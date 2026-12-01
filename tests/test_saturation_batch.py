"""Saturation in batch mode: every draw's first request prefetched as batch jobs.

The batch path must send exactly the requests the live path sends and give the
same output. The Message Batches API is faked: created jobs are kept in memory
and answered from each request's payload by the same reply function the live
fake uses, so equal outputs mean the same requests reached the same draws.
"""

import json
from unittest.mock import patch

import pandas as pd
import pytest

import catstack
from catstack import _saturation_batch as sb
from catstack._saturation import ReplyCache

CATS = ["Partner", "Money", "Housing", "Work"]
Q = "Why did you move?"
INPUTS = ["moved in with my wife", "rent went up", float("nan"), "new job across town"]
TEXTS = [t for t in INPUTS if isinstance(t, str)]
GRID = dict(saturation_orders=3, saturation_variants=["v01", "v02"], saturation_repeats=2)


def reply_for(payload):
    """A reply that depends on the whole request: codes drawn from its hash."""
    h = ReplyCache.payload_key(payload)
    return json.dumps({str(k + 1): str(int(h[k], 16) % 2) for k in range(len(CATS))})


class FakeAPI:
    """Live calls and batch jobs, both answered by reply_for."""

    def __init__(self, fail=lambda custom_id: False):
        self.live, self.jobs, self.creates, self.downloads, self.fail = [], {}, 0, 0, fail

    def complete(self, client, messages, json_schema=None, creativity=None, thinking_budget=None,
                 force_json=True, **kw):
        payload = client._build_payload(messages, json_schema, creativity,
                                        thinking_budget=thinking_budget, force_json=force_json)
        if any(f'"{t}"' in messages[-1]["content"] for t in TEXTS):
            self.live.append(payload)
        return reply_for(payload), None

    def create(self, provider, api_key, model, file_id=None, requests_list=None):
        self.creates += 1
        job_id = f"msgbatch_{len(self.jobs):03d}"
        self.jobs[job_id] = requests_list
        return job_id

    def download(self, provider, api_key, job_id, status_data):
        self.downloads += 1
        out = []
        for r in self.jobs[job_id]:
            if self.fail(r["custom_id"]):
                result = {"type": "errored", "error": {"type": "api_error"}}
            else:
                result = {"type": "succeeded", "message": {
                    "content": [{"type": "text", "text": reply_for(r["params"])}],
                    "usage": {"input_tokens": 100, "output_tokens": 7}}}
            out.append(json.dumps({"custom_id": r["custom_id"], "result": result}))
        return "\n".join(out)


def run(api, inputs=INPUTS, **kw):
    def complete(self, messages, **k):
        return api.complete(self, messages, **k)

    with patch("catstack._providers.UnifiedLLMClient.complete", complete), \
            patch.object(sb, "_create_batch_job", api.create), \
            patch.object(sb, "_download_batch_results", api.download), \
            patch.object(sb, "_wait", lambda *a, **k: None):
        return catstack.classify(input_data=list(inputs), categories=CATS, api_key="k",
                                 user_model="claude-haiku-5-5", description=Q,
                                 check_verbosity=False, add_other=False, saturation=True,
                                 saturation_keep_draws=True, **GRID, **kw)


def cols(out):
    keep = [c for c in out.columns if c.startswith("category_") or c.startswith("saturation_")]
    return out[keep]


def test_batch_sends_the_live_requests_and_gives_the_same_output(tmp_path):
    live = FakeAPI()
    out_live = run(live)
    batch = FakeAPI()
    out_batch = run(batch, batch_mode=True, saturation_batch_dir=tmp_path / "b")
    sent = [r["params"] for job in batch.jobs.values() for r in job]
    assert sorted(map(ReplyCache.payload_key, sent)) == sorted(map(ReplyCache.payload_key, live.live))
    assert len(sent) == len(TEXTS) * 2 * 3 * 2
    assert batch.live == []                       # no classification call went out live
    pd.testing.assert_frame_equal(cols(out_live), cols(out_batch))
    assert json.loads((tmp_path / "b" / "usage.json").read_text())["succeeded"] == len(sent)


def test_rerun_reattaches_to_saved_batches(tmp_path):
    api = FakeAPI()
    first = run(api, batch_mode=True, saturation_batch_dir=tmp_path)
    creates, downloads = api.creates, api.downloads
    again = run(api, batch_mode=True, saturation_batch_dir=tmp_path)
    assert (api.creates, api.downloads) == (creates, downloads)   # nothing sent or fetched again
    pd.testing.assert_frame_equal(cols(first), cols(again))


def test_requests_split_into_several_jobs(tmp_path):
    api = FakeAPI()
    with patch.object(sb, "MAX_REQUESTS", 5):
        out = run(api, batch_mode=True, saturation_batch_dir=tmp_path)
    assert len(api.jobs) == -(-len(TEXTS) * 12 // 5) and api.live == []
    pd.testing.assert_frame_equal(cols(out), cols(run(FakeAPI())))


def test_a_few_failed_requests_are_sent_live(tmp_path):
    api = FakeAPI(fail=lambda cid: cid == "i1-v02_o01_r01")
    with patch.object(sb, "MAX_FAILED_SHARE", 0.05):          # 1 of 36 here
        out = run(api, batch_mode=True, saturation_batch_dir=tmp_path)
    assert len(api.live) == 1
    pd.testing.assert_frame_equal(cols(out), cols(run(FakeAPI())))


def test_many_failed_requests_stop_the_run(tmp_path):
    api = FakeAPI(fail=lambda cid: True)
    with pytest.raises(RuntimeError, match="stopping rather than sending them live"):
        run(api, batch_mode=True, saturation_batch_dir=tmp_path)
    assert api.live == []


def test_state_dir_for_other_requests_is_refused(tmp_path):
    run(FakeAPI(), batch_mode=True, saturation_batch_dir=tmp_path)
    with pytest.raises(ValueError, match="holds batches for other requests"):
        run(FakeAPI(), inputs=TEXTS[:2], batch_mode=True, saturation_batch_dir=tmp_path)


def test_only_anthropic_and_one_model():
    with pytest.raises(ValueError, match="Anthropic models only"):
        catstack.classify(input_data=["x"], categories=CATS, api_key="k", user_model="gpt-4o-mini",
                          saturation=True, batch_mode=True, check_verbosity=False, add_other=False)
    with pytest.raises(ValueError, match="needs saturation=True and batch_mode=True"):
        catstack.classify(input_data=["x"], categories=CATS, api_key="k",
                          user_model="claude-haiku-5-5", saturation=True,
                          saturation_batch_dir="somewhere", check_verbosity=False, add_other=False)
