"""Saturation draws through Anthropic's Message Batches API, at the batch discount.

classify(saturation=True, batch_mode=True) calls prefetch_saturation_replies()
before the usual saturation loop. It builds every draw's first request for every
response exactly as run_saturation would send it (grid_prompts for the prompts,
the client's own payload builder for the request), sends them as batch jobs, and
returns a ReplyCache of the replies keyed by the request payload. The saturation
loop then runs as usual with that cache: a draw whose request is in the cache
takes the batch reply, and anything else (a JSON re-ask, a request the batch
lost) is sent live, as in a run without batch mode. Because the cache is keyed
by the payload, a batch reply can only stand in for the identical request.

State: with state_dir, manifest.json records the batch ids as each is created,
and each batch's results are saved there once downloaded, so a stopped run
re-attaches to its batches instead of paying for them again. usage.json there
sums the batch replies' tokens.

Failed requests: a request the batch didn't answer (errored, expired, canceled,
or missing) is sent live by the saturation loop. If more than max_failed_share
of the requests failed, prefetch stops with an error instead, so a broken batch
can't quietly turn into a full-price live run.
"""

import hashlib
import json
import time
from pathlib import Path

import pandas as pd
import requests

from ._batch import (BATCH_ENDPOINTS, _build_jsonl_line, _create_batch_job,
                     _download_batch_results, _get_batch_headers)
from ._providers import UnifiedLLMClient
from ._saturation import (SATURATION_CREATIVITY, ReplyCache, draw_id, draw_thinking_budget,
                          grid_prompts)

MAX_REQUESTS = 5000             # requests per batch job
MAX_BYTES = 64 * 2**20          # request body per batch job (sent inline in one POST)
MAX_FAILED_SHARE = 0.02         # above this share of failed requests, stop instead of going live


def saturation_requests(client, items, n_cats, categories, categories_str, orders, variants,
                        repeats, survey_question, examples_text, multi_label, system_prompt,
                        json_schema, thinking_budget, provider, creativity=SATURATION_CREATIVITY,
                        prompt_style=None):
    """[(custom_id, payload key, payload)] for every draw's first request, in row order.
    Rows classify skips (missing text) are skipped here too."""
    budget = draw_thinking_budget(provider, thinking_budget)
    out = []
    for i, item in enumerate(items):
        if item is None or (not isinstance(item, str) and pd.isna(item)):
            continue
        for key, messages, schema, _ in grid_prompts(
                item, categories_str, n_cats, survey_question=survey_question,
                examples_text=examples_text, multi_label=multi_label,
                system_prompt=system_prompt, json_schema=json_schema, variants=variants,
                categories=categories, orders=orders, repeats=repeats,
                prompt_style=prompt_style):
            payload = client._build_payload(messages, schema, creativity,
                                            thinking_budget=budget)
            out.append((f"i{i}-{draw_id(*key)}", ReplyCache.payload_key(payload), payload))
    return out


def _groups(lines, max_requests=None, max_bytes=None):
    """Split batch lines into jobs of at most max_requests and about max_bytes each."""
    max_requests, max_bytes = max_requests or MAX_REQUESTS, max_bytes or MAX_BYTES
    groups, cur, size = [], [], 0
    for line in lines:
        n = len(json.dumps(line).encode("utf-8"))
        if cur and (len(cur) >= max_requests or size + n > max_bytes):
            groups.append(cur)
            cur, size = [], 0
        cur.append(line)
        size += n
    if cur:
        groups.append(cur)
    return groups


def _status(api_key, job_id):
    url = BATCH_ENDPOINTS["anthropic"]["status"].format(job_id=job_id)
    for attempt in range(6):
        try:
            resp = requests.get(url, headers=_get_batch_headers("anthropic", api_key), timeout=30)
            if resp.status_code < 500:
                resp.raise_for_status()
                return resp.json()
        except requests.exceptions.RequestException as e:
            if attempt == 5:
                raise
            print(f"  [batch] status check failed ({e}); retrying")
        time.sleep(min(30 * 2 ** attempt, 300))
    raise RuntimeError(f"batch {job_id}: status unavailable")


def _wait(api_key, job_ids, poll_interval, timeout):
    """Poll every batch until all have ended; one progress line per round."""
    start, ended = time.time(), {}
    while True:
        counts = {"processing": 0, "succeeded": 0, "errored": 0, "canceled": 0, "expired": 0}
        for job_id in job_ids:
            if job_id not in ended:
                data = _status(api_key, job_id)
                if data.get("processing_status") == "ended":
                    ended[job_id] = data
                cur = data
            else:
                cur = ended[job_id]
            for k in counts:
                counts[k] += (cur.get("request_counts") or {}).get(k, 0)
        mins = (time.time() - start) / 60
        print(f"  [batch] {len(ended)}/{len(job_ids)} batches ended, {mins:.0f} min: "
              + ", ".join(f"{k} {v:,}" for k, v in counts.items() if v), flush=True)
        if len(ended) == len(job_ids):
            return
        if time.time() - start > timeout:
            raise TimeoutError(f"batches not ended after {timeout / 3600:.1f}h; rerun with the same "
                               "state_dir to re-attach to them")
        time.sleep(poll_interval)


def prefetch_saturation_replies(cfg, items, *, n_cats, categories, categories_str, orders,
                                variants, repeats, survey_question="", examples_text="",
                                multi_label=True, system_prompt="", json_schema=None,
                                thinking_budget=0, state_dir=None, poll_interval=60.0,
                                timeout=86400.0, max_failed_share=None, max_requests=None,
                                creativity=SATURATION_CREATIVITY, prompt_style=None):
    """Send every draw's first request as Message Batches jobs; return a ReplyCache."""
    max_failed_share = MAX_FAILED_SHARE if max_failed_share is None else max_failed_share
    provider, api_key, model = cfg["provider"], cfg["api_key"], cfg["model"]
    if provider != "anthropic":
        raise ValueError(f"saturation with batch_mode=True supports Anthropic models only, got {provider}")
    client = UnifiedLLMClient(provider=provider, api_key=api_key, model=model)
    reqs = saturation_requests(client, items, n_cats, categories, categories_str, orders, variants,
                               repeats, survey_question, examples_text, multi_label, system_prompt,
                               json_schema, thinking_budget, provider, creativity=creativity,
                               prompt_style=prompt_style)
    if not reqs:
        return ReplyCache()
    key_of = {cid: key for cid, key, _ in reqs}
    fingerprint = hashlib.sha256("\n".join(f"{cid} {key}" for cid, key, _ in reqs)
                                 .encode("utf-8")).hexdigest()

    state_dir = Path(state_dir) if state_dir else None
    manifest = {"fingerprint": fingerprint, "model": model, "requests": len(reqs), "batches": []}
    if state_dir:
        state_dir.mkdir(parents=True, exist_ok=True)
        mpath = state_dir / "manifest.json"
        if mpath.exists():
            saved = json.loads(mpath.read_text())
            if saved.get("fingerprint") != fingerprint:
                raise ValueError(f"{state_dir} holds batches for other requests; use a new state_dir")
            manifest = saved
            print(f"[batch] re-attaching to {len(manifest['batches'])} batch(es) in {state_dir}")
    else:
        print("[batch] no state_dir: a stopped run can't re-attach to its batches")

    groups = _groups([_build_jsonl_line(provider, cid, payload, model) for cid, _, payload in reqs],
                     max_requests=max_requests)
    print(f"[batch] {len(reqs):,} requests in {len(groups)} batch job(s) for {model}")
    for gi, group in enumerate(groups):
        if gi < len(manifest["batches"]):
            assert manifest["batches"][gi]["first"] == group[0]["custom_id"], "batch split changed"
            continue
        job_id = _create_batch_job(provider=provider, api_key=api_key, model=model,
                                   requests_list=group)
        manifest["batches"].append({"id": job_id, "n": len(group), "first": group[0]["custom_id"],
                                    "last": group[-1]["custom_id"], "created": time.time()})
        if state_dir:
            (state_dir / "manifest.json").write_text(json.dumps(manifest, indent=1))
        print(f"  [batch] created {job_id} ({len(group):,} requests)", flush=True)

    _wait(api_key, [b["id"] for b in manifest["batches"]], poll_interval, timeout)

    cache, seen, failed = ReplyCache(), set(), []
    usage = {"requests": len(reqs), "succeeded": 0, "input_tokens": 0, "output_tokens": 0,
             "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0}
    for b in manifest["batches"]:
        path = state_dir / f"results_{b['id']}.jsonl" if state_dir else None
        if path is not None and path.exists():
            raw = path.read_text()
        else:
            raw = _download_batch_results(provider, api_key, b["id"], {})
            if path is not None:
                path.write_text(raw)
        for line in raw.splitlines():
            if not line.strip():
                continue
            data = json.loads(line)
            cid, result = data.get("custom_id"), data.get("result") or {}
            if cid not in key_of:
                continue
            seen.add(cid)
            if result.get("type") != "succeeded":
                failed.append((cid, result.get("type"), str(result.get("error", ""))[:300]))
                continue
            message = result.get("message") or {}
            cache.put(key_of[cid], client._parse_response(message))
            usage["succeeded"] += 1
            for k in ("input_tokens", "output_tokens", "cache_read_input_tokens",
                      "cache_creation_input_tokens"):
                usage[k] += (message.get("usage") or {}).get(k) or 0
    missing = [cid for cid in key_of if cid not in seen]
    failed += [(cid, "missing", "") for cid in missing]
    usage["failed"] = len(failed)
    if state_dir:
        (state_dir / "usage.json").write_text(json.dumps(usage, indent=1))
    print(f"[batch] {usage['succeeded']:,} of {len(reqs):,} requests answered; "
          f"{usage['input_tokens']:,} input and {usage['output_tokens']:,} output tokens")
    if failed:
        kinds = pd.Series([f[1] for f in failed]).value_counts().to_dict()
        print(f"[batch] {len(failed):,} request(s) failed {kinds}, e.g. {failed[0]}")
        if len(failed) > max_failed_share * len(reqs):
            raise RuntimeError(
                f"{len(failed):,} of {len(reqs):,} batch requests failed (more than "
                f"{max_failed_share:.0%}); stopping rather than sending them live. "
                f"Details in {state_dir or 'the output above'}.")
        print("[batch] the saturation loop will send them live")
    return cache
