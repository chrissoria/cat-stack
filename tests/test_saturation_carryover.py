"""classify(saturation=True) honors the options a single call honors.

The prompt (v01, original order) must be exactly what saturation=False sends, in
every prompt_style; creativity, per-model options, the formatter, safety saves,
fail_strategy and the pilot must carry over; options that change a single call's
flow and can't run in the grid must raise instead of being ignored.
"""

import json
from unittest.mock import patch

import pandas as pd
import pytest

import catstack
from catstack import _pilot_test
from catstack import text_functions_ensemble as tfe
from catstack._saturation import grid_prompts, run_saturation
from catstack.prompts.saturation_prompts import render

CATS = ["Partner", "Money", "Housing"]
CATS_STR = "\n".join(f"{i + 1}. {c}" for i, c in enumerate(CATS))
Q = "Why did you move?"
TEXT = "moved in with my wife"
REPLY = '{"1":"1","2":"0","3":"0"}'


def _capture(**kw):
    """Run classify on one text; return the (messages, kwargs) of every call."""
    sent = []

    def fake_complete(self, messages, **k):
        if not messages[-1]["content"].startswith("Reply with exactly"):   # skip the preflight
            sent.append((messages, {**k, "model": self.model}))
        return REPLY, None

    with patch("cat_stack._providers.UnifiedLLMClient.complete", fake_complete):
        out = catstack.classify(input_data=[TEXT], categories=CATS, api_key="k",
                                description=Q, check_verbosity=False, add_other=False,
                                json_retries=0, **{"user_model": "gpt-4o-mini", **kw})
    return out, sent


@pytest.mark.parametrize("style", ["current", "catllm_0.0.97"])
@pytest.mark.parametrize("multi_label", [True, False])
def test_v01_is_the_single_call_prompt(style, multi_label):
    opts = dict(prompt_style=style, multi_label=multi_label, system_prompt="Be careful.",
                examples=["'I moved for my partner' -> 1"])
    _, single = _capture(**opts)
    _, grid = _capture(saturation=True, saturation_variants=["v01"], **opts)
    assert len(single) == len(grid) == 1
    assert grid[0][0] == single[0][0]


@pytest.mark.parametrize("multi_label", [True, False])
def test_catllm_style_keeps_v01_json_wording(multi_label):
    # Runs made before prompt_style carried over used v01.json's text; with
    # prompt_style="catllm_0.0.97" the grid sends the same text, byte for byte.
    for system_prompt, examples in (("", ""), ("Be careful.", "Example: x -> 1")):
        (_, msgs, _, _), = grid_prompts(TEXT, CATS_STR, 3, survey_question=Q,
                                        examples_text=examples, multi_label=multi_label,
                                        system_prompt=system_prompt, variants=["v01"],
                                        prompt_style="catllm_0.0.97")
        assert msgs == render("v01", TEXT, CATS_STR, survey_question=Q, examples_text=examples,
                              multi_label=multi_label, system_prompt=system_prompt)


def test_other_variants_ignore_prompt_style():
    a = grid_prompts(TEXT, CATS_STR, 3, survey_question=Q, variants=["v02", "v07"],
                     prompt_style="current")
    b = grid_prompts(TEXT, CATS_STR, 3, survey_question=Q, variants=["v02", "v07"],
                     prompt_style="catllm_0.0.97")
    assert [m for _, m, _, _ in a] == [m for _, m, _, _ in b]


def test_draws_use_creativity_when_set():
    _, sent = _capture(saturation=True, saturation_variants=["v01", "v02"])
    assert [k["creativity"] for _, k in sent] == [0, 0]          # default: temperature 0
    _, sent = _capture(saturation=True, saturation_variants=["v01", "v02"], creativity=0.7)
    assert [k["creativity"] for _, k in sent] == [0.7, 0.7]


def test_per_model_creativity_carries_over():
    models = [("gpt-4o-mini", "openai", "k", {"creativity": 0.3}),
              ("gpt-4o", "openai", "k")]
    _, sent = _capture(models=models, saturation=True, saturation_variants=["v01"],
                       creativity=0.9)
    got = {k["model"]: k["creativity"] for _, k in sent}
    assert got == {"gpt-4o-mini": 0.3, "gpt-4o": 0.9}


def test_formatter_sees_the_shown_category_order():
    calls = []

    def formatter(json_result, reply, chunk_categories=None):
        calls.append(chunk_categories)
        return '{"1":"1","2":"0","3":"0"}'      # shown position 1

    class Client:
        def complete(self, **k):
            return "not json", None

    order = (2, 0, 1)                           # Housing, Partner, Money shown
    _, _, stats = run_saturation(Client(), TEXT, CATS_STR, 3, survey_question=Q,
                                 extract_json_fn=lambda r: '{"1":"e"}',
                                 formatter_fallback_fn=formatter, variants=["v01"],
                                 categories=CATS, orders=[(0, 1, 2), order], json_retries=0)
    assert calls == [None, ["Housing", "Partner", "Money"]]
    # shown position 1 is Housing, so the shuffled draw codes category 3
    assert stats["detail"] == {"v01_o00_r00": "100", "v01_o01_r00": "001"}


def test_strict_failure_leaves_cells_empty():
    def fake_complete(self, messages, **k):
        if self.model == "gpt-4o":
            return None, "API error"
        return REPLY, None

    with patch("cat_stack._providers.UnifiedLLMClient.complete", fake_complete):
        out = catstack.classify(input_data=[TEXT], categories=CATS, description=Q,
                                models=[("gpt-4o-mini", "openai", "k"), ("gpt-4o", "openai", "k")],
                                check_verbosity=False, add_other=False, json_retries=0,
                                saturation=True, saturation_variants=["v01", "v02"],
                                fail_strategy="strict", batch_retries=0, max_retries=1,
                                retry_delay=0)
    assert (out["processing_status"] == "error").all()
    cat_cols = [c for c in out.columns if c.startswith("category_")]
    assert out[cat_cols].isna().all().all()


def test_safety_saves_hold_proportions(tmp_path):
    saved = []
    original = tfe._save_partial_results

    def spy(*a, **k):
        original(*a, **k)
        saved.append(pd.read_csv(tmp_path / "out.csv"))

    def fake_complete(self, messages, **k):
        content = messages[-1]["content"]
        return (REPLY if content.startswith("Context:") else '{"1":"0","2":"0","3":"0"}'), None

    with patch("cat_stack._providers.UnifiedLLMClient.complete", fake_complete), \
            patch.object(tfe, "_save_partial_results", spy):
        catstack.classify(input_data=[TEXT], categories=CATS, api_key="k",
                          user_model="gpt-4o-mini", description=Q, check_verbosity=False,
                          add_other=False, json_retries=0, saturation=True,
                          saturation_variants=["v01", "v02", "v03", "v04"], safety=True,
                          filename="out.csv", save_directory=str(tmp_path))
    assert saved, "no safety save was written"
    part = saved[-1]
    col = next(c for c in part.columns if c.startswith("category_1_"))
    assert part[col].iloc[0] == pytest.approx(0.25)          # 1 of 4 draws, not the 0/1 vote
    assert any(c.startswith("saturation_draws_") for c in part.columns)


def test_two_step_from_a_model_option_runs_two_phases():
    sent = []

    def fake_complete(self, messages, **k):
        content = messages[-1]["content"]
        if content.startswith("Reply with exactly"):
            return REPLY, None
        sent.append((content, k))
        return "Partner", None                          # step 1: names, read in code

    with patch("cat_stack._providers.UnifiedLLMClient.complete", fake_complete):
        out = catstack.classify(input_data=[TEXT], categories=CATS, description=Q,
                                models=[("gpt-4o-mini", "openai", "k", {"two_step_classify": True})],
                                check_verbosity=False, add_other=False, json_retries=0,
                                json_formatter=False, saturation=True,
                                saturation_variants=["v01", "v02"])
    assert len(sent) == 2                                # no step-2 call needed
    assert all(k["json_schema"] is None and k["force_json"] is False for _, k in sent)
    assert "Read this text response" in sent[0][0]       # v01: the single call's step 1
    assert "names" in sent[1][0]                         # v02: its "names" answer line
    assert out["category_1"].iloc[0] == pytest.approx(1.0)


def test_several_models_refuse_consensus_options():
    models = [("gpt-4o-mini", "openai", "k"), ("gpt-4o", "openai", "k")]
    with pytest.raises(ValueError, match="consensus_threshold"):
        _capture(models=models, saturation=True, saturation_variants=["v01"],
                 consensus_threshold="majority")
    _capture(models=models, saturation=True, saturation_variants=["v01"])   # default is fine


def test_pilot_runs_the_grid_and_reads_proportions():
    seen = {}

    def fake_ensemble(**kw):
        seen.update(kw)
        n = len(kw["input_data"])
        return pd.DataFrame({"category_1": [0.7] * n, "category_2": [0.2] * n,
                             "category_3": [0.5] * n})

    with patch("builtins.input", return_value=""):
        res = _pilot_test.collect_corrections(
            [TEXT], CATS, models=[("gpt-4o-mini", "openai", "k")],
            classify_ensemble_fn=fake_ensemble,
            ensemble_kwargs={"saturation": True, "saturation_orders": 3,
                             "prompt_style": "catllm_0.0.97"},
            sample_size=1, ui="terminal")
    assert seen["saturation"] is True and seen["prompt_style"] == "catllm_0.0.97"
    assert res["corrections"][0]["original"] == {"Partner": 1, "Money": 0, "Housing": 1}


def test_classify_passes_saturation_to_the_pilot():
    captured = {}

    def fake_pilot(**kw):
        captured.update(kw["ensemble_kwargs"])
        return None                                  # user declines: classify stops

    with patch("catstack._pilot_test.run_pilot_test", fake_pilot):
        out = catstack.classify(input_data=[TEXT], categories=CATS, api_key="k",
                                user_model="gpt-4o-mini", description=Q,
                                check_verbosity=False, add_other=False, saturation=True,
                                saturation_orders=3, prompt_style="catllm_0.0.97",
                                pilot_test=1)
    assert out is None
    assert captured["saturation"] is True and captured["saturation_orders"] == 3
    assert captured["prompt_style"] == "catllm_0.0.97"
