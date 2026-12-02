"""classify(saturation=True) on Ollama models.

Ollama models default to two-step classification, which the saturation grid can't
use; under saturation that default is off, so every draw is one call. An explicit
request for two-step still raises. The Ollama server and model checks are mocked;
the requests are captured at the HTTP layer, so the Ollama payload (temperature,
think, JSON mode) is the one cat-stack would really send.
"""

import json
import json as json_mod
import re
from unittest.mock import patch

import pytest

import catstack
from catstack import text_functions_ensemble as tfe

CATS = ["Partner", "Money", "Housing"]
Q = "Why did you move?"
TEXTS = ["moved in with my wife", "rent went up"]


class _Resp:
    status_code = 200

    def __init__(self, body):
        self._body = body
        self.text = json.dumps(body)

    def json(self):
        return self._body

    def raise_for_status(self):
        pass


def _run(model="qwen3:0.6b", **kw):
    """Run saturation on an Ollama model; return (output, captured request bodies)."""
    bodies = []

    def fake_post(url, *a, json=None, **k):
        bodies.append(json)
        content = json["messages"][-1]["content"]
        if content.startswith("Reply with exactly"):
            reply = '{"1":"0"}'
        else:
            # code the category by name, at whatever position it is shown
            want = "Money" if "rent went up" in content else "Partner"
            shown = dict(re.findall(r"^(\d+)\. (\w+)", content, flags=re.M))
            reply = json_mod.dumps({n: str(int(c == want)) for n, c in shown.items()})
        return _Resp({"choices": [{"message": {"content": reply}}],
                      "usage": {"prompt_tokens": 10, "completion_tokens": 5}})

    with patch.object(tfe, "check_ollama_running", lambda *a, **k: True), \
            patch.object(tfe, "check_ollama_model", lambda *a, **k: True), \
            patch("requests.post", fake_post), \
            patch("requests.Session.post", lambda self, url, *a, **k: fake_post(url, *a, **k)):
        out = catstack.classify(input_data=TEXTS, categories=CATS, user_model=model,
                                model_source="ollama", description=Q, check_verbosity=False,
                                add_other=False, json_formatter=False, saturation=True,
                                **kw)
    calls = [b for b in bodies if not b["messages"][-1]["content"].startswith("Reply with exactly")]
    return out, calls


def test_ollama_saturation_runs_one_call_per_draw():
    out, calls = _run(saturation_orders=2)
    assert len(calls) == len(TEXTS) * 10 * 2                   # no two-step second calls
    assert list(out["category_1"]) == [pytest.approx(1.0), pytest.approx(0.0)]
    assert list(out["category_2"]) == [pytest.approx(0.0), pytest.approx(1.0)]
    assert list(out["saturation_draws"]) == [20, 20]


def test_ollama_payload_has_temperature_think_and_schema():
    _, calls = _run(saturation_variants=["v01", "v02"], thinking_budget=0)
    for body in calls:
        assert body["temperature"] == 0                          # saturation's temperature
        assert body["think"] is False                            # qwen3 with thinking off
        rf = body["response_format"]                               # schema enforced
        assert rf["type"] == "json_schema"
        assert sorted(rf["json_schema"]["schema"]["properties"]) == ["1", "2", "3"]


def test_ollama_creativity_carries_over():
    _, calls = _run(saturation_variants=["v01"], creativity=0.6)
    assert {b["temperature"] for b in calls} == {0.6}


def test_ollama_explicit_two_step_is_refused():
    with pytest.raises(ValueError, match="two_step_classify|two-step"):
        _run(saturation_variants=["v01"], two_step_classify=True)


def test_old_ollama_without_schema_support_falls_back_to_json_mode():
    from catstack._providers import UnifiedLLMClient
    sent = []

    class Bad:
        status_code = 400
        text = '{"error": "unsupported response_format type json_schema"}'

    def fake_post(url, *a, json=None, **k):
        sent.append(json["response_format"])
        if json["response_format"]["type"] == "json_schema":
            return Bad()
        return _Resp({"choices": [{"message": {"content": '{"1":"1"}'}}]})

    client = UnifiedLLMClient(provider="ollama", api_key=None, model="qwen3:0.6b")
    schema = {"type": "object", "properties": {"1": {"type": "string"}}, "required": ["1"]}
    with patch("requests.post", fake_post):
        for _ in range(2):
            reply, err = client.complete(messages=[{"role": "user", "content": "x"}],
                                         json_schema=schema, creativity=0)
            assert err is None and reply == '{"1":"1"}'
    # the first call tried the schema once, then JSON mode; the second went straight to JSON mode
    assert [r["type"] for r in sent] == ["json_schema", "json_object", "json_object"]
