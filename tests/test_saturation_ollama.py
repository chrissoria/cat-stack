"""classify(saturation=True) on Ollama models.

Ollama models default to two-step classification. Under saturation the grid then
runs in two phases: every draw asks for the names of the categories that apply
(plain text, no JSON mode), then the distinct replies are structured, in code
when the names match, else by one step-2 call each. two_step_classify=False runs
one JSON call per draw with the schema enforced. The Ollama server and model
checks are mocked; requests are captured at the HTTP layer, so the payloads are
the ones cat-stack would really send.
"""

import json
import re
from unittest.mock import patch

import pytest

import catstack
from catstack import text_functions_ensemble as tfe
from catstack._saturation import grid_prompts, read_names_reply
from catstack.text_functions import two_step_step1_messages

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


def _want(content):
    return "Money" if "rent went up" in content else "Partner"


def _shown(content):
    return dict(re.findall(r"^(\d+)\. (\w+)", content, flags=re.M))


def _default_reply(body):
    """A well-behaved model: names in step 1, JSON for JSON calls."""
    content = body["messages"][-1]["content"]
    if "Selected categories" in content:                      # step 2
        sel = content.split("Selected categories")[1]
        return json.dumps({str(i + 1): str(int(c in sel.split("Output a JSON")[0]))
                           for i, c in enumerate(CATS)})
    if "response_format" not in body:                         # step 1: names
        return _want(content)
    return json.dumps({n: str(int(c == _want(content))) for n, c in _shown(content).items()})


def _run(model="qwen3:0.6b", reply=_default_reply, **kw):
    """Run saturation on an Ollama model; return (output, step-1/JSON calls, step-2 calls)."""
    bodies = []

    def fake_post(url, *a, json=None, **k):
        bodies.append(json)
        content = json["messages"][-1]["content"]
        text = '{"1":"0"}' if content.startswith("Reply with exactly") else reply(json)
        return _Resp({"choices": [{"message": {"content": text}}],
                      "usage": {"prompt_tokens": 10, "completion_tokens": 5}})

    with patch.object(tfe, "check_ollama_running", lambda *a, **k: True), \
            patch.object(tfe, "check_ollama_model", lambda *a, **k: True), \
            patch("requests.post", fake_post), \
            patch("requests.Session.post", lambda self, url, *a, **k: fake_post(url, *a, **k)):
        out = catstack.classify(input_data=TEXTS, categories=CATS, user_model=model,
                                model_source="ollama", description=Q, check_verbosity=False,
                                add_other=False, json_formatter=False, saturation=True,
                                **kw)
    bodies = [b for b in bodies if not b["messages"][-1]["content"].startswith("Reply with exactly")]
    step2 = [b for b in bodies if "Selected categories" in b["messages"][-1]["content"]]
    return out, [b for b in bodies if b not in step2], step2


def test_ollama_default_runs_two_phases():
    out, calls, step2 = _run(saturation_orders=2)
    assert len(calls) == len(TEXTS) * 10 * 2                   # one step-1 call per draw
    assert step2 == []                                         # names matched in code
    for b in calls:
        assert "response_format" not in b                      # plain text, no JSON mode
        assert b["temperature"] == 0 and b["think"] is False
        assert b["reasoning_effort"] == "none"                 # what Ollama's /v1 honors
        assert b["max_tokens"] == 512                          # a looping model stops
    assert list(out["category_1"]) == [pytest.approx(1.0), pytest.approx(0.0)]
    assert list(out["category_2"]) == [pytest.approx(0.0), pytest.approx(1.0)]
    assert list(out["saturation_draws"]) == [20, 20]


def test_thinking_on_caps_at_budget_plus_answer():
    _, calls, _ = _run(saturation_orders=1, thinking_budget=1024)
    for b in calls:
        assert b["think"] is not False
        assert b["max_tokens"] == 1024 + 512                   # no runaway thought


def test_shown_numbers_are_read_in_the_draws_order():
    def numbers(body):
        content = body["messages"][-1]["content"]
        return next(n for n, c in _shown(content).items() if c == _want(content))
    out, _, step2 = _run(reply=numbers, saturation_orders=3)
    assert step2 == []
    assert list(out["category_1"]) == [pytest.approx(1.0), pytest.approx(0.0)]
    assert list(out["category_2"]) == [pytest.approx(0.0), pytest.approx(1.0)]


def test_unreadable_replies_go_to_step_2_once_each():
    def vague(body):
        content = body["messages"][-1]["content"]
        if "Selected categories" in content:
            want = "2" if "the cash one" in content else "1"
            return json.dumps({str(k): str(int(str(k) == want)) for k in (1, 2, 3)})
        if "response_format" not in body:
            return "the cash one" if _want(content) == "Money" else "the spouse one"
        raise AssertionError("unexpected JSON call")
    out, calls, step2 = _run(reply=vague, saturation_orders=2)
    assert len(calls) == 40
    assert len(step2) == 2                                     # one per distinct reply
    for b in step2:                                            # schema, original order
        assert b["response_format"]["type"] == "json_schema"
        assert b["max_tokens"] == 256
    assert list(out["category_1"]) == [pytest.approx(1.0), pytest.approx(0.0)]
    assert list(out["category_2"]) == [pytest.approx(0.0), pytest.approx(1.0)]


def test_two_step_off_sends_one_json_call_per_draw():
    out, calls, step2 = _run(saturation_variants=["v01", "v02"], thinking_budget=0,
                             two_step_classify=False)
    assert len(calls) == 4 and step2 == []
    for body in calls:
        assert body["temperature"] == 0 and body["think"] is False
        rf = body["response_format"]                           # schema enforced
        assert rf["type"] == "json_schema"
        assert sorted(rf["json_schema"]["schema"]["properties"]) == ["1", "2", "3"]
    assert list(out["category_1"]) == [pytest.approx(1.0), pytest.approx(0.0)]


def test_creativity_carries_over():
    _, calls, _ = _run(saturation_variants=["v01"], creativity=0.6)
    assert {b["temperature"] for b in calls} == {0.6}


def test_v01_step1_is_the_single_two_step_prompt():
    cats_str = "\n".join(f"{i + 1}. {c}" for i, c in enumerate(CATS))
    (_, msgs, schema, _), = grid_prompts(TEXTS[0], cats_str, 3, survey_question=Q,
                                         variants=["v01"], prompt_style="current",
                                         two_step=True)
    assert schema is None
    assert msgs == two_step_step1_messages(TEXTS[0], cats_str, Q)


def test_single_two_step_call_sends_step1_as_plain_text():
    out, calls, step2 = None, [], []
    bodies = []

    def fake_post(url, *a, json=None, **k):
        bodies.append(json)
        text = '{"1":"0"}' if json["messages"][-1]["content"].startswith("Reply with exactly") \
            else _default_reply(json)
        return _Resp({"choices": [{"message": {"content": text}}]})

    with patch.object(tfe, "check_ollama_running", lambda *a, **k: True), \
            patch.object(tfe, "check_ollama_model", lambda *a, **k: True), \
            patch("requests.post", fake_post), \
            patch("requests.Session.post", lambda self, url, *a, **k: fake_post(url, *a, **k)):
        out = catstack.classify(input_data=TEXTS[:1], categories=CATS, user_model="qwen3:0.6b",
                                model_source="ollama", description=Q, check_verbosity=False,
                                add_other=False, json_formatter=False)
    step1 = [b for b in bodies if "Read this text response" in b["messages"][-1]["content"]]
    assert step1 and all("response_format" not in b for b in step1)
    assert out["category_1"].iloc[0] == 1


@pytest.mark.parametrize("reply,codes,canon", [
    ("Partner\nHousing", {"1": 1, "2": 0, "3": 1}, "Partner\nHousing"),
    ("- partner.\n* **Money**", {"1": 1, "2": 1, "3": 0}, "Partner\nMoney"),
    ("None", {"1": 0, "2": 0, "3": 0}, "None"),
    ("1. None", {"1": 0, "2": 0, "3": 0}, "None"),
    ("1. Partner: None\n2. None\n3. Housing: None", {"1": 0, "2": 0, "3": 0}, "None"),
    ("Money\n2. Housing: None", {"1": 0, "2": 1, "3": 0}, "Money"),
    ("Partner, Money", {"1": 1, "2": 1, "3": 0}, "Partner\nMoney"),
    ('["Housing"]', {"1": 0, "2": 0, "3": 1}, "Housing"),
    ("<think>hmm</think>\nMoney", {"1": 0, "2": 1, "3": 0}, "Money"),
    ("hous", {"1": 0, "2": 0, "3": 1}, "Housing"),             # one partial match
    ("the cash one", None, "the cash one"),
    ("", None, None),
])
def test_read_names_reply(reply, codes, canon):
    assert read_names_reply(reply, CATS) == (codes, canon)


def test_read_names_reply_maps_shown_numbers():
    # shown order Housing, Partner, Money: "1" is Housing, "3." is Money
    assert read_names_reply("1\n3.", CATS, (2, 0, 1)) == ({"1": 0, "2": 1, "3": 1},
                                                          "Housing\nMoney")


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
