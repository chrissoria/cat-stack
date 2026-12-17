"""Catch-all detection and the add_other modes. No model is ever called."""

from unittest.mock import patch

import pytest

from catstack._category_analysis import (
    OTHER_CATEGORY_TEXT,
    _catch_all_verdict,
    none_may_apply_line,
    has_other_category,
    resolve_other_category,
)

YES = [
    "Other", "other", "OTHER.", "Others", "Other reason", "Other Reasons", "Other_reason",
    "Any other response", "All others", "7. Other", "Other (please specify)", "**Other**",
    "Other: The response does not fit any of the above categories.",
    "Other (does not fit any of the above categories, or too vague to classify)",
    "Other - anything not listed", "Other/Misc", "Other, unclear", "Other or unclear",
    "Something else", "Anything else", "Everything else", "Misc.", "Miscellaneous: odds and ends",
    "Catch-all", "Residual", "N/A", "None", "None of the above", "None of these",
    "None of the categories apply", "None of the above descriptions apply",
    "None/Not Clear", "Not Clear / Uncodeable", "other / not categorizable", "No category applies", "Does not fit", "Doesn’t fit any category",
    "Uncodeable", "Uncodable", "Uncoded", "Uncategorized", "Unclassified", "Not listed",
    "Unclear", "Unknown", "Neutral", "Ambiguous: hard to tell",
    "Otro", "Otra", "Ninguna de las anteriores", "Autre", "Sonstiges", "Outros", "其他",
]
MAYBE = [
    "Other housing reasons", "Other_Help", "Other Reasons for No Help", "Other family members",
    "Family or other", "General: responses that do not fit any of the other categories",
    "Residue: anything not covered by the categories above",
    "Responses that don't fit any other category",
    # from real codebooks
    "Support due to reasons not covered in the other categories.",
    "No support due to reasons not encompassed in the other categories.",
    "A valid response that is not included in the other categories.",
    "a reason for moving that does not fit into any other category above",
]
NO = [
    "Significant other", "Helping others", "Trust in others", "Other-oriented motives",
    "Family", "No friends", "No Family", "No steps taken", "Mother", "Brother", "Another job",
    "Job: moved for work, school, or other career reasons",
    "Financial: rent, pay cuts, and other money concerns",
    "Personal Character: the friend is kind, loyal, or otherwise dependable",
    "Does not fit the clinical profile", "Not married", "Unknown caller complaints",
    "Anxiety: worry that does not improve", "Neutral country policy", "Don't know",
    "indicates confidence in receiving support based on promises made by others",
    "caring: Displaying kindness and concern for others.", "None-smoker",
    "Nonetheless satisfied", "Unclear instructions", "Misconduct",
    "Duration: they have known each other for years, not mentioned above age ten",
]


@pytest.mark.parametrize("label", YES)
def test_clear_catch_alls(label):
    assert _catch_all_verdict(label) == "yes"


@pytest.mark.parametrize("label", MAYBE)
def test_possible_catch_alls(label):
    assert _catch_all_verdict(label) == "maybe"


@pytest.mark.parametrize("label", NO)
def test_ordinary_categories(label):
    assert _catch_all_verdict(label) == "no"


def test_auto_adds_the_described_category_and_says_so(capsys):
    cats = ["Family", "Job"]
    assert resolve_other_category(cats) == ["Family", "Job", OTHER_CATEGORY_TEXT]
    assert cats == ["Family", "Job"]
    assert "add_other=True" in capsys.readouterr().out
    assert resolve_other_category(cats, is_text=False) == ["Family", "Job", "Other"]


def test_none_means_the_default():
    cats = ["Family", "Job"]
    assert resolve_other_category(cats, None) == resolve_other_category(cats)


def test_adding_twice_changes_nothing():
    once = resolve_other_category(["Family", "Job"])
    assert resolve_other_category(once) == once


def test_auto_holds_back_on_a_possible_catch_all_but_true_adds(capsys):
    cats = ["Job", "Other housing reasons"]
    assert resolve_other_category(cats) == cats
    assert "Other housing reasons" in capsys.readouterr().out
    assert len(resolve_other_category(cats, True)) == 3


@pytest.mark.parametrize("cats", [["Mentions family"], ["Yes", "No"], ["True", "False"],
                                  ["Job", "Misc"], [], "auto"])
def test_auto_leaves_these_alone(cats):
    assert resolve_other_category(cats) == cats


def test_false_never_adds_and_bad_value_raises():
    assert resolve_other_category(["A", "B"], False) == ["A", "B"]
    with pytest.raises(ValueError):
        resolve_other_category(["A", "B"], "yes please")


def test_prompt_mode_asks():
    with patch("builtins.input", return_value="n"):
        assert resolve_other_category(["A", "B"], "prompt") == ["A", "B"]
    with patch("builtins.input", return_value=""):
        assert len(resolve_other_category(["A", "B"], "prompt")) == 3


def test_has_other_category_without_a_key_is_rules_only():
    assert has_other_category(["Job", "Other reasons"])
    assert not has_other_category(["Job", "Family"])


def _classify(**kw):
    import catstack
    kw.setdefault("categories", ["Job", "Family"])
    sent = []

    def fake_complete(self, messages, **_):
        sent.append(messages[-1]["content"])
        return '{"1":"1","2":"0","3":"0"}', None

    with patch("cat_stack._providers.UnifiedLLMClient.complete", fake_complete), \
         patch("builtins.input", side_effect=AssertionError("classify() must not ask")):
        df = catstack.classify(input_data=["moved for work"],
                               api_key="k", user_model="gpt-4o-mini", check_verbosity=False, **kw)
    return df, [m for m in sent if "Categorize this" in m][0]


def _cat_cols(df):
    return [c for c in df.columns if c.startswith("category_")]


def test_default_offers_other_but_does_not_return_it(tmp_path):
    import pandas as pd
    df, prompt = _classify(filename="out.csv", save_directory=str(tmp_path))
    assert f"3. {OTHER_CATEGORY_TEXT}" in prompt
    assert _cat_cols(df) == ["category_1", "category_2"]
    saved = pd.read_csv(tmp_path / "out.csv")
    assert list(saved.columns) == list(df.columns)


def test_true_returns_and_saves_other(tmp_path):
    import pandas as pd
    df, prompt = _classify(add_other=True, filename=str(tmp_path / "out.csv"))
    assert f"3. {OTHER_CATEGORY_TEXT}" in prompt
    assert _cat_cols(df)[-1] == "category_3"
    assert "category_3" in pd.read_csv(tmp_path / "out.csv").columns


def test_a_catch_all_of_the_users_own_is_always_returned():
    df, prompt = _classify(categories=["Job", "Family", "Something else"])
    assert "4." not in prompt
    assert "category_3" in df.columns


def test_ensemble_output_has_no_other_columns():
    df, prompt = _classify(models=[("gpt-4o-mini", "openai", "k"), ("gpt-4o", "openai", "k")])
    assert f"3. {OTHER_CATEGORY_TEXT}" in prompt
    assert "category_2_consensus" in df.columns
    assert not [c for c in df.columns if c.startswith("category_3")]


@pytest.mark.parametrize("add_other,n", [(None, 2), (False, 2), (True, 3)])
def test_chunked_output(add_other, n):
    df, _ = _classify(add_other=add_other, categories_per_call=1)
    assert len(_cat_cols(df)) == n


@pytest.mark.parametrize("kw", [{"add_other": False}, {"prompt_style": "catllm_0.0.97"},
                                {"prompt_style": "catllm_0.0.97", "add_other": None}])
def test_classify_does_not_add(kw):
    df, prompt = _classify(**kw)
    assert "Other" not in prompt
    assert "category_3" not in df.columns


@pytest.mark.parametrize("last,tail", [
    (OTHER_CATEGORY_TEXT, " If none do, assign category 3 (Other)."),
    ("Something else", " If none do, assign category 3 (Something else)."),
    ("None of the above", " If none do, assign category 3 (None of the above)."),
    ("Neutral: no emotion", ""),      # a real category, not a home for off-list answers
    ("Unclear", ""),
    ("Other housing reasons", ""),
    ("School", ""),
])
def test_none_line_points_to_other(last, tail):
    line = none_may_apply_line(f"1. Job\n2. Family\n3. {last}")
    assert line == "None of the categories may apply." + tail


@pytest.mark.parametrize("style", ["current", "survey"])
def test_default_prompt_has_other_and_points_to_it(style):
    _, prompt = _classify(prompt_style=style)
    assert (f"3. {OTHER_CATEGORY_TEXT}\n"
            "None of the categories may apply. If none do, assign category 3 (Other).\n") in prompt


def test_prompt_without_other_does_not_mention_it():
    _, prompt = _classify(add_other=False)
    assert "None of the categories may apply.\n" in prompt
    _, prompt = _classify(multi_label=False)
    assert "may apply" not in prompt
