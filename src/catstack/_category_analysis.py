"""
Category analysis utilities for CatLLM.

Provides functions for analyzing user-provided category lists,
such as detecting whether an "Other" catch-all category exists.
"""

import json
import re

from .text_functions import NONE_MAY_APPLY_LINE, UnifiedLLMClient, detect_provider

__all__ = ["has_other_category", "check_category_verbosity"]

# ---------------------------------------------------------------------------
# Catch-all detection. Rules only, no model call: the answer decides how many
# output columns a run has, so it must not vary by model or by run.
#
# Each label gets one of three verdicts:
#   "yes"   - clearly a catch-all ("Other", "Other reasons", "Misc.", "Otro")
#   "maybe" - might be one ("Other housing reasons", "Family or other")
#   "no"    - an ordinary category ("Significant other", "No friends")
# A missed catch-all gives the model two overlapping ones, which is worse than
# not adding one, so automatic addition treats "maybe" as "yes".
# ---------------------------------------------------------------------------

# Nouns that leave "other" generic: "Other reasons", "Any other response".
_GENERIC = (
    r"(?:reasons?|responses?|answers?|categor(?:y|ies)|topics?|themes?|types?|"
    r"kinds?|issues?|factors?|things?|comments?|mentions?|options?|codes?|"
    r"causes?|explanations?|concerns?|subjects?|content|stuff)"
)
_CATCH_ALL_LABEL = re.compile(
    r"^(?:"
    rf"(?:(?:any|all|some|the)\s+)?others?(?:\s+{_GENERIC})?(?:\s+not (?:listed|mentioned|covered|specified))?"
    r"|(?:something|anything|everything|someone|somewhere) else"
    r"|misc|miscellaneous|miscellany|catch[\s-]?all|residual(?: category)?|leftovers?"
    r"|n/?a|not applicable|unknown|unclear|ambiguous|neutral"
    r"|un(?:classified|classifiable|categori[sz]ed|categori[sz]able|coded|codeable|codable)"
    r"|not (?:clear|categori[sz]able|classifiable|codeable|codable|listed|covered|elsewhere classified)(?: above| here)?"
    r"|(?:none|neither)(?: of (?:the|these|those)(?: \w+){0,2})?(?: (?:above|apply|applies|fit|fits|listed))?"
    r"|no (?:category|categories|code|codes|theme|themes) (?:apply|applies|fits?|match(?:es)?)"
    r"|(?:does not|doesn't|do not|don't|did not|didn't) (?:fit|match)(?: (?:any|anywhere|elsewhere|here|above|in|into|of|the|these|other|categor(?:y|ies)))*"
    # the same idea in other languages (exact labels only)
    r"|otr[oa]s?|ningun[oa](?: de (?:las|los) anteriores)?|autres?|aucun(?:e)?(?: des (?:réponses )?ci-dessus)?"
    r"|sonstiges?|sonstige|andere|outr[oa]s?|nenhum(?:a)?(?: das anteriores)?|altr[oaie]"
    r"|其他|其它|その他|기타|другое|أخرى"
    r")$",
    re.IGNORECASE,
)
# A label that starts or ends with "other" without matching the above. Checked
# on short labels only; a long one ending in "others" is a definition.
_MAX_EDGE_WORDS = 6
_OTHER_AT_EDGE = re.compile(r"^(?:any |all )?others?\b|\bothers?$", re.IGNORECASE)
# Ordinary labels that end in "other(s)".
_NOT_RESIDUAL = re.compile(
    r"(?:\b(?:significant|each|one an?|one|an)\s*others?|"
    r"^\w+(?:ing|s)?\s+(?:\w+\s+)?others)$"
    r"|^other[- ](?:oriented|directed|focused|regarding)\b",
    re.IGNORECASE,
)
# Definitions that describe a catch-all whatever the label says.
_CATCH_ALL_DEFINITION = re.compile(
    r"(?:not|n't|neither|never|none|cannot|nothing)\b[^.;]{0,40}?"
    r"\b(?:fit|fits|match(?:es)?|cover(?:ed)?|captur(?:e|ed)|belongs?|includ(?:e|ed)|encompass(?:ed)?|address(?:ed)?|listed|described|mentioned|falls?|of)\b"
    r"[^.;]{0,30}?\b(?:(?:any|the)(?: of)?(?: the)? (?:above|others?|listed|specific|previous)|"
    r"(?:other|above|listed|previous|specific) (?:categor|code|theme|option)|"
    r"categories above|codes above|above(?=\s*(?:$|[.,;)\]]))|elsewhere)",
    re.IGNORECASE,
)
_LIST_NUMBER = re.compile(r"^\s*(?:\(?\d{1,3}[.):]|[-*•])\s+")


def _catch_all_verdict(category) -> str:
    """"yes", "maybe" or "no": is this one category a catch-all?"""
    text = str(category).replace("’", "'").replace("_", " ")
    text = re.sub(r"\s+", " ", _LIST_NUMBER.sub("", text)).strip().strip("\"'*").strip()
    # The label ends at the first colon, parenthesis, spaced dash or full stop.
    parts = re.split(r"\s*(?:[:：(\[]|\s[-–—]\s|[–—]|\.(?:\s|$))", text, maxsplit=1)
    label = parts[0].strip(" \"'*.,;")
    definition = parts[1] if len(parts) > 1 else ""

    if _CATCH_ALL_LABEL.match(label):
        return "yes"
    # "Other/Misc", "Other or unclear": every piece, or only some of them
    pieces = [x.strip() for x in re.split(r"\s*[/,;|&]\s*|\s+(?:or|and)\s+", label) if x.strip()]
    hits = [bool(_CATCH_ALL_LABEL.match(x)) for x in pieces]
    if len(pieces) > 1 and all(hits):
        return "yes"
    if len(pieces) > 1 and any(hits):
        return "maybe"
    short = len(label.split()) <= _MAX_EDGE_WORDS
    if short and _OTHER_AT_EDGE.search(label) and not _NOT_RESIDUAL.search(label):
        return "maybe"
    if _CATCH_ALL_DEFINITION.search(definition):
        return "maybe"
    # A label that is itself a sentence: "Responses that do not fit any other category"
    if _CATCH_ALL_DEFINITION.search(label):
        return "maybe"
    return "no"


# Clear catch-alls that still are not where an off-list answer belongs.
_NOT_A_DESTINATION = re.compile(
    r"^(?:neutral|ambiguous|unclear|not clear|unknown|n/?a|not applicable|"
    r"un(?:coded|codeable|codable|classifiable|categori[sz]able)|"
    r"not (?:codeable|codable|classifiable|categori[sz]able))\b",
    re.IGNORECASE,
)


def none_may_apply_line(categories_str: str) -> str:
    """The line that follows the category list in multi-label prompts.

    categories_str is the numbered list as it appears in the prompt. When the list
    has an "Other"-type category, the line sends the model there by number, so it
    works whatever the user called it:
        None of the categories may apply. If none do, assign category 7 (Other).
    Otherwise it is only the first sentence.
    """
    for number, text in re.findall(r"^\s*(\d+)\. (.+)$", categories_str, flags=re.MULTILINE):
        label = re.split(r"\s*[:：(]", text, maxsplit=1)[0].strip()
        if _catch_all_verdict(text) == "yes" and not _NOT_A_DESTINATION.match(label):
            return f"{NONE_MAY_APPLY_LINE} If none do, assign category {number} ({label})."
    return NONE_MAY_APPLY_LINE


def _heuristic_check(categories: list) -> bool:
    """Fast, free check: True if any category is clearly a catch-all."""
    return any(_catch_all_verdict(c) == "yes" for c in categories)


# The category added when a list has no catch-all. The text version is the one
# tested in docs/prompt-design.md.
OTHER_LABEL = "Other"
OTHER_CATEGORY_TEXT = (
    "Other: the response mentions something not covered by the categories above."
)
_YES_NO = re.compile(r"^(?:yes|no|true|false|present|absent)\b[^\w]*$", re.IGNORECASE)


def resolve_other_category(categories, add_other="auto", is_text=True) -> list:
    """Return `categories`, with an "Other" category appended if add_other calls for it.

    add_other:
        "auto"   - add unless a catch-all is present or might be. Also skips a
                   single category and yes/no lists, where "Other" has no meaning.
        True     - add unless a catch-all is clearly present.
        "prompt" - ask, unless a catch-all is clearly present.
        False    - never add.
        None     - the default, "auto". Lets wrappers pass the argument on
                   without naming a default of their own.
    Never calls a model. Prints what it did whenever it adds, or holds back.
    classify() returns the added category's column only for True and "prompt".
    """
    if add_other is None:
        add_other = "auto"
    if add_other not in ("auto", "prompt", True, False):
        raise ValueError(
            f"add_other must be \"auto\", True, False or \"prompt\", got {add_other!r}")
    if not add_other or not categories or categories == "auto":
        return categories
    if _heuristic_check(categories):
        return categories
    other = OTHER_CATEGORY_TEXT if is_text else OTHER_LABEL

    if add_other == "prompt":
        print(
            "\n[CatLLM] It looks like your categories may not include a catch-all\n"
            "  'Other' option. Adding one can improve accuracy by giving the\n"
            "  model an outlet for ambiguous responses instead of forcing them\n"
            "  into ill-fitting categories.\n"
            "  (If you already have a catch-all under a different name, choose 'n'.)\n"
        )
        try:
            answer = input("  Add 'Other' to your categories? (Y/n): ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            answer = "n"
        if answer not in ("", "y", "yes"):
            print("  -> Keeping original categories.\n")
            return categories
    elif add_other == "auto":
        if len(categories) < 2 or all(_YES_NO.match(str(c).strip()) for c in categories):
            return categories
        maybe = [str(c) for c in categories if _catch_all_verdict(c) == "maybe"]
        if maybe:
            print(
                f"[CatLLM] Did not add an 'Other' category: {maybe[0][:80]!r} may already "
                f"be a catch-all. Set add_other=True to add one, or False to silence this."
            )
            return categories

    out = list(categories) + [other]
    if add_other == "auto":
        print(
            f"[CatLLM] No catch-all category found, so the model is also offered {other!r}. "
            f"Set add_other=True to get its column in the output, or False to leave it out "
            f"of the prompt."
        )
    else:
        print(f"[CatLLM] Added category {len(out)}: {other!r}.")
    return out


def drop_extra_category_columns(df, n_categories: int):
    """Drop category_N* columns numbered above n_categories."""
    extra = [c for c in df.columns
             if (m := re.match(r"category_(\d+)(?:_|$)", str(c))) and int(m.group(1)) > n_categories]
    return df.drop(columns=extra) if extra else df


# Top-tier model per provider for the LLM fallback
_TOP_TIER_MODELS = {
    "openai": "gpt-4o",
    "anthropic": "claude-sonnet-4-5-20250929",
    "google": "gemini-2.5-flash",
    "mistral": "mistral-large-latest",
    "xai": "grok-2",
    "perplexity": "sonar-pro",
    "huggingface": "meta-llama/Llama-3.3-70B-Instruct",
}


def _llm_check(categories: list, api_key: str, model: str, provider: str) -> bool:
    """
    Use an LLM to determine whether the category list contains a catch-all.

    Makes a single API call and parses a yes/no answer.

    Returns True if the LLM judges a catch-all category exists, False otherwise.
    """
    cat_list = "\n".join(f"- {c}" for c in categories)
    messages = [
        {
            "role": "system",
            "content": (
                "You are a helpful assistant. Answer with ONLY 'yes' or 'no', "
                "nothing else."
            ),
        },
        {
            "role": "user",
            "content": (
                "Does the following list of categories contain a catch-all or "
                "'Other' category — i.e., a category meant to capture responses "
                "that don't fit any of the specific categories?\n\n"
                f"Categories:\n{cat_list}\n\n"
                "Answer 'yes' or 'no'."
            ),
        },
    ]

    client = UnifiedLLMClient(provider=provider, api_key=api_key, model=model)
    response_text, error = client.complete(
        messages=messages,
        force_json=False,
        max_retries=2,
        creativity=0.0,
    )

    if error or not response_text:
        return False

    # Strip whitespace and punctuation, then check for affirmative answer
    answer = response_text.strip().lower().rstrip(".!,;:")
    return answer in ("yes", "true")


def _resolve_provider_and_model(user_model, model_source):
    """Resolve provider and model from user args, falling back to top-tier defaults."""
    if user_model is not None:
        provider = detect_provider(user_model, provider=model_source)
        model = user_model
    else:
        if model_source and model_source.lower() != "auto":
            provider = model_source.lower()
        else:
            provider = "openai"
        model = _TOP_TIER_MODELS.get(provider, "gpt-4o")
    return provider, model


def has_other_category(
    categories: list,
    api_key: str = None,
    user_model: str = None,
    model_source: str = "auto",
) -> bool:
    """
    Detect whether a list of categories contains a catch-all / "Other" category.

    Uses a two-stage approach:
      1. **Rules** (free, instant) — checks each label for a clear catch-all like
         "Other", "Other reasons", "None of the above" or "Miscellaneous".
      2. **LLM fallback** (1 API call) — if the heuristic finds nothing and an
         ``api_key`` is provided, asks an LLM to judge whether a catch-all exists.

    Args:
        categories: List of category strings to analyze.
        api_key: Optional API key for the LLM fallback. If not provided and the
                 heuristic doesn't match, the function returns ``False``.
        user_model: Optional model name for the LLM fallback. If not provided,
                    a top-tier default model is selected based on the provider.
        model_source: Provider to use for the LLM fallback (e.g. "openai",
                      "anthropic", "google"). Defaults to "auto" which auto-detects
                      from ``user_model``, or falls back to "openai" when no model
                      is specified.

    Returns:
        ``True`` if a catch-all / "Other" category is detected, ``False`` otherwise.

    Examples:
        >>> has_other_category(["Positive", "Negative", "Other"])
        True

        >>> has_other_category(["Positive", "Negative"])
        False

        >>> has_other_category(
        ...     ["Happy", "Sad", "Doesn't fit any category"],
        ...     api_key="sk-...",
        ... )
        True
    """
    if not categories:
        return False

    # Stage 1: heuristic
    if _heuristic_check(categories):
        return True

    # Stage 2: LLM fallback (only if api_key provided)
    if api_key is None:
        return False

    provider, model = _resolve_provider_and_model(user_model, model_source)
    return _llm_check(categories, api_key, model, provider)


# =============================================================================
# Category Verbosity Check
# =============================================================================

def check_category_verbosity(
    categories: list,
    api_key: str,
    user_model: str = None,
    model_source: str = "auto",
) -> list:
    """
    Assess whether each category has a clear description and illustrative examples.

    Makes a single LLM call to evaluate all categories at once. Returns per-category
    flags indicating what's present and what's missing.

    Args:
        categories: List of category strings to analyze.
        api_key: API key for the LLM provider (required).
        user_model: Model name to use. If not provided, a top-tier default is
                    selected based on the provider.
        model_source: Provider (e.g. "openai", "anthropic", "google").
                      Defaults to "auto".

    Returns:
        A list of dicts, one per category, each containing::

            {
                "category": str,         # the original category text
                "has_description": bool,  # has an explanation beyond a bare label
                "has_examples": bool,     # includes concrete examples
                "is_verbose": bool,       # True if BOTH description and examples present
            }

    Examples:
        >>> check_category_verbosity(
        ...     ["Positive", "Negative: expresses dissatisfaction (e.g., 'I hate this')"],
        ...     api_key="sk-...",
        ... )
        [
            {"category": "Positive", "has_description": False, "has_examples": False, "is_verbose": False},
            {"category": "Negative: ...", "has_description": True, "has_examples": True, "is_verbose": True},
        ]
    """
    if not categories:
        return []

    provider, model = _resolve_provider_and_model(user_model, model_source)

    # Build numbered list for the prompt
    cat_list = "\n".join(f"{i+1}. {c}" for i, c in enumerate(categories))

    messages = [
        {
            "role": "system",
            "content": (
                "You are an expert at evaluating classification category definitions. "
                "Return ONLY valid JSON, no other text."
            ),
        },
        {
            "role": "user",
            "content": (
                "For each category below, assess two things:\n"
                "1. **has_description**: Does it include an explanation or clarification "
                "beyond just a bare label? (e.g., 'Positive: the response expresses "
                "satisfaction or approval' has a description, but just 'Positive' does not)\n"
                "2. **has_examples**: Does it include concrete examples of what belongs "
                "in the category? (e.g., 'such as rent increases, pay cuts' or "
                "'e.g., I love this product')\n\n"
                f"Categories:\n{cat_list}\n\n"
                'Return a JSON object with a "results" array containing one object per '
                "category (in the same order), each with:\n"
                '- "category_number": the 1-based index\n'
                '- "has_description": true or false\n'
                '- "has_examples": true or false\n\n'
                "Example response format:\n"
                '{"results": [{"category_number": 1, "has_description": false, '
                '"has_examples": false}, ...]}'
            ),
        },
    ]

    client = UnifiedLLMClient(provider=provider, api_key=api_key, model=model)
    response_text, error = client.complete(
        messages=messages,
        force_json=True,
        max_retries=3,
        creativity=0.0,
    )

    # Parse the LLM response
    results = _parse_verbosity_response(response_text, error, categories)
    return results


def _parse_verbosity_response(response_text, error, categories):
    """Parse LLM response into per-category verbosity flags."""
    # Default: assume nothing is verbose (safe fallback)
    default = [
        {
            "category": cat,
            "has_description": False,
            "has_examples": False,
            "is_verbose": False,
        }
        for cat in categories
    ]

    if error or not response_text:
        return default

    try:
        data = json.loads(response_text)
    except json.JSONDecodeError:
        # Try extracting JSON from the response (may have markdown wrapping)
        match = re.search(r'\{.*\}', response_text, re.DOTALL)
        if not match:
            return default
        try:
            data = json.loads(match.group())
        except json.JSONDecodeError:
            return default

    llm_results = data.get("results", [])

    output = []
    for i, cat in enumerate(categories):
        # Find the matching LLM result by index
        llm_entry = None
        for entry in llm_results:
            if entry.get("category_number") == i + 1:
                llm_entry = entry
                break
        # Fall back to positional match
        if llm_entry is None and i < len(llm_results):
            llm_entry = llm_results[i]

        has_desc = bool(llm_entry.get("has_description", False)) if llm_entry else False
        has_ex = bool(llm_entry.get("has_examples", False)) if llm_entry else False

        output.append({
            "category": cat,
            "has_description": has_desc,
            "has_examples": has_ex,
            "is_verbose": has_desc and has_ex,
        })

    return output
