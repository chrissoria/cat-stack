"""Saturation prompting: classify one text once per prompt in a grid of equivalent prompts.

classify(saturation=True) sends every variant in catstack.prompts.saturation_prompts
(v01 ... v10) for each response, at temperature 0 unless classify() was given a
creativity, so the draws differ only in wording. v01 is the plain single-call prompt
in classify()'s prompt_style, built by the same function a single call uses, so
(v01, original order) is exactly the prompt saturation=False would send. saturation_orders > 1 crosses each wording with that many category
orders (the original order plus shuffled ones; see "The prompt grid" below), and
saturation_repeats sends each prompt more than once. The main output is, for
every response and category, the proportion of usable draws that assigned the
category (the mean assignment rate across the draws: 2 of 10 -> 0.2), with
saturation_draws giving the number of usable draws (the denominator).

Proportions: the share of usable draws coding the category 1 (a draw whose reply
can't be scored is left out of the denominator).

Failed draws: a draw lost to an API or connection error is sent again, in up to
DRAW_RETRIES extra passes over just the failed variants (with a pause before each),
before the draws are combined. A draw that returned a reply that can't be scored
is not re-sent here: it already had the JSON re-asks, and at temperature 0 the
same prompt gives the same reply. Rows left with fewer usable draws than variants
are reported at the end of the run.

Batch mode (classify(saturation=True, batch_mode=True), Anthropic only): every
draw's first request is sent ahead of time as a Message Batches job (see
_saturation_batch.py) and its reply kept in a ReplyCache keyed by the exact
request payload. The draws then run as above, but a draw whose request is in the
cache takes the batch reply instead of calling the API; anything else (a JSON
re-ask, a request the batch lost) is sent live as before.

Two-step classification (classify's default for Ollama models, or
two_step_classify=True) runs the grid in two phases. Phase 1 sends every prompt
in the grid asking for the names of the categories that apply, one per line, in
plain text (v01 is then the single call's step-1 prompt; the other variants use
their "names" answer line). Phase 2 structures the replies: identical replies
are structured once, a reply whose lines all name a category (or a shown
number, read in that draw's order) is coded in code, and only the rest go to the
step-2 LLM call (once per distinct reply, original category numbers, the JSON
schema enforced), then to the fine-tuned formatter. Step 2 sees names, not
positions, so its codes need no unshuffling. See run_saturation.

A majority label is also formed, only so the row passes through the usual
consensus / retry machinery (it is not in the output):
  multi-label   category k is 1 when more than half of the usable draws code it 1;
                an exact half goes to v01's code (0 if v01 failed).
  single-label  the category with the most votes; a tie goes to v01's category
                if it is among the tied, else to the lowest-numbered tied category.
"""

import hashlib
import json
import math
import random
import re
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor

from ._utils import classification_codes
from .prompts.saturation_prompts import VARIANT_IDS, render

SATURATION_CREATIVITY = 0  # draws differ in wording (and category order) only
DRAW_RETRIES = 2           # extra passes over draws that failed with an API error
SATURATION_SEED = 20261116  # default seed for the shuffled category orders
# Two-step reply caps (Ollama only). A list of names, and a K-key JSON object, are
# short; a small local model that loops on its answer stops here instead of
# filling the context (qwen3:0.6b did, at about 10 s a call). Ollama has no
# separate thinking budget and its reasoning counts against the cap, so with
# thinking on the cap is the thinking budget plus the answer's cap. Uncapped,
# qwen3:0.6b's thinking often ran to Ollama's 10-minute timeout; a thought cut
# off at the cap leaves an empty answer, and that draw is dropped.
TWO_STEP_NAMES_MAX_TOKENS = 512
TWO_STEP_JSON_MAX_TOKENS = 256


def two_step_cap(answer_cap, thinking_budget):
    """The output-token cap for a two-step call: the answer's cap, plus the thinking budget."""
    return answer_cap + (int(thinking_budget) if thinking_budget else 0)


# ---------------------------------------------------------------------------
# The prompt grid: wording variants x category orders x repeats
# ---------------------------------------------------------------------------
#
# Every wording variant is crossed with the same category orders, so wording
# and order effects can be told apart. Order 0 is always the original order,
# which makes (v01, order 0) the plain single-call prompt (in the run's
# prompt_style; see grid_prompts). The other orders
# are distinct random permutations from a seeded generator, the same for every
# response. Each shown order is numbered 1..K from the top; a reply is mapped
# back to the original category numbers before the draws are combined.
#
# K categories have only K! orders, so the grid holds at most
# len(variants) * K! distinct prompts: 20 for 2 categories and 60 for 3 with
# the ten wordings. An order count above K! is capped at K!, and every order is
# used. At temperature 0 a repeated prompt returns the same reply, so repeats
# are for models that can't run at temperature 0 (a sampling-noise control).

def max_prompts(n_cats, n_variants=len(VARIANT_IDS)):
    """Distinct prompts available: n_variants wordings x n_cats! category orders."""
    return n_variants * math.factorial(n_cats)


def category_orders(n_cats, n_orders=1, seed=SATURATION_SEED):
    """The category orders for a saturation grid, as tuples of original indexes
    (order[j] is the original 0-based index of the category shown at position j).

    The original order comes first. n_orders is capped at n_cats!; at or above
    the cap every order is returned (in lexicographic order, original first).
    Below it, the other orders are distinct permutations drawn with
    random.Random(seed), so the same (n_cats, n_orders, seed) always gives the
    same orders.
    """
    if not isinstance(n_orders, int) or isinstance(n_orders, bool) or n_orders < 1:
        raise ValueError(f"the number of category orders must be a positive integer, got {n_orders!r}")
    identity = tuple(range(n_cats))
    if n_orders >= math.factorial(n_cats):
        import itertools
        return list(itertools.permutations(identity))   # identity is first
    rng = random.Random(seed)
    orders, seen = [identity], {identity}
    while len(orders) < n_orders:
        perm = tuple(rng.sample(identity, n_cats))
        if perm not in seen:
            seen.add(perm)
            orders.append(perm)
    return orders


def draw_id(variant, order, repeat):
    """Label of one draw in the grid, e.g. 'v03_o07_r00'."""
    return f"{variant}_o{order:02d}_r{repeat:02d}"


def check_saturation_options(variants=None, orders=1, repeats=1, workers=1):
    """Validate classify()'s saturation_* options; returns the variant ids to use."""
    if variants is None:
        variants = VARIANT_IDS
    if isinstance(variants, str):
        variants = [variants]
    variants = tuple(variants)
    unknown = [v for v in variants if v not in VARIANT_IDS]
    if not variants or unknown:
        raise ValueError(f"saturation_variants must be a non-empty subset of {VARIANT_IDS}"
                         + (f"; unknown: {unknown}" if unknown else ""))
    if len(set(variants)) != len(variants):
        raise ValueError("saturation_variants has a variant more than once; use saturation_repeats "
                         "to send a prompt several times")
    for name, val in (("saturation_orders", orders), ("saturation_repeats", repeats),
                      ("saturation_workers", workers)):
        if not isinstance(val, int) or isinstance(val, bool) or val < 1:
            raise ValueError(f"{name} must be a positive integer, got {val!r}")
    return variants


def describe_grid(n_cats, variants, n_orders_requested, orders, repeats):
    """One-paragraph description of the grid for the run log."""
    n = len(variants) * len(orders) * repeats
    lines = [f"[CatLLM] saturation grid: {len(variants)} wording(s) x {len(orders)} category "
             f"order(s) x {repeats} repeat(s) = {n} calls per response per model."]
    if n_orders_requested > len(orders):
        lines.append(f"  {n_cats} categories have only {len(orders)} orders ({n_cats}!), so "
                     f"saturation_orders={n_orders_requested} was capped at {len(orders)}; "
                     f"every order is used. At most {max_prompts(n_cats, len(variants))} "
                     f"distinct prompts exist for {len(variants)} wording(s).")
    return "\n".join(lines)


def ordered_categories_str(categories, order):
    """The numbered category list as shown in one order: '1. ...\\n2. ...'."""
    return "\n".join(f"{j + 1}. {categories[i]}" for j, i in enumerate(order))


def reorder_schema(schema, order):
    """The JSON schema for one shown order. build_json_schema describes key "j"
    with category j's text; a shuffled list numbers the categories by shown
    position, so key "j" must carry the description of the category shown at j
    (on providers that put the schema in the prompt, e.g. Anthropic structured
    outputs, the model reads both). Returns the schema unchanged when it isn't
    keyed "1".."K"."""
    if not isinstance(schema, dict):
        return schema
    props = schema.get("properties")
    keys = [str(k) for k in range(1, len(order) + 1)]
    if not isinstance(props, dict) or sorted(props, key=str) != sorted(keys, key=str):
        return schema
    shown = {str(j + 1): dict(props[str(i + 1)]) for j, i in enumerate(order)}
    return {**schema, "properties": {k: shown[k] for k in keys}}


def unshuffle_codes(codes, order):
    """Map a reply's codes, keyed by shown position '1'..'K', back to the original
    category numbers. None (an unusable reply) stays None."""
    if codes is None:
        return None
    return {str(i + 1): codes.get(str(j + 1), 0) for j, i in enumerate(order)}

# Providers whose client accepts a thinking budget (mirrors classify_single).
_THINKING_PROVIDERS = ("google", "openai", "anthropic", "huggingface",
                       "huggingface-together", "ollama")


def draw_thinking_budget(provider, thinking_budget):
    """The thinking budget a draw sends: none for providers whose client takes no budget."""
    return thinking_budget if provider in _THINKING_PROVIDERS else None


class ReplyCache:
    """Replies fetched ahead of time (a batch job), keyed by the exact request payload.

    take() builds the payload the client would send for a draw's first attempt and
    pops a reply stored for that payload, or returns None, and the caller sends
    the request live. A payload sent more than once (repeats) has one reply per
    send; identical requests' replies are interchangeable. Thread-safe.
    """

    def __init__(self):
        self._replies = {}
        self._lock = threading.Lock()
        self.hits = self.misses = 0

    @staticmethod
    def payload_key(payload):
        return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False)
                              .encode("utf-8")).hexdigest()

    def put(self, key, reply):
        with self._lock:
            self._replies.setdefault(key, deque()).append(reply)

    def __len__(self):
        with self._lock:
            return sum(len(q) for q in self._replies.values())

    def take(self, client, messages, json_schema, thinking_budget,
             creativity=SATURATION_CREATIVITY):
        # the same builder and arguments client.complete() uses for its first send
        payload = client._build_payload(messages, json_schema, creativity,
                                        thinking_budget=thinking_budget)
        key = self.payload_key(payload)
        with self._lock:
            q = self._replies.get(key)
            if q:
                self.hits += 1
                return q.popleft()
            self.misses += 1
            return None


def _one_draw(client, messages, json_schema, provider, thinking_budget, max_retries,
              json_retries, n_cats, extract_json_fn, formatter_fallback_fn, reply_cache=None,
              creativity=SATURATION_CREATIVITY):
    """One variant's call, with classify_single's JSON re-ask and formatter fallback.
    With a reply_cache, the first attempt takes the cached batch reply when there is one.
    formatter_fallback_fn(json_result, reply) must read the reply in the shown
    category order (run_saturation binds it to the order).

    Returns (codes dict "1".."n" -> 0/1 or None if unusable, error or None).
    """
    from ._utils import classification_reply_is_usable

    budget = draw_thinking_budget(provider, thinking_budget)
    json_result = '{"1":"e"}'
    for attempt in range(json_retries + 1):
        msgs = messages
        if attempt > 0:
            last = messages[-1]
            msgs = messages[:-1] + [{**last, "content": last["content"]
                                     + "\n\nRespond with ONLY valid JSON, no explanation or additional text."}]
        reply = None
        if attempt == 0 and reply_cache is not None:
            reply = reply_cache.take(client, msgs, json_schema, budget, creativity)
        if reply is not None:
            error = None
        else:
            reply, error = client.complete(
                messages=msgs,
                json_schema=json_schema,
                creativity=creativity,
                thinking_budget=budget,
                max_retries=max_retries,
            )
        if error:
            return None, error
        json_result = extract_json_fn(reply)
        if classification_reply_is_usable(json_result, n_cats):
            break
        if attempt == json_retries and formatter_fallback_fn is not None:
            json_result = formatter_fallback_fn(json_result, reply)
    return classification_codes(json_result, n_cats), None


def combine_draws(draws, n_cats, multi_label=True):
    """Majority across usable draws.

    draws: list in variant order (v01 first); each a codes dict ("1".."n" -> 0/1) or None.
    Returns (majority codes dict, shares list of length n_cats, number of usable
    draws). shares[k] is the proportion of usable draws coding category k+1 as 1.
    The majority is None when no draw was usable.
    """
    usable = [d for d in draws if d is not None]
    n = len(usable)
    if n == 0:
        return None, [None] * n_cats, 0
    keys = [str(k) for k in range(1, n_cats + 1)]
    votes = [sum(int(d.get(k, 0)) for d in usable) for k in keys]
    shares = [v / n for v in votes]
    base = draws[0]                                  # v01, or None if it failed
    if multi_label:
        final = {}
        for k, v in zip(keys, votes):
            if 2 * v > n:
                final[k] = 1
            elif 2 * v == n:
                final[k] = int(base.get(k, 0)) if base is not None else 0
            else:
                final[k] = 0
    else:
        # each usable draw names its first coded category (single-label replies
        # carry one 1; a stray extra 1 counts toward the lowest-numbered one)
        picks = [next((k for k in keys if int(d.get(k, 0)) == 1), None) for d in usable]
        counts = {k: picks.count(k) for k in keys}
        top = max(counts.values())
        if top == 0:
            final = {k: 0 for k in keys}
        else:
            tied = [k for k in keys if counts[k] == top]
            base_pick = (next((k for k in keys if int(base.get(k, 0)) == 1), None)
                         if base is not None else None)
            winner = base_pick if base_pick in tied else tied[0]
            final = {k: int(k == winner) for k in keys}
    return final, shares, n


# ---------------------------------------------------------------------------
# Two-step: reading a step-1 reply (category names, one per line)
# ---------------------------------------------------------------------------

_BULLET = re.compile(r"^\s*(?:[-*\u2022]+|\(?(\d+)[.):]?)\s*")
_NONE_WORDS = {"none", "no categories", "none apply", "no category", "n/a"}


def _norm_name(text):
    """Case-folded, trimmed, quotes/markdown and trailing punctuation removed."""
    t = text.strip().strip("*_`\"'\u201c\u201d\u2018\u2019").strip()
    t = re.sub(r"\s+", " ", t).rstrip(".,;:").strip()
    return t.casefold()


def _reply_lines(reply):
    """The lines of a step-1 reply; a JSON list (or an object holding one) counts too."""
    reply = re.sub(r"<think>.*?</think>", "", reply or "", flags=re.S).strip()
    try:
        obj = json.loads(reply)
    except (json.JSONDecodeError, TypeError):
        obj = None
    if isinstance(obj, dict):
        obj = next((v for v in obj.values() if isinstance(v, list)), None)
    if isinstance(obj, list) and all(isinstance(x, str) for x in obj):
        return [x for x in obj if x.strip()]
    return [ln for ln in reply.splitlines() if ln.strip()]


def _match_name(text, norm_cats):
    """The index of the one category `text` names (exact, else one unambiguous
    partial match), or None."""
    t = _norm_name(text)
    if not t:
        return None
    # a category written "Name: description" also matches by its name alone
    exact = [i for i, c in enumerate(norm_cats) if c == t or c.split(":")[0].strip() == t]
    if len(exact) == 1:
        return exact[0]
    if len(t) < 3:
        return None
    part = [i for i, c in enumerate(norm_cats) if c.startswith(t) or t in c or c in t]
    return part[0] if len(part) == 1 else None


def read_names_reply(reply, categories, order=None):
    """Read a two-step step-1 reply in code.

    Each line is a category name (bullets and "3." prefixes stripped) or a bare
    shown number, read in this draw's `order`. A line that matches no category on
    its own may be a comma- or semicolon-separated list. "None" (alone) codes
    nothing.

    Returns (codes, canonical): codes is {"1".."K": 0/1} in original category
    numbers, or None when some line can't be read; lines that say "None" ("None",
    "1. None", "Financial: None") code nothing; canonical is the reply with
    numbers replaced by names and markup stripped, one name per line, the same
    for any category order (the text step 2 sees, and the key identical replies
    share). canonical is None for an empty reply (an unusable draw).
    """
    order = tuple(range(len(categories))) if order is None else tuple(order)
    norm_cats = [_norm_name(c) for c in categories]
    lines = _reply_lines(reply)
    if not lines:
        return None, None
    found, canon, unread = set(), [], False
    for ln in lines:
        m = _BULLET.match(ln)
        num, rest = (m.group(1), ln[m.end():]) if m else (None, ln)
        # "None" codes nothing, alone, numbered ("1. None"), or against a
        # category ("3. Financial: None", a model listing every category)
        if _norm_name(rest) in _NONE_WORDS or re.search(r":\s*none\W*$", rest, flags=re.I):
            continue
        if num is not None and not _norm_name(rest):
            j = int(num) - 1                         # a bare shown number
            if 0 <= j < len(order):
                found.add(order[j])
                canon.append(categories[order[j]])
            else:
                unread = True
                canon.append(ln.strip())
            continue
        i = _match_name(rest, norm_cats)
        if i is None:
            pieces = [p for p in re.split(r"[;,]", rest) if p.strip()]
            idx = [_match_name(p, norm_cats) for p in pieces] if len(pieces) > 1 else [None]
            if all(x is not None for x in idx):
                found.update(idx)
                canon.extend(categories[x] for x in idx)
                continue
            unread = True
            canon.append(_norm_name(rest) if _norm_name(rest) else ln.strip())
            continue
        found.add(i)
        canon.append(categories[i])
    canonical = "\n".join(dict.fromkeys(canon)) or "None"
    if unread:
        return None, canonical
    return {str(k + 1): int(k in found) for k in range(len(categories))}, canonical


def structure_names_replies(client, canonicals, categories, json_schema=None, max_retries=5,
                            thinking_budget=None, formatter_fallback_fn=None, workers=1):
    """Step 2 for the distinct step-1 replies code couldn't read: one LLM call each
    (two_step_format, original category numbers), then the formatter when step 2
    fails or returns all zeros for a reply that named something.
    Returns {canonical: codes dict or None}."""
    from .text_functions import two_step_format, extract_json
    from ._utils import classification_reply_is_usable

    n = len(categories)

    def one(text):
        json_result, error = two_step_format(client, text, categories, max_retries=max_retries,
                                             json_schema=json_schema,
                                             thinking_budget=thinking_budget,
                                             max_output_tokens=two_step_cap(TWO_STEP_JSON_MAX_TOKENS,
                                                                            thinking_budget))
        codes = classification_codes(json_result, n) if not error else None
        named = text.strip().lower() not in ("", "none")
        if formatter_fallback_fn is not None and (codes is None or (named and not any(codes.values()))):
            fmt = formatter_fallback_fn(json_result if not error else '{"1":"e"}', text)
            if classification_reply_is_usable(fmt, n):
                codes = classification_codes(fmt, n)
        return codes

    texts = list(dict.fromkeys(canonicals))
    if workers > 1 and len(texts) > 1:
        with ThreadPoolExecutor(max_workers=min(workers, len(texts))) as ex:
            return dict(zip(texts, ex.map(one, texts)))
    return {t: one(t) for t in texts}


def single_call_messages(response_text, categories_str, survey_question="", examples_text="",
                         multi_label=True, system_prompt="", prompt_style="catllm_0.0.97"):
    """The plain single-call prompt, built exactly as classify(saturation=False) builds
    it for a text response (no chain of thought, step-back or context_prompt)."""
    from .text_functions_ensemble import build_context_line, build_text_classification_prompt
    return build_text_classification_prompt(
        response_text, categories_str,
        survey_question_context=build_context_line(survey_question, prompt_style),
        examples_text=examples_text, multi_label=multi_label, system_prompt=system_prompt,
        prompt_style=prompt_style)


def grid_prompts(response_text, categories_str, n_cats, survey_question="", examples_text="",
                 multi_label=True, system_prompt="", json_schema=None, variants=VARIANT_IDS,
                 categories=None, orders=None, repeats=1, prompt_style=None, two_step=False):
    """Every prompt in the grid for one response, in grid order (variant, then order,
    then repeat): a list of (key, messages, schema, order), key = (variant, order
    index, repeat). Shared by run_saturation and the batch path, so both send the
    same requests.

    prompt_style (classify()'s): v01 is then the single-call prompt in that style
    (single_call_messages), so (v01, original order) is what saturation=False sends.
    With "catllm_0.0.97" this is the same text as v01.json. None keeps v01.json's
    wording (callers outside classify).

    two_step=True builds two-step step-1 prompts (names, one per line; no schema):
    with a prompt_style, v01 is the single call's step-1 prompt
    (two_step_step1_messages, which takes no examples or system prompt, as the
    single call doesn't); the other variants are rendered with their "names" line."""
    identity = tuple(range(n_cats))
    orders = [identity] if orders is None else [tuple(o) for o in orders]
    if any(o != identity for o in orders) and categories is None:
        raise ValueError("run_saturation: shuffled category orders need `categories`")
    out = []
    for vid in variants:
        for oi, order in enumerate(orders):
            shown = categories_str if order == identity else ordered_categories_str(categories, order)
            schema = json_schema if order == identity else reorder_schema(json_schema, order)
            if two_step:
                schema = None
                if vid == "v01" and prompt_style is not None:
                    from .text_functions import two_step_step1_messages
                    messages = two_step_step1_messages(response_text, shown, survey_question,
                                                       multi_label=multi_label)
                else:
                    messages = render(vid, response_text, shown, survey_question=survey_question,
                                      examples_text=examples_text, multi_label=multi_label,
                                      system_prompt=system_prompt, answer="names")
            elif vid == "v01" and prompt_style is not None:
                messages = single_call_messages(
                    response_text, shown, survey_question=survey_question,
                    examples_text=examples_text, multi_label=multi_label,
                    system_prompt=system_prompt, prompt_style=prompt_style)
            else:
                messages = render(vid, response_text, shown, survey_question=survey_question,
                                  examples_text=examples_text, multi_label=multi_label,
                                  system_prompt=system_prompt)
            for r in range(repeats):
                out.append(((vid, oi, r), messages, schema, order))
    return out


def run_saturation(client, response_text, categories_str, n_cats, survey_question="",
                   examples_text="", multi_label=True, system_prompt="", json_schema=None,
                   provider="", thinking_budget=0, max_retries=5, json_retries=2,
                   extract_json_fn=None, formatter_fallback_fn=None, variants=VARIANT_IDS,
                   draw_retries=DRAW_RETRIES, retry_delay=1.0, categories=None, orders=None,
                   repeats=1, workers=1, reply_cache=None, creativity=SATURATION_CREATIVITY,
                   prompt_style=None, two_step=False):
    """Classify one response once per prompt in the grid and combine.

    The grid is variants x orders x repeats (see category_orders). orders=None
    means the original order only; any other order needs `categories` (the
    category texts in original order) to build its shown list. workers > 1
    sends a response's draws concurrently.

    Returns (json_result string, error or None, stats). stats holds "draws" (the
    number of usable draws), "shares" (per category, the proportion of usable
    draws coding it 1), "failed", "planned" (the grid size) and "detail"
    ({draw id: the draw's 0/1 codes as a string in original category order, or
    None if unusable}). json_result is the majority label, '{"1":"e"}' with an
    error when no draw is usable. reply_cache (a ReplyCache) supplies batch
    replies for the draws' first attempts. creativity is the temperature every
    draw sends; prompt_style sets v01's wording (see grid_prompts).

    two_step=True runs the grid in two phases (see the module docstring): phase 1
    sends every prompt for category names in plain text; phase 2 reads each reply
    in code (read_names_reply) and sends only the distinct replies it can't read
    to step 2 (structure_names_replies, with json_schema in the original order).
    A draw whose step-1 reply is empty is unusable. stats then also holds
    "step2_calls", the number of distinct replies that went to step 2.
    """
    if two_step and reply_cache is not None:
        raise ValueError("saturation batch mode can't run two-step classification")
    prompts = {key: (messages, schema, order) for key, messages, schema, order in grid_prompts(
        response_text, categories_str, n_cats, survey_question=survey_question,
        examples_text=examples_text, multi_label=multi_label, system_prompt=system_prompt,
        json_schema=json_schema, variants=variants, categories=categories, orders=orders,
        repeats=repeats, prompt_style=prompt_style, two_step=two_step)}
    grid = list(prompts)
    identity = tuple(range(n_cats))

    def formatter_for(order):
        # The formatter numbers categories as listed; a shuffled draw's reply is
        # keyed by shown position, so it must see the categories in shown order.
        if formatter_fallback_fn is None or order == identity or categories is None:
            return formatter_fallback_fn
        shown = [categories[i] for i in order]
        return lambda json_result, reply: formatter_fallback_fn(json_result, reply, shown)

    budget = draw_thinking_budget(provider, thinking_budget)

    def draw(key):
        messages, schema, order = prompts[key]
        if two_step:                               # phase 1: the names, in plain text
            reply, error = client.complete(messages=messages, json_schema=None,
                                           creativity=creativity, thinking_budget=budget,
                                           force_json=False, max_retries=max_retries,
                                           max_output_tokens=two_step_cap(TWO_STEP_NAMES_MAX_TOKENS, budget))
            return (None if error else (reply or "")), error
        codes, error = _one_draw(client, messages, schema, provider, thinking_budget,
                                 max_retries, json_retries, n_cats, extract_json_fn,
                                 formatter_for(order), reply_cache=reply_cache,
                                 creativity=creativity)
        return unshuffle_codes(codes, order), error

    codes, errors = {}, {}

    def send(keys):
        if workers > 1 and len(keys) > 1:
            with ThreadPoolExecutor(max_workers=min(workers, len(keys))) as ex:
                for key, (c, e) in zip(keys, ex.map(draw, keys)):
                    codes[key], errors[key] = c, e
        else:
            for key in keys:
                codes[key], errors[key] = draw(key)

    send(grid)
    # Re-send only the draws an API / connection error lost
    for attempt in range(draw_retries):
        failed = [key for key in grid if errors[key]]
        if not failed:
            break
        if retry_delay:
            time.sleep(retry_delay * (attempt + 1))
        send(failed)
    stats_extra = {}
    if two_step:                                   # phase 2: structure the replies
        replies = codes
        codes, canon = {}, {}
        for key in grid:
            if errors[key]:
                codes[key] = None
                continue
            codes[key], canon[key] = read_names_reply(replies[key], categories or [
                str(k + 1) for k in range(n_cats)], prompts[key][2])
        todo = [canon[k] for k in canon if codes[k] is None and canon[k] is not None]
        structured = structure_names_replies(
            client, todo, categories or [str(k + 1) for k in range(n_cats)],
            json_schema=json_schema, max_retries=max_retries, thinking_budget=budget,
            formatter_fallback_fn=formatter_fallback_fn, workers=workers) if todo else {}
        for key in canon:
            if codes[key] is None and canon[key] is not None:
                codes[key] = structured.get(canon[key])
        stats_extra["step2_calls"] = len(structured)
    draws = [codes[key] for key in grid]       # (v01, original order) first when present
    detail = {draw_id(*key): (None if codes[key] is None else
                              "".join(str(int(codes[key].get(str(k), 0))) for k in range(1, n_cats + 1)))
              for key in grid}
    errors = [f"{draw_id(*key)}: {errors[key]}" for key in grid if errors[key]]
    final, shares, n = combine_draws(draws, n_cats, multi_label)
    stats = {"draws": n, "shares": shares, "failed": len(errors), "planned": len(grid),
             "detail": detail, **stats_extra}
    if final is None:
        return '{"1":"e"}', "saturation: no usable draw (" + "; ".join(errors[:3]) + ")", stats
    return json.dumps({k: str(v) for k, v in final.items()}), None, stats


# ---------------------------------------------------------------------------
# Output helpers (used by build_output_dataframes)
# ---------------------------------------------------------------------------

def apply_saturation_proportions(df, stats, model_names, n_cats, keep_draws=False,
                                 report_short=True):
    """Replace each model's category columns with the proportion of usable draws that
    assigned the category, and add saturation_draws_{model} after processing_status.
    keep_draws=True also adds saturation_detail_{model}: a JSON object mapping each
    draw id ('v03_o07_r00') to that draw's 0/1 codes as a string in original
    category order ('0100...'), or null for an unusable draw.
    With several models, category_k_consensus becomes the mean of the models'
    proportions and the 0/1 agreement / resolved_by columns are dropped.
    Rows whose processing_status is "error" (e.g. fail_strategy="strict" with a
    failed model) keep empty category cells, as a single-call run leaves them.
    stats is {(row, model): stats dict}; rows are matched on input_index.
    report_short=False skips the note on rows with missing draws (partial saves)."""
    import pandas as pd

    rows = df["input_index"].tolist()
    pos = list(df.columns).index("processing_status") + 1 if "processing_status" in df else len(df.columns)
    errored = (df["processing_status"] == "error").tolist() if "processing_status" in df \
        else [False] * len(rows)
    for m in model_names:
        got = [stats.get((r, m)) for r in rows]
        for k in range(n_cats):
            col = f"category_{k + 1}_{m}"
            if col in df:
                df[col] = pd.array([g["shares"][k] if g and not bad and g["shares"][k] is not None
                                    else None for g, bad in zip(got, errored)], dtype="Float64")
        df.insert(pos, f"saturation_draws_{m}",
                  pd.array([g["draws"] if g else None for g in got], dtype="Int64"))
        pos += 1
        if keep_draws:
            df.insert(pos, f"saturation_detail_{m}",
                      [json.dumps(g["detail"]) if g and "detail" in g else None for g in got])
            pos += 1
    if len(model_names) > 1:
        for k in range(1, n_cats + 1):
            cols = [f"category_{k}_{m}" for m in model_names if f"category_{k}_{m}" in df]
            if f"category_{k}_consensus" in df:
                df[f"category_{k}_consensus"] = df[cols].mean(axis=1, skipna=True).astype("Float64")
        df.drop(columns=[c for c in df.columns if c.endswith("_agreement") or c.endswith("_resolved_by")],
                inplace=True)
    if not report_short:
        return df
    # Report rows that ended with fewer usable draws than the grid planned
    planned = max((g.get("planned", len(VARIANT_IDS)) for g in stats.values() if g),
                  default=len(VARIANT_IDS))
    for m in model_names:
        d = df[f"saturation_draws_{m}"]
        short = int((d.fillna(0) < planned).sum())
        if short:
            print(f"[CatLLM] saturation: {short} of {len(d)} rows have fewer than {planned} usable "
                  f"draws for {m} (min {int(d.fillna(0).min())}); their proportions rest on fewer draws.")
    return df
