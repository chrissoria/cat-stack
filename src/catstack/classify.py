"""
Classification functions for CatLLM.

This module provides unified classification for text, image, and PDF inputs,
supporting both single-model and multi-model (ensemble) classification.
"""

import math
import threading
import warnings
from typing import Union, Callable, Optional

__all__ = [
    # Main entry point
    "classify",
    # Ensemble function
    "classify_ensemble",
    # Deprecated functions (kept for backward compatibility)
    "multi_class",
    "image_multi_class",
    "pdf_multi_class",
]

# Import provider infrastructure
from ._providers import (
    UnifiedLLMClient,
    detect_provider,
)

# Category analysis
from ._category_analysis import has_other_category, check_category_verbosity

# Import the implementation functions from existing modules
from .text_functions_ensemble import (
    classify_ensemble,
    build_context_line,
    check_prompt_style,
    collect_examples,
    format_examples_text,
)

# Import deprecated functions for backward compatibility
from .text_functions import multi_class
from .image_functions import image_multi_class
from .pdf_functions import pdf_multi_class


# Minimum estimated API calls (rows x batch-capable models) before the
# batch-mode cost tip is worth printing. Below this, the absolute savings
# are small and the async round-trip isn't worth suggesting.
_BATCH_NUDGE_MIN_REQUESTS = 500


def _resolve_model_provider(m):
    """Provider for one entry of a normalized `models` list, resolved the way
    prepare_model_configs will ("auto"/None -> detect_provider). None when it
    cannot be resolved."""
    from ._providers import detect_provider

    name, provider = None, None
    if isinstance(m, (list, tuple)):
        name = m[0] if len(m) >= 1 else None
        provider = m[1] if len(m) >= 2 else None
    elif isinstance(m, dict):
        name = m.get("model")
        provider = m.get("provider")
    elif isinstance(m, str):
        name = m
    if not provider or provider == "auto":
        if not name:
            return None
        try:
            provider = detect_provider(name)
        except Exception:
            return None
    return provider


def _maybe_print_batch_nudge(
    input_data,
    models,
    categories_per_call,
    chain_of_verification,
    embedding_tiebreaker,
    progress_callback,
    saturation=False,
):
    """Print a one-line cost tip when a synchronous run qualifies for
    batch_mode=True. Checks the same eligibility rules the batch path
    enforces, so the tip is only shown when opting in would actually work."""
    # Options the batch path rejects or ignores -> no tip.
    if (
        categories_per_call is not None
        or chain_of_verification
        or saturation
        or embedding_tiebreaker
        or progress_callback is not None
    ):
        return

    try:
        n_rows = len(input_data)
    except TypeError:
        return
    if n_rows == 0:
        return

    # Batch mode is text-only.
    from .text_functions_ensemble import _detect_input_type
    if _detect_input_type(input_data) != "text":
        return

    # Count models on batch-capable providers (openai/anthropic/google/
    # mistral/xai). `models` is already normalized to a list here; provider
    # may still be "auto"/None in the spec, so resolve it the same way
    # prepare_model_configs will.
    from ._batch import UNSUPPORTED_BATCH_PROVIDERS

    n_capable = 0
    for m in models:
        provider = _resolve_model_provider(m)
        if provider is not None and provider not in UNSUPPORTED_BATCH_PROVIDERS:
            n_capable += 1

    est_requests = n_rows * n_capable
    if n_capable == 0 or est_requests < _BATCH_NUDGE_MIN_REQUESTS:
        return

    print(
        f"\n[CatLLM] Tip: this run (~{est_requests:,} API calls across "
        f"{n_capable} batch-capable model(s)) qualifies for batch_mode=True.\n"
        "  The async batch API costs ~50% less with identical prompts and\n"
        "  results, and gets higher rate limits. The trade-off is latency:\n"
        "  the job completes asynchronously (typically minutes to a few\n"
        "  hours; 24h worst case). Add batch_mode=True to opt in.\n"
    )


def classify(
    input_data,
    categories,
    api_key=None,
    input_type="text",
    description="",
    user_model="gpt-4o",
    mode="image",
    input_mode=None,
    creativity=None,
    safety=False,
    chain_of_verification=False,
    chain_of_thought=False,
    step_back_prompt=False,
    context_prompt=False,
    thinking_budget=0,
    example1=None,
    example2=None,
    example3=None,
    example4=None,
    example5=None,
    example6=None,
    examples=None,
    filename=None,
    save_directory=None,
    model_source="auto",
    max_categories=12,
    categories_per_chunk=10,
    divisions=10,
    research_question=None,
    progress_callback=None,
    # Batch mode parameters
    batch_mode: bool = False,
    batch_poll_interval: float = 30.0,
    batch_timeout: float = 86400.0,
    # Multi-model parameters
    models=None,
    consensus_threshold: Union[str, float] = "unanimous",
    # Parameters previously only on classify_ensemble
    survey_question: str = "",
    use_json_schema: bool = True,
    max_workers: int = None,
    parallel: bool = None,
    fail_strategy: str = "partial",
    max_retries: int = 5,
    batch_retries: int = 1,
    json_retries: int = 2,
    retry_delay: float = 1.0,
    row_delay: float = 0.0,
    pdf_dpi: int = 150,
    auto_download: bool = False,
    add_other = "prompt",
    check_verbosity: bool = True,
    json_formatter: Optional[bool] = None,
    two_step_classify: Optional[bool] = None,
    embeddings: bool = False,
    category_descriptions: dict = None,
    embedding_tiebreaker: bool = False,
    min_centroid_size: int = 3,
    multi_label: bool = True,
    categories_per_call: int = None,
    pilot_test: Union[bool, int] = False,
    system_prompt: str = "",
    prompt_style: str = "current",
    saturation: bool = False,
    saturation_orders: int = 1,
    saturation_variants: Optional[list] = None,
    saturation_repeats: int = 1,
    saturation_seed: int = 20261116,
    saturation_workers: int = 1,
    saturation_keep_draws: bool = False,
    saturation_batch_dir: Optional[str] = None,
    prompt_tune: Union[bool, int] = False,
    tune_iterations: int = 3,
    tune_ui: str = "browser",
    tune_optimize: str = "balanced",
    # Diagnostic switch, intentionally undocumented: True adds raw_reply /
    # raw_attempts / parsed_json / raw_error columns (per model) so a row's
    # parsed 0/1 values can be traced to what the model actually replied.
    test: bool = False,
):
    """
    Unified classification function for text, image, and PDF inputs.

    Supports single-model and multi-model (ensemble) classification. Input type
    is auto-detected from the data (text strings, image paths, or PDF paths).

    Args:
        input_data: The data to classify. Can be:
            - For text: list of text responses or pandas Series
            - For image: directory path or list of image file paths
            - For pdf: directory path or list of PDF file paths
        categories (list): List of category names for classification.
        api_key (str): API key for the model provider (single-model mode).
        input_type (str): DEPRECATED - input type is now auto-detected.
            Kept for backward compatibility.
        description (str): Description of the input data context.
        user_model (str): Model name to use. Default "gpt-4o".
        input_mode (str): What you want the model to do with the input. Default None.
            - None: Auto-select based on file type (text/docx→"text", image→"visual",
              pdf→uses mode param or "visual")
            - "text": Classify text content, regardless of source format. For images
              and scanned PDFs, uses LLM-based OCR to extract text first.
            - "visual": Classify visual features of images/rendered PDFs. Not
              compatible with text or DOCX input.
        mode (str): PDF processing mode (legacy, use input_mode instead):
            - "image" (default): Render pages as images
            - "text": Extract text only
            - "both": Send both image and extracted text
        creativity (float): Temperature setting. None uses model default,
            except for Ollama where it defaults to 0.0 (classification is not
            creative generation; deterministic output reproduces across runs
            and avoids high-entropy junk that throws off small local models).
            Pass an explicit value to override.
        safety (bool): If True, saves progress after each item.
        chain_of_verification (bool): Enable Chain of Verification for accuracy.
        chain_of_thought (bool): Enable step-by-step reasoning. Default False.
        saturation (bool): Saturation prompting. Each text response is classified
            once per prompt-wording variant (catstack.prompts.saturation_prompts,
            v01-v10), so the draws differ only in wording. v01 is the plain
            single-call prompt in this call's prompt_style, so (v01, original
            order) is exactly what saturation=False sends; v02-v10 reword cat-llm
            0.0.97's survey prompt. Draws use creativity (per-model creativity
            first) when it is set, else temperature 0. Each category cell then
            holds the proportion of usable draws that assigned it (2 of 10 -> 0.2),
            and saturation_draws gives the number of usable draws. 10 calls per
            response per model with the defaults below. The same system_prompt,
            examples, add_other, multi_label, use_json_schema, json_formatter,
            thinking_budget, retries, safety saves, pilot_test and fail_strategy
            apply. Text input only. Not combinable with chain_of_thought,
            chain_of_verification, step_back_prompt, context_prompt,
            categories_per_call or two-step classification (Ollama's default
            two-step is turned off; asking for it raises); with several models,
            category_k_consensus is the mean of their proportions, so
            consensus_threshold and embedding_tiebreaker don't apply. batch_mode
            works with one Anthropic model (see batch_mode). Default False.
        saturation_orders (int): Category orders crossed with every wording
            variant. 1 (default) keeps the original order. N > 1 adds N-1
            shuffled orders (the same ones for every response, from
            saturation_seed); each shown order is numbered 1..K from the top and
            the replies are mapped back to the original categories. Capped at
            K! for K categories (2 orders for 2 categories, 6 for 3), in which
            case every order is used.
        saturation_variants (list of str): Wording variants to use, e.g. ["v01"]
            for an order-only grid. Default None (all ten, v01-v10).
        saturation_repeats (int): Times each prompt in the grid is sent.
            Default 1. At temperature 0 a repeat returns the same reply; repeats
            are for models that can't run at temperature 0 (a sampling-noise
            control, e.g. saturation_variants=["v01"], saturation_repeats=10).
        saturation_seed (int): Seed for the shuffled category orders.
        saturation_workers (int): Draws sent at once for each response.
            Default 1 (one after another).
        saturation_keep_draws (bool): Add a saturation_detail column with every
            draw's 0/1 codes, as JSON {"v03_o07_r00": "0100...", ...} in original
            category order (null for an unusable draw). Default False.
        saturation_batch_dir (str): With saturation=True and batch_mode=True, a
            folder for the batch jobs' state (their ids and results), so a stopped
            run re-attaches to its batches instead of sending them again. Each set
            of requests needs its own folder. Default None (state kept in memory).
        step_back_prompt (bool): Enable step-back prompting.
        context_prompt (bool): Add expert context to prompts.
        thinking_budget (int): A single token-count reasoning knob, translated
            to each provider's native form so the same value is comparable
            across providers (0=off everywhere):
            Google / older Anthropic (Opus 4.6, Sonnet 4.6): literal token
                budget for extended thinking.
            Newer Anthropic (Opus 4.7+, Sonnet 5, Fable 5): adaptive thinking
                with effort graded from the budget.
            OpenAI / xAI: reasoning_effort, graded low/medium/high by budget
                (<=2048 low, <=8192 medium, else high; 0=off-floor).
        example1-6 (str): Example categorizations for few-shot learning.
        examples (list of str): Further few-shot examples, with no cap, placed
            after example1-6 (a single string counts as one). Each becomes an
            "Example N: ..." line in the prompt, numbered on from example1-6.
        filename (str): Output filename for CSV.
        save_directory (str): Directory to save results.
        model_source (str): Provider - "auto", "openai", "anthropic", "google",
            "mistral", "perplexity", "huggingface", "xai".
        progress_callback: Optional callback for progress updates.
        batch_mode (bool): If True, use async batch API (50% cost savings, higher rate limits).
            Supported providers: openai, anthropic, google, mistral, xai.
            Not supported: huggingface, perplexity, ollama.
            Ensemble mode: supported. Each model submits its own batch job concurrently.
            Providers without batch API (HuggingFace, Perplexity, Ollama) fall back to
            synchronous calls and are merged in with the batch results.
            Incompatible with: PDF/image input, progress_callback.
            With saturation=True (Anthropic, one model only): every draw's first
            request goes out as Message Batches jobs, and the saturation loop then
            uses those replies; JSON re-asks and requests the batch lost are sent
            live. See _saturation_batch.py.
            Large qualifying synchronous runs (>= ~500 estimated API calls)
            print a one-line tip suggesting batch_mode=True.
        batch_poll_interval (float): Seconds between batch job status checks. Default 30.
        batch_timeout (float): Max seconds to wait for batch completion. Default 86400 (24h).
        models (list): For multi-model mode, list of (model, provider, api_key) tuples.
            If provided, overrides user_model/api_key/model_source.
        consensus_threshold (str or float): For multi-model mode, agreement threshold.
            - "unanimous": 100% agreement (default — empirically produces
              the highest accuracy by aggressively eliminating false positives)
            - "majority": STRICT majority — more than half of the models
              must vote positive. Ties (50/50 splits on even-model
              ensembles like 2-2 of 4) resolve to "0" (the negative
              class). This matches sklearn's VotingClassifier default
              and standard ensemble-literature treatment. For 2-model
              ensembles, "majority" effectively requires unanimous
              agreement on positive (there's no "more than half" of 2
              without being all); use 3+ models for a non-degenerate
              majority vote, or pass `0.5` numerically to keep the
              old "tie favors positive" semantics.
            - "two-thirds": 67% agreement (uses >= semantics)
            - float: Custom threshold between 0 and 1, evaluated with
              `>=` semantics (the user picked a number, they get the
              literal interpretation).

            The output DataFrame includes `category_N_agreement` columns
            (the fraction of models that match the consensus decision)
            so callers can inspect per-row confidence and gate
            downstream actions on it.

            For even-model ensembles with `consensus_threshold="majority"`,
            pair with `embedding_tiebreaker=True` to resolve true 50/50
            ties via embedding-centroid similarity instead of the
            default "tie → 0". The tiebreaker also adds a
            `category_N_resolved_by` audit column showing whether each
            cell was decided by `"vote"` or `"centroid"`.
        survey_question (str): Deprecated alias for `description`. Pass
            `description=` instead. If provided non-empty, emits a
            DeprecationWarning and is mirrored to `description` when
            `description` is empty.
        use_json_schema (bool): Use JSON schema for structured output. Default True.
        max_workers (int): Max parallel workers for API calls. None = auto.
        parallel (bool): Controls concurrent vs sequential model execution.
            - None (default): auto-detect. Sequential for local models (Ollama),
              parallel for cloud providers.
            - True: force parallel execution.
            - False: force sequential execution.
            Sequential mode is useful for resource-constrained environments
            (e.g., Ollama on limited hardware) or debugging.
        fail_strategy (str): How to handle failures - "partial" (default) or "strict".
        max_retries (int): Max retries per API call. Default 5.
        batch_retries (int): Max retries for batch-level failures. Default 1.
            Note: composes multiplicatively with json_retries — a row can hit
            the LLM up to (1 + json_retries) * (1 + batch_retries) times.
        json_retries (int): Per-row retries when the LLM returns JSON that
            fails schema validation. On each retry, the prompt appends
            "Respond with ONLY valid JSON, no explanation or additional
            text." On the final attempt, the formatter fallback (if
            enabled) fires before the row is marked failed. Default 2.
        retry_delay (float): Delay between retries in seconds. Default 1.0.
        row_delay (float): Delay in seconds between processing each row. Useful
            when multiple models share the same API provider/key to avoid rate
            limits. Default 0.0 (no delay).
        pdf_dpi (int): DPI for PDF page rendering. Default 150.
        auto_download (bool): Auto-download Ollama models. Default False.
        add_other (str or bool): Controls auto-addition of an "Other" catch-all
            category when none is detected. An "Other" category improves accuracy
            by preventing the model from forcing ambiguous responses into
            ill-fitting categories.
            - "prompt" (default): Ask the user to accept or reject the suggestion.
            - True: Silently add "Other" without prompting.
            - False: Never add "Other".
        check_verbosity (bool): Check whether each category has a description
            and examples (1 API call). Verbose categories with descriptions and
            examples significantly improve classification accuracy over bare
            labels. Default True. Set to False to skip.
        json_formatter (bool or None): Three-state control of the local
            JSON-repair fallback model that fixes malformed LLM output before
            marking rows as failed. The formatter runs only when extract_json()
            produces invalid output — zero cost on the happy path. On first
            use, the model (~1GB) is downloaded from HuggingFace Hub.
            Requires: pip install cat-llm[formatter].
            - True: Eagerly load + use the formatter (implicit consent for
              the ~1.5 GB dependency install if needed).
            - False: Disabled — malformed rows stay as failures.
            - None (default): Auto-prompt on first malformed row. If
              dependencies are installed, asks "Use the formatter for this
              run? (Y/n)"; if not, asks "Download deps (~1.5 GB) and use
              the formatter? (Y/n)". Non-TTY contexts (CI, batch scripts)
              decline silently and print a one-time suggestion.
            Auto-enabled when two_step_classify is True (or when any model in
            `models` uses the Ollama provider).
        two_step_classify (bool): Split classification into two LLM calls:
            (1) natural-language reasoning, then (2) JSON formatting.  More
            reliable for weaker models — local Ollama models, but also lower-
            tier API models (gpt-4o-mini, claude-haiku, gemini-flash) that
            struggle to produce strict per-category JSON in a single shot.
            When enabled, the raw step-1 reasoning is routed through the
            fine-tuned JSON formatter (json_formatter is auto-enabled).
            Default None: auto-enable for Ollama models, disable otherwise.
            Set True to force it on any provider; False to disable for Ollama.
            Per-model override is also supported via the 4-tuple options dict:
                ("gpt-4o-mini", "openai", key, {"two_step_classify": True})
        embeddings (bool): If True, add embedding-based similarity scores
            alongside binary 0/1 classifications. Uses a local sentence-
            transformer model (BAAI/bge-small-en-v1.5, ~130MB) to compute
            cosine similarity between each input text and each category.
            Scores are independent per (text, category) pair — no softmax.
            On first use, the model is downloaded from HuggingFace Hub.
            Only works with text input (skipped for PDF/image).
            Requires: pip install cat-llm[embeddings]. Default False.
        category_descriptions (dict): Optional dict mapping category names
            to richer text descriptions for embedding similarity. E.g.,
            {"Past_Support": "References to help received from family"}.
            Only used when embeddings=True.
        embedding_tiebreaker (bool): If True, use embedding centroids to
            resolve true ties in ensemble consensus. Builds per-category
            centroids from unanimously-agreed rows and compares tied texts
            to those centroids; the closer centroid wins. Most useful when
            `consensus_threshold="majority"` is used with an even-model
            ensemble — the default behavior is "tie → 0", and this
            replaces that default with an evidence-based decision per
            tied row. Adds a `category_N_resolved_by` audit column to
            the output (values: `"vote"` or `"centroid"`). Only applies
            to multi-model ensemble mode with text input; not yet
            supported in `batch_mode=True`. Requires:
            pip install cat-llm[embeddings]. Default False.
        min_centroid_size (int): Minimum number of unanimously-agreed rows
            needed to build a centroid for a category. Categories with fewer
            confident rows fall back to vote-based consensus. Default 3.
        multi_label (bool): If True (default), allow multiple categories per
            input (multi-label classification). If False, the prompt instructs
            the model to pick the single best category (single-label mode).
            The output format is unchanged — still one 0/1 column per category,
            but exactly one column will be "1" per row in single-label mode.
        categories_per_call (int): Maximum number of categories to send per
            LLM call. When set, the category list is split into chunks of this
            size, each chunk gets its own LLM call with local 1..N numbering,
            and results are merged back into global numbering. This reduces
            prompt complexity per call and can improve accuracy for large
            category sets (e.g., 20+). Default None (all categories in one call).
            Not supported with batch_mode=True.
        pilot_test (bool or int): Run a pilot classification on a small random
            sample before the full run. The user reviews each result and marks
            it correct or incorrect. If too many are wrong, classification can
            be cancelled so categories can be refined.
            - False (default): Skip pilot test.
            - True: Run pilot test on 10 random items.
            - int: Run pilot test on that many random items.
        system_prompt (str): Custom system-level instruction prepended to the
            classification prompt. Use prompt_tune() to generate an optimized
            instruction from labeled examples. Takes precedence over
            context_prompt when provided. Default "".
        prompt_style (str): Wording of the text-classification prompt.
            - "current" (default): 'Context: {description}.' and
              'Categorize this text response ...'.
            - "catllm_0.0.97": the survey template of cat-llm 0.0.97,
              'A respondent was asked: {description}.' and 'Categorize this
              survey response ...', with that version's JSON instruction.
              cat-survey passes this by default.
        prompt_tune (bool or int): Run automatic prompt optimization before the
            full classification. Classifies a small sample, opens a browser UI
            for corrections, then generates an optimized system_prompt.
            - False (default): Skip prompt tuning.
            - True: Tune on 10 random items.
            - int: Tune on that many random items.
            Overrides system_prompt if provided.
        tune_iterations (int): Max optimization attempts per category. Default 3.
        tune_ui (str): Review UI for prompt tuning — "browser" or "terminal".
        tune_optimize (str): Metric to optimize — "balanced", "precision",
            or "sensitivity". Default "balanced".

    Returns:
        pd.DataFrame: Results with classification columns.

    Examples:
        >>> import cat_stack as cat
        >>>
        >>> # Single model classification
        >>> results = cat.classify(
        ...     input_data=df['responses'],
        ...     categories=["Positive", "Negative", "Neutral"],
        ...     description="Customer feedback survey",
        ...     api_key="your-api-key"
        ... )
        >>>
        >>> # Multi-model ensemble
        >>> results = cat.classify(
        ...     input_data=df['responses'],
        ...     categories=["Positive", "Negative"],
        ...     models=[
        ...         ("gpt-4o", "openai", "sk-..."),
        ...         ("claude-sonnet-4-5-20250929", "anthropic", "sk-ant-..."),
        ...     ],
        ...     consensus_threshold="unanimous",  # or "majority", "two-thirds", or 0.75
        ... )
    """
    # Reconcile the canonical `description=` with the deprecated
    # `survey_question=` (each is mirrored into the other when only one is
    # given — see _resolve_description_context for the full rules).
    from ._utils import _resolve_description_context
    description, survey_question = _resolve_description_context(
        description, survey_question, "classify"
    )
    check_prompt_style(prompt_style)

    # =========================================================================
    # Validate saturation
    # =========================================================================
    if saturation:
        _sat_conflicts = [name for name, on in (
            ("chain_of_thought", chain_of_thought),
            ("chain_of_verification", chain_of_verification),
            ("step_back_prompt", step_back_prompt),
            ("context_prompt", context_prompt),
            ("categories_per_call", categories_per_call is not None),
            ("two_step_classify", bool(two_step_classify)),
        ) if on]
        if _sat_conflicts:
            raise ValueError(
                "saturation=True can't be combined with " + ", ".join(_sat_conflicts)
                + ". The saturation prompt variants cover the plain classification prompt only."
            )
        # Ollama models default to two-step classification, a different call flow
        # the grid can't use: with saturation, unless two-step was asked for (which
        # raised above, or raises per model in classify_ensemble), every model
        # classifies in one call per draw.
        if two_step_classify is None:
            two_step_classify = False
        from .text_functions_ensemble import _detect_input_type as _sat_detect
        _sat_type = _sat_detect(input_data)
        if _sat_type in ("pdf", "image"):
            raise ValueError(f"saturation=True supports text input only, got {_sat_type} input.")
        if creativity is not None:
            print(f"[CatLLM] saturation=True: every draw uses creativity={creativity} "
                  "(temperature 0 when creativity is not set).")
        from ._saturation import check_saturation_options
        saturation_variants = check_saturation_options(
            saturation_variants, saturation_orders, saturation_repeats, saturation_workers)
        if saturation_orders > 1 and collect_examples(
                example1, example2, example3, example4, example5, example6, examples):
            print("[CatLLM] saturation_orders > 1: the categories are renumbered in each shuffled "
                  "order. Examples that name a category by its number will not follow it; name "
                  "categories by their text instead.")

    # Build models list
    if models is None:
        # Single model mode - build models list from individual params
        models = [(user_model, model_source, api_key)]

    # Auto-append "Other" catch-all category if missing
    if add_other and categories and categories != "auto":
        if not has_other_category(categories):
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
                if answer in ("", "y", "yes"):
                    categories = list(categories) + ["Other"]
                    print(f"  -> Categories are now: {categories}\n")
                else:
                    print("  -> Keeping original categories.\n")
            else:
                # add_other=True — silently add
                categories = list(categories) + ["Other"]
                print(
                    f"[CatLLM] Auto-added 'Other' catch-all category. "
                    f"Categories are now: {categories}  "
                    f"(set add_other=False to disable)"
                )

    # Check category verbosity (1 API call)
    if check_verbosity and categories and categories != "auto":
        # Extract API key and provider from first model entry
        first_entry = models[0]
        check_model = first_entry[0] if len(first_entry) >= 1 else None
        check_key = first_entry[2] if len(first_entry) >= 3 else None
        check_source = first_entry[1] if len(first_entry) >= 2 else "auto"

        if check_key:
            try:
                verbosity = check_category_verbosity(
                    categories,
                    api_key=check_key,
                    user_model=check_model,
                    model_source=check_source,
                )
                lacking = [r for r in verbosity if not r["is_verbose"]]

                if lacking:
                    missing_desc = [r for r in lacking if not r["has_description"]]
                    missing_ex = [r for r in lacking if not r["has_examples"]]

                    print(
                        "\n[CatLLM] Category verbosity check (set check_verbosity=False to skip):"
                    )
                    for r in lacking:
                        issues = []
                        if not r["has_description"]:
                            issues.append("description")
                        if not r["has_examples"]:
                            issues.append("examples")
                        print(f'  - "{r["category"]}"  (missing: {", ".join(issues)})')

                    print(
                        "\n  Verbose categories with descriptions and examples significantly\n"
                        "  improve classification accuracy over bare labels.\n"
                        "\n"
                        "  Instead of:\n"
                        '    "Positive"\n'
                        "  Consider:\n"
                        '    "Positive: The response expresses satisfaction, approval, or\n'
                        "     happiness (e.g., 'I love this product', 'Great experience',\n"
                        "     'Very pleased with the result')\"\n"
                    )
            except Exception:
                pass  # Non-critical — don't block classification

    # =========================================================================
    # Pilot test — classify a small sample for user validation
    # =========================================================================
    if pilot_test and categories and categories != "auto":
        from ._pilot_test import run_pilot_test

        # bool is an int subclass — pilot_test=True must mean "10 items",
        # not a sample of size 1
        pilot_sample_size = pilot_test if isinstance(pilot_test, int) and not isinstance(pilot_test, bool) else 10

        # Build kwargs that mirror what classify() passes to classify_ensemble
        _pilot_ensemble_kwargs = dict(
            input_description=description,
            survey_question=survey_question,
            pdf_mode=mode if mode in ("image", "text", "both") else "image",
            pdf_dpi=pdf_dpi,
            creativity=creativity,
            safety=False,
            chain_of_thought=chain_of_thought,
            chain_of_verification=chain_of_verification,
            step_back_prompt=step_back_prompt,
            context_prompt=context_prompt,
            thinking_budget=thinking_budget,
            use_json_schema=use_json_schema,
            max_workers=max_workers,
            parallel=parallel,
            fail_strategy=fail_strategy,
            max_retries=max_retries,
            batch_retries=batch_retries,
            json_retries=json_retries,
            retry_delay=retry_delay,
            row_delay=row_delay,
            auto_download=auto_download,
            example1=example1,
            example2=example2,
            example3=example3,
            example4=example4,
            example5=example5,
            example6=example6,
            examples=examples,
            consensus_threshold=consensus_threshold,
            multi_label=multi_label,
            input_mode=input_mode,
            system_prompt=system_prompt,
            two_step_classify=two_step_classify,
            categories_per_call=categories_per_call,
            prompt_style=prompt_style,
            # the pilot classifies the way the full run will (live, not batch)
            saturation=saturation,
            saturation_orders=saturation_orders,
            saturation_variants=saturation_variants,
            saturation_repeats=saturation_repeats,
            saturation_seed=saturation_seed,
            saturation_workers=saturation_workers,
        )

        pilot_result = run_pilot_test(
            input_data=input_data,
            categories=categories,
            models=models,
            classify_ensemble_fn=classify_ensemble,
            ensemble_kwargs=_pilot_ensemble_kwargs,
            sample_size=pilot_sample_size,
        )

        if pilot_result is None or not pilot_result["proceed"]:
            return None

    # =========================================================================
    # Prompt tuning — optimize system_prompt before full classification
    # =========================================================================
    if prompt_tune and categories and categories != "auto":
        from .prompt_tune import prompt_tune as _prompt_tune

        # bool is an int subclass — prompt_tune=True must mean "10 items",
        # not a sample of size 1
        tune_sample_size = prompt_tune if isinstance(prompt_tune, int) and not isinstance(prompt_tune, bool) else 10

        tune_result = _prompt_tune(
            input_data=input_data,
            categories=categories,
            models=models,
            description=description,
            survey_question=survey_question,
            sample_size=tune_sample_size,
            max_iterations=tune_iterations,
            multi_label=multi_label,
            creativity=creativity,
            use_json_schema=use_json_schema,
            consensus_threshold=consensus_threshold,
            max_retries=max_retries,
            input_mode=input_mode,
            ui=tune_ui,
            optimize=tune_optimize,
            add_other=False,  # already handled above
        )

        if tune_result["system_prompt"]:
            system_prompt = tune_result["system_prompt"]
            print(f"\n[CatLLM] Using optimized prompt from prompt_tune.\n")
            if saturation:
                print("[CatLLM] saturation=True: prompt_tune tuned the prompt on single calls; "
                      "the tuned system prompt is prepended to every prompt in the grid.")

    # =========================================================================
    # Validate categories_per_call
    # =========================================================================
    if categories_per_call is not None:
        if not isinstance(categories_per_call, int) or categories_per_call < 1:
            raise ValueError(
                f"categories_per_call must be a positive integer, got {categories_per_call!r}"
            )
        if batch_mode:
            raise ValueError(
                "categories_per_call is not supported with batch_mode=True. "
                "Set batch_mode=False to use categories_per_call."
            )
        if categories and categories != "auto":
            if categories_per_call >= len(categories):
                categories_per_call = None  # no-op, all categories fit in one call
            else:
                num_chunks = math.ceil(len(categories) / categories_per_call)
                print(
                    f"[CatLLM] categories_per_call={categories_per_call}: "
                    f"splitting {len(categories)} categories into {num_chunks} chunks"
                )

    # =========================================================================
    # Evidence-based warnings for prompting strategies
    # Based on empirical findings from Soria et al. (2026) comparing prompting
    # strategies across 4 representative models and 4 survey tasks.
    # =========================================================================
    _strategy_warnings = []

    if saturation:
        _strategy_warnings.append(
            "[CatLLM] NOTE: saturation=True is enabled.\n"
            "  Each response is classified once per prompt in the saturation grid\n"
            "  (wording variants x category orders x repeats) at temperature 0. Each\n"
            "  category cell holds the proportion of draws that assigned it (e.g. 0.2 =\n"
            "  2 of 10). Cost: one API call per prompt in the grid, per response."
        )

    if chain_of_verification:
        _strategy_warnings.append(
            "[CatLLM] WARNING: chain_of_verification=True is enabled.\n"
            "  Empirical evidence shows CoVe DEGRADES accuracy by ~2 pp and\n"
            "  sensitivity by up to 12 pp for structured classification tasks.\n"
            "  The verification step causes models to retract correct classifications.\n"
            "  Cost: ~4x API calls per response.\n"
            "  This feature is provided for research purposes only — it is not\n"
            "  recommended for improving classification accuracy."
        )

    n_examples = len(collect_examples(
        example1, example2, example3, example4, example5, example6, examples))
    if n_examples > 0:
        _strategy_warnings.append(
            f"[CatLLM] NOTE: {n_examples} few-shot example(s) provided.\n"
            "  Empirical evidence shows few-shot examples DEGRADE accuracy by\n"
            "  ~1.1-1.2 pp on average. Examples encourage over-classification\n"
            "  (sensitivity up, but precision drops ~2-3 pp), amplifying false\n"
            "  positives. This feature is provided for research purposes — for\n"
            "  best results, use verbose category definitions instead."
        )

    if thinking_budget and thinking_budget > 0:
        _strategy_warnings.append(
            f"[CatLLM] NOTE: thinking_budget={thinking_budget} is enabled.\n"
            "  Empirical evidence shows reasoning/thinking modes produce negligible\n"
            "  accuracy gains (<1 pp) for classification tasks, while significantly\n"
            "  increasing latency, token usage, and failure rates (up to 40% timeouts\n"
            "  observed for some models). Consider thinking_budget=0 unless you are\n"
            "  specifically researching reasoning effects."
        )

    if chain_of_thought:
        _strategy_warnings.append(
            "[CatLLM] NOTE: chain_of_thought=True is enabled.\n"
            "  Empirical evidence shows CoT has no measurable effect on structured\n"
            "  classification accuracy (~0 pp change). When categories are well-defined\n"
            "  with verbose descriptions, explicit reasoning steps add no value.\n"
            "  This won't hurt results, but it won't help either."
        )

    if step_back_prompt:
        _strategy_warnings.append(
            "[CatLLM] NOTE: step_back_prompt=True is enabled.\n"
            "  Empirical evidence shows step-back prompting produces small, inconsistent\n"
            "  gains (+0.6 pp average) and actually degrades top-tier model performance.\n"
            "  Cost: ~2x API calls per response."
        )

    if _strategy_warnings:
        print()
        print("\n\n".join(_strategy_warnings))
        print()

    # =========================================================================
    # Batch-mode cost nudge
    # =========================================================================
    # One-line tip when a large synchronous run would qualify for the async
    # batch API (~50% cheaper, higher rate limits, identical prompts and
    # results). Fires only when batch_mode=True would actually accept this
    # run — text input, no batch-incompatible options, at least one
    # batch-capable provider — so the tip is never a dead end. Informational
    # only: must never affect or abort the run.
    if not batch_mode:
        try:
            _maybe_print_batch_nudge(
                input_data=input_data,
                models=models,
                categories_per_call=categories_per_call,
                chain_of_verification=chain_of_verification,
                embedding_tiebreaker=embedding_tiebreaker,
                progress_callback=progress_callback,
                saturation=saturation,
            )
        except Exception:
            pass

    # =========================================================================
    # JSON formatter fallback
    # =========================================================================
    # Auto-enable when Ollama (or any local model with colon-tag syntax) is in
    # use, since small local models more often emit malformed classification
    # JSON. Pass json_formatter=False explicitly to opt out.
    def _uses_ollama_provider():
        ms = (model_source or "").lower()
        if ms == "ollama":
            return True
        if models:
            for m in models:
                provider = None
                if isinstance(m, (list, tuple)) and len(m) >= 2:
                    provider = m[1]
                elif isinstance(m, dict):
                    provider = m.get("provider")
                if provider and str(provider).lower() == "ollama":
                    return True
        return False

    # Local Ollama models benefit enormously from temperature=0 on classification:
    # in benchmarks, qwen2.5:7b accuracy jumped from 78% to 85% and produced
    # bit-identical labels across runs (no more "{Negative: '.$/1234567890...'}"
    # high-entropy junk).  Classification is not creative generation; the user
    # can still override by passing creativity= explicitly.
    if creativity is None and _uses_ollama_provider():
        creativity = 0.0

    if json_formatter is None:
        if two_step_classify is True:
            json_formatter = True
            print(
                "\n[CatLLM] two_step_classify=True — auto-enabling JSON formatter\n"
                "  (the formatter receives the step-1 reasoning text and is what\n"
                "  makes the two-step path actually more accurate than one-shot).\n"
                "  Pass json_formatter=False to opt out."
            )
        else:
            json_formatter = _uses_ollama_provider()
            if json_formatter:
                print(
                    "\n[CatLLM] Ollama detected — auto-enabling JSON formatter fallback\n"
                    "  (small local models more often emit malformed JSON).\n"
                    "  Pass json_formatter=False to opt out."
                )

    # The formatter MODEL is loaded lazily on the first parse failure (saves
    # ~1 GB RAM + load time when no rows actually need rescuing). The dep
    # check + cache verification still run upfront -- that's the fast part
    # and lets us cleanly disable the formatter if deps can't be installed.
    #
    # Three states for `json_formatter` at this point:
    #   True  → explicit (or Ollama/two_step inferred) opt-in. Eager dep
    #           check + state with `_consent="approved"`. Existing behavior.
    #   False → explicit opt-out. No formatter_state, formatter never runs.
    #   None  → fell through the auto-enable checks above. Auto-mode: build a
    #           placeholder state; deps NOT loaded; on the first malformed
    #           JSON row, `_try_formatter_fallback` will prompt for consent
    #           (or print a non-TTY suggestion and skip).
    _formatter_state = None
    if json_formatter is True:
        try:
            from ._formatter import ensure_formatter_available, load_formatter

            if ensure_formatter_available():
                _formatter_state = {
                    "model": None,
                    "tokenizer": None,
                    "device": None,
                    "_loaded": False,
                    "_loader": load_formatter,
                    # Serializes the lazy-load and run_formatter calls across
                    # ThreadPoolExecutor workers. Both the ~1 GB model load
                    # and the model.generate() call need single-threaded
                    # execution — transformer models are not thread-safe.
                    "_lock": threading.Lock(),
                    # Explicit opt-in == already-consented.
                    "_consent": "approved",
                }
            else:
                json_formatter = False
                print("[CatLLM] Continuing without JSON formatter fallback.")
        except ImportError as e:
            json_formatter = False
            print(f"[CatLLM] JSON formatter unavailable: {e}")
            print("[CatLLM] Continuing without JSON formatter fallback.")
    elif json_formatter is None:
        # Auto-mode placeholder. Deps NOT loaded; loader populated lazily
        # when consent is approved. The malformed-JSON fallback path checks
        # `_consent` before touching the formatter:
        #   "auto"      → prompt now (cached for the rest of the run)
        #   "approved"  → load + run as usual
        #   "declined"  → skip, return the raw row
        _formatter_state = {
            "model": None,
            "tokenizer": None,
            "device": None,
            "_loaded": False,
            "_loader": None,  # set after consent
            "_lock": threading.Lock(),
            "_consent": "auto",
        }

    # =========================================================================
    # Embedding-based probability scores (opt-in)
    # =========================================================================
    _embedding_state = None
    if embeddings:
        try:
            from ._embeddings import ensure_embeddings_available, load_embedding_model

            if ensure_embeddings_available():
                _embedding_state = {
                    "model": load_embedding_model(),
                    "category_descriptions": category_descriptions,
                }
            else:
                embeddings = False
                print("[CatLLM] Continuing without embedding scores.")
        except ImportError as e:
            embeddings = False
            print(f"[CatLLM] Embeddings unavailable: {e}")
            print("[CatLLM] Continuing without embedding scores.")

    # Helper: apply embedding scores to a result DataFrame if enabled
    def _maybe_apply_embeddings(result):
        if _embedding_state is None:
            return result
        from ._embeddings import apply_embedding_scores
        import pandas as _pd
        if isinstance(result, _pd.DataFrame):
            return apply_embedding_scores(
                result, categories, _embedding_state["model"],
                _embedding_state["category_descriptions"],
            )
        return result

    # Map mode to pdf_mode
    pdf_mode = mode if mode in ("image", "text", "both") else "image"

    # Guard: skip embeddings for PDF/image input (embeddings need text)
    if _embedding_state is not None:
        from .text_functions_ensemble import _detect_input_type
        _emb_detected_type = _detect_input_type(input_data)
        if _emb_detected_type in ("pdf", "image"):
            print(
                f"[CatLLM] Embedding scores skipped — not supported for {_emb_detected_type} input."
            )
            _embedding_state = None

    # =========================================================================
    # Embedding tiebreaker setup (opt-in)
    # =========================================================================
    _embedding_tiebreaker_state = None
    if embedding_tiebreaker:
        # Guards: skip for single-model, PDF/image, batch mode
        is_single_model = models is not None and len(models) == 1
        if is_single_model:
            print("[CatLLM] Embedding tiebreaker skipped — not applicable for single-model mode.")
        else:
            # Check input type
            from .text_functions_ensemble import _detect_input_type
            _tb_detected_type = _detect_input_type(input_data)
            if _tb_detected_type in ("pdf", "image"):
                print(
                    f"[CatLLM] Embedding tiebreaker skipped — not supported for {_tb_detected_type} input."
                )
            else:
                try:
                    from ._embeddings import ensure_embeddings_available, load_embedding_model

                    # Reuse embedding model if embeddings=True already loaded it
                    if _embedding_state is not None:
                        tb_model = _embedding_state["model"]
                    elif ensure_embeddings_available():
                        tb_model = load_embedding_model()
                    else:
                        tb_model = None
                        print("[CatLLM] Continuing without embedding tiebreaker.")

                    if tb_model is not None:
                        # Resolve threshold to numeric for the tiebreaker
                        from .text_functions_ensemble import _resolve_consensus_threshold
                        _embedding_tiebreaker_state = {
                            "model": tb_model,
                            "threshold": _resolve_consensus_threshold(consensus_threshold),
                            "min_centroid_size": min_centroid_size,
                        }
                except ImportError as e:
                    print(f"[CatLLM] Embedding tiebreaker unavailable: {e}")
                    print("[CatLLM] Continuing without embedding tiebreaker.")

    # =========================================================================
    # Batch mode on a provider without a batch API (single model)
    # =========================================================================
    # The ensemble batch path already runs such models synchronously; a single
    # model used to raise instead, so one call site could not switch providers
    # without also switching batch_mode. Fall back the same way, and say so.
    # Saturation in batch mode runs through classify_ensemble with a batch
    # prefetch of the draws (see _saturation_batch.py), not the batch path below.
    saturation_batch = bool(saturation and batch_mode)
    if saturation_batch:
        if len(models) != 1:
            raise ValueError("saturation=True with batch_mode=True supports one model only")
        _sat_provider = _resolve_model_provider(models[0])
        if _sat_provider != "anthropic":
            raise ValueError("saturation=True with batch_mode=True supports Anthropic models only "
                             f"(Message Batches); got provider '{_sat_provider}'")
        batch_mode = False
    elif saturation_batch_dir is not None:
        raise ValueError("saturation_batch_dir needs saturation=True and batch_mode=True")

    if batch_mode and len(models) == 1:
        from ._batch import UNSUPPORTED_BATCH_PROVIDERS as _NO_BATCH
        _provider = _resolve_model_provider(models[0])
        if _provider in _NO_BATCH:
            print(
                f"[CatLLM] NOTE: provider '{_provider}' has no batch API; running "
                "batch_mode=True as ordinary synchronous calls (no batch discount). "
                "Batch providers: openai, anthropic, google, mistral, xai."
            )
            batch_mode = False

    # =========================================================================
    # Batch mode — bypass classify_ensemble entirely
    # =========================================================================
    if batch_mode:
        from ._batch import UNSUPPORTED_BATCH_PROVIDERS, run_batch_classify
        from .text_functions_ensemble import prepare_json_schemas, prepare_model_configs

        # Guard: batch mode can't auto-discover categories (that happens in
        # classify_ensemble, which batch mode bypasses) — without this,
        # enumerate("auto") would silently classify into the four one-letter
        # categories "a", "u", "t", "o".
        if categories == "auto":
            raise ValueError(
                "categories='auto' is not supported with batch_mode=True. "
                "Discover categories first (e.g. with cat_stack.explore()) and pass "
                "the resulting list, or set batch_mode=False."
            )

        # Guard: text input only (auto-detect)
        from .text_functions_ensemble import _convert_docx_to_text, _detect_input_type
        detected_type = _detect_input_type(input_data)
        if detected_type in ("pdf", "image"):
            if input_mode == "text":
                raise ValueError(
                    "batch_mode=True does not support OCR (input_mode='text' on image/PDF input). "
                    "Set batch_mode=False to use OCR-based classification."
                )
            raise ValueError(
                f"batch_mode=True only supports text input, but detected input type is '{detected_type}'. "
                "Set batch_mode=False for PDF/image classification."
            )
        if detected_type == "docx":
            # Mirror the sync path (classify_ensemble): convert to text first.
            print("Converting DOCX files to text...")
            input_data = _convert_docx_to_text(input_data)
            if isinstance(input_data, str):
                input_data = [input_data]

        # Warn if embedding_tiebreaker was provided (not supported in batch mode yet)
        if _embedding_tiebreaker_state is not None:
            print(
                "[CatLLM] WARNING: embedding_tiebreaker is not supported in batch_mode. "
                "The tiebreaker will be skipped for this run."
            )
            _embedding_tiebreaker_state = None

        # Warn if progress_callback was provided (incompatible with batch)
        if progress_callback is not None:
            print(
                "[CatLLM] WARNING: progress_callback is not available in batch_mode "
                "(no per-item progress until the job completes). Ignoring callback."
            )

        # Build prompt components (mirrors what classify_ensemble does)
        categories_str = "\n".join(f"{i + 1}. {cat}" for i, cat in enumerate(categories))
        survey_question_context = build_context_line(survey_question, prompt_style)
        examples_text = format_examples_text(collect_examples(
            example1, example2, example3, example4, example5, example6, examples))

        model_configs = prepare_model_configs(models, auto_download=auto_download)
        json_schemas = prepare_json_schemas(model_configs, categories, use_json_schema)
        items = list(input_data) if not isinstance(input_data, list) else input_data

        if len(models) == 1:
            cfg = model_configs[0]
            if cfg["provider"] in UNSUPPORTED_BATCH_PROVIDERS:
                raise ValueError(
                    f"batch_mode=True is not supported for provider '{cfg['provider']}'. "
                    f"Supported providers: openai, anthropic, google, mistral, xai."
                )
            prompt_params = {
                "categories_str": categories_str,
                "survey_question_context": survey_question_context,
                "examples_text": examples_text,
                "chain_of_thought": chain_of_thought,
                "context_prompt": context_prompt,
                "step_back_prompt": step_back_prompt,
                "stepback_insights": {},
                "system_prompt": system_prompt,
                "json_schema": json_schemas[cfg["model"]],
                "creativity": cfg["creativity"] if cfg["creativity"] is not None else creativity,
                "thinking_budget": thinking_budget,
                "multi_label": multi_label,
                "prompt_style": prompt_style,
            }
            result = run_batch_classify(
                items=items,
                cfg=cfg,
                categories=categories,
                prompt_params=prompt_params,
                filename=filename,
                save_directory=save_directory,
                batch_poll_interval=batch_poll_interval,
                batch_timeout=batch_timeout,
                fail_strategy=fail_strategy,
                **({"test": True} if test else {}),
            )
            return _maybe_apply_embeddings(result)

        # Ensemble batch path: one job per model, run concurrently
        print(
            "[CatLLM] NOTE: batch_mode=True with multiple models is experimental. "
            "Each model submits a separate batch job concurrently. Providers without "
            "a batch API (HuggingFace, Perplexity, Ollama) fall back to synchronous calls."
        )
        from ._batch import run_batch_ensemble_classify
        prompt_params_per_model = {
            cfg["model"]: {
                "categories_str": categories_str,
                "survey_question_context": survey_question_context,
                "examples_text": examples_text,
                "chain_of_thought": chain_of_thought,
                "context_prompt": context_prompt,
                "step_back_prompt": step_back_prompt,
                "stepback_insights": {},
                "system_prompt": system_prompt,
                "json_schema": json_schemas[cfg["model"]],
                "creativity": cfg["creativity"] if cfg["creativity"] is not None else creativity,
                "thinking_budget": thinking_budget,
                "prompt_style": prompt_style,
                "multi_label": multi_label,
            }
            for cfg in model_configs
        }
        result = run_batch_ensemble_classify(
            items=items,
            model_configs=model_configs,
            categories=categories,
            prompt_params_per_model=prompt_params_per_model,
            consensus_threshold=consensus_threshold,
            fail_strategy=fail_strategy,
            filename=filename,
            save_directory=save_directory,
            batch_poll_interval=batch_poll_interval,
            batch_timeout=batch_timeout,
            **({"test": True} if test else {}),
        )
        return _maybe_apply_embeddings(result)

    result = classify_ensemble(
        input_data=input_data,
        categories=categories,
        models=models,
        input_description=description,
        survey_question=survey_question,
        pdf_mode=pdf_mode,
        pdf_dpi=pdf_dpi,
        creativity=creativity,
        safety=safety,
        chain_of_thought=chain_of_thought,
        chain_of_verification=chain_of_verification,
        step_back_prompt=step_back_prompt,
        context_prompt=context_prompt,
        thinking_budget=thinking_budget,
        use_json_schema=use_json_schema,
        max_workers=max_workers,
        parallel=parallel,
        fail_strategy=fail_strategy,
        max_retries=max_retries,
        batch_retries=batch_retries,
        json_retries=json_retries,
        retry_delay=retry_delay,
        row_delay=row_delay,
        auto_download=auto_download,
        example1=example1,
        example2=example2,
        example3=example3,
        example4=example4,
        example5=example5,
        example6=example6,
        examples=examples,
        consensus_threshold=consensus_threshold,
        max_categories=max_categories,
        categories_per_chunk=categories_per_chunk,
        divisions=divisions,
        research_question=research_question,
        filename=filename,
        save_directory=save_directory,
        progress_callback=progress_callback,
        formatter_state=_formatter_state,
        two_step_classify=two_step_classify,
        multi_label=multi_label,
        categories_per_call=categories_per_call,
        embedding_tiebreaker_state=_embedding_tiebreaker_state,
        input_mode=input_mode,
        system_prompt=system_prompt,
        prompt_style=prompt_style,
        saturation=saturation,
        saturation_orders=saturation_orders,
        saturation_variants=saturation_variants,
        saturation_repeats=saturation_repeats,
        saturation_seed=saturation_seed,
        saturation_workers=saturation_workers,
        saturation_keep_draws=saturation_keep_draws,
        **({"saturation_batch": True, "saturation_batch_dir": saturation_batch_dir,
            "batch_poll_interval": batch_poll_interval, "batch_timeout": batch_timeout}
           if saturation_batch else {}),
        **({"test": True} if test else {}),
    )
    return _maybe_apply_embeddings(result)
