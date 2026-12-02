"""
Ensemble text classification functions for CatLLM.

This module provides multi-model ensemble classification using parallel execution.
Multiple LLM models are called simultaneously and results are combined using
majority voting for more robust classification.

MODULE STRUCTURE:
=================
Helper Functions:
    - sanitize_model_name(): Convert model names to column-safe suffixes
    - prepare_model_configs(): Validate model configurations, check Ollama

Shared Utilities (reusable for image/pdf classification):
    - normalize_model_input(): Convert various input formats to list of tuples
    - gather_stepback_insights(): Get step-back insights from each model
    - prepare_json_schemas(): Build JSON schemas per provider
    - aggregate_results(): Majority voting consensus
    - build_output_dataframes(): Build output DataFrames

Text-Specific (swap for image classification):
    - build_text_classification_prompt(): Build prompt for text classification

Main Function:
    - multi_class_ensemble(): Main entry point
        - Supports single model (returns DataFrame) or multiple models (returns dict)
        - Supports categories="auto" for auto-detection

Chain of Verification (CoVe):
============================
CoVe is a 4-step prompting strategy to improve classification accuracy:
    Step 1: Initial classification (existing classify_single)
    Step 2: Generate verification questions about the classification
    Step 3: Answer each verification question (up to 5 questions)
    Step 4: Final corrected classification based on Q&A

Usage: Set chain_of_verification=True in multi_class_ensemble()
Note: CoVe requires ~4x API calls per response. Not recommended for ensemble mode
      due to cost, but supported for single-model usage.
"""

__all__ = ["classify_ensemble", "multi_class_ensemble", "summarize_ensemble"]

import functools
import json
import os
import re
import threading
import time
import pandas as pd
from pathlib import Path
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Optional, Callable, Union

from ._utils import _extract_balanced_json, classification_reply_is_usable
from ._providers import _require_agent_sign_in
from .text_functions import (
    UnifiedLLMClient,
    detect_provider,
    build_json_schema,
    extract_json,
    validate_classification_json,
    ollama_two_step_classify,
    check_ollama_running,
    check_ollama_model,
    pull_ollama_model,
    check_claude_cli_available,
    _get_stepback_insight,
)

# PDF utility imports
from .pdf_functions import (
    _load_pdf_files,
    _get_pdf_pages,
    _extract_page_as_image_bytes,
    _extract_page_as_pdf_bytes,
    _extract_page_text,
    _encode_bytes_to_base64,
)

# Image utility imports
from .image_functions import (
    _load_image_files,
    _encode_image,
)


# =============================================================================
# Consensus Threshold Helper
# =============================================================================

def _resolve_consensus_threshold(threshold: Union[str, float, int]) -> float:
    """
    Convert consensus threshold to a numeric value.

    Accepts both string aliases and numeric values for flexibility:
    - String values: "majority" (0.5), "two-thirds" (0.67), "unanimous" (1.0)
    - Numeric values: Any float between 0 and 1

    Args:
        threshold: Either a string alias or numeric value (0-1)

    Returns:
        float: The resolved threshold value

    Examples:
        >>> _resolve_consensus_threshold("majority")
        0.5
        >>> _resolve_consensus_threshold("two-thirds")
        0.6666666666666666
        >>> _resolve_consensus_threshold(0.75)
        0.75
    """
    if isinstance(threshold, str):
        mapping = {
            "majority": 0.5,
            # Exact fraction, NOT 0.67 — the consensus comparison is
            # `positive_rate >= threshold`, and 2 of 3 models is 0.6667,
            # which fails against 0.67 (making "two-thirds" behave like
            # "unanimous" for any multiple-of-3 ensemble).
            "two-thirds": 2 / 3,
            "two_thirds": 2 / 3,
            "twothirds": 2 / 3,
            "unanimous": 1.0,
        }
        resolved = mapping.get(threshold.lower().strip())
        if resolved is None:
            valid_options = ", ".join(f'"{k}"' for k in ["majority", "two-thirds", "unanimous"])
            raise ValueError(
                f"Invalid consensus_threshold string: '{threshold}'. "
                f"Valid options: {valid_options}, or a numeric value between 0 and 1."
            )
        return resolved
    else:
        value = float(threshold)
        if not 0 <= value <= 1:
            raise ValueError(f"consensus_threshold must be between 0 and 1, got {value}")
        return value


# =============================================================================
# Test Utilities (for debugging batch retry logic)
# =============================================================================

# Global flag and state for retry testing - set _TEST_FORCE_FAILURE = True to test
_TEST_FORCE_FAILURE = False
_test_attempted_pairs = set()


def _test_should_force_failure(response_text: str, model_name: str) -> bool:
    """
    Test helper: Returns True if this (response, model) pair should be forced to fail.

    Only forces failure on FIRST attempt. Subsequent attempts (retries) will proceed normally.

    Usage: Set _TEST_FORCE_FAILURE = True at module level to enable testing.
    """
    if not _TEST_FORCE_FAILURE:
        return False

    pair_key = (response_text[:50], model_name)
    if pair_key not in _test_attempted_pairs:
        _test_attempted_pairs.add(pair_key)
        print(f"  [TEST] Forcing error for: {model_name} on '{response_text[:30]}...'")
        return True
    return False


def _test_reset():
    """Reset test state between test runs."""
    global _test_attempted_pairs
    _test_attempted_pairs = set()


# =============================================================================
# Input Type Detection
# =============================================================================

# Supported image extensions (from image_functions.py)
_IMAGE_EXTENSIONS = {
    '.png', '.jpg', '.jpeg', '.gif', '.webp', '.svg', '.svgz',
    '.avif', '.apng', '.tif', '.tiff', '.bmp', '.heif', '.heic',
    '.ico', '.psd', '.jfif', '.pjpeg', '.pjp', '.jpe'
}

_DOCX_EXTENSIONS = {'.docx', '.doc'}


def _extract_docx_text(file_path: str) -> str:
    """Extract text from a DOCX file using python-docx."""
    try:
        from docx import Document
    except ImportError:
        raise ImportError(
            "The 'python-docx' package is required for DOCX support. "
            "Install it with: pip install python-docx"
        )
    try:
        doc = Document(file_path)
    except Exception as e:
        # python-docx reads only OOXML .docx; legacy binary .doc (OLE2) files
        # land here with an opaque PackageNotFoundError.
        raise ValueError(
            f"Could not read '{file_path}' as a DOCX file. Legacy binary .doc "
            f"files are not supported — save/convert the file to .docx first. ({e})"
        ) from e
    return "\n\n".join(p.text for p in doc.paragraphs if p.text.strip())


def _convert_docx_to_text(input_data):
    """Convert DOCX file paths to extracted text strings.

    Accepts the same input formats as classify(): single path, list, Series, or directory.
    Returns the same shape but with file paths replaced by extracted text.
    """
    def _convert_single(item):
        if item is None or (isinstance(item, float) and pd.isna(item)):
            return item
        item_str = str(item)
        ext = os.path.splitext(item_str)[1].lower()
        if ext in _DOCX_EXTENSIONS and os.path.isfile(item_str):
            return _extract_docx_text(item_str)
        return item

    # Single file path
    if isinstance(input_data, (str, Path)):
        input_str = str(input_data)
        # Directory of DOCX files
        if os.path.isdir(input_str):
            texts = []
            for f in sorted(os.listdir(input_str)):
                f_path = os.path.join(input_str, f)
                f_ext = os.path.splitext(f)[1].lower()
                if f_ext in _DOCX_EXTENSIONS:
                    texts.append(_extract_docx_text(f_path))
            return texts if texts else [input_str]
        return _convert_single(input_str)

    # List or Series
    if isinstance(input_data, pd.Series):
        return input_data.apply(_convert_single)

    if hasattr(input_data, '__iter__'):
        return [_convert_single(item) for item in input_data]

    return input_data


def _ocr_extract_text(
    cfg: dict,
    image_data: dict = None,
    page_data: dict = None,
    max_retries: int = 3,
) -> tuple:
    """
    Use an LLM to extract (OCR) text from an image or PDF page.

    Sends a multimodal message asking the model to return only the raw text
    visible in the document.  No JSON schema is used — the response is plain text.

    Args:
        cfg: Model configuration dict (from prepare_model_configs)
        image_data: Dict from _prepare_image_data (for images)
        page_data: Dict from _prepare_page_data (for PDF pages)
        max_retries: Max retry attempts

    Returns:
        (extracted_text, error) — error is None on success
    """
    ocr_prompt = (
        "Extract all visible text from this document. "
        "Return only the raw extracted text, preserving paragraph breaks. "
        "Do not add any commentary, labels, or formatting."
    )

    provider = cfg["provider"]

    # Build multimodal message based on source type
    if image_data is not None:
        encoded = image_data.get("encoded_image", "")
        ext = image_data.get("extension", "png")

        if provider == "anthropic":
            content = [
                {"type": "text", "text": ocr_prompt},
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": f"image/{ext}",
                        "data": encoded,
                    },
                },
            ]
        elif provider == "google":
            content = [
                {"type": "text", "text": ocr_prompt},
                {"type": "inline_data", "mime_type": f"image/{ext}", "data": encoded},
            ]
        else:
            encoded_url = f"data:image/{ext};base64,{encoded}"
            content = [
                {"type": "text", "text": ocr_prompt},
                {"type": "image_url", "image_url": {"url": encoded_url, "detail": "high"}},
            ]

    elif page_data is not None:
        # PDF page — prefer image_bytes, fall back to pdf_bytes
        if page_data.get("image_bytes"):
            img_b64 = _encode_bytes_to_base64(page_data["image_bytes"])
            if provider == "anthropic":
                content = [
                    {"type": "text", "text": ocr_prompt},
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/png",
                            "data": img_b64,
                        },
                    },
                ]
            elif provider == "google":
                content = [
                    {"type": "text", "text": ocr_prompt},
                    {"type": "inline_data", "mime_type": "image/png", "data": img_b64},
                ]
            else:
                encoded_url = f"data:image/png;base64,{img_b64}"
                content = [
                    {"type": "text", "text": ocr_prompt},
                    {"type": "image_url", "image_url": {"url": encoded_url, "detail": "high"}},
                ]
        elif page_data.get("pdf_bytes"):
            pdf_b64 = _encode_bytes_to_base64(page_data["pdf_bytes"])
            if provider == "anthropic":
                content = [
                    {"type": "text", "text": ocr_prompt},
                    {
                        "type": "document",
                        "source": {
                            "type": "base64",
                            "media_type": "application/pdf",
                            "data": pdf_b64,
                        },
                    },
                ]
            elif provider == "google":
                content = [
                    {"type": "text", "text": ocr_prompt},
                    {"type": "inline_data", "mime_type": "application/pdf", "data": pdf_b64},
                ]
            else:
                return ("", "Provider does not support native PDF for OCR; render as image first")
        else:
            return ("", "No image or PDF bytes available for OCR")
    else:
        return ("", "No image_data or page_data provided for OCR")

    messages = [{"role": "user", "content": content}]

    try:
        if provider == "google":
            # Google multimodal needs direct API call (handled later in classify_ensemble
            # via _call_google_multimodal). Here we use the same approach but without
            # JSON schema so we get plain text back.
            import requests

            model_name = cfg["model"]
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent"
            headers = {
                "x-goog-api-key": cfg["api_key"],
                "Content-Type": "application/json",
            }

            parts = []
            for part in content:
                if part.get("type") == "text":
                    parts.append({"text": part["text"]})
                elif part.get("type") == "inline_data":
                    parts.append({
                        "inline_data": {
                            "mime_type": part["mime_type"],
                            "data": part["data"],
                        }
                    })

            payload = {"contents": [{"parts": parts}]}

            for attempt in range(max_retries):
                try:
                    response = requests.post(url, headers=headers, json=payload, timeout=120)
                    response.raise_for_status()
                    result = response.json()
                    if "candidates" in result and result["candidates"]:
                        text = result["candidates"][0]["content"]["parts"][0]["text"]
                        return (text.strip(), None)
                    return ("", "No response from Google OCR")
                except requests.exceptions.HTTPError as e:
                    if e.response.status_code in (429, 500, 502, 503, 504) and attempt < max_retries - 1:
                        time.sleep(2 * (2 ** attempt))
                    else:
                        return ("", f"Google OCR HTTP error: {e}")
                except Exception as e:
                    if attempt < max_retries - 1:
                        time.sleep(2 * (2 ** attempt))
                    else:
                        return ("", f"Google OCR error: {e}")
            return ("", "Google OCR max retries exceeded")

        else:
            client = UnifiedLLMClient(
                provider=provider,
                api_key=cfg["api_key"],
                model=cfg["model"],
            )
            reply, error = client.complete(
                messages=messages,
                json_schema=None,
                force_json=False,
                max_retries=max_retries,
            )
            if error:
                return ("", f"OCR error: {error}")
            return (reply.strip() if reply else "", None)

    except Exception as e:
        return ("", f"OCR exception: {e}")


def _resolve_input_params(
    input_mode,
    input_type,
    old_mode,
    input_data,
) -> tuple:
    """
    Resolve the new input_mode/input_type params, handling backward compat.

    Args:
        input_mode: "text", "visual", or None (auto based on detected type)
        input_type: "auto", "pdf", "image", "docx", "text" — file type filter
        old_mode: Legacy mode param ("image", "text", "both")
        input_data: The raw input data (for auto-detection)

    Returns:
        (resolved_mode, file_type, warnings) where:
            resolved_mode: "text" or "visual"
            file_type: "text", "pdf", "image", "docx"
            warnings: list of deprecation/info warning strings
    """
    warnings_list = []

    # Step 1: Detect the file type
    if input_type == "auto":
        file_type = _detect_input_type(input_data)
    else:
        file_type = input_type.lower().rstrip("s")

    # Step 2: Resolve input_mode
    if input_mode is not None:
        resolved_mode = input_mode.lower()
        if resolved_mode not in ("text", "visual"):
            raise ValueError(
                f"input_mode must be 'text' or 'visual', got '{input_mode}'"
            )
        # Validate: visual mode on text/docx is an error
        if resolved_mode == "visual" and file_type in ("text", "docx"):
            raise ValueError(
                f"input_mode='visual' is not compatible with {file_type} input. "
                f"Visual mode requires image or PDF files."
            )
        # Warn if old mode is also set
        if old_mode and old_mode != "image":
            warnings_list.append(
                f"[CatStack] Both input_mode='{input_mode}' and mode='{old_mode}' "
                f"are set. Using input_mode='{input_mode}' (mode is deprecated)."
            )
    else:
        # input_mode is None — backward compat defaults
        if file_type in ("text", "docx"):
            resolved_mode = "text"
        elif file_type == "image":
            resolved_mode = "visual"  # preserve current behavior
        elif file_type == "pdf":
            # Map old mode param to new system
            if old_mode == "text":
                resolved_mode = "text"
            else:
                resolved_mode = "visual"  # "image" and "both" → visual
        else:
            resolved_mode = "text"

    return (resolved_mode, file_type, warnings_list)


def _detect_input_type(input_data) -> str:
    """
    Detect if input is text strings, PDF files, image files, or DOCX files.

    Auto-detection logic:
    - If input ends in .pdf → PDF mode
    - If input ends in .docx/.doc → DOCX mode (converted to text)
    - If input ends in image extension (.png, .jpg, etc.) → Image mode
    - If input is a directory → Check first file to determine mode
    - Otherwise → Text mode

    Args:
        input_data: Text strings, PDF paths, image paths, DOCX paths, or directory path

    Returns:
        'text', 'pdf', 'image', or 'docx'
    """
    # Handle single string input
    if isinstance(input_data, (str, Path)):
        survey_str = str(input_data)
        ext = os.path.splitext(survey_str)[1].lower()

        if ext == '.pdf':
            return 'pdf'
        if ext in _DOCX_EXTENSIONS:
            return 'docx'
        if ext in _IMAGE_EXTENSIONS:
            return 'image'

        # Check if it's a directory (could contain PDFs, images, or DOCX)
        if os.path.isdir(survey_str):
            try:
                for f in sorted(os.listdir(survey_str)):
                    f_ext = os.path.splitext(f)[1].lower()
                    if f_ext == '.pdf':
                        return 'pdf'
                    if f_ext in _DOCX_EXTENSIONS:
                        return 'docx'
                    if f_ext in _IMAGE_EXTENSIONS:
                        return 'image'
            except OSError:
                pass
            return 'pdf'

        return 'text'

    # Handle list/series input
    if hasattr(input_data, '__iter__'):
        for item in input_data:
            if item is not None and not pd.isna(item):
                item_str = str(item)
                ext = os.path.splitext(item_str)[1].lower()
                if ext == '.pdf':
                    return 'pdf'
                if ext in _DOCX_EXTENSIONS:
                    return 'docx'
                if ext in _IMAGE_EXTENSIONS:
                    return 'image'
                return 'text'

    return 'text'


# =============================================================================
# Helper Functions
# =============================================================================

def sanitize_model_name(model: str) -> str:
    """
    Convert model name to a valid column suffix.

    Examples:
        gpt-4o -> gpt_4o
        claude-sonnet-4-5-20250929 -> claude_sonnet_4_5_20250929
        llama3.2:latest -> llama3_2_latest

    Args:
        model: The model name string

    Returns:
        Sanitized string suitable for use in column names
    """
    sanitized = re.sub(r'[^a-zA-Z0-9]', '_', model)
    sanitized = re.sub(r'_+', '_', sanitized)
    sanitized = sanitized.strip('_').lower()
    return sanitized[:40]  # Truncate to reasonable length


def _format_creativity_suffix(creativity) -> str:
    """Format creativity value as a column suffix, e.g. 0.25 -> '_t25', 1.0 -> '_t100'."""
    if creativity is None:
        return "_tauto"
    # Multiply by 100 and format as integer: 0 -> 0, 0.25 -> 25, 1.0 -> 100
    return f"_t{int(round(creativity * 100))}"


def prepare_model_configs(
    models: list,
    auto_download: bool = False,
    two_step_classify: Optional[bool] = None,
) -> list:
    """
    Validate and prepare model configurations.

    Args:
        models: List of tuples. Each tuple can be:
            - (model, provider, api_key) — 3 elements
            - (model, provider, api_key, options) — 4 elements, where options is a
              dict with per-model overrides (e.g. {"creativity": 0.5,
              "two_step_classify": True})
        auto_download: If True, automatically download missing Ollama models
        two_step_classify: Global override for the two-step classify mode.
            None (default) → auto-enable for Ollama, off for everything else.
            True → enable for all models (useful for weaker API models that
            also struggle with strict JSON). False → never use it.
            Per-model overrides via the options dict take precedence.

    Returns:
        List of config dicts with validated settings

    Raises:
        ValueError: If API key missing for non-Ollama provider
        ConnectionError: If Ollama not running when needed
        RuntimeError: If Ollama model not available and auto_download is False
    """
    configs = []
    has_ollama = False
    ollama_checked = False
    is_ensemble = len(models) > 1

    for entry in models:
        if len(entry) == 4:
            model, provider, api_key, options = entry
        elif len(entry) == 3:
            model, provider, api_key = entry
            options = {}
        else:
            raise ValueError(
                f"Each model entry must be a 3-tuple (model, provider, api_key) "
                f"or 4-tuple (model, provider, api_key, options), got {len(entry)} elements"
            )

        detected_provider = detect_provider(model, provider)

        if detected_provider == "ollama":
            has_ollama = True
            # Check Ollama running (once)
            if not ollama_checked:
                if not check_ollama_running():
                    raise ConnectionError(
                        "\n" + "="*60 + "\n"
                        "  OLLAMA NOT RUNNING\n"
                        "="*60 + "\n\n"
                        "Ollama must be running to use local models.\n\n"
                        "To start Ollama:\n"
                        "  macOS:   Open the Ollama app, or run 'ollama serve'\n"
                        "  Linux:   Run 'ollama serve' in terminal\n"
                        "  Windows: Open the Ollama app\n\n"
                        + "="*60
                    )
                ollama_checked = True

            # Check model availability
            if not check_ollama_model(model):
                if not pull_ollama_model(model, auto_confirm=auto_download):
                    raise RuntimeError(
                        f"Ollama model '{model}' not available. "
                        f"Run: ollama pull {model}"
                    )
        elif detected_provider == "claude-code":
            if not check_claude_cli_available():
                raise ConnectionError(
                    "\n" + "="*60 + "\n"
                    "  CLAUDE CLI NOT FOUND\n"
                    "="*60 + "\n\n"
                    "The claude CLI must be installed to use claude-code as a provider.\n"
                    "Install: https://docs.anthropic.com/en/docs/claude-code\n"
                    + "="*60
                )
        elif detected_provider == "claude-agent":
            try:
                import catclaws  # noqa: F401
            except ImportError:
                raise ConnectionError(
                    "\n" + "="*60 + "\n"
                    "  CAT-AGENT NOT INSTALLED\n"
                    "="*60 + "\n\n"
                    "The cat-claws package is required to use claude-agent as a provider.\n"
                    "Install: pip install cat-stack[agent]\n"
                    + "="*60
                )
            _require_agent_sign_in(detected_provider)
        elif detected_provider == "codex-agent":
            try:
                import catclaws  # noqa: F401
            except ImportError:
                raise ConnectionError(
                    "\n" + "="*60 + "\n"
                    "  CAT-AGENT NOT INSTALLED\n"
                    "="*60 + "\n\n"
                    "The cat-claws package is required to use codex-agent as a provider.\n"
                    'Install: pip install "cat-stack[codex-agent]"\n'
                    + "="*60
                )
            _require_agent_sign_in(detected_provider)
        else:
            # Validate API key exists for cloud providers
            if not api_key:
                raise ValueError(
                    f"API key required for provider '{detected_provider}' (model: {model})"
                )

        # Preflight probe: test the model with a minimal JSON call to catch
        # issues (model not found, structured output not supported) before
        # processing thousands of rows.
        if detected_provider not in ("ollama", "claude-code", "claude-agent", "codex-agent"):
            try:
                probe_client = UnifiedLLMClient(
                    provider=detected_provider,
                    api_key=api_key,
                    model=model,
                )
                probe_schema = {"type": "object", "properties": {"1": {"type": "string"}}, "required": ["1"], "additionalProperties": False}
                probe_reply, probe_error = probe_client.complete(
                    messages=[{"role": "user", "content": 'Reply with exactly: {"1":"0"}'}],
                    json_schema=probe_schema,
                    creativity=0,
                    max_retries=1,
                    initial_delay=1.0,
                )
                if probe_error:
                    if "not found" in str(probe_error).lower():
                        raise ValueError(
                            f"\n[CatLLM] Model '{model}' not found on {detected_provider}. "
                            f"Check the model name and try again."
                        )
                    # Non-fatal: log warning but continue (e.g., structured output fallback)
                    print(f"\n[CatLLM] Warning: preflight test for '{model}' returned: {probe_error}")
                    print(f"  Classification will continue, but this model may have issues.\n")
            except (ValueError, ConnectionError):
                raise  # Re-raise model-not-found errors
            except Exception:
                pass  # Network timeouts etc. — don't block on preflight

        # Per-model creativity override (None means use global)
        per_model_creativity = options.get("creativity", None) if options else None

        # Resolve two-step setting.  Precedence:
        #   1. per-model option override  (options["two_step_classify"])
        #   2. global parameter override   (two_step_classify=)
        #   3. auto-detect: True iff provider is Ollama
        per_model_two_step = options.get("two_step_classify", None) if options else None
        if per_model_two_step is not None:
            effective_two_step = bool(per_model_two_step)
        elif two_step_classify is not None:
            effective_two_step = bool(two_step_classify)
        else:
            effective_two_step = (detected_provider == "ollama")

        # Build sanitized column name
        base_name = sanitize_model_name(model)
        if is_ensemble:
            base_name += _format_creativity_suffix(per_model_creativity)

        configs.append({
            "model": model,
            "provider": detected_provider,
            "api_key": api_key,
            "use_two_step": effective_two_step,
            "sanitized_name": base_name,
            "creativity": per_model_creativity,
        })

    # Check for duplicate sanitized names
    sanitized_names = [c["sanitized_name"] for c in configs]
    if len(sanitized_names) != len(set(sanitized_names)):
        # Find duplicates and make unique by appending index
        seen = {}
        for cfg in configs:
            name = cfg["sanitized_name"]
            if name in seen:
                seen[name] += 1
                cfg["sanitized_name"] = f"{name}_{seen[name]}"
            else:
                seen[name] = 0

    return configs


def _normalize_json_keys(parsed: dict, expected_keys: set) -> dict:
    """Normalize JSON keys by extracting leading numeric prefix.

    Handles keys like "1. Category name" -> "1" (and true/false values -> "1"/"0"), which some HuggingFace
    models produce when using json_object mode (no strict schema enforcement).
    """
    from ._utils import _leading_category_number, _normalize_category_value

    normalized = {}
    for k, v in parsed.items():
        v = _normalize_category_value(v)  # true/false -> "1"/"0"
        stripped = str(k).strip()
        # Extract the leading category number (skipping punctuation like ".1")
        num_part = _leading_category_number(stripped)
        norm_key = num_part if num_part else stripped
        # Prefer exact match; only use normalized key if exact not already present
        if stripped in expected_keys:
            normalized[stripped] = v
        elif norm_key in expected_keys and norm_key not in normalized:
            normalized[norm_key] = v
    return normalized


def aggregate_results(
    model_results: dict,
    categories: list,
    consensus_threshold: Union[str, float],
    fail_strategy: str,
    formatter_state: dict = None,
) -> dict:
    """
    Aggregate results from multiple models using majority voting.

    Args:
        model_results: Dict mapping model name to (json_str, error)
        categories: List of category names
        consensus_threshold: Threshold for majority vote. Can be:
            - "majority": STRICT majority — more than half must vote
              positive. Ties (50/50 splits on even-model ensembles)
              resolve to "0". For a 2-model ensemble this effectively
              requires unanimous positive agreement; use 3+ models or
              pass `0.5` numerically for the old `>=` behavior.
            - "two-thirds": ~67% agreement (uses `>=` semantics)
            - "unanimous": 100% agreement (uses `>=` semantics; same effect)
            - float: Custom threshold between 0 and 1, evaluated with
              `>=` semantics (user-specified numbers preserve the literal
              interpretation).
        fail_strategy: How to handle failures ("partial" or "strict")

    Returns:
        Dict with per_model results, consensus, agreement scores, and metadata.
        `agreement[key]` is the fraction of models that match the consensus
        decision for that category — useful as a per-row confidence score
        for downstream gating (low agreement = the ensemble is split).
    """
    # Resolve string thresholds to numeric values
    threshold = _resolve_consensus_threshold(consensus_threshold)
    # The `"majority"` string alias means STRICT majority — more than
    # half — so a 50/50 tie (2-2 of 4, 3-3 of 6, etc.) resolves to "0",
    # not "1". The old `>= 0.5` rule arbitrarily defaulted ties toward
    # the positive label, biasing even-model ensembles toward
    # false-positive assignments. Numeric thresholds (e.g. 0.5
    # explicitly) keep `>=` semantics — the user picked a number and
    # gets the literal interpretation.
    _strict_majority = (
        isinstance(consensus_threshold, str)
        and consensus_threshold.lower().strip() == "majority"
    )
    successful = {}
    failed_models = []

    num_cats = len(categories)
    expected_keys = {str(i) for i in range(1, num_cats + 1)}

    for model_name, (json_str, error) in model_results.items():
        if error:
            failed_models.append(model_name)
        else:
            # Models may only return present categories (e.g. {"3": "1"}) —
            # missing keys default to 0 downstream. classification_codes()
            # rejects replies where a code would be dropped instead.
            from ._utils import classification_codes
            cleaned = classification_codes(json_str, num_cats)
            if cleaned is not None:
                successful[model_name] = cleaned
            else:
                failed_models.append(model_name)

    # Handle failure strategies
    if fail_strategy == "strict" and failed_models:
        return {
            "per_model": {},
            "consensus": {},
            "agreement": {},
            "failed_models": failed_models,
            "missing_keys": {},
            "error": f"Models failed (strict mode): {failed_models}",
        }

    if not successful:
        return {
            "per_model": {},
            "consensus": {},
            "agreement": {},
            "missing_keys": {},
            "failed_models": failed_models,
            "error": "All models failed",
        }

    # Calculate consensus via majority vote
    consensus = {}
    agreement_scores = {}
    num_successful = len(successful)
    # Track missing keys per model (keys in range but absent from response)
    missing_keys_count = {}

    for i in range(1, len(categories) + 1):
        key = str(i)
        votes = []
        for model_name, parsed in successful.items():
            if key not in parsed:
                missing_keys_count[model_name] = missing_keys_count.get(model_name, 0) + 1
            vote = parsed.get(key, "0")
            # Handle both string and int values
            try:
                votes.append(int(vote))
            except (ValueError, TypeError):
                votes.append(0)

        positive_rate = sum(votes) / num_successful if num_successful > 0 else 0
        if _strict_majority:
            consensus_val = "1" if positive_rate > threshold else "0"
        else:
            consensus_val = "1" if positive_rate >= threshold else "0"
        consensus[key] = consensus_val
        # Agreement = fraction of models that match the consensus decision
        consensus_int = int(consensus_val)
        matching = sum(1 for v in votes if v == consensus_int)
        agreement_scores[key] = round(matching / num_successful, 3) if num_successful > 0 else 0

    return {
        "per_model": successful,
        "consensus": consensus,
        "agreement": agreement_scores,
        "failed_models": failed_models,
        "missing_keys": missing_keys_count,
        "error": None,
    }


# =============================================================================
# Shared Utility Functions
# =============================================================================

def normalize_model_input(
    model: str = None,
    api_key: str = None,
    provider: str = "auto",
    models: list = None,
) -> list:
    """
    Normalize model input to a list of tuples.

    Supports three input formats:
    - Single model: model="gpt-4o", api_key="sk-...", provider="auto"
    - Single tuple: models=("gpt-4o", "openai", "sk-...")
    - List of tuples: models=[("gpt-4o", "openai", "sk-..."), ...]

    Args:
        model: Single model name
        api_key: API key for single model
        provider: Provider for single model (default "auto")
        models: List of tuples or single tuple

    Returns:
        List of tuples: [(model, provider, api_key), ...]

    Raises:
        ValueError: If no model specified
    """
    if models is None and model is not None:
        # Single model mode: model="gpt-4o", api_key="sk-...", provider="auto"
        return [(model, provider, api_key)]
    elif models is not None:
        # Check if it's a single tuple (not a list of tuples)
        if isinstance(models, tuple) and len(models) in (3, 4) and isinstance(models[0], str):
            return [models]
        return models

    raise ValueError(
        "No model specified. Use either:\n"
        "  - Single model: model='gpt-4o', api_key='sk-...'\n"
        "  - Multiple models: models=[('gpt-4o', 'openai', 'sk-...'), ...]"
    )


def gather_stepback_insights(
    model_configs: list,
    stepback_prompt: str,
    creativity: float = None,
) -> dict:
    """
    Gather step-back insights from each model.

    Step-back prompting first asks about underlying factors before the main task.

    Args:
        model_configs: List of model configuration dicts
        stepback_prompt: The fully-formed question/prompt sent to each model
            to elicit stepback insights. Callers build this string for their
            use case (e.g., classify templates around the survey question;
            summarize templates around the summarization goal).
        creativity: Temperature setting

    Returns:
        Dict mapping model name to (stepback_prompt, insight) tuples
    """
    if not stepback_prompt:
        raise TypeError(
            "stepback_prompt is required when using step_back_prompt. "
            "Pass the prepared stepback question/prompt to send to the models."
        )

    print("Getting step-back insights for each model...")
    stepback_insights = {}

    for cfg in model_configs:
        if cfg["provider"] != "ollama":
            effective_creativity = cfg.get("creativity") if cfg.get("creativity") is not None else creativity
            insight, added = _get_stepback_insight(
                cfg["provider"],
                stepback_prompt,
                cfg["api_key"],
                cfg["model"],
                effective_creativity
            )
            if added:
                stepback_insights[cfg["model"]] = (stepback_prompt, insight)

    return stepback_insights


def prepare_json_schemas(
    model_configs: list,
    categories: list,
    use_json_schema: bool = True,
) -> dict:
    """
    Prepare JSON schemas for each model based on provider requirements.

    Args:
        model_configs: List of model configuration dicts
        categories: List of category names
        use_json_schema: Whether to use strict JSON schema

    Returns:
        Dict mapping model name to JSON schema (or None)
    """
    json_schemas = {}

    for cfg in model_configs:
        if use_json_schema:
            # Google doesn't support additionalProperties
            include_additional = (cfg["provider"] != "google")
            json_schemas[cfg["model"]] = build_json_schema(categories, include_additional)
        else:
            json_schemas[cfg["model"]] = None

    return json_schemas


# =============================================================================
# Chain of Verification (CoVe) Functions
# =============================================================================

def build_cove_prompts(original_task: str, response_text: str) -> tuple:
    """
    Build Chain of Verification prompts for the 4-step verification process.

    Args:
        original_task: The original classification prompt/task
        response_text: The text response being classified

    Returns:
        Tuple of (step2_prompt, step3_prompt, step4_prompt)
    """
    step2_prompt = """You provided this initial categorization:
<<INITIAL_REPLY>>

Original task: {original_task}

Generate a focused list of 3-5 verification questions to fact-check your categorization. Each question should:
- Be concise and specific (one sentence)
- Address a distinct aspect of the categorization
- Be answerable independently

Focus on verifying:
- Whether each category assignment is accurate
- Whether the categories match the criteria in the original task
- Whether there are any logical inconsistencies

Provide only the verification questions as a numbered list.""".format(original_task=original_task)

    step3_prompt = """Answer the following verification question based on the text response provided.

Text response: {response_text}

Verification question: <<QUESTION>>

Provide a brief, direct answer (1-2 sentences maximum).

Answer:""".format(response_text=response_text)

    step4_prompt = """Original task: {original_task}
Initial categorization:
<<INITIAL_REPLY>>
Verification questions and answers:
<<VERIFICATION_QA>>
If no categories are present, assign "0" to all categories.
Provide the final corrected categorization in the same JSON format:""".format(original_task=original_task)

    return step2_prompt, step3_prompt, step4_prompt


def _remove_numbering(line: str) -> str:
    """
    Remove numbering/bullets from a line for CoVe question parsing.

    Handles formats like:
    - "1. Question"
    - "1) Question"
    - "- Question"
    - "• Question"
    """
    line = line.strip()
    if line.startswith('- '):
        return line[2:].strip()
    if line.startswith('• '):
        return line[2:].strip()
    if line and line[0].isdigit():
        i = 0
        while i < len(line) and line[i].isdigit():
            i += 1
        if i < len(line) and line[i] in '.)':
            return line[i+1:].strip()
    return line


def run_chain_of_verification(
    client,
    initial_reply: str,
    step2_prompt: str,
    step3_prompt: str,
    step4_prompt: str,
    json_schema: dict,
    creativity: float = None,
    max_retries: int = 5,
) -> str:
    """
    Run the Chain of Verification process.

    This is a 4-step process:
    1. Initial classification (already done, passed as initial_reply)
    2. Generate verification questions
    3. Answer each verification question
    4. Final corrected classification

    Args:
        client: UnifiedLLMClient instance
        initial_reply: The initial JSON classification result
        step2_prompt: Prompt template for generating questions
        step3_prompt: Prompt template for answering questions
        step4_prompt: Prompt template for final classification
        json_schema: JSON schema for the final classification
        creativity: Temperature setting
        max_retries: Maximum retry attempts for each API call

    Returns:
        Final corrected JSON classification string
    """
    # Step 2: Generate verification questions (text response, not JSON)
    step2_filled = step2_prompt.replace("<<INITIAL_REPLY>>", initial_reply)
    questions_reply, err = client.complete(
        messages=[{"role": "user", "content": step2_filled}],
        creativity=creativity,
        force_json=False,  # Text response
        max_retries=max_retries,
    )
    if err:
        return initial_reply  # Fall back to initial reply on error

    # Parse questions
    questions = [
        _remove_numbering(line)
        for line in questions_reply.strip().split('\n')
        if line.strip()
    ]

    # Step 3: Answer each verification question (text responses)
    qa_pairs = []
    for question in questions[:5]:  # Limit to 5 questions
        step3_filled = step3_prompt.replace("<<QUESTION>>", question)
        answer_reply, err = client.complete(
            messages=[{"role": "user", "content": step3_filled}],
            creativity=creativity,
            force_json=False,  # Text response
            max_retries=max_retries,
        )
        if not err:
            qa_pairs.append(f"Q: {question}\nA: {answer_reply.strip()}")

    verification_qa = "\n\n".join(qa_pairs)

    # Step 4: Final corrected categorization (JSON response)
    step4_filled = step4_prompt.replace(
        "<<INITIAL_REPLY>>", initial_reply
    ).replace(
        "<<VERIFICATION_QA>>", verification_qa
    )
    final_reply, err = client.complete(
        messages=[{"role": "user", "content": step4_filled}],
        json_schema=json_schema,
        creativity=creativity,
        max_retries=max_retries,
    )

    if err:
        return initial_reply

    # Extract and validate JSON from the response (critical for providers
    # like HuggingFace that use json_object mode instead of strict json_schema)
    extracted = extract_json(final_reply)
    try:
        parsed = json.loads(extracted)
        # Verify it has at least one valid key
        if parsed and any(v in ("0", "1") for v in parsed.values()):
            return extracted
    except (json.JSONDecodeError, AttributeError):
        pass

    # Fall back to initial reply if extraction/validation fails
    return initial_reply


# =============================================================================
# Text-Specific Functions (swap these for image classification)
# =============================================================================

# Prompt wording for text classification. "current" is cat-stack's
# domain-neutral template ("Context: ..." / "text response"). "catllm_0.0.97"
# is the survey template of cat-llm 0.0.97, the version behind the JSSAM
# survey-coding results, with that version's JSON line; it drops 0.0.97's
# stray indentation (an artifact of backslash line continuations) and keeps
# cat-stack's line breaks. cat-survey uses "catllm_0.0.97" by default.
PROMPT_STYLES = ("current", "catllm_0.0.97")
_LEGACY_JSON_LINE = (
    "Provide your work in JSON format where the number belonging to each "
    "category is the key and a 1 if the category is present and a 0 if it is "
    "not present as key values."
)
_LEGACY_COT_JSON_LINE = (
    "Provide your reasoning for each category, then provide your final answer "
    "in JSON format where the number belonging to each category is the key and "
    "a 1 if the category is present and a 0 if it is not present as key values."
)


def collect_examples(example1=None, example2=None, example3=None, example4=None,
                     example5=None, example6=None, examples=None) -> list:
    """Few-shot examples in prompt order: example1..example6 (those given),
    then each item of `examples`. `examples` has no cap; a single string is
    treated as one example."""
    out = [ex for ex in (example1, example2, example3, example4, example5, example6)
           if ex is not None]
    if examples is not None:
        if isinstance(examples, str):
            examples = [examples]
        out.extend(ex for ex in examples if ex is not None)
    return out


def format_examples_text(examples: list) -> str:
    """'Example 1: ...' lines, the format example1..example6 always had."""
    return "\n".join(f"Example {i}: {ex}" for i, ex in enumerate(examples, 1))


def check_prompt_style(prompt_style: str) -> str:
    """Return prompt_style if known, else raise ValueError."""
    if prompt_style not in PROMPT_STYLES:
        raise ValueError(
            f"prompt_style must be one of {PROMPT_STYLES}, got {prompt_style!r}"
        )
    return prompt_style


def build_context_line(survey_question: str, prompt_style: str = "current") -> str:
    """The line that opens the classification prompt.

    "current":       'Context: {survey_question}.'
    "catllm_0.0.97": 'A respondent was asked: {survey_question}.'
    Empty when survey_question is empty.
    """
    if not survey_question:
        return ""
    if check_prompt_style(prompt_style) == "catllm_0.0.97":
        return f"A respondent was asked: {survey_question}."
    return f"Context: {survey_question}."


def build_text_classification_prompt(
    response_text: str,
    categories_str: str,
    survey_question_context: str = "",
    examples_text: str = "",
    chain_of_thought: bool = False,
    context_prompt: bool = False,
    step_back_prompt: bool = False,
    stepback_insights: dict = None,
    model_name: str = None,
    multi_label: bool = True,
    system_prompt: str = "",
    prompt_style: str = "current",
) -> list:
    """
    Build the classification prompt for a text response.

    This is the text-specific prompt builder. For image classification,
    a different function would be used.

    Args:
        response_text: The text to classify
        categories_str: Formatted string of categories (numbered list)
        survey_question_context: Context about the survey question
        examples_text: Few-shot examples text
        chain_of_thought: Whether to use step-by-step reasoning
        context_prompt: Whether to add expert context prefix
        step_back_prompt: Whether step-back prompting is enabled
        stepback_insights: Dict of step-back insights per model
        model_name: Current model name (for step-back lookup)
        system_prompt: Custom system-level instruction to prepend (e.g. from
            prompt_tune()). Takes precedence over context_prompt when provided.
        prompt_style: "current" or "catllm_0.0.97" (see PROMPT_STYLES). The
            legacy style says "survey response" and uses 0.0.97's JSON line;
            survey_question_context should come from build_context_line()
            with the same style.

    Returns:
        List of message dicts for the LLM
    """
    legacy = check_prompt_style(prompt_style) == "catllm_0.0.97"
    response_noun = "survey response" if legacy else "text response"
    if multi_label:
        categorize_instruction = 'into the following categories that apply'
        json_instruction = 'Provide your answer in JSON format where the category number is the key and "1" if present, "0" if not.'
        cot_step3 = 'assign 1 to matching categories and 0 to non-matching categories'
    else:
        categorize_instruction = 'into the single most appropriate category'
        json_instruction = 'Provide your answer in JSON format where the category number is the key. Assign "1" to the single best matching category and "0" to all others.'
        cot_step3 = 'assign 1 to the single best matching category and 0 to all others'
    if legacy and multi_label:
        json_instruction = _LEGACY_COT_JSON_LINE if chain_of_thought else _LEGACY_JSON_LINE

    if chain_of_thought:
        user_prompt = f"""{survey_question_context}

Categorize this {response_noun} "{response_text}" {categorize_instruction}:
{categories_str}

Let's think step by step:
1. First, identify the main themes mentioned in the response
2. Then, match each theme to the relevant categories
3. Finally, {cot_step3}

{examples_text}

{json_instruction}"""
    else:
        user_prompt = f"""{survey_question_context}
Categorize this {response_noun} "{response_text}" {categorize_instruction}:
{categories_str}
{examples_text}
{json_instruction}"""

    # Add system-level instruction: custom system_prompt takes precedence
    if system_prompt:
        user_prompt = system_prompt.rstrip() + "\n\n" + user_prompt
    elif context_prompt:
        label_type = "multi-label" if multi_label else "single-label"
        context = f"""You are an expert researcher in text data categorization.
Apply {label_type} classification and base decisions on explicit and implicit meanings.
When uncertain, prioritize precision over recall.

"""
        user_prompt = context + user_prompt

    # Build messages list
    messages = []

    # Add step-back insight if available for this model
    if step_back_prompt and stepback_insights and model_name in stepback_insights:
        sb_question, sb_insight = stepback_insights[model_name]
        messages.append({"role": "user", "content": sb_question})
        messages.append({"role": "assistant", "content": sb_insight})

    messages.append({"role": "user", "content": user_prompt})

    return messages


# =============================================================================
# Summarization Functions
# =============================================================================

def build_summary_json_schema(include_additional_properties: bool = True) -> dict:
    """
    Build JSON schema for summary output.

    Args:
        include_additional_properties: Whether to include additionalProperties: false.
            Should be False for Google (not supported).

    Returns:
        JSON schema dict for structured summary output
    """
    schema = {
        "type": "object",
        "properties": {
            "summary": {
                "type": "string",
                "description": "A concise summary of the input text"
            }
        },
        "required": ["summary"],
    }
    if include_additional_properties:
        schema["additionalProperties"] = False
    return schema


def build_text_summarization_prompt(
    response_text: str,
    input_description: str = "",
    summary_instructions: str = "",
    max_length: int = None,
    focus: str = None,
    chain_of_thought: bool = False,
    context_prompt: bool = False,
    step_back_prompt: bool = False,
    stepback_insights: dict = None,
    model_name: str = None,
) -> list:
    """
    Build the summarization prompt for a text input.

    Args:
        response_text: The text to summarize
        input_description: Description of what the text contains
        summary_instructions: Specific instructions (e.g., "bullet points", "one sentence")
        max_length: Maximum summary length in words
        focus: What to focus on (e.g., "main arguments", "emotional content")
        chain_of_thought: Whether to use step-by-step reasoning
        context_prompt: Whether to add expert context prefix
        step_back_prompt: Whether step-back prompting is enabled
        stepback_insights: Dict of step-back insights per model
        model_name: Current model name (for step-back lookup)

    Returns:
        List of message dicts for the LLM
    """
    # Build focus instruction if provided
    focus_instruction = ""
    if focus:
        focus_instruction = f", focusing on {focus}"

    # Build description context if provided
    description_context = ""
    if input_description:
        description_context = f"The following text is: {input_description}\n\n"

    # Build length instruction if provided
    length_instruction = ""
    if max_length:
        length_instruction = f"\n\nKeep the summary under {max_length} words."

    # Build custom instructions if provided
    custom_instructions = ""
    if summary_instructions:
        custom_instructions = f"\n\nAdditional instructions: {summary_instructions}"

    if chain_of_thought:
        user_prompt = f"""{description_context}Summarize the following text{focus_instruction}:

"{response_text}"

Let's think step by step:
1. First, identify the main topic or theme
2. Then, extract the key points
3. Finally, synthesize into a concise summary{length_instruction}{custom_instructions}

Provide your answer in JSON format: {{"summary": "your summary here"}}"""
    else:
        user_prompt = f"""{description_context}Summarize the following text{focus_instruction}:

"{response_text}"{length_instruction}{custom_instructions}

Provide your answer in JSON format: {{"summary": "your summary here"}}"""

    # Add context prompt prefix if enabled
    if context_prompt:
        context = """You are an expert at synthesizing key insights from text.
Focus on accuracy, clarity, and identifying the most important themes.
Provide concise summaries that capture essential information.

"""
        user_prompt = context + user_prompt

    # Build messages list
    messages = []

    # Add step-back insight if available for this model
    if step_back_prompt and stepback_insights and model_name in stepback_insights:
        sb_question, sb_insight = stepback_insights[model_name]
        messages.append({"role": "user", "content": sb_question})
        messages.append({"role": "assistant", "content": sb_insight})

    messages.append({"role": "user", "content": user_prompt})

    return messages


def _extract_json_for_summary(reply: str) -> str:
    """Extract JSON from model reply without destroying freeform text content.

    Unlike extract_json() (designed for classification 0/1 values), this
    preserves spaces, brackets, and newlines inside string values.
    """
    if reply is None:
        return '{"summary": ""}'

    # Strip thinking tags if present (Qwen3, DeepSeek, etc.)
    import re as _re
    reply = _re.sub(r'<think>.*?</think>', '', reply, flags=_re.DOTALL).strip()

    # Find first balanced-brace JSON object (string-aware, stdlib only)
    try:
        extracted = _extract_balanced_json(reply)
        if extracted is not None:
            return extracted
    except Exception:
        pass

    # Fallback: try simple JSON parse
    try:
        import json
        json.loads(reply)
        return reply
    except Exception:
        pass

    return '{"summary": ""}'


_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$", re.IGNORECASE)
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
# `"summary": "` ... last `"` ... then only closing braces / a fence
_LENIENT_SUMMARY_RE = re.compile(r'"summary"\s*:\s*"(.*)"\s*\}*\s*(?:```)?\s*$', re.DOTALL)


def _parse_summary_reply(reply) -> tuple:
    """Read a summary out of a model reply as tolerantly as is safe.

    Returns ``(json_str, error)``: ``json_str`` is a ``{"summary": ...}``
    object and ``error`` is None, or ``error`` explains why no summary could
    be read (so the row is retried and the reason reaches `error_message`,
    instead of the row failing silently as it used to).

    Tried in order:
      1. strict: the first JSON object in the reply (code fences and
         <think> blocks are fine);
      2. lenient: a `"summary": "..."` object that is not valid JSON, most
         often unescaped double quotes or raw newlines inside the text
         (common with quoted category labels or non-English text);
      3. prose: a reply with no JSON object at all is taken as the summary
         itself (the model answered in plain text).
    """
    if reply is None or not str(reply).strip():
        return '{"summary": ""}', "the model returned an empty reply"
    text = _THINK_RE.sub("", str(reply)).strip()

    json_str = _extract_json_for_summary(text)
    ok, _ = extract_summary_from_json(json_str)
    if ok:
        return json_str, None

    m = _LENIENT_SUMMARY_RE.search(text)
    if m:
        value = m.group(1).replace('\\"', '"').replace("\\n", "\n").strip()
        if value:
            return json.dumps({"summary": value}, ensure_ascii=False), None

    if "{" not in text:
        prose = _FENCE_RE.sub("", text).strip()
        if prose:
            return json.dumps({"summary": prose}, ensure_ascii=False), None

    snippet = " ".join(text.split())[:200]
    return '{"summary": ""}', f"could not read a summary from the model's reply: {snippet!r}"


def extract_summary_from_json(json_str: str) -> tuple:
    """
    Extract summary from JSON response.

    Args:
        json_str: JSON string containing {"summary": "..."}

    Returns:
        Tuple of (is_valid, summary_text or None)
    """
    try:
        data = json.loads(json_str)
        if isinstance(data, dict) and "summary" in data:
            summary = data["summary"]
            if isinstance(summary, str) and summary.strip():
                return True, summary.strip()
            elif isinstance(summary, list):
                # Model returned summary as a list of strings (e.g., bullet points)
                joined = "\n".join(str(s) for s in summary if s)
                if joined.strip():
                    return True, joined.strip()
        return False, None
    except (json.JSONDecodeError, TypeError):
        return False, None


def build_pdf_summarization_prompt(
    page_data: dict,
    input_description: str = "",
    summary_instructions: str = "",
    max_length: int = None,
    focus: str = None,
    provider: str = "openai",
    pdf_mode: str = "image",
    chain_of_thought: bool = False,
    context_prompt: bool = False,
    step_back_prompt: bool = False,
    stepback_insights: dict = None,
    model_name: str = None,
) -> list:
    """
    Build the summarization prompt for a PDF page.

    This is the PDF-specific prompt builder, parallel to build_pdf_classification_prompt()
    but for summarization instead of classification.

    Args:
        page_data: Dict containing:
            - pdf_path: Path to source PDF
            - page_index: Page number (0-indexed)
            - page_label: Label like "document_p1"
            - image_bytes: PNG bytes (for image mode)
            - pdf_bytes: PDF bytes (for native PDF providers)
            - text: Extracted text (for text mode)
        input_description: Description of what the PDF documents contain
        summary_instructions: Specific instructions (e.g., "bullet points")
        max_length: Maximum summary length in words
        focus: What to focus on in the summary
        provider: Provider name for format-specific handling
        pdf_mode: "image", "text", or "both"
        chain_of_thought: Whether to use step-by-step reasoning
        context_prompt: Whether to add expert context prefix
        step_back_prompt: Whether step-back prompting is enabled
        stepback_insights: Dict of step-back insights per model
        model_name: Current model name (for step-back lookup)

    Returns:
        List of message content parts for the LLM (format varies by provider)
    """
    # Build focus instruction if provided
    focus_instruction = ""
    if focus:
        focus_instruction = f", focusing on {focus}"

    # Build examine instruction based on mode
    if pdf_mode == "text":
        examine_instruction = "Examine the following text extracted from a PDF page"
    elif pdf_mode == "both":
        examine_instruction = "Examine the attached PDF page AND the extracted text below"
    else:  # image mode
        examine_instruction = "Examine the attached PDF page"

    # Build length instruction if provided
    length_instruction = ""
    if max_length:
        length_instruction = f"\n\nKeep the summary under {max_length} words."

    # Build custom instructions if provided
    custom_instructions = ""
    if summary_instructions:
        custom_instructions = f"\n\nAdditional instructions: {summary_instructions}"

    if chain_of_thought:
        base_text = f"""You are a document summarization assistant.
Task: {examine_instruction} and provide a concise summary{focus_instruction}.

{f'Document context: {input_description}' if input_description else ''}

Let's analyze step by step:
1. First, identify the main topic or theme of this page
2. Then, extract the key points and important information
3. Finally, synthesize into a concise summary{length_instruction}{custom_instructions}

Provide your answer in JSON format: {{"summary": "your summary here"}}"""
    else:
        base_text = f"""You are a document summarization assistant.
Task: {examine_instruction} and provide a concise summary{focus_instruction}.

{f'Document context: {input_description}' if input_description else ''}{length_instruction}{custom_instructions}

Provide your answer in JSON format: {{"summary": "your summary here"}}"""

    # Add extracted text for text and both modes
    if page_data.get("text") and pdf_mode in ("text", "both"):
        base_text += f"\n\n--- EXTRACTED TEXT FROM PAGE ---\n{page_data['text']}\n--- END OF EXTRACTED TEXT ---"

    # Add context prompt prefix if enabled
    if context_prompt:
        context = """You are an expert at synthesizing key insights from documents.
Focus on accuracy, clarity, and identifying the most important themes.
Provide concise summaries that capture essential information.

"""
        base_text = context + base_text

    # Build messages based on provider and mode
    messages = []

    # Add step-back insight if available
    if step_back_prompt and stepback_insights and model_name in stepback_insights:
        sb_question, sb_insight = stepback_insights[model_name]
        messages.append({"role": "user", "content": sb_question})
        messages.append({"role": "assistant", "content": sb_insight})

    # TEXT-ONLY MODE: No image/PDF attachment
    if pdf_mode == "text":
        messages.append({"role": "user", "content": base_text})
        return messages

    # IMAGE/BOTH MODE: Include visual content
    # Format depends on provider

    if provider in _NATIVE_PDF_PROVIDERS and page_data.get("pdf_bytes"):
        # Anthropic or Google with native PDF
        encoded_pdf = _encode_bytes_to_base64(page_data["pdf_bytes"])

        if provider == "anthropic":
            content = [
                {"type": "text", "text": base_text},
                {
                    "type": "document",
                    "source": {
                        "type": "base64",
                        "media_type": "application/pdf",
                        "data": encoded_pdf
                    }
                }
            ]
            messages.append({"role": "user", "content": content})

        elif provider == "google":
            # Google uses a special format
            content = [
                {"type": "text", "text": base_text},
                {
                    "type": "inline_data",
                    "mime_type": "application/pdf",
                    "data": encoded_pdf
                }
            ]
            messages.append({"role": "user", "content": content})

    elif page_data.get("image_bytes"):
        # Providers requiring image conversion (OpenAI, Mistral, xAI, etc.)
        encoded_image = _encode_bytes_to_base64(page_data["image_bytes"])
        encoded_image_url = f"data:image/png;base64,{encoded_image}"

        content = [
            {"type": "text", "text": base_text},
            {"type": "image_url", "image_url": {"url": encoded_image_url, "detail": "high"}}
        ]
        messages.append({"role": "user", "content": content})

    else:
        # Fallback to text-only if no visual data available
        messages.append({"role": "user", "content": base_text})

    return messages


# =============================================================================
# PDF-Specific Functions
# =============================================================================

# Provider-specific PDF support info
_NATIVE_PDF_PROVIDERS = {"anthropic", "google"}  # Send native PDF bytes
_IMAGE_PROVIDERS = {"openai", "mistral", "xai", "perplexity", "huggingface"}  # Convert to image
_TEXT_ONLY_PROVIDERS = {"ollama"}  # Text extraction only


def build_pdf_classification_prompt(
    page_data: dict,
    categories_str: str,
    input_description: str = "",
    provider: str = "openai",
    pdf_mode: str = "image",
    chain_of_thought: bool = False,
    context_prompt: bool = False,
    step_back_prompt: bool = False,
    stepback_insights: dict = None,
    model_name: str = None,
    example_json: str = None,
    multi_label: bool = True,
) -> list:
    """
    Build the classification prompt for a PDF page.

    This is the PDF-specific prompt builder, parallel to build_text_classification_prompt().

    Args:
        page_data: Dict containing:
            - pdf_path: Path to source PDF
            - page_index: Page number (0-indexed)
            - page_label: Label like "document_p1"
            - image_bytes: PNG bytes (for image mode)
            - pdf_bytes: PDF bytes (for native PDF providers)
            - text: Extracted text (for text mode)
        categories_str: Formatted string of categories (numbered list)
        input_description: Description of what the PDF documents contain
        provider: Provider name for format-specific handling
        pdf_mode: "image", "text", or "both"
        chain_of_thought: Whether to use step-by-step reasoning
        context_prompt: Whether to add expert context prefix
        step_back_prompt: Whether step-back prompting is enabled
        stepback_insights: Dict of step-back insights per model
        model_name: Current model name (for step-back lookup)
        example_json: Example JSON output format

    Returns:
        List of message content parts for the LLM (format varies by provider)
    """
    # Build the base text prompt
    if pdf_mode == "text":
        examine_instruction = "Examine the following text extracted from a PDF page"
    elif pdf_mode == "both":
        examine_instruction = "Examine the attached PDF page AND the extracted text below"
    else:  # image mode
        examine_instruction = "Examine the attached PDF page"

    if multi_label:
        task_instruction = f'{examine_instruction} and decide, **for each category below**, whether it is PRESENT (1) or NOT PRESENT (0).'
        cot_step3 = 'assign 1 to matching categories and 0 to non-matching categories'
    else:
        task_instruction = f'{examine_instruction} and decide which **single category** below best describes this document page. Assign PRESENT (1) to only the best match and NOT PRESENT (0) to all others.'
        cot_step3 = 'assign 1 to the single best matching category and 0 to all others'

    if chain_of_thought:
        base_text = f"""You are a document-tagging assistant.
Task: {task_instruction}

{f'Document page is expected to contain: {input_description}' if input_description else ''}

Categories:
{categories_str}

Let's analyze step by step:
1. First, identify the key content elements in the document page
2. Then, match each element to the relevant categories
3. Finally, {cot_step3}

Output format: Respond with **only** a JSON object whose keys are the quoted category numbers ('1', '2', ...) and whose values are 1 or 0. No additional keys, comments, or text.

{f'Example JSON format: {example_json}' if example_json else ''}"""
    else:
        base_text = f"""You are a document-tagging assistant.
Task: {task_instruction}

{f'Document page is expected to contain: {input_description}' if input_description else ''}

Categories:
{categories_str}

Output format: Respond with **only** a JSON object whose keys are the quoted category numbers ('1', '2', ...) and whose values are 1 or 0. No additional keys, comments, or text.

{f'Example JSON format: {example_json}' if example_json else ''}"""

    # Add extracted text for text and both modes
    if page_data.get("text") and pdf_mode in ("text", "both"):
        base_text += f"\n\n--- EXTRACTED TEXT FROM PAGE ---\n{page_data['text']}\n--- END OF EXTRACTED TEXT ---"

    # Add context prompt prefix if enabled
    if context_prompt:
        label_type = "multi-label" if multi_label else "single-label"
        context = f"""You are an expert document analyst specializing in page categorization.
Apply {label_type} classification based on explicit and implicit content cues.
When uncertain, prioritize precision over recall.

"""
        base_text = context + base_text

    # Build messages based on provider and mode
    messages = []

    # Add step-back insight if available
    if step_back_prompt and stepback_insights and model_name in stepback_insights:
        sb_question, sb_insight = stepback_insights[model_name]
        messages.append({"role": "user", "content": sb_question})
        messages.append({"role": "assistant", "content": sb_insight})

    # TEXT-ONLY MODE: No image/PDF attachment
    if pdf_mode == "text":
        messages.append({"role": "user", "content": base_text})
        return messages

    # IMAGE/BOTH MODE: Include visual content
    # Format depends on provider

    if provider in _NATIVE_PDF_PROVIDERS and page_data.get("pdf_bytes"):
        # Anthropic or Google with native PDF
        encoded_pdf = _encode_bytes_to_base64(page_data["pdf_bytes"])

        if provider == "anthropic":
            content = [
                {"type": "text", "text": base_text},
                {
                    "type": "document",
                    "source": {
                        "type": "base64",
                        "media_type": "application/pdf",
                        "data": encoded_pdf
                    }
                }
            ]
            messages.append({"role": "user", "content": content})

        elif provider == "google":
            # Google uses a special format - return dict for google-specific handling
            content = [
                {"type": "text", "text": base_text},
                {
                    "type": "inline_data",
                    "mime_type": "application/pdf",
                    "data": encoded_pdf
                }
            ]
            messages.append({"role": "user", "content": content})

    elif page_data.get("image_bytes"):
        # Providers requiring image conversion (OpenAI, Mistral, xAI, etc.)
        encoded_image = _encode_bytes_to_base64(page_data["image_bytes"])
        encoded_image_url = f"data:image/png;base64,{encoded_image}"

        content = [
            {"type": "text", "text": base_text},
            {"type": "image_url", "image_url": {"url": encoded_image_url, "detail": "high"}}
        ]
        messages.append({"role": "user", "content": content})

    else:
        # Fallback to text-only if no visual data available
        messages.append({"role": "user", "content": base_text})

    return messages


def _prepare_page_data(
    pdf_path: str,
    page_index: int,
    page_label: str,
    pdf_mode: str,
    provider: str,
    pdf_dpi: int = 150,
) -> dict:
    """
    Prepare page data for classification based on mode and provider.

    Args:
        pdf_path: Path to the PDF file
        page_index: Page number (0-indexed)
        page_label: Label for the page (e.g., "document_p1")
        pdf_mode: "image", "text", or "both"
        provider: Provider name for determining format
        pdf_dpi: DPI for image extraction

    Returns:
        Dict with page data ready for classification
    """
    page_data = {
        "pdf_path": pdf_path,
        "page_index": page_index,
        "page_label": page_label,
        "text": None,
        "image_bytes": None,
        "pdf_bytes": None,
        "error": None,
    }

    # Extract text if needed
    if pdf_mode in ("text", "both"):
        text, is_valid, error = _extract_page_text(pdf_path, page_index)
        if is_valid:
            page_data["text"] = text
        elif pdf_mode == "text":
            # Text mode requires text
            page_data["error"] = f"Failed to extract text: {error}"
            return page_data

    # Extract visual content if needed
    if pdf_mode in ("image", "both"):
        if provider in _NATIVE_PDF_PROVIDERS:
            # Extract as PDF bytes for native PDF providers
            pdf_bytes, is_valid = _extract_page_as_pdf_bytes(pdf_path, page_index)
            if is_valid:
                page_data["pdf_bytes"] = pdf_bytes
            else:
                # Fallback to image
                image_bytes, is_valid = _extract_page_as_image_bytes(pdf_path, page_index, dpi=pdf_dpi)
                if is_valid:
                    page_data["image_bytes"] = image_bytes
                else:
                    page_data["error"] = "Failed to extract page as PDF or image"
        else:
            # Extract as image for other providers
            image_bytes, is_valid = _extract_page_as_image_bytes(pdf_path, page_index, dpi=pdf_dpi)
            if is_valid:
                page_data["image_bytes"] = image_bytes
            else:
                page_data["error"] = "Failed to extract page as image"

    return page_data


# =============================================================================
# Image-Specific Functions
# =============================================================================

def build_image_summarization_prompt(
    image_data: dict,
    input_description: str = "",
    summary_instructions: str = "",
    max_length: int = None,
    focus: str = None,
    provider: str = "openai",
    chain_of_thought: bool = False,
    context_prompt: bool = False,
    step_back_prompt: bool = False,
    stepback_insights: dict = None,
    model_name: str = None,
) -> list:
    """
    Build the summarization prompt for an image.

    Parallel to build_pdf_summarization_prompt() but for standalone images.

    Args:
        image_data: Dict from _prepare_image_data() containing:
            - encoded_image: Base64 encoded image
            - extension: Image file extension (without dot)
        input_description: Description of what the images contain
        summary_instructions: Specific instructions (e.g., format/tone)
        max_length: Maximum summary length in words
        focus: What to focus on in the summary
        provider: Provider name for format-specific handling
        chain_of_thought: Whether to use step-by-step reasoning
        context_prompt: Whether to add expert context prefix
        step_back_prompt: Whether step-back prompting is enabled
        stepback_insights: Dict of step-back insights per model
        model_name: Current model name (for step-back lookup)

    Returns:
        List of message dicts for the LLM (format varies by provider)
    """
    focus_instruction = f", focusing on {focus}" if focus else ""
    length_instruction = f"\n\nKeep the summary under {max_length} words." if max_length else ""
    custom_instructions = f"\n\nAdditional instructions: {summary_instructions}" if summary_instructions else ""

    if chain_of_thought:
        base_text = f"""You are an image summarization assistant.
Task: Examine the attached image and provide a concise summary{focus_instruction}.

{f'Image context: {input_description}' if input_description else ''}

Let's analyze step by step:
1. First, identify the main subject and visual elements in the image
2. Then, extract the key information, text, or message conveyed
3. Finally, synthesize into a concise summary{length_instruction}{custom_instructions}

Provide your answer in JSON format: {{"summary": "your summary here"}}"""
    else:
        base_text = f"""You are an image summarization assistant.
Task: Examine the attached image and provide a concise summary{focus_instruction}.

{f'Image context: {input_description}' if input_description else ''}{length_instruction}{custom_instructions}

Provide your answer in JSON format: {{"summary": "your summary here"}}"""

    if context_prompt:
        context = """You are an expert at analyzing and describing visual content.
Focus on accuracy, key details, and any text visible in the image.

"""
        base_text = context + base_text

    messages = []

    if step_back_prompt and stepback_insights and model_name in stepback_insights:
        sb_question, sb_insight = stepback_insights[model_name]
        messages.append({"role": "user", "content": sb_question})
        messages.append({"role": "assistant", "content": sb_insight})

    encoded = image_data.get("encoded_image", "")
    ext = image_data.get("extension", "png")

    if provider == "anthropic":
        content = [
            {"type": "text", "text": base_text},
            {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": f"image/{ext}",
                    "data": encoded
                }
            }
        ]
        messages.append({"role": "user", "content": content})
    elif provider == "google":
        content = [
            {"type": "text", "text": base_text},
            {
                "type": "inline_data",
                "mime_type": f"image/{ext}",
                "data": encoded
            }
        ]
        messages.append({"role": "user", "content": content})
    else:
        encoded_url = f"data:image/{ext};base64,{encoded}"
        content = [
            {"type": "text", "text": base_text},
            {"type": "image_url", "image_url": {"url": encoded_url, "detail": "high"}}
        ]
        messages.append({"role": "user", "content": content})

    return messages


def build_image_classification_prompt(
    image_data: dict,
    categories_str: str,
    input_description: str = "",
    provider: str = "openai",
    chain_of_thought: bool = False,
    context_prompt: bool = False,
    step_back_prompt: bool = False,
    stepback_insights: dict = None,
    model_name: str = None,
    example_json: str = None,
    multi_label: bool = True,
) -> list:
    """
    Build the classification prompt for an image.

    This is the image-specific prompt builder, parallel to build_pdf_classification_prompt().

    Args:
        image_data: Dict containing:
            - image_path: Path to source image
            - image_label: Label for the image (filename without extension)
            - encoded_image: Base64 encoded image
            - extension: Image file extension (without dot)
        categories_str: Formatted string of categories (numbered list)
        input_description: Description of what the images contain
        provider: Provider name for format-specific handling
        chain_of_thought: Whether to use step-by-step reasoning
        context_prompt: Whether to add expert context prefix
        step_back_prompt: Whether step-back prompting is enabled
        stepback_insights: Dict of step-back insights per model
        model_name: Current model name (for step-back lookup)
        example_json: Example JSON output format

    Returns:
        List of message content parts for the LLM (format varies by provider)
    """
    # Build the base text prompt
    if multi_label:
        task_instruction = 'Examine the attached image and decide, **for each category below**, whether it is PRESENT (1) or NOT PRESENT (0).'
        cot_step3 = 'assign 1 to matching categories and 0 to non-matching categories'
    else:
        task_instruction = 'Examine the attached image and decide which **single category** below best describes this image. Assign PRESENT (1) to only the best match and NOT PRESENT (0) to all others.'
        cot_step3 = 'assign 1 to the single best matching category and 0 to all others'

    if chain_of_thought:
        base_text = f"""You are an image-tagging assistant.
Task: {task_instruction}

{f'The image is expected to contain: {input_description}' if input_description else ''}

Categories:
{categories_str}

Let's analyze step by step:
1. First, identify the key visual elements in the image
2. Then, match each element to the relevant categories
3. Finally, {cot_step3}

Output format: Respond with **only** a JSON object whose keys are the quoted category numbers ('1', '2', ...) and whose values are 1 or 0. No additional keys, comments, or text.

{f'Example JSON format: {example_json}' if example_json else ''}"""
    else:
        base_text = f"""You are an image-tagging assistant.
Task: {task_instruction}

{f'The image is expected to contain: {input_description}' if input_description else ''}

Categories:
{categories_str}

Output format: Respond with **only** a JSON object whose keys are the quoted category numbers ('1', '2', ...) and whose values are 1 or 0. No additional keys, comments, or text.

{f'Example JSON format: {example_json}' if example_json else ''}"""

    # Add context prompt prefix if enabled
    if context_prompt:
        label_type = "multi-label" if multi_label else "single-label"
        context = f"""You are an expert visual analyst specializing in image categorization.
Apply {label_type} classification based on explicit and implicit visual cues.
When uncertain, prioritize precision over recall.

"""
        base_text = context + base_text

    # Build messages based on provider
    messages = []

    # Add step-back insight if available
    if step_back_prompt and stepback_insights and model_name in stepback_insights:
        sb_question, sb_insight = stepback_insights[model_name]
        messages.append({"role": "user", "content": sb_question})
        messages.append({"role": "assistant", "content": sb_insight})

    # Get encoded image and extension
    encoded = image_data.get("encoded_image", "")
    ext = image_data.get("extension", "png")

    # Format depends on provider
    if provider == "anthropic":
        # Anthropic uses explicit media_type
        content = [
            {"type": "text", "text": base_text},
            {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": f"image/{ext}",
                    "data": encoded
                }
            }
        ]
        messages.append({"role": "user", "content": content})

    elif provider == "google":
        # Google uses inline_data format
        content = [
            {"type": "text", "text": base_text},
            {
                "type": "inline_data",
                "mime_type": f"image/{ext}",
                "data": encoded
            }
        ]
        messages.append({"role": "user", "content": content})

    else:
        # OpenAI, Mistral, xAI, etc. use image_url format
        encoded_url = f"data:image/{ext};base64,{encoded}"
        content = [
            {"type": "text", "text": base_text},
            {"type": "image_url", "image_url": {"url": encoded_url, "detail": "high"}}
        ]
        messages.append({"role": "user", "content": content})

    return messages


def _prepare_image_data(
    image_path: str,
    image_label: str,
) -> dict:
    """
    Prepare image data for classification.

    Args:
        image_path: Path to the image file
        image_label: Label for the image (typically filename without extension)

    Returns:
        Dict with image_path, image_label, encoded_image, extension, error
    """
    image_data = {
        "image_path": image_path,
        "image_label": image_label,
        "encoded_image": None,
        "extension": None,
        "error": None,
    }

    try:
        # _encode_image returns (encoded_data, extension, is_valid)
        encoded, ext_from_encode, is_valid = _encode_image(image_path)
        if not is_valid:
            image_data["error"] = "Failed to encode image"
            return image_data

        # Normalize extension
        ext = ext_from_encode.lower() if ext_from_encode else os.path.splitext(image_path)[1].lower().replace('.', '')
        if ext in ('jpg', 'jpe', 'jfif', 'pjpeg', 'pjp'):
            ext = 'jpeg'

        image_data["encoded_image"] = encoded
        image_data["extension"] = ext
    except Exception as e:
        image_data["error"] = str(e)

    return image_data


def _save_partial_results(
    all_results: list,
    model_configs: list,
    categories: list,
    filename: str,
    save_directory: str,
    saturation_stats: dict = None,
    saturation_keep_draws: bool = False,
) -> None:
    """
    Save partial results to file for safety/incremental saves.

    This is a simplified version of build_output_dataframes that only
    saves the combined DataFrame without building per-model DataFrames.
    With saturation_stats (saturation=True), the category cells hold the
    proportions of draws, as in the final output, not the majority labels.
    """
    model_names = [cfg["sanitized_name"] for cfg in model_configs]
    num_categories = len(categories)

    # Check if any results have PDF or image metadata
    has_pdf_metadata = any(result.get("pdf_path") is not None for result in all_results)
    has_image_metadata = any(result.get("image_path") is not None for result in all_results)

    # Build partial data
    rows = []
    for result in all_results:
        # Determine processing status
        if result.get("skipped"):
            status = "skipped"
        elif result["aggregated"]["error"]:
            status = "error"
        elif result["aggregated"]["failed_models"]:
            status = "partial"
        else:
            status = "success"

        row = {
            "input_data": result["response"],
            "processing_status": status,
            "failed_models": ",".join(result["aggregated"]["failed_models"]) if result["aggregated"]["failed_models"] else "",
        }

        # Add PDF metadata columns if present
        if has_pdf_metadata:
            row["pdf_path"] = result.get("pdf_path", "")
            row["page_index"] = result.get("page_index", "")

        # Add image metadata columns if present
        if has_image_metadata:
            row["image_path"] = result.get("image_path", "")

        # Per-model results
        failed_set = set(result["aggregated"].get("failed_models", []))
        is_skipped = result.get("skipped", False)
        for model_name in model_names:
            if is_skipped or model_name in failed_set:
                # Skipped (NaN input) or model failed — mark as NA
                for i in range(1, num_categories + 1):
                    row[f"category_{i}_{model_name}"] = None
            else:
                parsed = result["aggregated"]["per_model"].get(model_name, {})
                for i in range(1, num_categories + 1):
                    key = str(i)
                    value = parsed.get(key, "0")
                    try:
                        row[f"category_{i}_{model_name}"] = int(value)
                    except (ValueError, TypeError):
                        row[f"category_{i}_{model_name}"] = 0

        # Consensus results
        for i in range(1, num_categories + 1):
            key = str(i)
            consensus_val = result["aggregated"]["consensus"].get(key, None)
            agreement_val = result["aggregated"]["agreement"].get(key, None)

            if consensus_val is not None:
                try:
                    row[f"category_{i}_consensus"] = int(consensus_val)
                except (ValueError, TypeError):
                    row[f"category_{i}_consensus"] = None
            else:
                row[f"category_{i}_consensus"] = None

            row[f"category_{i}_agreement"] = agreement_val

        rows.append(row)

    # Create DataFrame and save
    partial_df = pd.DataFrame(rows)
    if saturation_stats is not None and len(partial_df):
        from ._saturation import apply_saturation_proportions
        partial_df.insert(0, "input_index", range(len(partial_df)))  # as build_output_dataframes
        apply_saturation_proportions(partial_df, saturation_stats, model_names, num_categories,
                                     keep_draws=saturation_keep_draws, report_short=False)

    save_path = filename
    if save_directory:
        os.makedirs(save_directory, exist_ok=True)
        save_path = os.path.join(save_directory, filename)

    partial_df.to_csv(save_path, index=False)


def _call_google_multimodal(client, messages, json_schema, creativity, thinking_budget, max_retries):
    """Handle Google's multimodal API format for PDF/image content.

    Module-level so summarize_ensemble can reach it too; otherwise it would
    only be visible inside classify_ensemble's closure.
    """
    import requests

    def _parts_from_content(content):
        if isinstance(content, str):
            return [{"text": content}]
        parts = []
        for part in content:
            if part.get("type") == "text":
                parts.append({"text": part["text"]})
            elif part.get("type") == "inline_data":
                parts.append({
                    "inline_data": {
                        "mime_type": part["mime_type"],
                        "data": part["data"]
                    }
                })
            elif part.get("type") == "image_url":
                url = part["image_url"]["url"]
                if url.startswith("data:image/png;base64,"):
                    data = url.replace("data:image/png;base64,", "")
                    parts.append({
                        "inline_data": {
                            "mime_type": "image/png",
                            "data": data
                        }
                    })
        return parts

    # Convert EVERY message, not just the last one — the prompt builders
    # prepend step-back insight turns (user question + assistant answer)
    # that must reach Gemini as multi-turn contents. Anthropic-style
    # "assistant" maps to Gemini's "model" role.
    contents = [
        {
            "role": "model" if msg.get("role") == "assistant" else "user",
            "parts": _parts_from_content(msg.get("content", [])),
        }
        for msg in messages
    ]

    model_name = client.model

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent"
    headers = {
        "x-goog-api-key": client.api_key,
        "Content-Type": "application/json"
    }

    payload = {
        "contents": contents,
        "generationConfig": {
            "responseMimeType": "application/json",
        }
    }

    # Sampling + reasoning params via the shared shaper — same shaping as the
    # text path (_build_google_payload), including sending an explicit zero
    # budget at thinking_budget=0 (Gemini's default is thinking ON) and the
    # client's cached thinking floor.
    from ._providers import apply_model_params
    apply_model_params(
        payload,
        "google",
        client.model,
        creativity=creativity,
        thinking_budget=thinking_budget,
        overrides=client._param_overrides(),
    )

    for attempt in range(max_retries):
        try:
            response = requests.post(url, headers=headers, json=payload, timeout=120)
            response.raise_for_status()
            result = response.json()

            if "candidates" in result and result["candidates"]:
                reply = result["candidates"][0]["content"]["parts"][0]["text"]
                return reply, None
            else:
                return None, "No response generated"

        except requests.exceptions.HTTPError as e:
            status_code = e.response.status_code
            retryable_errors = [429, 500, 502, 503, 504]

            if status_code in retryable_errors and attempt < max_retries - 1:
                import time
                wait_time = 10 * (2 ** attempt) if status_code == 429 else 2 * (2 ** attempt)
                time.sleep(wait_time)
            else:
                return None, f"HTTP error {status_code}: {str(e)}"

        except Exception as e:
            if attempt < max_retries - 1:
                import time
                time.sleep(2 * (2 ** attempt))
            else:
                return None, str(e)

    return None, "Max retries exceeded"


def classify_ensemble(
    input_data,
    categories,
    # Single model mode (like original multi_class)
    model: str = None,
    api_key: str = None,
    provider: str = "auto",
    # Multi-model mode
    models: list = None,
    # Common parameters
    survey_question: str = "",
    example1: str = None,
    example2: str = None,
    example3: str = None,
    example4: str = None,
    example5: str = None,
    example6: str = None,
    examples: list = None,
    creativity: float = None,
    chain_of_thought: bool = False,
    chain_of_verification: bool = False,
    step_back_prompt: bool = False,
    context_prompt: bool = False,
    thinking_budget: int = 0,
    use_json_schema: bool = True,
    max_workers: int = None,
    parallel: bool = None,
    consensus_threshold: Union[str, float] = "unanimous",
    fail_strategy: str = "partial",
    safety: bool = False,
    max_retries: int = 5,
    batch_retries: int = 1,
    json_retries: int = 2,
    retry_delay: float = 1.0,
    row_delay: float = 0.0,
    filename: str = None,
    save_directory: str = None,
    progress_callback: Callable = None,
    # Auto-category detection parameters
    max_categories: int = 12,
    categories_per_chunk: int = 10,
    divisions: int = 10,
    research_question: str = None,
    # PDF-specific parameters (only used when input_data contains PDFs)
    pdf_mode: str = "image",
    pdf_dpi: int = 150,
    input_description: str = "",
    # Ollama parameters
    auto_download: bool = False,
    # JSON formatter fallback
    formatter_state: dict = None,
    # Two-step classify (text-first then format). None = auto-detect for Ollama.
    two_step_classify: Optional[bool] = None,
    # Label mode
    multi_label: bool = True,
    # Chunked classification
    categories_per_call: int = None,
    # Embedding tiebreaker
    embedding_tiebreaker_state: dict = None,
    # New input_mode / input_type parameters
    input_mode: str = None,
    input_type: str = "auto",
    # Custom system prompt (e.g. from prompt_tune())
    system_prompt: str = "",
    # Prompt wording: "current" or "catllm_0.0.97" (see PROMPT_STYLES)
    prompt_style: str = "current",
    # Saturation prompting: every prompt in the grid per response (see _saturation.py)
    saturation: bool = False,
    saturation_orders: int = 1,
    saturation_variants=None,
    saturation_repeats: int = 1,
    saturation_seed: int = 20261116,
    saturation_workers: int = 1,
    saturation_keep_draws: bool = False,
    # saturation in batch mode: draws prefetched as batch jobs (_saturation_batch.py)
    saturation_batch: bool = False,
    saturation_batch_dir=None,
    batch_poll_interval: float = 60.0,
    batch_timeout: float = 86400.0,
    # Diagnostic: keep each model's raw reply per row (see _raw_capture.py)
    test: bool = False,
):
    """
    Multi-class classification with support for text AND PDF inputs, single or multiple LLM models.

    This unified function auto-detects whether the input is text or PDF and processes accordingly.

    Input type detection:
    - If input_data is a directory path -> PDF mode
    - If input_data contains .pdf file paths -> PDF mode
    - Otherwise -> Text mode

    This function can work in multiple modes:
    1. Single model mode: Like the original multi_class function
    2. Ensemble mode: Call multiple models in parallel with majority voting
    3. PDF mode: Classify PDF pages instead of text responses

    Args:
        input_data: Text responses OR PDF paths (auto-detected)
            - Text mode: List or Series of text strings to classify
            - PDF mode: Directory path, single PDF path, or list of PDF paths

        categories: List of category names, or "auto" to auto-detect categories

        # Single model mode (use these for simple single-model classification):
        model: Model name (e.g., "gpt-4o", "claude-sonnet-4-5-20250929")
        api_key: API key for the provider
        provider: Provider name or "auto" to detect from model name

        # Multi-model mode (use this for ensemble classification):
        models: List of tuples (model_name, provider, api_key), or a single tuple
            Example: [("gpt-4o", "openai", "sk-..."), ("claude-sonnet-4-5-20250929", "anthropic", "sk-ant-...")]

        # Classification parameters:
        survey_question: Context about what question was asked (required for categories="auto")
        example1-6: Optional few-shot examples for classification
        creativity: Temperature setting (None for provider default)
        chain_of_thought: If True, uses step-by-step reasoning in prompt
        chain_of_verification: If True, uses 4-step verification to improve accuracy
            (Note: ~4x API calls per response - expensive for ensemble mode)
        saturation: If True, classifies each text response once per prompt-wording
            variant (catstack.prompts.saturation_prompts, v01-v10) at temperature 0
            and takes the majority (see _saturation.py). 10 calls per response per
            model. Each category cell then holds the proportion of usable draws that
            assigned it, and saturation_draws the number of usable draws.
        step_back_prompt: If True, first asks about underlying factors before classifying
        context_prompt: If True, adds expert context prefix to prompts
        thinking_budget: Token budget for Google's extended thinking (0 to disable)
        use_json_schema: Whether to use strict JSON schema (vs just json_object mode)

        # Ensemble parameters:
        max_workers: Maximum parallel workers (default: min(len(models), 8))
        consensus_threshold: Threshold for consensus vote. Can be:
            - "unanimous": 100% agreement (default — best accuracy in empirical testing)
            - "majority": 50% agreement
            - "two-thirds": 67% agreement
            - float: Custom threshold between 0 and 1 (e.g., 0.75 for 75%)
        fail_strategy: How to handle model failures:
            - "partial": Continue with successful models
            - "strict": Fail row if any model fails
        safety: If True, saves results incrementally during processing to prevent
            data loss. Requires filename to be set.
        max_retries: Maximum retry attempts for each API call (handles rate limits,
            server errors, timeouts). Default 5.
        batch_retries: Maximum retry passes for failed (row, model) pairs after
            the batch completes. Default 1 means up to 2 total attempts. Set to 0
            to disable batch-level retries. Note: composes multiplicatively with
            json_retries — a row can hit the LLM up to
            (1 + json_retries) * (1 + batch_retries) times.
        retry_delay: Seconds to wait between batch retry passes.

        # Output parameters:
        filename: Optional CSV filename to save combined results (required if safety=True)
        save_directory: Optional directory for saved files
        progress_callback: Optional callback(response_idx, model_name, success, total, completed)

        # Auto-category detection parameters (used when categories="auto"):
        max_categories: Maximum number of categories to discover (default 12)
        categories_per_chunk: Categories to extract per data chunk (default 10)
        divisions: Number of chunks to divide data into (default 10)
        research_question: Optional research context for category discovery

        # PDF-specific parameters (only used when input_data contains PDFs):
        pdf_mode: How to process PDF pages. Options:
            - "image": Render pages as images (best for visual elements)
            - "text": Extract text only (faster/cheaper for text-heavy docs)
            - "both": Send both text and image (most comprehensive)
        pdf_dpi: Resolution for PDF to image conversion (default 150)
        input_description: Description of what the PDF documents contain

        # Ollama parameters:
        auto_download: If True, automatically download missing Ollama models

    Returns:
        - Single model: Returns DataFrame directly (backward compatible with multi_class)
        - Multiple models: Returns dict containing:
            - "combined": DataFrame with all per-model and consensus columns
            - "consensus": DataFrame with only consensus results
            - "<model_name>": Individual DataFrame for each model

        DataFrame columns:
        - input_data: Text string OR page label (e.g., "document_p1")
        - category_N_<model>: Per-model results (0/1)
        - category_N_consensus: Majority vote result
        - category_N_agreement: Model agreement score
        - processing_status: "success", "partial", "error", "skipped"
        - failed_models: List of failed models

        Additional columns (PDF mode only):
        - pdf_path: Source PDF file path
        - page_index: Page number (0-indexed)

    Examples:
        # TEXT MODE - Single model (returns DataFrame directly):
        df = multi_class_ensemble(
            input_data=["I moved for a new job"],
            categories=["Employment", "Family", "Housing"],
            model="gpt-4o",
            api_key="sk-...",
            survey_question="Why did you move?",
        )

        # TEXT MODE - Ensemble with multiple models (returns dict):
        results = multi_class_ensemble(
            input_data=["I moved for a new job"],
            categories=["Employment", "Family", "Housing"],
            models=[
                ("gpt-4o", "openai", "sk-..."),
                ("claude-sonnet-4-5-20250929", "anthropic", "sk-ant-..."),
            ],
            survey_question="Why did you move?",
        )
        combined_df = results["combined"]

        # PDF MODE - Single model (auto-detected from .pdf paths):
        df = multi_class_ensemble(
            input_data="reports/",  # Directory of PDFs
            categories=["Has Chart", "Has Table", "Financial Summary"],
            model="gpt-4o",
            api_key="sk-...",
            pdf_mode="image",
            input_description="Financial reports with charts and tables",
        )

        # PDF MODE - Ensemble with native PDF support:
        results = multi_class_ensemble(
            input_data=["doc1.pdf", "doc2.pdf"],
            categories=["Diagnosis", "Treatment Plan"],
            models=[
                ("gpt-4o", "openai", "sk-..."),
                ("claude-sonnet-4-5-20250929", "anthropic", "sk-ant-..."),  # Native PDF
            ],
            pdf_mode="both",
            consensus_threshold=0.5,
        )
    """
    # Normalize model input to list of tuples
    models = normalize_model_input(model, api_key, provider, models)

    # Validate safety parameter
    if safety and filename is None:
        raise TypeError(
            "filename is required when using safety=True. "
            "Please provide a filename to save incremental results to."
        )

    # Handle categories="auto" - auto-detect categories from the data
    if categories == "auto":
        from .extract import extract

        # Detect input type to choose the right extraction path
        detected_type = _detect_input_type(input_data)

        if detected_type == "text" and survey_question == "":
            raise TypeError(
                "survey_question is required when using categories='auto' with text input. "
                "Please provide the survey question you are analyzing."
            )

        # Use first model for category discovery
        first_entry = models[0]
        first_model, first_provider, first_api_key = first_entry[0], first_entry[1], first_entry[2]
        detected_provider = detect_provider(first_model, first_provider)

        print(f"Auto-detecting categories using {first_model} (input type: {detected_type})...")
        auto_result = extract(
            input_data=input_data,
            api_key=first_api_key,
            input_type=detected_type,
            description=survey_question or input_description,
            max_categories=max_categories,
            categories_per_chunk=categories_per_chunk,
            divisions=divisions,
            user_model=first_model,
            model_source=detected_provider,
            research_question=research_question,
            mode=pdf_mode,
        )
        categories = auto_result["top_categories"]
        print(f"Discovered {len(categories)} categories: {categories}")

    if not isinstance(categories, list) or len(categories) == 0:
        raise ValueError("categories must be a non-empty list of category names, or 'auto'")

    # Prepare model configurations
    print(f"Validating {len(models)} model configuration(s)...")
    model_configs = prepare_model_configs(
        models,
        auto_download=auto_download,
        two_step_classify=two_step_classify,
    )

    # Print model info
    print(f"\nModels to use:")
    for cfg in model_configs:
        print(f"  - {cfg['model']} ({cfg['provider']}) -> column suffix: {cfg['sanitized_name']}")

    # =============================================================================
    # RESOLVE INPUT MODE AND FILE TYPE
    # =============================================================================
    resolved_mode, file_type, resolve_warnings = _resolve_input_params(
        input_mode=input_mode,
        input_type=input_type,
        old_mode=pdf_mode,
        input_data=input_data,
    )
    for w in resolve_warnings:
        print(w)

    print(f"\nFile type detected: {file_type.upper()}")
    print(f"Input mode: {resolved_mode}")

    is_visual_mode = (resolved_mode == "visual")
    needs_ocr = (resolved_mode == "text" and file_type in ("image", "pdf"))

    # DOCX pre-processing: convert to text, then proceed as text mode
    if file_type == 'docx':
        print("Converting DOCX files to text...")
        input_data = _convert_docx_to_text(input_data)
        file_type = 'text'
        needs_ocr = False
        print(f"Converted to {len(input_data) if hasattr(input_data, '__len__') else 1} text item(s)")

    # Guard: no OCR in batch mode (batch APIs don't support the two-call pattern)
    # (This is checked at the classify() level too, but guard here as well)

    # Initialize processing variables
    items_to_process = []
    is_pdf_mode = (file_type == 'pdf')
    is_image_mode = (file_type == 'image')

    # Build example JSON for visual modes (PDF/image)
    category_dict = {str(i+1): "0" for i in range(len(categories))}
    example_json = json.dumps(category_dict, indent=2)

    if is_image_mode:
        # =================================================================
        # IMAGE MODE: Load images
        # =================================================================
        print(f"Loading images...")

        # Load image files
        image_files = _load_image_files(input_data)

        if not image_files:
            raise ValueError("No images found in the provided input.")

        print(f"Total images to process: {len(image_files)}")

        # items_to_process is list of (image_path, image_label) tuples
        items_to_process = [
            (img_path, os.path.splitext(os.path.basename(img_path))[0])
            for img_path in image_files
        ]

    elif is_pdf_mode:
        # =================================================================
        # PDF MODE: Load PDFs and extract all pages
        # =================================================================
        # Validate pdf_mode parameter
        pdf_mode = pdf_mode.lower()
        if pdf_mode not in {"image", "text", "both"}:
            raise ValueError(f"pdf_mode must be 'image', 'text', or 'both', got: {pdf_mode}")

        print(f"PDF processing mode: {pdf_mode}")

        # Load PDF files
        pdf_files = _load_pdf_files(input_data)

        # Extract all pages from all PDFs
        all_pages = []
        for pdf_path in pdf_files:
            pages = _get_pdf_pages(pdf_path)
            all_pages.extend(pages)

        if not all_pages:
            raise ValueError("No pages found in the provided PDF files.")

        print(f"Total pages to process: {len(all_pages)}")

        # items_to_process is list of (pdf_path, page_index, page_label) tuples
        items_to_process = all_pages

    else:
        # =================================================================
        # TEXT MODE: input_data is the items to process
        # =================================================================
        items_to_process = input_data

    # Select OCR model config: first model that supports multimodal (skip Ollama)
    _ocr_cfg = None
    if needs_ocr:
        _text_only_providers = {"ollama"}
        for cfg in model_configs:
            if cfg["provider"] not in _text_only_providers:
                _ocr_cfg = cfg
                break
        if _ocr_cfg is None:
            raise ValueError(
                "input_mode='text' on image/PDF input requires OCR, but no multimodal-capable "
                "model is available in the ensemble. Add a cloud provider model (OpenAI, Anthropic, Google, etc.)."
            )

    # Auto-resolve parallel mode: sequential for all-local (Ollama), parallel otherwise
    if parallel is None:
        all_local = all(cfg["provider"] == "ollama" for cfg in model_configs)
        parallel = not all_local

    # Set max workers
    effective_workers = max_workers or min(len(models), 8)
    if parallel:
        print(f"\nParallel workers: {effective_workers}")
    else:
        print(f"\nSequential mode (models run one at a time per row)")

    # Warn about CoVe cost with ensemble
    if chain_of_verification:
        print("\n[Chain of Verification enabled]")
        print("  - ~4x API calls per response per model")
        if len(models) > 1:
            print("  - WARNING: CoVe with ensemble is expensive. Consider single-model mode.")

    # Build shared prompt components
    categories_str = "\n".join(f"{i + 1}. {cat}" for i, cat in enumerate(categories))

    examples_text = format_examples_text(collect_examples(
        example1, example2, example3, example4, example5, example6, examples))

    check_prompt_style(prompt_style)
    survey_question_context = build_context_line(survey_question, prompt_style)

    # Print categories
    print(f"\nCategories to classify ({len(categories)} total):")
    for i, cat in enumerate(categories, 1):
        print(f"  {i}. {cat}")
    print()

    # Get step-back insights per model (if enabled)
    stepback_insights = {}
    if step_back_prompt:
        if not survey_question:
            raise TypeError(
                "survey_question is required when using step_back_prompt. "
                "Please provide the survey question you are analyzing."
            )
        stepback_prompt = (
            f'What are the underlying factors or dimensions that explain '
            f'how people typically answer "{survey_question}"?'
        )
        stepback_insights = gather_stepback_insights(model_configs, stepback_prompt, creativity)

    # Build JSON schemas per provider
    json_schemas = prepare_json_schemas(model_configs, categories, use_json_schema)

    # Build original task prompt for CoVe (if enabled)
    cove_original_task = ""
    if chain_of_verification:
        if multi_label:
            cove_categorize = "into the following categories"
            cove_json = 'Provide your answer in JSON format where the category number is the key and "1" if present, "0" if not.'
            if prompt_style == "catllm_0.0.97":
                cove_json = _LEGACY_JSON_LINE
        else:
            cove_categorize = "into the single most appropriate category"
            cove_json = 'Provide your answer in JSON format where the category number is the key. Assign "1" to the single best matching category and "0" to all others.'
        cove_noun = "survey responses" if prompt_style == "catllm_0.0.97" else "text responses"
        cove_original_task = f"""{survey_question_context}
Categorize {cove_noun} {cove_categorize}:
{categories_str}
{cove_json}"""

    # Formatter fallback helper (only active when formatter_state is provided)
    def _try_formatter_fallback(json_result, raw_reply, chunk_categories=None):
        """Try the JSON formatter if extract_json produced invalid output.

        Lazily loads the formatter model into RAM the first time this helper
        is invoked with a real failure -- saves ~1 GB RAM + load time when
        every row parses cleanly on the first try.

        Args:
            chunk_categories: When called from chunked classification, the
                actual chunk category list (not the full list). Needed so the
                formatter sees the correct category names and count.
        """
        if not formatter_state:
            return json_result
        cats = chunk_categories if chunk_categories is not None else categories
        n = len(cats)
        # The formatter runs only on replies the aggregator cannot use, not
        # on usable sparse ones.
        from ._utils import classification_reply_is_usable, reply_parses_as_json
        if classification_reply_is_usable(json_result, n):
            return json_result
        # Valid JSON without usable codes (e.g. all "NA") stays a failure;
        # the formatter would fill it with zeros. See reply_parses_as_json().
        if reply_parses_as_json(raw_reply):
            return json_result

        # Fast skip — once consent has been declined for this run, every
        # subsequent malformed row returns immediately without touching
        # the lock.
        if formatter_state.get("_consent") == "declined":
            return json_result

        # Fast path didn't apply — we need the formatter. Two races here
        # under ThreadPoolExecutor:
        #   1. Concurrent lazy-load: two workers both see `_loaded=False`,
        #      both invoke `_loader()` (a ~10s, ~1 GB load), both race-write
        #      to the shared dict.
        #   2. Concurrent inference on the same transformer model is not
        #      thread-safe — the KV cache can corrupt and outputs go wrong.
        # Both fixed by serializing the load + run_formatter under one lock.
        # `setdefault` is atomic under CPython's GIL so the lock itself is
        # safe even if a caller forgot to pre-create it.
        lock = formatter_state.setdefault("_lock", threading.Lock())
        with lock:
            # Auto-mode consent prompt: fires on the first malformed row of
            # the run. Cached after the first answer so no re-prompts.
            consent = formatter_state.get("_consent")
            if consent == "auto":
                from ._formatter import _prompt_formatter_consent
                consent = _prompt_formatter_consent()
                formatter_state["_consent"] = consent
                if consent == "approved":
                    # Defer this import until consent is granted — `_formatter`
                    # imports transformers/torch, which we don't want to load
                    # until the user has said yes.
                    from ._formatter import load_formatter
                    formatter_state["_loader"] = load_formatter

            if formatter_state.get("_consent") != "approved":
                return json_result

            if not formatter_state.get("_loaded"):
                print(
                    "\n[CatLLM] First malformed-JSON row encountered -- loading\n"
                    "  JSON formatter model into RAM now (one-time per session)."
                )
                fmt_model, fmt_tokenizer, fmt_device = formatter_state["_loader"]()
                formatter_state["model"] = fmt_model
                formatter_state["tokenizer"] = fmt_tokenizer
                formatter_state["device"] = fmt_device
                formatter_state["_loaded"] = True

            from ._formatter import run_formatter
            fixed_output = run_formatter(
                raw_reply, cats,
                formatter_state["model"],
                formatter_state["tokenizer"],
                formatter_state["device"],
            )

        fixed_json = extract_json(fixed_output)
        fixed_valid, _ = validate_classification_json(fixed_json, n)
        if fixed_valid:
            return fixed_json
        return json_result

    # When chunking is active, extend categories with unified "Other" so
    # aggregate_results and build_output_dataframes create the column.
    # Save original list for the actual chunked LLM calls (which add their
    # own per-chunk "Other" internally).
    _original_categories = categories
    _add_unified_other = False
    if categories_per_call is not None:
        from ._category_analysis import has_other_category as _has_other
        if not _has_other(categories):
            categories = list(categories) + ["Other"]
            _add_unified_other = True

    # test=True: raw replies per (row index, model), filled from the main
    # thread as each classify_single() returns. None when test is off.
    _raw_store = None
    if test:
        from ._raw_capture import RawReplyRecorder, RawRowStore
        _raw_store = RawRowStore()

    def _new_recorder():
        return RawReplyRecorder() if _raw_store is not None else None

    # saturation=True: draws and proportions per (row index, model), from classify_single.
    _saturation_stats = {}
    _saturation_lock = threading.Lock()
    if saturation:
        from ._saturation import (category_orders, check_saturation_options, describe_grid,
                                  run_saturation)
        _sat_variants = check_saturation_options(saturation_variants, saturation_orders,
                                                 saturation_repeats, saturation_workers)
        _sat_orders = category_orders(len(categories), saturation_orders, saturation_seed)
        print(describe_grid(len(categories), _sat_variants, saturation_orders, _sat_orders,
                            saturation_repeats))
        # Options that change a single call's flow can't carry over to the grid:
        # fail here rather than run the grid without them.
        # Two-step models (Ollama's default, or two_step_classify) run the grid in
        # two phases: every draw's category names first, then structuring
        # (run_saturation(two_step=True)).
        _two_step = [cfg["sanitized_name"] for cfg in model_configs if cfg.get("use_two_step")]
        if _two_step:
            print("[CatLLM] saturation with two-step classification for " + ", ".join(_two_step)
                  + ": every draw names its categories in plain text, then the distinct "
                  "replies are structured (in code where the names match, else by a step-2 call).")
            if saturation_batch:
                raise ValueError("saturation batch mode can't run two-step classification ("
                                 + ", ".join(_two_step) + ").")
        if len(model_configs) > 1:
            if embedding_tiebreaker_state is not None:
                raise ValueError(
                    "saturation=True with several models can't use embedding_tiebreaker: the "
                    "consensus is the mean of the models' proportions, so there are no ties to break.")
            if consensus_threshold != "unanimous":
                raise ValueError(
                    f"saturation=True with several models can't apply consensus_threshold="
                    f"{consensus_threshold!r}: category_k_consensus is the mean of the models' "
                    "proportions. Apply a threshold to that column afterwards instead.")
            print("[CatLLM] saturation with several models: category_k_consensus is the mean of "
                  "the models' proportions (consensus_threshold is not applied).")
    def _partial_saturation_kwargs():
        """Safety saves under saturation=True write proportions, like the final file."""
        if not saturation:
            return {}
        with _saturation_lock:
            stats = dict(_saturation_stats)
        return {"saturation_stats": stats, "saturation_keep_draws": saturation_keep_draws}

    def _saturation_creativity(cfg):
        """A draw's temperature: the model's own creativity, else classify()'s, else 0."""
        from ._saturation import SATURATION_CREATIVITY
        for c in (cfg.get("creativity"), creativity):
            if c is not None:
                return c
        return SATURATION_CREATIVITY

    # saturation_batch: every draw's first request answered ahead of time by batch jobs
    _sat_cache = None
    if saturation and saturation_batch:
        from ._saturation_batch import prefetch_saturation_replies
        if len(model_configs) != 1 or is_pdf_mode or is_image_mode:
            raise ValueError("saturation batch mode needs one model and text input")
        _sat_cache = prefetch_saturation_replies(
            model_configs[0], items_to_process, n_cats=len(categories), categories=categories,
            categories_str=categories_str, orders=_sat_orders, variants=_sat_variants,
            repeats=saturation_repeats, survey_question=survey_question,
            examples_text=examples_text, multi_label=multi_label, system_prompt=system_prompt,
            json_schema=json_schemas[model_configs[0]["model"]], thinking_budget=thinking_budget,
            state_dir=saturation_batch_dir, poll_interval=batch_poll_interval,
            timeout=batch_timeout, creativity=_saturation_creativity(model_configs[0]),
            prompt_style=prompt_style)

    # Classification function for single model + single item (text, PDF page, or image)
    def classify_single(cfg: dict, item, _recorder=None, _row=None) -> tuple:
        """
        Classify one item (text response, PDF page, or image) with one model.

        Args:
            cfg: Model configuration dict
            item: Either:
                - Text string (text mode)
                - Tuple (pdf_path, page_index, page_label) (PDF mode)
                - Tuple (image_path, image_label) (image mode)

        Returns:
            tuple: (model_name, json_result, error)
        """
        # test=True only: count calls and keep replies (client.complete and
        # the Google multimodal call are routed through the recorder).
        _google_mm = (
            _recorder.wrap_fn(_call_google_multimodal)
            if _recorder is not None else _call_google_multimodal
        )

        # Resolve per-model creativity override (falls back to global)
        effective_creativity = cfg["creativity"] if cfg["creativity"] is not None else creativity

        # Determine item type and identifier
        if is_image_mode and isinstance(item, tuple) and len(item) == 2:
            # Image mode: item is (image_path, image_label)
            image_path, image_label = item
            item_identifier = image_label
        elif is_pdf_mode and isinstance(item, tuple) and len(item) == 3:
            # PDF mode: item is (pdf_path, page_index, page_label)
            pdf_path, page_index, page_label = item
            item_identifier = page_label
        else:
            # Text mode: item is text string
            item_identifier = str(item) if item else ""

        # Test hook for debugging batch retries (only active when _TEST_FORCE_FAILURE = True)
        if _test_should_force_failure(item_identifier, cfg["sanitized_name"]):
            return (cfg["sanitized_name"], '{"1":"e"}', "TEST: Forced first-attempt failure")

        # =================================================================
        # CHUNKED PATH: split categories into smaller per-call chunks
        # =================================================================
        if categories_per_call is not None:
            from ._chunked import run_chunked_classification
            try:
                client = UnifiedLLMClient(
                    provider=cfg["provider"],
                    api_key=cfg["api_key"],
                    model=cfg["model"]
                )
                if _recorder is not None:
                    _recorder.wrap_client(client)
                json_result, error = run_chunked_classification(
                    client=client,
                    cfg=cfg,
                    item=item,
                    categories=_original_categories,
                    categories_str=categories_str,
                    example_json=example_json,
                    json_schema=json_schemas[cfg["model"]],
                    cove_original_task=cove_original_task,
                    effective_creativity=effective_creativity,
                    use_json_schema=use_json_schema,
                    survey_question=survey_question,
                    survey_question_context=survey_question_context,
                    examples_text=examples_text,
                    chain_of_thought=chain_of_thought,
                    context_prompt=context_prompt,
                    step_back_prompt=step_back_prompt,
                    stepback_insights=stepback_insights,
                    chain_of_verification=chain_of_verification,
                    thinking_budget=thinking_budget,
                    max_retries=max_retries,
                    multi_label=multi_label,
                    system_prompt=system_prompt,
                    categories_per_call=categories_per_call,
                    add_unified_other=_add_unified_other,
                    formatter_fallback_fn=_try_formatter_fallback,
                    is_pdf_mode=is_pdf_mode,
                    is_image_mode=is_image_mode,
                    pdf_mode=pdf_mode,
                    pdf_dpi=pdf_dpi,
                    input_description=input_description,
                    build_text_prompt_fn=functools.partial(
                        build_text_classification_prompt, prompt_style=prompt_style),
                    build_pdf_prompt_fn=build_pdf_classification_prompt,
                    build_image_prompt_fn=build_image_classification_prompt,
                    google_multimodal_fn=_google_mm,
                    prepare_page_data_fn=_prepare_page_data,
                    prepare_image_data_fn=_prepare_image_data,
                    build_cove_prompts_fn=build_cove_prompts,
                    run_cove_fn=run_chain_of_verification,
                    raw_recorder=_recorder,
                )
                return (cfg["sanitized_name"], json_result, error)
            except Exception as e:
                return (cfg["sanitized_name"], '{"1":"e"}', str(e))

        try:
            client = UnifiedLLMClient(
                provider=cfg["provider"],
                api_key=cfg["api_key"],
                model=cfg["model"]
            )
            if _recorder is not None:
                _recorder.wrap_client(client)

            # =================================================================
            # PDF MODE: Build PDF-specific prompt
            # =================================================================
            if is_pdf_mode and isinstance(item, tuple):
                pdf_path, page_index, page_label = item

                # Prepare page data based on mode and provider
                page_data = _prepare_page_data(
                    pdf_path=pdf_path,
                    page_index=page_index,
                    page_label=page_label,
                    pdf_mode=pdf_mode,
                    provider=cfg["provider"],
                    pdf_dpi=pdf_dpi,
                )

                # Check for extraction errors
                if page_data.get("error"):
                    return (cfg["sanitized_name"], '{"1":"e"}', page_data["error"])

                # Build PDF classification prompt
                messages = build_pdf_classification_prompt(
                    page_data=page_data,
                    categories_str=categories_str,
                    input_description=input_description,
                    provider=cfg["provider"],
                    pdf_mode=pdf_mode,
                    chain_of_thought=chain_of_thought,
                    context_prompt=context_prompt,
                    step_back_prompt=step_back_prompt,
                    stepback_insights=stepback_insights,
                    model_name=cfg["model"],
                    example_json=example_json,
                    multi_label=multi_label,
                )

                # Handle Google API separately (different format)
                if cfg["provider"] == "google":
                    # Google needs special handling for multimodal content
                    reply, error = _google_mm(
                        client=client,
                        messages=messages,
                        json_schema=json_schemas[cfg["model"]],
                        creativity=effective_creativity,
                        thinking_budget=thinking_budget,
                        max_retries=max_retries,
                    )
                else:
                    reply, error = client.complete(
                        messages=messages,
                        json_schema=json_schemas[cfg["model"]],
                        creativity=effective_creativity,
                        thinking_budget=thinking_budget if cfg["provider"] in ("google", "openai", "anthropic", "huggingface", "huggingface-together", "ollama") else None,
                        max_retries=max_retries,
                    )

                if error:
                    json_result = '{"1":"e"}'
                else:
                    json_result = extract_json(reply)
                    json_result = _try_formatter_fallback(json_result, reply)

                # Note: CoVe for PDF mode is not yet implemented
                # (would require re-attaching PDF/image to verification prompts)

            # =================================================================
            # IMAGE MODE: Build image-specific prompt
            # =================================================================
            elif is_image_mode and isinstance(item, tuple):
                image_path, image_label = item

                # Prepare image data
                image_data = _prepare_image_data(image_path, image_label)

                # Check for encoding errors
                if image_data.get("error"):
                    return (cfg["sanitized_name"], '{"1":"e"}', image_data["error"])

                # Build image classification prompt
                messages = build_image_classification_prompt(
                    image_data=image_data,
                    categories_str=categories_str,
                    input_description=input_description,
                    provider=cfg["provider"],
                    chain_of_thought=chain_of_thought,
                    context_prompt=context_prompt,
                    step_back_prompt=step_back_prompt,
                    stepback_insights=stepback_insights,
                    model_name=cfg["model"],
                    example_json=example_json,
                    multi_label=multi_label,
                )

                # Handle Google API separately (different format)
                if cfg["provider"] == "google":
                    # Google needs special handling for multimodal content
                    reply, error = _google_mm(
                        client=client,
                        messages=messages,
                        json_schema=json_schemas[cfg["model"]],
                        creativity=effective_creativity,
                        thinking_budget=thinking_budget,
                        max_retries=max_retries,
                    )
                else:
                    reply, error = client.complete(
                        messages=messages,
                        json_schema=json_schemas[cfg["model"]],
                        creativity=effective_creativity,
                        thinking_budget=thinking_budget if cfg["provider"] in ("google", "openai", "anthropic", "huggingface", "huggingface-together", "ollama") else None,
                        max_retries=max_retries,
                    )

                if error:
                    json_result = '{"1":"e"}'
                else:
                    json_result = extract_json(reply)
                    json_result = _try_formatter_fallback(json_result, reply)

                # Note: CoVe for image mode is not yet implemented

            # =================================================================
            # TEXT MODE: Original text classification logic
            # =================================================================
            else:
                response_text = item

                if saturation:
                    # One call per prompt in the grid, majority across them (_saturation.py)
                    json_result, error, _sat = run_saturation(
                        client=client,
                        response_text=response_text,
                        categories_str=categories_str,
                        n_cats=len(categories),
                        survey_question=survey_question,
                        examples_text=examples_text,
                        multi_label=multi_label,
                        system_prompt=system_prompt,
                        json_schema=json_schemas[cfg["model"]],
                        provider=cfg["provider"],
                        thinking_budget=thinking_budget,
                        max_retries=max_retries,
                        json_retries=json_retries,
                        extract_json_fn=extract_json,
                        formatter_fallback_fn=_try_formatter_fallback,
                        retry_delay=retry_delay,
                        variants=_sat_variants,
                        categories=categories,
                        orders=_sat_orders,
                        repeats=saturation_repeats,
                        workers=saturation_workers,
                        reply_cache=_sat_cache,
                        creativity=_saturation_creativity(cfg),
                        prompt_style=prompt_style,
                        two_step=bool(cfg.get("use_two_step")),
                    )
                    if _row is not None:
                        with _saturation_lock:
                            _saturation_stats[(_row, cfg["sanitized_name"])] = _sat
                elif cfg["use_two_step"]:  # Ollama (or two_step_classify=True)
                    json_result, step1_raw, error = ollama_two_step_classify(
                        client=client,
                        response_text=response_text,
                        categories=categories,
                        categories_str=categories_str,
                        survey_question=survey_question,
                        creativity=effective_creativity,
                        max_retries=max_retries,
                    )
                    # Normal path: step 2 (qwen as formatter) usually maps the
                    # step-1 list correctly. Only fall back to the fine-tuned
                    # formatter when step 2 returned all-zeros AND step 1 said
                    # something non-empty — that combination signals step 2
                    # silently lost the classification signal (the original bug).
                    # Overriding a confident, non-zero step-2 result with the
                    # formatter's interpretation of messy step-1 text loses
                    # accuracy in the common case.
                    def _is_all_zero(js):
                        try:
                            d = json.loads(js)
                            return all(str(v) == "0" for v in d.values())
                        except Exception:
                            return False

                    step1_meaningful = step1_raw and step1_raw.strip().lower() not in ("", "none")
                    if step1_meaningful and _is_all_zero(json_result):
                        fmt_result = _try_formatter_fallback('{"1":"e"}', step1_raw)
                        if fmt_result != '{"1":"e"}':
                            json_result = fmt_result
                    elif error or not json_result:
                        json_result = _try_formatter_fallback(json_result or '{"1":"e"}', step1_raw or "")
                    # CoVe not supported for Ollama two-step (already has verification)
                else:
                    messages = build_text_classification_prompt(
                        response_text=response_text,
                        categories_str=categories_str,
                        survey_question_context=survey_question_context,
                        examples_text=examples_text,
                        chain_of_thought=chain_of_thought,
                        context_prompt=context_prompt,
                        step_back_prompt=step_back_prompt,
                        stepback_insights=stepback_insights,
                        model_name=cfg["model"],
                        multi_label=multi_label,
                        system_prompt=system_prompt,
                        prompt_style=prompt_style,
                    )

                    json_result = '{"1":"e"}'
                    error = None
                    _n_cats = len(categories)

                    for _json_attempt in range(json_retries + 1):
                        # On retries, nudge the model toward plain JSON output
                        if _json_attempt > 0:
                            _nudge = "\n\nRespond with ONLY valid JSON, no explanation or additional text."
                            _last = messages[-1]
                            _content = _last.get("content", "")
                            _retry_messages = messages[:-1] + [{**_last, "content": _content + _nudge}]
                        else:
                            _retry_messages = messages

                        reply, error = client.complete(
                            messages=_retry_messages,
                            json_schema=json_schemas[cfg["model"]],
                            creativity=effective_creativity,
                            thinking_budget=thinking_budget if cfg["provider"] in ("google", "openai", "anthropic", "huggingface", "huggingface-together", "ollama") else None,
                            max_retries=max_retries,
                        )

                        if error:
                            json_result = '{"1":"e"}'
                            break  # API-level failure already retried by max_retries

                        json_result = extract_json(reply)
                        # Re-ask only when the reply is unusable: a sparse reply
                        # ({"3": "1"}) is read downstream with the rest as 0, and
                        # re-asking it cost a paid call and swapped in a
                        # different answer for the same row.
                        from ._utils import classification_reply_is_usable
                        _json_valid = classification_reply_is_usable(json_result, _n_cats)

                        if _json_valid:
                            break

                        # Final attempt: invoke formatter before giving up
                        if _json_attempt == json_retries:
                            json_result = _try_formatter_fallback(json_result, reply)

                    # Run Chain of Verification if enabled
                    if chain_of_verification and not error:
                        step2, step3, step4 = build_cove_prompts(
                            cove_original_task, response_text
                        )
                        json_result = run_chain_of_verification(
                            client=client,
                            initial_reply=json_result,
                            step2_prompt=step2,
                            step3_prompt=step3,
                            step4_prompt=step4,
                            json_schema=json_schemas[cfg["model"]],
                            creativity=effective_creativity,
                            max_retries=max_retries,
                        )
                        json_result = _try_formatter_fallback(json_result, json_result)

            return (cfg["sanitized_name"], json_result, error)

        except Exception as e:
            return (cfg["sanitized_name"], '{"1":"e"}', str(e))

    # Process all items (text responses, PDF pages, or images)
    all_results = []
    completed_calls = [0]  # Mutable for closure
    total_calls = len(items_to_process) * len(model_configs)

    # Set progress description based on mode
    if needs_ocr:
        progress_desc = "OCR + Classifying" + (" images" if is_image_mode else " PDF pages")
    elif is_image_mode:
        progress_desc = "Classifying images"
    elif is_pdf_mode:
        progress_desc = "Classifying PDF pages"
    else:
        progress_desc = "Classifying responses"

    # Disable tqdm when progress_callback is provided (e.g., for Streamlit/GUI apps)
    use_tqdm = progress_callback is None
    for idx, item in enumerate(tqdm(items_to_process, desc=progress_desc, disable=not use_tqdm)):
        skipped_nan = False

        # Determine the display identifier and metadata for this item
        if is_image_mode and isinstance(item, tuple) and len(item) == 2:
            image_path, image_label = item
            display_id = image_label
            pdf_metadata = None
            image_metadata = {"image_path": image_path}
        elif is_pdf_mode and isinstance(item, tuple) and len(item) == 3:
            pdf_path, page_index, page_label = item
            display_id = page_label
            pdf_metadata = {"pdf_path": pdf_path, "page_index": page_index}
            image_metadata = None
        else:
            display_id = item
            pdf_metadata = None
            image_metadata = None

        # =================================================================
        # OCR PRE-PROCESSING: Extract text from images/PDFs before classifying
        # =================================================================
        if needs_ocr and not (not is_pdf_mode and not is_image_mode):
            ocr_text = None

            if is_image_mode and isinstance(item, tuple) and len(item) == 2:
                img_path, img_label = item
                img_data = _prepare_image_data(img_path, img_label)
                if img_data.get("error"):
                    ocr_text = ""
                else:
                    ocr_text, ocr_err = _ocr_extract_text(
                        cfg=_ocr_cfg, image_data=img_data, max_retries=max_retries
                    )
                    if ocr_err:
                        import sys
                        sys.stderr.write(f"[CatStack] OCR failed for {img_label}: {ocr_err}\n")
                        ocr_text = ""

            elif is_pdf_mode and isinstance(item, tuple) and len(item) == 3:
                p_path, p_idx, p_label = item
                # Try PyMuPDF text extraction first
                text_content, text_valid, text_err = _extract_page_text(p_path, p_idx)
                if text_valid and text_content and len(text_content.strip()) > 20:
                    ocr_text = text_content
                else:
                    # No extractable text — render as image and OCR
                    print(f"[CatStack] Page {p_label} has no extractable text. Using LLM-based OCR.")
                    pg_data = _prepare_page_data(
                        pdf_path=p_path,
                        page_index=p_idx,
                        page_label=p_label,
                        pdf_mode="image",
                        provider=_ocr_cfg["provider"],
                        pdf_dpi=pdf_dpi,
                    )
                    if pg_data.get("error"):
                        ocr_text = ""
                    else:
                        ocr_text, ocr_err = _ocr_extract_text(
                            cfg=_ocr_cfg, page_data=pg_data, max_retries=max_retries
                        )
                        if ocr_err:
                            import sys
                            sys.stderr.write(f"[CatStack] OCR failed for {p_label}: {ocr_err}\n")
                            ocr_text = ""

            # Replace the item with OCR-extracted text for classification
            if ocr_text is not None:
                _pre_ocr_item = item  # preserve original tuple for retry
                item = ocr_text
                # After OCR, this item is a plain text string so classify_single
                # will naturally route to the text classification path

        # Check for NaN (text mode only)
        if not is_pdf_mode and not is_image_mode and pd.isna(item):
            # Handle NaN - mark as skipped, bypass classification entirely
            skipped_nan = True
            model_results = {}
            # Build a clean aggregated result so downstream code doesn't
            # list every model as failed for a legitimately skipped row.
            skipped_aggregated = {
                "per_model": {},
                "consensus": {},
                "agreement": {},
                "failed_models": [],
                "missing_keys": {},
                "error": None,
            }
        else:
            # Classification across models
            model_results = {}
            if parallel:
                with ThreadPoolExecutor(max_workers=effective_workers) as executor:
                    if _raw_store is None:
                        futures = {
                            executor.submit(classify_single, cfg, item, _row=idx): cfg["sanitized_name"]
                            for cfg in model_configs
                        }
                    else:
                        _recs = {cfg["sanitized_name"]: _new_recorder() for cfg in model_configs}
                        futures = {
                            executor.submit(classify_single, cfg, item, _recs[cfg["sanitized_name"]], _row=idx): cfg["sanitized_name"]
                            for cfg in model_configs
                        }

                    for future in as_completed(futures):
                        model_name, json_result, error = future.result()
                        model_results[model_name] = (json_result, error)
                        if _raw_store is not None:
                            _raw_store.put_recorder(idx, model_name, _recs[futures[future]], json_result, error)

                        # Update progress (for multi-model detailed callbacks only)
                        completed_calls[0] += 1
            else:
                for cfg in model_configs:
                    if _raw_store is None:
                        model_name, json_result, error = classify_single(cfg, item, _row=idx)
                    else:
                        _rec = _new_recorder()
                        model_name, json_result, error = classify_single(cfg, item, _rec, _row=idx)
                        _raw_store.put_recorder(idx, model_name, _rec, json_result, error)
                    model_results[model_name] = (json_result, error)
                    completed_calls[0] += 1

        # Aggregate results with majority voting (skip for NaN rows)
        if skipped_nan:
            aggregated = skipped_aggregated
        else:
            aggregated = aggregate_results(
                model_results,
                categories,
                consensus_threshold,
                fail_strategy
            )

        # Build result entry
        result_entry = {
            "response": display_id,  # Page label for PDF, text for text mode
            "model_results": model_results,
            "aggregated": aggregated,
            "skipped": skipped_nan,
        }

        # Add PDF metadata if in PDF mode
        if pdf_metadata:
            result_entry["pdf_path"] = pdf_metadata["pdf_path"]
            result_entry["page_index"] = pdf_metadata["page_index"]

        # Add image metadata if in image mode
        if image_metadata:
            result_entry["image_path"] = image_metadata["image_path"]

        # Store the original item for retry logic
        result_entry["_original_item"] = item

        all_results.append(result_entry)

        # Call progress callback with simple item-level signature
        # This is for UI integrations (like Streamlit) that want per-item updates
        if progress_callback:
            try:
                # Try simple signature: (current_idx, total, item_label)
                progress_callback(idx, len(items_to_process), display_id)
            except TypeError:
                # Fallback: callback might expect keyword args (old signature)
                pass

        # Safety incremental save
        if safety:
            _save_partial_results(
                all_results,
                model_configs,
                categories,
                filename,
                save_directory,
                **_partial_saturation_kwargs(),
            )

        # Per-row delay to avoid rate limits when models share a provider
        if row_delay > 0 and idx < len(items_to_process) - 1:
            time.sleep(row_delay)

    # Retry logic for failed (row, model) pairs
    if batch_retries > 0:
        num_cats = len(categories)
        expected_keys = {str(i) for i in range(1, num_cats + 1)}

        for retry_num in range(1, batch_retries + 1):
            # Find all failed (row_idx, model_config) pairs
            failed_pairs = []
            for row_idx, result in enumerate(all_results):
                # Skip rows that were NaN inputs
                if result.get("skipped"):
                    continue
                # Check each model for this row
                for cfg in model_configs:
                    model_name = cfg["sanitized_name"]
                    json_str, error = result["model_results"].get(model_name, (None, "Missing"))
                    if error is not None:
                        failed_pairs.append((row_idx, cfg))
                    else:
                        # Check JSON parsing AND schema validation
                        if not classification_reply_is_usable(json_str, len(expected_keys)):
                            failed_pairs.append((row_idx, cfg))

            if not failed_pairs:
                break  # All successful, no retries needed

            print(f"\n[Batch retry {retry_num}/{batch_retries}] Retrying {len(failed_pairs)} failed (row, model) pairs...")

            # Wait before retrying
            if retry_delay > 0:
                time.sleep(retry_delay)

            # Retry failed pairs
            successes_this_round = 0
            if parallel:
                with ThreadPoolExecutor(max_workers=effective_workers) as executor:
                    if _raw_store is None:
                        futures = {
                            executor.submit(classify_single, cfg, all_results[row_idx]["_original_item"], _row=row_idx): (row_idx, cfg)
                            for row_idx, cfg in failed_pairs
                        }
                    else:
                        _recs = {(row_idx, cfg["sanitized_name"]): _new_recorder() for row_idx, cfg in failed_pairs}
                        futures = {
                            executor.submit(
                                classify_single, cfg, all_results[row_idx]["_original_item"],
                                _recs[(row_idx, cfg["sanitized_name"])], _row=row_idx,
                            ): (row_idx, cfg)
                            for row_idx, cfg in failed_pairs
                        }

                    for future in as_completed(futures):
                        row_idx, cfg = futures[future]
                        model_name, json_result, error = future.result()

                        # Update the result in place
                        all_results[row_idx]["model_results"][model_name] = (json_result, error)
                        if _raw_store is not None:
                            _raw_store.put_recorder(
                                row_idx, model_name, _recs[(row_idx, cfg["sanitized_name"])],
                                json_result, error,
                            )

                        if error is None:
                            # Verify JSON is valid and has correct schema
                            if classification_reply_is_usable(json_result, len(expected_keys)):
                                successes_this_round += 1
            else:
                for row_idx, cfg in failed_pairs:
                    if _raw_store is None:
                        model_name, json_result, error = classify_single(cfg, all_results[row_idx]["_original_item"], _row=row_idx)
                    else:
                        _rec = _new_recorder()
                        model_name, json_result, error = classify_single(cfg, all_results[row_idx]["_original_item"], _rec, _row=row_idx)
                        _raw_store.put_recorder(row_idx, model_name, _rec, json_result, error)
                    all_results[row_idx]["model_results"][model_name] = (json_result, error)
                    if error is None:
                        if classification_reply_is_usable(json_result, len(expected_keys)):
                            successes_this_round += 1

            # Recalculate aggregation for all affected rows
            affected_rows = set(row_idx for row_idx, _ in failed_pairs)
            for row_idx in affected_rows:
                all_results[row_idx]["aggregated"] = aggregate_results(
                    all_results[row_idx]["model_results"],
                    categories,
                    consensus_threshold,
                    fail_strategy
                )

            print(f"  -> {successes_this_round}/{len(failed_pairs)} pairs succeeded on retry")

            # Safety save after retry
            if safety:
                _save_partial_results(
                    all_results,
                    model_configs,
                    categories,
                    filename,
                    save_directory,
                    **_partial_saturation_kwargs(),
                )

            # Early exit if ALL retries failed (likely server down or out of credits)
            if successes_this_round == 0:
                print(f"  -> All retries failed. Stopping retry loop (possible server issue).")
                break

    # Print summary of filled/failed values
    total_filled = 0
    filled_by_model = {}
    total_schema_failures = 0
    failures_by_model = {}
    for result in all_results:
        if result.get("skipped"):
            continue
        agg = result["aggregated"]
        # Count missing keys that were filled with 0
        for model_name, count in agg.get("missing_keys", {}).items():
            total_filled += count
            filled_by_model[model_name] = filled_by_model.get(model_name, 0) + count
        # Count models that still failed after retries
        for model_name in agg.get("failed_models", []):
            total_schema_failures += 1
            failures_by_model[model_name] = failures_by_model.get(model_name, 0) + 1

    if total_filled > 0 or total_schema_failures > 0:
        print(f"\n--- Classification Quality Summary ---")
        if total_filled > 0:
            print(f"  Missing JSON keys filled with 0: {total_filled} values")
            for model_name, count in sorted(filled_by_model.items()):
                print(f"    {model_name}: {count} filled")
        if total_schema_failures > 0:
            print(f"  Schema failures (after retries): {total_schema_failures}")
            for model_name, count in sorted(failures_by_model.items()):
                print(f"    {model_name}: {count} failed rows")
        print()

    # Embedding tiebreaker: resolve true ties using centroids
    if embedding_tiebreaker_state is not None and len(model_configs) > 1:
        from ._tiebreaker import resolve_ties_with_centroids

        resolve_ties_with_centroids(
            all_results,
            categories,
            embedding_tiebreaker_state["model"],
            embedding_tiebreaker_state["threshold"],
            embedding_tiebreaker_state.get("min_centroid_size", 3),
        )

    # Build output DataFrames
    print("Building output DataFrames...")
    if _sat_cache is not None:
        print(f"[batch] saturation draws: {_sat_cache.hits:,} answered by the batch, "
              f"{_sat_cache.misses:,} first attempts sent live; {len(_sat_cache):,} batch "
              "replies unused")
    _sat_kwargs = ({"saturation_stats": _saturation_stats,
                    "saturation_keep_draws": saturation_keep_draws} if saturation else {})
    if _raw_store is None:
        return build_output_dataframes(
            all_results,
            model_configs,
            categories,
            filename,
            save_directory,
            **_sat_kwargs,
        )
    return build_output_dataframes(
        all_results,
        model_configs,
        categories,
        filename,
        save_directory,
        raw_capture=_raw_store,
        **_sat_kwargs,
    )


def build_output_dataframes(
    all_results: list,
    model_configs: list,
    categories: list,
    filename: str,
    save_directory: str,
    raw_capture=None,
    saturation_stats=None,
    saturation_keep_draws=False,
) -> dict:
    """
    Build the output DataFrames from classification results.

    With saturation_stats (classify(saturation=True)), each category cell holds the
    proportion of usable draws that assigned the category; see _saturation.py.

    Returns:
        Dict with "combined", "consensus", and per-model DataFrames
    """
    model_names = [cfg["sanitized_name"] for cfg in model_configs]
    num_categories = len(categories)

    # Check if any results have PDF metadata
    has_pdf_metadata = any(result.get("pdf_path") is not None for result in all_results)

    # Check if any results have image metadata
    has_image_metadata = any(result.get("image_path") is not None for result in all_results)

    # Initialize data structures
    combined_data = {
        "input_index": [],
        "input_data": [],
        "processing_status": [],
        "failed_models": [],
    }

    # Add PDF metadata columns if present
    if has_pdf_metadata:
        combined_data["pdf_path"] = []
        combined_data["page_index"] = []

    # Add image metadata columns if present
    if has_image_metadata:
        combined_data["image_path"] = []

    # Add columns for each model and each category
    for model_name in model_names:
        for i in range(1, num_categories + 1):
            combined_data[f"category_{i}_{model_name}"] = []

    # Add consensus and agreement columns
    for i in range(1, num_categories + 1):
        combined_data[f"category_{i}_consensus"] = []
        combined_data[f"category_{i}_agreement"] = []

    # Check if tiebreaker data exists
    has_tiebreaker = any(
        "tiebreaker_resolved" in result.get("aggregated", {})
        for result in all_results
        if not result.get("skipped")
    )
    if has_tiebreaker:
        for i in range(1, num_categories + 1):
            combined_data[f"category_{i}_resolved_by"] = []

    # Populate data
    for idx, result in enumerate(all_results):
        combined_data["input_index"].append(idx)
        # Full input_data (whitespace-collapsed). Truncating here breaks
        # downstream joins against gold-standard files and silently feeds
        # truncated text to any pipeline that reuses input_data as input.
        raw = result["response"]
        clean = " ".join(str(raw).split())  # collapse whitespace/newlines
        combined_data["input_data"].append(clean)
        aggregated = result["aggregated"]

        # Add PDF metadata if present
        if has_pdf_metadata:
            combined_data["pdf_path"].append(result.get("pdf_path", ""))
            combined_data["page_index"].append(result.get("page_index", ""))

        # Add image metadata if present
        if has_image_metadata:
            combined_data["image_path"].append(result.get("image_path", ""))

        # Determine processing status
        if result.get("skipped"):
            combined_data["processing_status"].append("skipped")
        elif aggregated["error"]:
            combined_data["processing_status"].append("error")
        elif aggregated["failed_models"]:
            combined_data["processing_status"].append("partial")
        else:
            combined_data["processing_status"].append("success")

        combined_data["failed_models"].append(
            ",".join(aggregated["failed_models"]) if aggregated["failed_models"] else ""
        )

        # Per-model results
        failed_set = set(aggregated.get("failed_models", []))
        is_skipped = result.get("skipped", False)
        for model_name in model_names:
            if is_skipped or model_name in failed_set:
                # Skipped (NaN input) or model failed — mark as NA
                # (matching _save_partial_results; without the skipped check,
                # rows never sent to any model came back as all-zero votes)
                for i in range(1, num_categories + 1):
                    combined_data[f"category_{i}_{model_name}"].append(None)
            else:
                parsed = aggregated["per_model"].get(model_name, {})
                for i in range(1, num_categories + 1):
                    key = str(i)
                    col_name = f"category_{i}_{model_name}"
                    value = parsed.get(key, "0")
                    try:
                        combined_data[col_name].append(int(value))
                    except (ValueError, TypeError):
                        combined_data[col_name].append(0)

        # Consensus results
        for i in range(1, num_categories + 1):
            key = str(i)
            consensus_val = aggregated["consensus"].get(key, None)
            agreement_val = aggregated["agreement"].get(key, None)

            if consensus_val is not None:
                try:
                    combined_data[f"category_{i}_consensus"].append(int(consensus_val))
                except (ValueError, TypeError):
                    combined_data[f"category_{i}_consensus"].append(None)
            else:
                combined_data[f"category_{i}_consensus"].append(None)

            combined_data[f"category_{i}_agreement"].append(agreement_val)

        # Resolved-by metadata (tiebreaker)
        if has_tiebreaker:
            tiebreaker_data = aggregated.get("tiebreaker_resolved", {})
            for i in range(1, num_categories + 1):
                key = str(i)
                combined_data[f"category_{i}_resolved_by"].append(
                    tiebreaker_data.get(key, "")
                )

    # Create combined DataFrame
    combined_df = pd.DataFrame(combined_data)

    # Convert category columns to Int64 (nullable integer)
    cat_cols = [c for c in combined_df.columns if c.startswith("category_") and not c.endswith("_agreement") and not c.endswith("_resolved_by")]
    for col in cat_cols:
        combined_df[col] = pd.to_numeric(combined_df[col], errors='coerce').astype('Int64')

    # Saturation: cells become proportions of draws (mean assignment rate)
    if saturation_stats is not None:
        from ._saturation import apply_saturation_proportions
        apply_saturation_proportions(combined_df, saturation_stats, model_names, num_categories,
                                     keep_draws=saturation_keep_draws)

    # Create consensus-only DataFrame
    consensus_cols = ["input_data", "processing_status", "failed_models"]
    # Add PDF columns if present
    if has_pdf_metadata:
        consensus_cols += ["pdf_path", "page_index"]
    # Add image columns if present
    if has_image_metadata:
        consensus_cols += ["image_path"]
    consensus_cols += [c for c in combined_df.columns if "_consensus" in c or "_agreement" in c or "_resolved_by" in c]
    consensus_df = combined_df[consensus_cols].copy()

    # Create per-model DataFrames
    output = {
        "combined": combined_df,
        "consensus": consensus_df,
    }

    for model_name in model_names:
        model_cols = ["input_data", "processing_status"]
        # Add PDF columns if present
        if has_pdf_metadata:
            model_cols += ["pdf_path", "page_index"]
        # Add image columns if present
        if has_image_metadata:
            model_cols += ["image_path"]
        model_cols += [c for c in combined_df.columns if f"_{model_name}" in c]
        output[model_name] = combined_df[model_cols].copy()

    # If only one model, simplify before saving (backward compatible with multi_class)
    if len(model_names) == 1:
        model_name = model_names[0]
        simplified_df = combined_df.copy()

        # Remove consensus/agreement/resolved_by/failed_models columns (redundant for single model)
        cols_to_drop = [c for c in simplified_df.columns if "_consensus" in c or "_agreement" in c or "_resolved_by" in c]
        if "failed_models" in simplified_df.columns:
            cols_to_drop.append("failed_models")
        simplified_df = simplified_df.drop(columns=cols_to_drop)

        # Rename category columns to remove model suffix: category_1_model_name -> category_1
        rename_map = {}
        for col in simplified_df.columns:
            if col.startswith(("category_", "saturation_")) and f"_{model_name}" in col:
                new_name = col.replace(f"_{model_name}", "")
                rename_map[col] = new_name
        simplified_df = simplified_df.rename(columns=rename_map)

        if raw_capture is not None:
            from ._raw_capture import attach_raw_columns
            attach_raw_columns(simplified_df, raw_capture, model_names)

        if filename:
            save_path = filename
            if save_directory:
                os.makedirs(save_directory, exist_ok=True)
                save_path = os.path.join(save_directory, filename)
            simplified_df.to_csv(save_path, index=False)
            print(f"\nCombined results saved to {save_path}")

        return simplified_df

    if raw_capture is not None:
        from ._raw_capture import attach_raw_columns
        attach_raw_columns(combined_df, raw_capture, model_names)

    # Multi-model: save the full combined DataFrame
    if filename:
        save_path = filename
        if save_directory:
            os.makedirs(save_directory, exist_ok=True)
            save_path = os.path.join(save_directory, filename)
        combined_df.to_csv(save_path, index=False)
        print(f"\nCombined results saved to {save_path}")

    # For multiple models, return the combined DataFrame (contains all model results + consensus)
    return combined_df


# Backward compatibility alias
multi_class_ensemble = classify_ensemble


# =============================================================================
# Summarization helpers
# =============================================================================

def _format_item_errors(errors: dict, multi_model: bool) -> str:
    """One row's failure reasons for the `error_message` column: the bare
    message for a single model, "model: message" pairs for an ensemble.
    Empty string when the row had no errors."""
    if not errors:
        return ""
    if not multi_model:
        return "; ".join(str(e) for e in errors.values())
    return "; ".join(f"{m}: {e}" for m, e in errors.items())


def _save_partial_summarize_results(all_results, model_configs, model_names, is_pdf_mode, filename, save_directory):
    """Save partial summarization results to CSV for safety/incremental saves."""
    rows = []
    for entry in all_results:
        item = entry["input_data"]
        if is_pdf_mode and isinstance(item, tuple) and len(item) == 3:
            pdf_path, page_index, page_label = item
            row = {
                "input_data": page_label,
                "pdf_path": pdf_path,
                "page_index": page_index,
            }
        elif isinstance(item, tuple) and len(item) == 2:
            # Image mode: item is (image_path, image_label)
            image_path, image_label = item
            row = {"input_data": image_label, "image_path": image_path}
        else:
            row = {"input_data": item}

        for model_name, json_str in entry["model_results"].items():
            is_valid, summary_text = extract_summary_from_json(json_str)
            if len(model_configs) > 1:
                row[f"summary_{model_name}"] = summary_text if is_valid else ""
            else:
                row["summary"] = summary_text if is_valid else ""

        if entry["errors"]:
            row["processing_status"] = "error" if all(
                not extract_summary_from_json(v)[1] for v in entry["model_results"].values()
            ) else "partial"
        else:
            row["processing_status"] = "success"
        row["error_message"] = _format_item_errors(entry["errors"], len(model_configs) > 1)

        rows.append(row)

    df = pd.DataFrame(rows)
    save_path = os.path.join(save_directory, filename) if save_directory else filename
    if save_directory:
        os.makedirs(save_directory, exist_ok=True)
    df.to_csv(save_path, index=False)


# =============================================================================
# Summarization Ensemble Function
# =============================================================================

def summarize_ensemble(
    input_data,
    api_key: str = None,
    input_description: str = "",
    summary_instructions: str = "",
    max_length: int = None,
    focus: str = None,
    user_model: str = "gpt-4o",
    model_source: str = "auto",
    pdf_mode: str = "image",
    pdf_dpi: int = 150,
    creativity: float = None,
    chain_of_thought: bool = False,
    context_prompt: bool = False,
    step_back_prompt: bool = False,
    max_retries: int = 5,
    batch_retries: int = 1,
    retry_delay: float = 1.0,
    row_delay: float = 0.0,
    fail_strategy: str = "partial",
    safety: bool = False,
    filename: str = None,
    save_directory: str = None,
    thinking_budget: int = 0,
    progress_callback: Optional[Callable] = None,
    # Multi-model parameters
    models: list = None,
    max_workers: int = None,
    parallel: bool = None,
    auto_download: bool = False,
    # New input_mode / input_type parameters
    input_mode: str = None,
    input_type: str = "auto",
) -> pd.DataFrame:
    """
    Summarize text or PDF inputs using LLMs with optional multi-model ensemble.

    Supports single-model and multi-model modes. In multi-model mode,
    summaries from all models are collected and synthesized into a consensus
    summary using an LLM. Input type is auto-detected from the data.

    Args:
        input_data: Data to summarize. Can be:
            - Text: list of strings, pandas Series, or single string
            - PDF: directory path, single PDF path, or list of PDF paths
        api_key: API key for single-model mode
        input_description: Description of what the content contains (provides context)
        summary_instructions: Specific summarization instructions (e.g., "bullet points")
        max_length: Maximum summary length in words
        focus: What to focus on (e.g., "main arguments", "emotional content")
        user_model: Model to use (default "gpt-4o")
        model_source: Provider - "auto", "openai", "anthropic", "google", etc.
        pdf_mode: PDF processing mode (only used for PDF input):
            - "image" (default): Render pages as images
            - "text": Extract text only
            - "both": Send both image and extracted text
        pdf_dpi: DPI for PDF page rendering (default 150)
        creativity: Temperature setting (None uses provider default)
        chain_of_thought: Enable step-by-step reasoning (default True)
        context_prompt: Add expert context prefix
        step_back_prompt: Enable step-back prompting
        max_retries: Max retries per API call
        batch_retries: Number of batch retry passes for failed items (default 1)
        retry_delay: Delay between retries in seconds
        row_delay: Delay in seconds between processing each row (default 0.0)
        fail_strategy: How to handle failures - "partial" (default) or "strict"
        thinking_budget: Token budget for extended thinking/reasoning (default 0)
        safety: Save progress after each item (requires filename)
        filename: Output CSV filename
        save_directory: Directory to save results
        progress_callback: Optional callback for progress updates
        models: For multi-model mode, list of (model, provider, api_key) tuples
        max_workers: Maximum parallel workers (default: min(len(models), 8))
        parallel: Controls concurrent vs sequential execution (None=auto-detect)
        auto_download: Auto-download missing Ollama models (default False)

    Returns:
        DataFrame with columns:
        - input_data: Original text or page label (for PDFs)
        - summary: Generated summary (or consensus summary for multi-model)
        - summary_<model>: Per-model summaries (multi-model only)
        - processing_status: "success", "error", "skipped"
        - failed_models: Comma-separated list (multi-model only)
        - pdf_path: Path to source PDF (PDF mode only)
        - page_index: Page number, 0-indexed (PDF mode only)

    Examples:
        >>> import cat_stack as cat
        >>>
        >>> # Single model text summarization
        >>> results = cat.summarize(
        ...     input_data=df['responses'],
        ...     description="Customer feedback",
        ...     api_key=api_key
        ... )
        >>>
        >>> # PDF summarization (auto-detected)
        >>> results = cat.summarize(
        ...     input_data="/path/to/pdfs/",
        ...     description="Research papers",
        ...     mode="image",
        ...     api_key=api_key
        ... )
        >>>
        >>> # Multi-model with synthesis
        >>> results = cat.summarize(
        ...     input_data=df['responses'],
        ...     models=[
        ...         ("gpt-4o", "openai", "sk-..."),
        ...         ("claude-sonnet-4-5-20250929", "anthropic", "sk-ant-..."),
        ...     ],
        ... )
    """
    # Safety validation
    if safety and filename is None:
        raise TypeError("filename is required when using safety=True.")

    # Resolve input mode and file type
    resolved_mode, file_type, resolve_warnings = _resolve_input_params(
        input_mode=input_mode,
        input_type=input_type,
        old_mode=pdf_mode,
        input_data=input_data,
    )
    for w in resolve_warnings:
        print(w)

    print(f"\nFile type detected: {file_type.upper()}")
    print(f"Input mode: {resolved_mode}")

    needs_ocr = (resolved_mode == "text" and file_type in ("image", "pdf"))
    is_pdf_mode = (file_type == 'pdf')
    is_image_mode = (file_type == 'image')

    # DOCX pre-processing
    if file_type == 'docx':
        print("Converting DOCX files to text...")
        input_data = _convert_docx_to_text(input_data)
        file_type = 'text'
        is_pdf_mode = False
        is_image_mode = False
        needs_ocr = False
        print(f"Converted to {len(input_data) if hasattr(input_data, '__len__') else 1} text item(s)")

    if is_pdf_mode:
        # Validate pdf_mode parameter
        pdf_mode = pdf_mode.lower()
        if pdf_mode not in {"image", "text", "both"}:
            raise ValueError(f"pdf_mode must be 'image', 'text', or 'both', got: {pdf_mode}")

        print(f"PDF processing mode: {pdf_mode}")

        # Load PDF files
        pdf_files = _load_pdf_files(input_data)

        # Extract all pages from all PDFs
        all_pages = []
        for pdf_path in pdf_files:
            pages = _get_pdf_pages(pdf_path)
            all_pages.extend(pages)

        if not all_pages:
            raise ValueError("No pages found in the provided PDF files.")

        items_to_process = all_pages
        print(f"Total PDF pages to summarize: {len(items_to_process)}")
    elif file_type == 'image':
        # IMAGE MODE: Load images
        print(f"Loading images...")
        image_files = _load_image_files(input_data)
        if not image_files:
            raise ValueError("No images found in the provided input.")
        items_to_process = [
            (img_path, os.path.splitext(os.path.basename(img_path))[0])
            for img_path in image_files
        ]
        print(f"Total images to summarize: {len(items_to_process)}")
    else:
        # TEXT MODE: Normalize input to list
        print(f"\nInput type detected: TEXT")
        if isinstance(input_data, str):
            input_data = [input_data]
        elif hasattr(input_data, 'tolist'):
            input_data = input_data.tolist()
        else:
            input_data = list(input_data)

        items_to_process = input_data
        print(f"Total texts to summarize: {len(items_to_process)}")

    # Normalize model input to list of tuples
    models = normalize_model_input(user_model, api_key, model_source, models)

    # Validate and prepare model configs
    print(f"Validating {len(models)} model configuration(s)...")
    model_configs = prepare_model_configs(models, auto_download=auto_download)

    if not model_configs:
        raise ValueError("No valid model configurations found.")

    model_names = [cfg["sanitized_name"] for cfg in model_configs]
    print(f"\nModels to use:")
    for cfg in model_configs:
        print(f"  - {cfg['model']} ({cfg['provider']}) -> column suffix: {cfg['sanitized_name']}")

    # Build JSON schemas per provider (for summary output)
    json_schemas = {}
    for cfg in model_configs:
        provider = cfg["provider"]
        include_additional = provider != "google"
        json_schemas[cfg["sanitized_name"]] = build_summary_json_schema(include_additional)

    # Example JSON for prompt
    example_json = '{"summary": "Your summary here"}'

    # Gather step-back insights if enabled
    stepback_insights = {}
    if step_back_prompt:
        print("\nGathering step-back insights...")
        focus_clause = f" with a focus on {focus}" if focus else ""
        stepback_prompt = (
            f"What are the key factors to consider when summarizing text{focus_clause}?"
        )
        stepback_insights = gather_stepback_insights(model_configs, stepback_prompt)

    # Initialize results storage
    all_results = []  # List of dicts, one per input item
    failed_pairs = []  # List of (idx, model_name) pairs that failed

    # Define the summarization function for a single item
    def summarize_single_item(item, idx, cfg):
        """Summarize a single text item or PDF page with a single model."""
        model_name = cfg["sanitized_name"]

        # Determine if this is a PDF page or text
        if is_pdf_mode and isinstance(item, tuple) and len(item) == 3:
            # PDF mode: item is (pdf_path, page_index, page_label)
            pdf_path, page_index, page_label = item

            try:
                # Prepare page data based on mode and provider
                page_data = _prepare_page_data(
                    pdf_path=pdf_path,
                    page_index=page_index,
                    page_label=page_label,
                    pdf_mode=pdf_mode,
                    provider=cfg["provider"],
                    pdf_dpi=pdf_dpi,
                )

                # Check for extraction errors
                if page_data.get("error"):
                    return (model_name, '{"summary": ""}', page_data["error"])

                # Build PDF summarization prompt
                messages = build_pdf_summarization_prompt(
                    page_data=page_data,
                    input_description=input_description,
                    summary_instructions=summary_instructions,
                    max_length=max_length,
                    focus=focus,
                    provider=cfg["provider"],
                    pdf_mode=pdf_mode,
                    chain_of_thought=chain_of_thought,
                    context_prompt=context_prompt,
                    step_back_prompt=step_back_prompt,
                    stepback_insights=stepback_insights,
                    # Raw model name — gather_stepback_insights keys the dict
                    # by cfg["model"]; the sanitized name never matches.
                    model_name=cfg["model"],
                )

                # Create client and make API call
                client = UnifiedLLMClient(
                    provider=cfg["provider"],
                    api_key=cfg["api_key"],
                    model=cfg["model"],
                )

                json_schema = json_schemas[model_name]

                # Resolve thinking_budget for this provider
                effective_thinking = thinking_budget if cfg["provider"] in ("google", "openai", "anthropic", "huggingface", "huggingface-together") else None

                # Handle Google multimodal differently
                if cfg["provider"] == "google" and pdf_mode != "text":
                    response, error = _call_google_multimodal(
                        client=client,
                        messages=messages,
                        json_schema=json_schema,
                        creativity=creativity,
                        thinking_budget=effective_thinking or 0,
                        max_retries=max_retries,
                    )
                else:
                    response, error = client.complete(
                        messages=messages,
                        json_schema=json_schema,
                        creativity=creativity,
                        thinking_budget=effective_thinking,
                        max_retries=max_retries,
                    )

                if error:
                    return (model_name, '{"summary": ""}', error)

                # Read the summary; an unreadable reply is an error (retried,
                # reported), never a silent empty summary
                json_str, parse_error = _parse_summary_reply(response)
                return (model_name, json_str, parse_error)

            except Exception as e:
                error_msg = str(e)
                return (model_name, '{"summary": ""}', error_msg)

        elif is_image_mode and isinstance(item, tuple) and len(item) == 2:
            # IMAGE MODE: item is (image_path, image_label)
            image_path, image_label = item

            try:
                image_data = _prepare_image_data(image_path, image_label)
                if image_data.get("error"):
                    return (model_name, '{"summary": ""}', image_data["error"])

                messages = build_image_summarization_prompt(
                    image_data=image_data,
                    input_description=input_description,
                    summary_instructions=summary_instructions,
                    max_length=max_length,
                    focus=focus,
                    provider=cfg["provider"],
                    chain_of_thought=chain_of_thought,
                    context_prompt=context_prompt,
                    step_back_prompt=step_back_prompt,
                    stepback_insights=stepback_insights,
                    # Raw model name — gather_stepback_insights keys the dict
                    # by cfg["model"]; the sanitized name never matches.
                    model_name=cfg["model"],
                )

                client = UnifiedLLMClient(
                    provider=cfg["provider"],
                    api_key=cfg["api_key"],
                    model=cfg["model"],
                )

                json_schema = json_schemas[model_name]
                effective_thinking = thinking_budget if cfg["provider"] in ("google", "openai", "anthropic", "huggingface", "huggingface-together") else None

                if cfg["provider"] == "google":
                    response, error = _call_google_multimodal(
                        client=client,
                        messages=messages,
                        json_schema=json_schema,
                        creativity=creativity,
                        thinking_budget=effective_thinking or 0,
                        max_retries=max_retries,
                    )
                else:
                    response, error = client.complete(
                        messages=messages,
                        json_schema=json_schema,
                        creativity=creativity,
                        thinking_budget=effective_thinking,
                        max_retries=max_retries,
                    )

                if error:
                    return (model_name, '{"summary": ""}', error)

                json_str, parse_error = _parse_summary_reply(response)
                return (model_name, json_str, parse_error)

            except Exception as e:
                return (model_name, '{"summary": ""}', str(e))

        else:
            # TEXT MODE: Original text handling
            # Skip empty/null items
            if item is None or (isinstance(item, str) and not item.strip()) or pd.isna(item):
                return (model_name, '{"summary": ""}', "skipped")

            try:
                # Build the prompt
                messages = build_text_summarization_prompt(
                    response_text=str(item),
                    input_description=input_description,
                    summary_instructions=summary_instructions,
                    max_length=max_length,
                    focus=focus,
                    chain_of_thought=chain_of_thought,
                    context_prompt=context_prompt,
                    step_back_prompt=step_back_prompt,
                    stepback_insights=stepback_insights,
                    # Raw model name — gather_stepback_insights keys the dict
                    # by cfg["model"]; the sanitized name never matches.
                    model_name=cfg["model"],
                )

                # Create client and make API call
                client = UnifiedLLMClient(
                    provider=cfg["provider"],
                    api_key=cfg["api_key"],
                    model=cfg["model"],
                )

                json_schema = json_schemas[model_name]

                # Resolve thinking_budget for this provider
                effective_thinking = thinking_budget if cfg["provider"] in ("google", "openai", "anthropic", "huggingface", "huggingface-together") else None

                response, error = client.complete(
                    messages=messages,
                    json_schema=json_schema,
                    creativity=creativity,
                    thinking_budget=effective_thinking,
                    max_retries=max_retries,
                )

                if error:
                    return (model_name, '{"summary": ""}', error)

                # Read the summary; an unreadable reply is an error (retried,
                # reported), never a silent empty summary
                json_str, parse_error = _parse_summary_reply(response)
                return (model_name, json_str, parse_error)

            except Exception as e:
                error_msg = str(e)
                return (model_name, '{"summary": ""}', error_msg)

    # Select OCR model config if needed
    _ocr_cfg = None
    if needs_ocr:
        _text_only_providers = {"ollama"}
        for cfg in model_configs:
            if cfg["provider"] not in _text_only_providers:
                _ocr_cfg = cfg
                break
        if _ocr_cfg is None:
            raise ValueError(
                "input_mode='text' on image/PDF input requires OCR, but no multimodal-capable "
                "model is available. Add a cloud provider model (OpenAI, Anthropic, Google, etc.)."
            )

    # Process all items
    if needs_ocr:
        progress_desc = "OCR + Summarizing" + (" images" if is_image_mode else " PDF pages")
    elif is_pdf_mode:
        progress_desc = "Summarizing PDF pages"
    elif is_image_mode:
        progress_desc = "Summarizing images"
    else:
        progress_desc = "Summarizing texts"
    print(f"\n{progress_desc}...")

    # Auto-resolve parallel mode: sequential for all-local (Ollama), parallel otherwise
    if parallel is None:
        all_local = all(cfg["provider"] == "ollama" for cfg in model_configs)
        parallel = not all_local

    # Determine number of workers
    effective_workers = max_workers or min(len(model_configs), 8)

    # Progress tracking
    total_items = len(items_to_process)

    for idx, item in enumerate(tqdm(items_to_process, desc=progress_desc)):
        original_item = item  # preserve for metadata extraction
        # When a PDF item goes through text-mode OCR, save the extracted
        # text so the per-model synthesis step (_synthesize_summaries) can
        # ground its consensus on the actual page content, not just the
        # page label. None when item isn't a PDF or no text was extracted
        # (visual-mode PDFs); synthesis falls back to page_label in those
        # cases.
        extracted_page_text: str | None = None

        # OCR pre-processing: extract text from images/PDFs before summarizing
        if needs_ocr:
            ocr_text = None

            if is_image_mode and isinstance(item, tuple) and len(item) == 2:
                img_path, img_label = item
                img_data = _prepare_image_data(img_path, img_label)
                if img_data.get("error"):
                    ocr_text = ""
                else:
                    ocr_text, ocr_err = _ocr_extract_text(
                        cfg=_ocr_cfg, image_data=img_data, max_retries=max_retries
                    )
                    if ocr_err:
                        import sys
                        sys.stderr.write(f"[CatStack] OCR failed for {img_label}: {ocr_err}\n")
                        ocr_text = ""

            elif is_pdf_mode and isinstance(item, tuple) and len(item) == 3:
                p_path, p_idx, p_label = item
                text_content, text_valid, text_err = _extract_page_text(p_path, p_idx)
                if text_valid and text_content and len(text_content.strip()) > 20:
                    ocr_text = text_content
                else:
                    print(f"[CatStack] Page {p_label} has no extractable text. Using LLM-based OCR.")
                    pg_data = _prepare_page_data(
                        pdf_path=p_path,
                        page_index=p_idx,
                        page_label=p_label,
                        pdf_mode="image",
                        provider=_ocr_cfg["provider"],
                        pdf_dpi=pdf_dpi,
                    )
                    if pg_data.get("error"):
                        ocr_text = ""
                    else:
                        ocr_text, ocr_err = _ocr_extract_text(
                            cfg=_ocr_cfg, page_data=pg_data, max_retries=max_retries
                        )
                        if ocr_err:
                            import sys
                            sys.stderr.write(f"[CatStack] OCR failed for {p_label}: {ocr_err}\n")
                            ocr_text = ""

            if ocr_text is not None:
                item = ocr_text
                # Only PDF items use this in synthesis; image items have
                # their own metadata flow and synthesis already gets the
                # OCR'd text via input_data for non-PDF cases.
                if is_pdf_mode and isinstance(original_item, tuple) and len(original_item) == 3:
                    extracted_page_text = ocr_text

        item_results = {}
        item_errors = {}

        # Process with each model (in parallel if enabled, sequential otherwise)
        if parallel and len(model_configs) > 1:
            with ThreadPoolExecutor(max_workers=effective_workers) as executor:
                futures = {
                    executor.submit(summarize_single_item, item, idx, cfg): cfg["sanitized_name"]
                    for cfg in model_configs
                }

                for future in as_completed(futures):
                    model_name, json_result, error = future.result()
                    item_results[model_name] = json_result
                    if error and error != "skipped":
                        item_errors[model_name] = error
                        failed_pairs.append((idx, model_name))
        else:
            for cfg in model_configs:
                model_name, json_result, error = summarize_single_item(item, idx, cfg)
                item_results[model_name] = json_result
                if error and error != "skipped":
                    item_errors[model_name] = error
                    failed_pairs.append((idx, model_name))

        # Store results for this item (use original_item to preserve metadata tuples)
        result_entry = {
            "idx": idx,
            "input_data": original_item,
            "model_results": item_results,
            "errors": item_errors,
            "page_text": extracted_page_text,
            # The item actually summarized (post-OCR text when input_mode="text"
            # replaced the tuple). Batch retries must reuse THIS, not the raw
            # items_to_process entry, or a retried row is re-summarized visually
            # in a mode the user disabled.
            "_retry_item": item,
        }
        all_results.append(result_entry)

        # Safety: incremental save after each item
        if safety:
            _save_partial_summarize_results(all_results, model_configs, model_names, is_pdf_mode, filename, save_directory)

        # Progress callback
        if progress_callback:
            progress_callback(idx + 1, total_items)

        # Row delay
        if row_delay > 0 and idx < len(items_to_process) - 1:
            time.sleep(row_delay)

    # Batch retries for failed pairs
    for retry_pass in range(batch_retries):
        if not failed_pairs:
            break

        print(f"\n[Batch retry {retry_pass + 1}/{batch_retries}] Retrying {len(failed_pairs)} failed (row, model) pairs...")
        time.sleep(retry_delay)

        retry_success = 0
        still_failed = []

        for idx, model_name in failed_pairs:
            cfg = next((c for c in model_configs if c["sanitized_name"] == model_name), None)
            if not cfg:
                continue

            item = all_results[idx].get("_retry_item", items_to_process[idx])
            model_name_result, json_result, error = summarize_single_item(item, idx, cfg)

            if error and error != "skipped":
                still_failed.append((idx, model_name))
                # Keep the latest reason so the output reports what the
                # final attempt actually hit.
                all_results[idx]["errors"][model_name] = error
            else:
                # Update the stored result
                all_results[idx]["model_results"][model_name] = json_result
                if model_name in all_results[idx]["errors"]:
                    del all_results[idx]["errors"][model_name]
                retry_success += 1

        failed_pairs = still_failed
        print(f"  -> {retry_success}/{len(failed_pairs) + retry_success} pairs succeeded on retry")

        # Safety: save after each batch retry pass
        if safety:
            _save_partial_summarize_results(all_results, model_configs, model_names, is_pdf_mode, filename, save_directory)

    # Build output DataFrame
    print("\nBuilding output DataFrame...")

    rows = []
    for entry in all_results:
        # Handle PDF mode: extract metadata from tuple
        item = entry["input_data"]
        if is_pdf_mode and isinstance(item, tuple) and len(item) == 3:
            pdf_path, page_index, page_label = item
            row = {
                "input_index": entry["idx"],
                "input_data": page_label,
                "pdf_path": pdf_path,
                "page_index": page_index,
            }
            # Prefer the OCR'd page text captured during summarization (text-mode PDFs).
            # Visual-mode PDFs have no extracted text — fall back to the page label so
            # synthesis still has *something* to anchor on (prior behavior).
            original_text_for_synthesis = entry.get("page_text") or page_label
        elif is_image_mode and isinstance(item, tuple) and len(item) == 2:
            # IMAGE MODE: item is (image_path, image_label) — surface the label
            # and path instead of the tuple repr.
            image_path, image_label = item
            row = {
                "input_index": entry["idx"],
                "input_data": image_label,
                "image_path": image_path,
            }
            original_text_for_synthesis = image_label
        else:
            # Truncate input_data for readability; add input_index for joining.
            # Truncation is intentional HERE (summarize): inputs can be whole
            # documents/PDF pages, and full text would bloat the output and the
            # synthesis context. classify()'s writer (build_output_dataframes)
            # deliberately does NOT truncate — survey-length inputs there are
            # reused for downstream joins. See repo TODO for the permanent
            # per-function input_data design (preview + stable join key).
            clean = " ".join(str(item).split())  # collapse whitespace/newlines
            preview = clean[:100] + "..." if len(clean) > 100 else clean
            row = {
                "input_index": entry["idx"],
                "input_data": preview,
            }
            original_text_for_synthesis = item

        # Extract summaries from each model
        summaries = {}
        has_errors = bool(entry["errors"])
        for model_name, json_str in entry["model_results"].items():
            is_valid, summary_text = extract_summary_from_json(json_str)
            if is_valid:
                summaries[model_name] = summary_text
            else:
                summaries[model_name] = ""

        # fail_strategy="strict": blank out results if any model failed
        if fail_strategy == "strict" and has_errors:
            summaries = {k: "" for k in summaries}

        # For multi-model: synthesize consensus
        if len(model_configs) > 1:
            # Add individual model summaries
            for model_name in model_names:
                row[f"summary_{model_name}"] = summaries.get(model_name, "")

            # Synthesize consensus summary using the first successful model
            valid_summaries = {k: v for k, v in summaries.items() if v}
            if valid_summaries:
                # Use the first model config for synthesis
                synthesis_cfg = model_configs[0]
                consensus = _synthesize_summaries(
                    summaries=valid_summaries,
                    original_text=str(original_text_for_synthesis),
                    synthesis_config=synthesis_cfg,
                    max_retries=max_retries,
                )
                row["summary"] = consensus
            else:
                row["summary"] = ""

            # Track failed models
            row["failed_models"] = ",".join(entry["errors"].keys()) if entry["errors"] else ""

        else:
            # Single model: just use the summary directly
            model_name = model_names[0]
            row["summary"] = summaries.get(model_name, "")

        # Processing status
        if all(not s for s in summaries.values()):
            # For PDF mode, check if it's a valid tuple (never skip PDFs)
            if is_pdf_mode:
                row["processing_status"] = "error"
            elif item is None or (isinstance(item, str) and not item.strip()) or (
                not isinstance(item, (tuple, list, str)) and pd.isna(item)
            ):
                # Same skip predicate as summarize_single_item — without the
                # pd.isna clause, float-NaN inputs were labeled "error".
                row["processing_status"] = "skipped"
            else:
                row["processing_status"] = "error"
        elif any(not s for s in summaries.values()):
            row["processing_status"] = "partial"
        else:
            row["processing_status"] = "success"

        # Why a row failed: previously collected per item but never written
        # out, so failures were silent (status "error", no reason).
        row["error_message"] = _format_item_errors(entry["errors"], len(model_configs) > 1)

        rows.append(row)

    df = pd.DataFrame(rows)

    n_failed = int((df["error_message"] != "").sum()) if "error_message" in df else 0
    if n_failed:
        first = df.loc[df["error_message"] != "", "error_message"].iloc[0]
        print(f"\n[CatLLM] WARNING: {n_failed} of {len(df)} item(s) had errors "
              f"(see the error_message column). First error: {first}")

    # Save to file if requested
    if filename:
        save_path = os.path.join(save_directory, filename) if save_directory else filename
        df.to_csv(save_path, index=False)
        print(f"\nResults saved to: {save_path}")

    return df


def _synthesize_summaries(
    summaries: dict,
    original_text: str,
    synthesis_config: dict,
    max_retries: int = 3,
) -> str:
    """
    Synthesize multiple model summaries into one consensus summary.

    Args:
        summaries: Dict of {model_name: summary_text}
        original_text: The original text that was summarized
        synthesis_config: Model config to use for synthesis
        max_retries: Max retries for synthesis call

    Returns:
        Synthesized consensus summary string
    """
    if len(summaries) == 1:
        return list(summaries.values())[0]

    # Build synthesis prompt
    summaries_text = "\n".join([
        f"- {model}: \"{summary}\""
        for model, summary in summaries.items()
    ])

    # Truncate original text if too long
    max_original_len = 500
    original_display = original_text[:max_original_len]
    if len(original_text) > max_original_len:
        original_display += "..."

    synthesis_prompt = f"""You are synthesizing multiple AI-generated summaries of the same text into one optimal summary.

Original text: "{original_display}"

Summaries from different models:
{summaries_text}

Create a single, comprehensive summary that captures the best insights from all summaries.
Resolve any contradictions by focusing on accuracy.

Provide your answer in JSON format: {{"summary": "your synthesized summary"}}"""

    try:
        client = UnifiedLLMClient(
            provider=synthesis_config["provider"],
            api_key=synthesis_config["api_key"],
            model=synthesis_config["model"],
        )

        json_schema = build_summary_json_schema(
            include_additional_properties=synthesis_config["provider"] != "google"
        )

        response, _err = client.complete(
            messages=[{"role": "user", "content": synthesis_prompt}],
            json_schema=json_schema,
            creativity=0.3,  # Low creativity for synthesis
            max_retries=max_retries,
        )

        json_str, _ = _parse_summary_reply(response)
        is_valid, summary = extract_summary_from_json(json_str)

        if is_valid:
            return summary
        else:
            # Fallback: return the longest summary
            return max(summaries.values(), key=len)

    except Exception as e:
        print(f"Warning: Synthesis failed ({e}), using longest summary as fallback")
        return max(summaries.values(), key=len)
