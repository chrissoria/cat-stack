"""By default classify() never installs the JSON formatter's packages (~1.5 GB)
or downloads its model (~1 GB)."""

from unittest.mock import patch

import pytest

import catstack
import catstack._formatter as fmt


def _never(*a, **k):
    raise AssertionError("tried to install, download or load the formatter")


@pytest.fixture
def no_downloads(monkeypatch):
    monkeypatch.setattr(fmt, "_install_dependencies", _never)
    monkeypatch.setattr(fmt, "ensure_formatter_available", _never)
    monkeypatch.setattr(fmt, "load_formatter", _never)


def _classify(reply="not json at all", **kw):
    def fake_complete(self, messages, **_):
        return reply, None

    base = dict(input_data=["a"], categories=["Job", "Family"], add_other=False,
                check_verbosity=False, max_retries=1, json_retries=0, batch_retries=0)
    base.update(kw)
    with patch("cat_stack._providers.UnifiedLLMClient.complete", fake_complete), \
         patch("catstack.text_functions_ensemble.check_ollama_running", return_value=True), \
         patch("catstack.text_functions_ensemble.check_ollama_model", return_value=True):
        return catstack.classify(**base)


OLLAMA = dict(user_model="qwen2.5:7b", model_source="ollama")
TWO_STEP = dict(user_model="gpt-4o-mini", api_key="k", two_step_classify=True)
PLAIN = dict(user_model="gpt-4o-mini", api_key="k")


@pytest.mark.parametrize("kw", [OLLAMA, TWO_STEP, PLAIN])
@pytest.mark.parametrize("deps,model", [(False, False), (True, False), (False, True)])
def test_default_downloads_nothing(no_downloads, monkeypatch, capsys, kw, deps, model):
    monkeypatch.setattr(fmt, "_deps_on_disk", lambda: deps)
    monkeypatch.setattr(fmt, "_check_dependencies_installed", lambda: deps)
    monkeypatch.setattr(fmt, "_is_model_cached", lambda: model)
    df = _classify(**kw)
    assert len(df) == 1
    if kw is not PLAIN:
        assert "json_formatter=True" in capsys.readouterr().out


def test_already_installed_formatter_is_still_used(monkeypatch):
    calls = []
    monkeypatch.setattr(fmt, "_deps_on_disk", lambda: True)
    monkeypatch.setattr(fmt, "_is_model_cached", lambda: True)
    monkeypatch.setattr(fmt, "ensure_formatter_available", lambda: calls.append(1) or True)
    monkeypatch.setattr(fmt, "load_formatter", lambda: (None, None, "cpu"))
    monkeypatch.setattr(fmt, "run_formatter", lambda *a, **k: '{"1":"1","2":"0"}')
    _classify(**OLLAMA)
    assert calls


@pytest.mark.parametrize("deps,model,expected", [
    (True, True, "approved"), (True, False, "declined"), (False, False, "declined")])
def test_enter_means_no_when_something_would_be_downloaded(monkeypatch, deps, model, expected):
    monkeypatch.setattr(fmt, "_install_dependencies", _never)
    monkeypatch.setattr(fmt, "_check_dependencies_installed", lambda: deps)
    monkeypatch.setattr(fmt, "_is_model_cached", lambda: model)
    with patch("sys.stdin.isatty", return_value=True), patch("builtins.input", return_value=""):
        assert fmt._prompt_formatter_consent("m") == expected
