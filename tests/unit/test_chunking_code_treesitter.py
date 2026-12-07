# tests/unit/test_chunking_code_treesitter.py
import importlib.util
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest

from perspicacite.models.papers import Paper, PaperSource
from perspicacite.pipeline import chunking_code


def _paper():
    return Paper(id="github:o/r@abc:f.go", title="t", abstract="", source=PaperSource.BIBTEX)


def test_constant_is_false_when_dep_missing():
    # Treat as a runtime probe — the constant equals importability. Mirror the
    # probe's own resolution order: either parser pack satisfies it.
    expected = (
        importlib.util.find_spec("tree_sitter_language_pack") is not None
        or importlib.util.find_spec("tree_sitter_languages") is not None
    )
    assert expected == chunking_code.HAS_TREE_SITTER


def test_resolver_supports_language_pack_1_x(monkeypatch):
    parser_factory = Mock()
    language_pack = ModuleType("tree_sitter_language_pack")
    language_pack.get_parser = parser_factory
    monkeypatch.setitem(sys.modules, "tree_sitter_language_pack", language_pack)
    monkeypatch.setattr(chunking_code, "_distribution_version", lambda _: "1.8.1")

    backend = chunking_code._resolve_ts_get_parser()

    assert backend.get_parser is parser_factory
    assert backend.package_name == "tree-sitter-language-pack"
    assert backend.package_version == "1.8.1"


def test_resolver_supports_language_pack_2_x_cache_only(monkeypatch):
    language = object()
    parser = object()
    pack = SimpleNamespace(language_cache_only=Mock(return_value=language))
    language_pack = ModuleType("tree_sitter_language_pack")
    language_pack.pack_with_config = Mock(return_value=pack)
    tree_sitter = ModuleType("tree_sitter")
    tree_sitter.Parser = Mock(return_value=parser)
    monkeypatch.setitem(sys.modules, "tree_sitter_language_pack", language_pack)
    monkeypatch.setitem(sys.modules, "tree_sitter", tree_sitter)
    monkeypatch.setattr(chunking_code, "_distribution_version", lambda _: "2.0.0")

    backend = chunking_code._resolve_ts_get_parser()

    assert backend.get_parser("go") is parser
    pack.language_cache_only.assert_called_once_with("go")
    tree_sitter.Parser.assert_called_once_with(language)
    assert backend.package_version == "2.0.0"


def test_resolver_returns_none_when_no_package_is_installed(monkeypatch):
    monkeypatch.setitem(sys.modules, "tree_sitter_language_pack", None)
    monkeypatch.setitem(sys.modules, "tree_sitter_languages", None)

    assert chunking_code._resolve_ts_get_parser() is None


def test_installed_unusable_package_warns_once_with_version(monkeypatch):
    language_pack = ModuleType("tree_sitter_language_pack")
    monkeypatch.setitem(sys.modules, "tree_sitter_language_pack", language_pack)
    monkeypatch.setitem(sys.modules, "tree_sitter_languages", None)
    monkeypatch.setattr(chunking_code, "_distribution_version", lambda _: "2.0.0")
    warning = Mock()
    monkeypatch.setattr(chunking_code.logger, "warning", warning)
    monkeypatch.setattr(chunking_code, "_TS_UNUSABLE_WARNING_EMITTED", False)

    assert chunking_code._resolve_ts_get_parser() is None
    assert chunking_code._resolve_ts_get_parser() is None

    warning.assert_called_once()
    fields = warning.call_args.kwargs
    assert fields["package"] == "tree-sitter-language-pack"
    assert fields["version"] == "2.0.0"
    assert "parser API" in fields["reason"]


@pytest.mark.skipif(
    not chunking_code.HAS_TREE_SITTER,
    reason="no tree-sitter parser pack installed",
)
def test_go_function_extracted():
    src = (
        "package main\n\n"
        "func Hello(name string) string {\n"
        "    return \"hi \" + name\n"
        "}\n"
    )
    chunks = chunking_code._chunk_treesitter(
        src, _paper(), file_path="f.go", language="go"
    )
    assert chunks is not None
    names = [c.metadata.symbol_name for c in chunks]
    assert "Hello" in names


def test_returns_none_when_dep_unavailable_and_caller_falls_back():
    # When the dep isn't installed, _chunk_treesitter must return None
    # so the dispatcher can fall through to the splitter.
    if chunking_code.HAS_TREE_SITTER:
        pytest.skip("dep present; this guard is only meaningful when absent")
    out = chunking_code._chunk_treesitter(
        "func F() {}\n", _paper(), file_path="f.go", language="go"
    )
    assert out is None


def test_cached_grammar_failure_warns_once_and_falls_back(monkeypatch):
    parser_error = RuntimeError("grammar is not present in the parser cache")
    backend = SimpleNamespace(
        get_parser=Mock(side_effect=parser_error),
        package_name="tree-sitter-language-pack",
        package_version="2.0.0",
    )
    warning = Mock()
    monkeypatch.setattr(chunking_code, "_TS_BACKEND", backend)
    monkeypatch.setattr(chunking_code, "_TS_GET_PARSER", backend.get_parser)
    monkeypatch.setattr(chunking_code, "HAS_TREE_SITTER", True)
    monkeypatch.setattr(chunking_code, "_TS_UNUSABLE_WARNING_EMITTED", False)
    monkeypatch.setattr(chunking_code.logger, "warning", warning)

    for _ in range(2):
        result = chunking_code._chunk_treesitter(
            "func F() {}\n", _paper(), file_path="f.go", language="go"
        )
        assert result is None

    warning.assert_called_once()
    fields = warning.call_args.kwargs
    assert fields["package"] == "tree-sitter-language-pack"
    assert fields["version"] == "2.0.0"
    assert "parser cache" in fields["reason"]
