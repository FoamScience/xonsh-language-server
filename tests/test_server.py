from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from lsprotocol import types as lsp

import xonsh_lsp.server as server_module


@pytest.fixture
def document():
    return SimpleNamespace(source="MyClass()\nls -la\n", path="/test/file.xsh", version=1)


@pytest.fixture
def backend():
    backend = SimpleNamespace()
    backend.get_semantic_tokens = AsyncMock(
        return_value=lsp.SemanticTokens(data=[0, 0, 7, 5, 0])
    )
    backend.get_semantic_tokens_range = AsyncMock(
        return_value=lsp.SemanticTokens(data=[0, 0, 7, 5, 0])
    )
    return backend


@pytest.fixture(autouse=True)
def _enable_semantic_tokens(monkeypatch):
    # Semantic tokens are off by default in production; the existing tests
    # exercise the handler logic, so flip the flag on for each test here.
    monkeypatch.setattr(server_module.server, "_semantic_tokens_enabled", True)


@pytest.mark.asyncio
async def test_semantic_tokens_full_uses_python_backend(
    monkeypatch,
    document,
    backend,
):
    # Given
    monkeypatch.setattr(server_module.server, "get_document", lambda uri: document)
    monkeypatch.setattr(server_module.server, "python_backend", backend)
    monkeypatch.setattr(
        server_module.server.parser,
        "get_semantic_tokens",
        lambda *args, **kwargs: None,
        raising=False,
    )

    # When
    result = await server_module.semantic_tokens_full(
        lsp.SemanticTokensParams(
            text_document=lsp.TextDocumentIdentifier(uri="file:///test/file.xsh")
        )
    )

    # Then
    backend.get_semantic_tokens.assert_awaited_once_with(document.source, document.path)
    assert result == lsp.SemanticTokens(data=[0, 0, 7, 5, 0])


@pytest.mark.asyncio
async def test_semantic_tokens_merge_backend_over_parser_overlap(monkeypatch, document, backend):
    # Given
    monkeypatch.setattr(server_module.server, "get_document", lambda uri: document)
    monkeypatch.setattr(server_module.server, "python_backend", backend)
    monkeypatch.setattr(
        server_module.server.parser,
        "get_semantic_tokens",
        lambda *args, **kwargs: lsp.SemanticTokens(data=[0, 0, 7, 8, 0, 1, 0, 2, 12, 0]),
    )

    # When
    result = await server_module.semantic_tokens_full(
        lsp.SemanticTokensParams(
            text_document=lsp.TextDocumentIdentifier(uri="file:///test/file.xsh")
        )
    )

    # Then
    assert result == lsp.SemanticTokens(data=[0, 0, 7, 5, 0, 1, 0, 2, 12, 0])


@pytest.mark.asyncio
async def test_semantic_tokens_full_uses_parser_tokens_when_backend_has_no_tokens(
    monkeypatch,
    document,
    backend,
):
    # Given
    backend.get_semantic_tokens.return_value = None
    monkeypatch.setattr(server_module.server, "get_document", lambda uri: document)
    monkeypatch.setattr(server_module.server, "python_backend", backend)
    monkeypatch.setattr(
        server_module.server.parser,
        "get_semantic_tokens",
        lambda *args, **kwargs: lsp.SemanticTokens(data=[1, 0, 2, 12, 0]),
    )

    # When
    result = await server_module.semantic_tokens_full(
        lsp.SemanticTokensParams(
            text_document=lsp.TextDocumentIdentifier(uri="file:///test/file.xsh")
        )
    )

    # Then
    backend.get_semantic_tokens.assert_awaited_once_with(document.source, document.path)
    assert result == lsp.SemanticTokens(data=[1, 0, 2, 12, 0])


@pytest.mark.asyncio
async def test_semantic_tokens_range_uses_python_backend(
    monkeypatch,
    document,
    backend,
):
    # Given
    monkeypatch.setattr(server_module.server, "get_document", lambda uri: document)
    monkeypatch.setattr(server_module.server, "python_backend", backend)
    monkeypatch.setattr(
        server_module.server.parser,
        "get_semantic_tokens",
        lambda *args, **kwargs: None,
        raising=False,
    )
    range_ = lsp.Range(
        start=lsp.Position(line=0, character=0),
        end=lsp.Position(line=0, character=9),
    )

    # When
    result = await server_module.semantic_tokens_range(
        lsp.SemanticTokensRangeParams(
            text_document=lsp.TextDocumentIdentifier(uri="file:///test/file.xsh"),
            range=range_,
        )
    )

    # Then
    backend.get_semantic_tokens_range.assert_awaited_once_with(
        document.source,
        0,
        0,
        0,
        9,
        document.path,
    )
    assert result == lsp.SemanticTokens(data=[0, 0, 7, 5, 0])


@pytest.mark.asyncio
async def test_semantic_tokens_disabled_returns_none(monkeypatch, document, backend):
    monkeypatch.setattr(server_module.server, "_semantic_tokens_enabled", False)
    monkeypatch.setattr(server_module.server, "get_document", lambda uri: document)
    monkeypatch.setattr(server_module.server, "python_backend", backend)

    full = await server_module.semantic_tokens_full(
        lsp.SemanticTokensParams(
            text_document=lsp.TextDocumentIdentifier(uri="file:///test/file.xsh")
        )
    )
    rng = await server_module.semantic_tokens_range(
        lsp.SemanticTokensRangeParams(
            text_document=lsp.TextDocumentIdentifier(uri="file:///test/file.xsh"),
            range=lsp.Range(
                start=lsp.Position(line=0, character=0),
                end=lsp.Position(line=0, character=9),
            ),
        )
    )

    assert full is None
    assert rng is None
    backend.get_semantic_tokens.assert_not_awaited()
    backend.get_semantic_tokens_range.assert_not_awaited()


@pytest.mark.asyncio
async def test_symbols_and_folding_reuse_cached_parse(monkeypatch, document):
    """documentSymbol and foldingRange share the (uri, version) parse cache."""
    uri = "file:///test/file.xsh"
    document.source = "def f():\n    x = 1\n    return x\n"

    real_server = server_module.XonshLanguageServer(name="test", version="0")
    monkeypatch.setattr(real_server, "get_document", lambda _uri: document)
    calls = []
    real_parse = real_server.parser.parse
    monkeypatch.setattr(
        real_server.parser,
        "parse",
        lambda source: (calls.append(source), real_parse(source))[1],
    )
    monkeypatch.setattr(server_module, "server", real_server)

    td = lsp.TextDocumentIdentifier(uri=uri)
    symbols = await server_module.document_symbols(lsp.DocumentSymbolParams(text_document=td))
    ranges = await server_module.folding_range(lsp.FoldingRangeParams(text_document=td))

    assert len(calls) == 1
    assert any(s.name == "f" for s in symbols)
    assert ranges


class TestDidSave:
    @pytest.fixture
    def mock_server(self, monkeypatch):
        mock = MagicMock()
        mock.python_backend = None
        mock.workspace.text_documents = {}
        mock.diagnostics_provider.get_diagnostics = AsyncMock(return_value=[])
        monkeypatch.setattr(server_module, "server", mock)
        return mock

    @pytest.mark.asyncio
    @pytest.mark.parametrize("uri", ["file:///test/file.lua", "file:///test/file.xsh"])
    async def test_unopened_document_is_ignored(self, mock_server, uri):
        await server_module.did_save(
            lsp.DidSaveTextDocumentParams(text_document=lsp.TextDocumentIdentifier(uri=uri))
        )

        mock_server.diagnostics_provider.get_diagnostics.assert_not_awaited()
        mock_server.text_document_publish_diagnostics.assert_not_called()

    @pytest.mark.asyncio
    async def test_unopened_xsh_save_still_refreshes_shadow(self, mock_server):
        mock_server.python_backend = MagicMock()
        mock_server.get_document.return_value = SimpleNamespace(path="/test/lib.xsh")

        await server_module.did_save(
            lsp.DidSaveTextDocumentParams(
                text_document=lsp.TextDocumentIdentifier(uri="file:///test/lib.xsh")
            )
        )

        mock_server.python_backend.refresh_shadow.assert_called_once_with("/test/lib.xsh")
        mock_server.diagnostics_provider.get_diagnostics.assert_not_awaited()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("language_id", ["xonsh", "python"])
    async def test_opened_document_is_diagnosed(self, mock_server, language_id):
        uri = "file:///c%3A/test/file%20name.xsh"
        mock_server.workspace.text_documents[uri] = SimpleNamespace(language_id=language_id)

        await server_module.did_save(
            lsp.DidSaveTextDocumentParams(text_document=lsp.TextDocumentIdentifier(uri=uri))
        )

        mock_server.diagnostics_provider.get_diagnostics.assert_awaited_once_with(uri)
        mock_server.text_document_publish_diagnostics.assert_called_once()


class TestDidChangeWatchedFiles:
    """.xsh changes made outside the editor reach the backend's shadow tree."""

    @pytest.fixture
    def shadow_backend(self, monkeypatch):
        backend = SimpleNamespace()
        backend.refresh_shadow = lambda path: refreshed.append(path)
        backend.remove_shadow = lambda path: removed.append(path)
        refreshed: list[str] = []
        removed: list[str] = []
        backend.refreshed = refreshed
        backend.removed = removed
        monkeypatch.setattr(server_module.server, "python_backend", backend)
        return backend

    async def _notify(self, uri, change_type):
        await server_module.did_change_watched_files(
            lsp.DidChangeWatchedFilesParams(
                changes=[lsp.FileEvent(uri=uri, type=change_type)]
            )
        )

    @pytest.mark.asyncio
    async def test_created_and_changed_refresh(self, shadow_backend):
        await self._notify("file:///w/a.xsh", lsp.FileChangeType.Created)
        await self._notify("file:///w/b.xsh", lsp.FileChangeType.Changed)
        # to_fs_path yields native separators, so compare as paths.
        assert [Path(p) for p in shadow_backend.refreshed] == [
            Path("/w/a.xsh"),
            Path("/w/b.xsh"),
        ]
        assert shadow_backend.removed == []

    @pytest.mark.asyncio
    async def test_deleted_removes(self, shadow_backend):
        await self._notify("file:///w/a.xsh", lsp.FileChangeType.Deleted)
        assert [Path(p) for p in shadow_backend.removed] == [Path("/w/a.xsh")]
        assert shadow_backend.refreshed == []

    @pytest.mark.asyncio
    async def test_non_xsh_files_ignored(self, shadow_backend):
        await self._notify("file:///w/a.py", lsp.FileChangeType.Changed)
        assert shadow_backend.refreshed == []
        assert shadow_backend.removed == []

    @pytest.mark.asyncio
    async def test_backend_without_shadow_support(self, monkeypatch):
        monkeypatch.setattr(server_module.server, "python_backend", SimpleNamespace())
        # Jedi backend has no shadow tree; must not raise.
        await self._notify("file:///w/a.xsh", lsp.FileChangeType.Changed)
