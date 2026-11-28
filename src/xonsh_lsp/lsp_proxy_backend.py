"""
LSP proxy backend for xonsh LSP.

This module implements the PythonBackend protocol by delegating to a child
LSP server (e.g. Pyright, basedpyright, pylsp). It spawns the child process,
manages document synchronization, forwards requests with position mapping,
and handles asynchronous diagnostics.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Optional, Union

from lsprotocol import types as lsp
from pygls.lsp.client import LanguageClient

from xonsh_lsp.preprocessing import (
    map_position_from_processed,
    map_position_to_processed,
    preprocess_with_mapping,
)
from xonsh_lsp.proxy_documents import ProxyDocuments
from xonsh_lsp.proxy_editor_bridge import EditorBridge
from xonsh_lsp.proxy_semantic_tokens import SemanticTokenRemapper
from xonsh_lsp.shadow_tree import ShadowTree

if TYPE_CHECKING:
    from pygls.lsp.server import LanguageServer

logger = logging.getLogger(__name__)

# Known backend shortcuts
KNOWN_BACKENDS: dict[str, list[str]] = {
    "pyright": ["pyright-langserver", "--stdio"],
    "basedpyright": ["basedpyright-langserver", "--stdio"],
    "pylsp": ["pylsp"],
    "ty": ["ty", "server"],
}


class LspProxyBackend:
    """Python analysis backend that delegates to a child LSP server.

    Implements the PythonBackend protocol by spawning a child LSP process
    (e.g. pyright-langserver) and forwarding preprocessed Python requests.
    """

    def __init__(
        self,
        command: list[str],
        on_diagnostics: Callable[[str, list[lsp.Diagnostic]], None] | None = None,
        backend_settings: dict[str, Any] | None = None,
        server: LanguageServer | None = None,
    ) -> None:
        """Initialize the proxy backend.

        Args:
            command: Command to spawn the child LSP server (e.g. ["pyright-langserver", "--stdio"]).
            on_diagnostics: Callback for asynchronous diagnostics from the backend.
                Called with (uri, diagnostics) when the backend publishes diagnostics.
            backend_settings: Fallback settings for when the editor doesn't respond
                to workspace/configuration requests.
            server: The parent LanguageServer instance, used to forward
                workspace/configuration requests from the child to the editor.
        """
        self._command = command
        self._client: LanguageClient | None = None
        self._on_diagnostics = on_diagnostics
        self._workspace_root: str | None = None
        self._started = False
        self._documents = ProxyDocuments()
        self._semantic_tokens = SemanticTokenRemapper()
        self._editor = EditorBridge(server, backend_settings or {})
        self._shadow = ShadowTree(None)

    async def start(self, workspace_root: str | None = None) -> None:
        """Start the child LSP server.

        Spawns the child process, sends initialize/initialized, and registers
        handlers for notifications from the child.
        """
        self._workspace_root = workspace_root
        logger.info(f"PROXY: starting child: command={self._command}, workspace={workspace_root}")

        # Build the sibling shadow tree before the child asks for configuration,
        # so the search paths are ready in the first workspace/configuration reply.
        self._build_shadow()

        # Create and start the language client
        from xonsh_lsp import __version__ as _xonsh_lsp_version
        self._client = LanguageClient("xonsh-lsp-proxy", _xonsh_lsp_version)
        _patch_converter(self._client.protocol._converter)

        # Register diagnostics handler before starting
        @self._client.feature(lsp.TEXT_DOCUMENT_PUBLISH_DIAGNOSTICS)
        def on_publish_diagnostics(params: lsp.PublishDiagnosticsParams) -> None:
            self._handle_diagnostics(params)

        # Register workspace/configuration handler — forwards to editor
        @self._client.feature(lsp.WORKSPACE_CONFIGURATION)
        async def on_workspace_configuration(
            params: lsp.ConfigurationParams,
        ) -> list[Any]:
            return await self._handle_configuration_request(params)

        # Forward progress notifications from child to editor
        @self._client.feature(lsp.WINDOW_WORK_DONE_PROGRESS_CREATE)
        async def on_work_done_progress_create(
            params: lsp.WorkDoneProgressCreateParams,
        ) -> None:
            await self._editor.progress_create(params)

        @self._client.feature(lsp.PROGRESS)
        def on_progress(params: lsp.ProgressParams) -> None:
            self._editor.progress(params)

        # Forward workspace/inlayHint/refresh from child to editor
        @self._client.feature(lsp.WORKSPACE_INLAY_HINT_REFRESH)
        async def on_inlay_hint_refresh(params: None) -> None:
            await self._editor.inlay_hint_refresh()

        # Forward workspace/semanticTokens/refresh from child to editor
        @self._client.feature(lsp.WORKSPACE_SEMANTIC_TOKENS_REFRESH)
        async def on_semantic_tokens_refresh(params: None) -> None:
            await self._editor.semantic_tokens_refresh()

        # Forward window/logMessage from child (avoids "unknown method" warnings)
        @self._client.feature(lsp.WINDOW_LOG_MESSAGE)
        def on_log_message(params: lsp.LogMessageParams) -> None:
            self._editor.log_message(params)

        # Guard against pygls setting results on already-cancelled futures.
        # This happens when Zed cancels a request (e.g. cursor moved) but the
        # child LSP (ty) response arrives afterward.
        _orig_handle_response = self._client.protocol._handle_response

        def _safe_handle_response(msg_id, result=None, error=None):
            future = self._client.protocol._request_futures.get(msg_id)
            if future is not None and future.cancelled():
                logger.debug("Dropping response for cancelled request %s", msg_id)
                self._client.protocol._request_futures.pop(msg_id, None)
                return
            _orig_handle_response(msg_id, result, error)

        self._client.protocol._handle_response = _safe_handle_response

        try:
            await self._client.start_io(*self._command)
            logger.info("PROXY: child process spawned")
        except Exception as e:
            logger.error(f"PROXY: Failed to start backend: {self._command}: {e}")
            self._client = None
            return

        # Send initialize
        workspace_uri = Path(workspace_root).as_uri() if workspace_root else None
        workspace_folders = None
        if workspace_root:
            workspace_folders = [
                lsp.WorkspaceFolder(
                    uri=workspace_uri,
                    name=Path(workspace_root).name,
                )
            ]

        try:
            result = await self._client.initialize_async(
                lsp.InitializeParams(
                    capabilities=lsp.ClientCapabilities(
                        text_document=lsp.TextDocumentClientCapabilities(
                            completion=lsp.CompletionClientCapabilities(
                                completion_item=lsp.ClientCompletionItemOptions(
                                    snippet_support=True,
                                ),
                            ),
                            hover=lsp.HoverClientCapabilities(),
                            definition=lsp.DefinitionClientCapabilities(),
                            references=lsp.ReferenceClientCapabilities(),
                            signature_help=lsp.SignatureHelpClientCapabilities(),
                            publish_diagnostics=lsp.PublishDiagnosticsClientCapabilities(),
                            document_symbol=lsp.DocumentSymbolClientCapabilities(),
                            inlay_hint=lsp.InlayHintClientCapabilities(
                                resolve_support=lsp.ClientInlayHintResolveOptions(
                                    properties=[
                                        "tooltip",
                                        "textEdits",
                                        "label.tooltip",
                                        "label.location",
                                    ],
                                ),
                            ),
                            semantic_tokens=lsp.SemanticTokensClientCapabilities(
                                requests=lsp.ClientSemanticTokensRequestOptions(
                                    full=True,
                                    range=True,
                                ),
                                token_types=[t.value for t in lsp.SemanticTokenTypes],
                                token_modifiers=[m.value for m in lsp.SemanticTokenModifiers],
                                formats=[lsp.TokenFormat.Relative],
                            ),
                        ),
                        workspace=lsp.WorkspaceClientCapabilities(
                            configuration=True,
                            workspace_folders=True,
                            inlay_hint=lsp.InlayHintWorkspaceClientCapabilities(
                                refresh_support=True,
                            ),
                            semantic_tokens=lsp.SemanticTokensWorkspaceClientCapabilities(
                                refresh_support=True,
                            ),
                            symbol=lsp.WorkspaceSymbolClientCapabilities(
                                resolve_support=lsp.ClientSymbolResolveOptions(
                                    properties=["location.range"],
                                ),
                            ),
                        ),
                        window=lsp.WindowClientCapabilities(
                            work_done_progress=True,
                        ),
                    ),
                    root_uri=workspace_uri,
                    workspace_folders=workspace_folders,
                    initialization_options=self._editor.backend_settings or None,
                )
            )
            server_info = getattr(result, 'server_info', None)
            logger.info(f"PROXY: backend initialized: {server_info}")

            # Build semantic token legend remap arrays
            self._semantic_tokens.build_legend_remap(result)
        except Exception as e:
            logger.error(f"PROXY: initialization failed: {e}")
            await self._try_stop_client()
            return

        # Send initialized notification
        self._client.initialized(lsp.InitializedParams())

        # Nudge the backend to request workspace/configuration.
        # Some backends (e.g. Pyright) don't send workspace/configuration
        # after initialized unless prompted by didChangeConfiguration.
        self._client.workspace_did_change_configuration(
            lsp.DidChangeConfigurationParams(settings={})
        )

        self._started = True
        logger.info(f"PROXY: backend ready: {' '.join(self._command)}")

    async def stop(self) -> None:
        """Stop the child LSP server."""
        await self._try_stop_client()
        self._started = False
        self._shadow.close()

    async def _try_stop_client(self) -> None:
        """Attempt to gracefully stop the client."""
        if self._client is None:
            return
        try:
            await self._client.shutdown_async(None)
            self._client.exit(None)
        except Exception as e:
            logger.debug(f"Error during backend shutdown: {e}")
        try:
            await self._client.stop()
        except Exception:
            pass
        self._client = None

    async def update_settings(self, settings: Any) -> None:
        """Forward settings changes to the child backend."""
        if not self._started or self._client is None:
            return
        try:
            self._client.workspace_did_change_configuration(
                lsp.DidChangeConfigurationParams(settings=settings)
            )
        except Exception as e:
            logger.debug(f"Failed to forward settings: {e}")

    # -- sibling module shadow tree -------------------------------------
    #
    # Type checkers resolve imports against the file system, not against
    # open-document overlays, so a sibling ``git_utils.xsh`` is invisible to
    # them.  Mirror every workspace ``.xsh`` file as a preprocessed ``.py``
    # file in a temporary tree and hand that tree to the child as an extra
    # module search path.

    @property
    def _shadow_dir(self) -> Path | None:
        """Root of the shadow tree, or None before it is built."""
        return self._shadow.root

    @property
    def _shadow_paths(self) -> list[str]:
        """Extra module search paths to hand the child backend."""
        return self._shadow.search_paths

    def _build_shadow(self) -> None:
        """Mirror the workspace's .xsh files as importable .py modules."""
        self._shadow = ShadowTree(self._workspace_root)
        self._shadow.build()
        if self._shadow.root is None:
            return
        for target in self._shadow.root.rglob("*.py"):
            source = self._shadow.source_of(target)
            if source is not None:
                self._documents.uri_map[target.as_uri()] = source.as_uri()

    def _write_shadow(self, path: Path) -> Path | None:
        """Mirror one .xsh file and route navigation back to the real file.

        Returns the shadow file that was written, or None if *path* was skipped.
        """
        target = self._shadow.write(path)
        if target is not None:
            self._documents.uri_map[target.as_uri()] = path.as_uri()
        return target

    def _notify_child(self, target: Path, change: lsp.FileChangeType) -> None:
        """Tell the child a shadow file appeared, changed, or went away.

        The shadow tree lives outside the workspace, so the child does not
        watch it — without this notification it keeps serving its first read.
        """
        if not self._started or self._client is None:
            return
        try:
            self._client.workspace_did_change_watched_files(
                lsp.DidChangeWatchedFilesParams(
                    changes=[lsp.FileEvent(uri=target.as_uri(), type=change)]
                )
            )
            if change != lsp.FileChangeType.Changed:
                # A module appeared or went away, so the child's search-path
                # cache is stale. Pyright only rechecks after a slow debounce
                # unless nudged; plain saves skip this to stay cheap.
                self._client.workspace_did_change_configuration(
                    lsp.DidChangeConfigurationParams(settings={})
                )
        except Exception as e:
            logger.debug(f"PROXY: failed to notify child about {target}: {e}")

    def refresh_shadow(self, path: str | None) -> None:
        """Re-mirror a .xsh file after it was opened, saved, or changed on disk."""
        if self._shadow_dir is None or path is None:
            return
        known_paths = len(self._shadow_paths)
        existed = self._shadow.target(Path(path))
        target = self._write_shadow(Path(path))
        if target is None:
            return
        if len(self._shadow_paths) != known_paths and self._started and self._client is not None:
            # A new directory joined the search paths; make the child re-read config.
            self._client.workspace_did_change_configuration(
                lsp.DidChangeConfigurationParams(settings={})
            )
        self._notify_child(
            target,
            lsp.FileChangeType.Changed if existed else lsp.FileChangeType.Created,
        )

    def remove_shadow(self, path: str | None) -> None:
        """Drop a shadow module after its .xsh file was deleted."""
        if self._shadow_dir is None or path is None:
            return
        target = self._shadow.remove(Path(path))
        if target is None:
            return
        self._documents.uri_map.pop(target.as_uri(), None)
        self._notify_child(target, lsp.FileChangeType.Deleted)

    def _inject_extra_paths(self, section: str, value: Any) -> Any:
        """Add the shadow directories to a configuration reply's search paths."""
        if not self._shadow_paths:
            return value
        value = dict(value) if isinstance(value, dict) else {}
        if section == "ty":
            configuration = dict(value.get("configuration") or {})
            environment = dict(configuration.get("environment") or {})
            environment["extra-paths"] = [
                *(environment.get("extra-paths") or []),
                *self._shadow_paths,
            ]
            configuration["environment"] = environment
            value["configuration"] = configuration
        elif section == "python":
            analysis = dict(value.get("analysis") or {})
            analysis["extraPaths"] = [
                *(analysis.get("extraPaths") or []),
                *self._shadow_paths,
            ]
            value["analysis"] = analysis
        elif section == "python.analysis":
            value["extraPaths"] = [
                *(value.get("extraPaths") or []),
                *self._shadow_paths,
            ]
        return value

    def _sync_document(self, source: str, path: str | None) -> tuple[str, str]:
        """Synchronize document content with the child LSP server.

        Sends didOpen the first time a document is seen, didChange afterwards.

        Returns:
            Tuple of (uri, final_source_sent_to_child).
        """
        if self._client is None:
            return ("", "")

        uri, masked_source, version = self._documents.sync(source, path)

        if version == 0:
            # First time seeing this document - send didOpen
            self._client.text_document_did_open(
                lsp.DidOpenTextDocumentParams(
                    text_document=lsp.TextDocumentItem(
                        uri=uri,
                        language_id="python",
                        version=version,
                        text=masked_source,
                    )
                )
            )
        else:
            # Document already open - send didChange with full content
            self._client.text_document_did_change(
                lsp.DidChangeTextDocumentParams(
                    text_document=lsp.VersionedTextDocumentIdentifier(
                        uri=uri,
                        version=version,
                    ),
                    content_changes=[
                        lsp.TextDocumentContentChangeWholeDocument(
                            text=masked_source,
                        )
                    ],
                )
            )

        return uri, masked_source

    async def get_completions(
        self, source: str, line: int, col: int, path: str | None = None
    ) -> list[lsp.CompletionItem]:
        """Get completions from the child LSP server."""
        if not self._started or self._client is None:
            return []

        try:
            preprocess_result = preprocess_with_mapping(source)
            uri = self._documents.file_uri(path)
            self._sync_document(source, path)

            mapped_line, mapped_col = map_position_to_processed(
                preprocess_result, line, col
            )
            mapped_line += self._documents.preamble_offset(uri)

            result = await self._client.text_document_completion_async(
                lsp.CompletionParams(
                    text_document=lsp.TextDocumentIdentifier(uri=uri),
                    position=lsp.Position(line=mapped_line, character=mapped_col),
                )
            )

            if result is None:
                return []

            items: list[lsp.CompletionItem] = []
            if isinstance(result, lsp.CompletionList):
                items = result.items
            elif isinstance(result, list):
                items = result

            # Adjust sort text to be lower priority than xonsh items
            for item in items:
                if item.sort_text is None:
                    item.sort_text = f"5_{item.label}"

            return items

        except Exception as e:
            logger.debug(f"PROXY: completion error: {e}")
            return []

    async def get_hover(
        self, source: str, line: int, col: int, path: str | None = None
    ) -> str | None:
        """Get hover information from the child LSP server."""
        if not self._started or self._client is None:
            return None

        try:
            preprocess_result = preprocess_with_mapping(source)
            uri = self._documents.file_uri(path)
            self._sync_document(source, path)

            mapped_line, mapped_col = map_position_to_processed(
                preprocess_result, line, col
            )
            mapped_line += self._documents.preamble_offset(uri)

            result = await self._client.text_document_hover_async(
                lsp.HoverParams(
                    text_document=lsp.TextDocumentIdentifier(uri=uri),
                    position=lsp.Position(line=mapped_line, character=mapped_col),
                )
            )

            if result is None:
                return None

            # Extract markdown content
            if isinstance(result.contents, lsp.MarkupContent):
                if result.contents.kind == lsp.MarkupKind.PlainText:
                    # Wrap plaintext (e.g. type signatures from ty) in a code fence
                    return f"```python\n{result.contents.value}\n```"
                return result.contents.value
            elif isinstance(result.contents, str):
                return f"```python\n{result.contents}\n```"
            elif isinstance(result.contents, list):
                parts = []
                for item in result.contents:
                    if isinstance(item, str):
                        parts.append(item)
                    elif isinstance(item, lsp.MarkedString_Type1):
                        parts.append(f"```{item.language}\n{item.value}\n```")
                return "\n\n".join(parts) if parts else None

            return None

        except Exception as e:
            logger.debug(f"Proxy hover error: {e}")
            return None

    async def get_definitions(
        self, source: str, line: int, col: int, path: str | None = None
    ) -> list[lsp.Location]:
        """Get definitions from the child LSP server."""
        if not self._started or self._client is None:
            return []

        try:
            preprocess_result = preprocess_with_mapping(source)
            uri = self._documents.file_uri(path)
            self._sync_document(source, path)

            mapped_line, mapped_col = map_position_to_processed(
                preprocess_result, line, col
            )
            mapped_line += self._documents.preamble_offset(uri)

            result = await self._client.text_document_definition_async(
                lsp.DefinitionParams(
                    text_document=lsp.TextDocumentIdentifier(uri=uri),
                    position=lsp.Position(line=mapped_line, character=mapped_col),
                )
            )

            return self._documents.normalize_locations(result, preprocess_result, path)

        except Exception as e:
            logger.debug(f"Proxy definition error: {e}")
            return []

    async def get_references(
        self, source: str, line: int, col: int, path: str | None = None
    ) -> list[lsp.Location]:
        """Get references from the child LSP server."""
        if not self._started or self._client is None:
            return []

        try:
            preprocess_result = preprocess_with_mapping(source)
            uri = self._documents.file_uri(path)
            self._sync_document(source, path)

            mapped_line, mapped_col = map_position_to_processed(
                preprocess_result, line, col
            )
            mapped_line += self._documents.preamble_offset(uri)

            result = await self._client.text_document_references_async(
                lsp.ReferenceParams(
                    text_document=lsp.TextDocumentIdentifier(uri=uri),
                    position=lsp.Position(line=mapped_line, character=mapped_col),
                    context=lsp.ReferenceContext(include_declaration=True),
                )
            )

            if result is None:
                return []

            return self._documents.normalize_locations(result, preprocess_result, path)

        except Exception as e:
            logger.debug(f"Proxy references error: {e}")
            return []

    async def rename(
        self,
        source: str,
        line: int,
        col: int,
        new_name: str,
        path: str | None = None,
    ) -> lsp.WorkspaceEdit | None:
        """Rename via the child LSP server, remapping ranges back to xonsh."""
        if not self._started or self._client is None:
            return None

        try:
            preprocess_result = preprocess_with_mapping(source)
            uri = self._documents.file_uri(path)
            self._sync_document(source, path)

            mapped_line, mapped_col = map_position_to_processed(
                preprocess_result, line, col
            )
            mapped_line += self._documents.preamble_offset(uri)

            result = await self._client.text_document_rename_async(
                lsp.RenameParams(
                    text_document=lsp.TextDocumentIdentifier(uri=uri),
                    position=lsp.Position(line=mapped_line, character=mapped_col),
                    new_name=new_name,
                )
            )

            if result is None:
                return None

            return self._documents.remap_workspace_edit(result)

        except Exception as e:
            logger.debug(f"Proxy rename error: {e}")
            return None

    async def get_diagnostics(
        self, source: str, path: str | None = None
    ) -> list[lsp.Diagnostic]:
        """Sync document with backend. Diagnostics come asynchronously via callback.

        Returns an empty list — Python diagnostics are delivered via the
        on_diagnostics callback when the backend publishes them.
        """
        if not self._started or self._client is None:
            return []

        try:
            self._sync_document(source, path)
        except Exception as e:
            logger.debug(f"Proxy diagnostics sync error: {e}")

        # Diagnostics arrive asynchronously via textDocument/publishDiagnostics
        return []

    async def get_document_symbols(
        self, source: str, path: str | None = None
    ) -> list[lsp.DocumentSymbol]:
        """Get document symbols from the child LSP server."""
        if not self._started or self._client is None:
            return []

        try:
            uri = self._documents.file_uri(path)
            self._sync_document(source, path)

            result = await self._client.text_document_document_symbol_async(
                lsp.DocumentSymbolParams(
                    text_document=lsp.TextDocumentIdentifier(uri=uri),
                )
            )

            if result is None:
                return []

            # Result can be DocumentSymbol[] or SymbolInformation[]
            symbols: list[lsp.DocumentSymbol] = []
            for item in result:
                if isinstance(item, lsp.DocumentSymbol):
                    symbols.append(item)
                elif isinstance(item, lsp.SymbolInformation):
                    # Convert SymbolInformation to DocumentSymbol
                    symbols.append(
                        lsp.DocumentSymbol(
                            name=item.name,
                            kind=item.kind,
                            range=item.location.range,
                            selection_range=item.location.range,
                            detail=item.container_name,
                        )
                    )

            return symbols

        except Exception as e:
            logger.debug(f"Proxy document symbols error: {e}")
            return []

    async def get_signature_help(
        self, source: str, line: int, col: int, path: str | None = None
    ) -> lsp.SignatureHelp | None:
        """Get signature help from the child LSP server."""
        if not self._started or self._client is None:
            return None

        try:
            preprocess_result = preprocess_with_mapping(source)
            uri = self._documents.file_uri(path)
            self._sync_document(source, path)

            mapped_line, mapped_col = map_position_to_processed(
                preprocess_result, line, col
            )
            mapped_line += self._documents.preamble_offset(uri)

            result = await self._client.text_document_signature_help_async(
                lsp.SignatureHelpParams(
                    text_document=lsp.TextDocumentIdentifier(uri=uri),
                    position=lsp.Position(line=mapped_line, character=mapped_col),
                )
            )

            return result

        except Exception as e:
            logger.debug(f"Proxy signature help error: {e}")
            return None

    async def get_inlay_hints(
        self, source: str, start_line: int, end_line: int, path: str | None = None
    ) -> list[lsp.InlayHint]:
        """Get inlay hints from the child LSP server."""
        if not self._started or self._client is None:
            return []

        try:
            preprocess_result = preprocess_with_mapping(source)
            uri = self._documents.file_uri(path)
            self._sync_document(source, path)

            preamble = self._documents.preamble_offset(uri)

            # Map range to preprocessed coordinates + preamble offset
            mapped_start, _ = map_position_to_processed(preprocess_result, start_line, 0)
            mapped_end, _ = map_position_to_processed(preprocess_result, end_line, 0)
            mapped_start += preamble
            mapped_end += preamble

            result = await self._client.text_document_inlay_hint_async(
                lsp.InlayHintParams(
                    text_document=lsp.TextDocumentIdentifier(uri=uri),
                    range=lsp.Range(
                        start=lsp.Position(line=mapped_start, character=0),
                        end=lsp.Position(line=mapped_end, character=0),
                    ),
                )
            )

            if result is None:
                return []

            masked = preprocess_result.masked_lines
            hints: list[lsp.InlayHint] = []
            for hint in result:
                orig_line = hint.position.line - preamble
                if orig_line < 0:
                    continue  # preamble hint

                orig_line, orig_col = map_position_from_processed(
                    preprocess_result, orig_line, hint.position.character
                )

                if orig_line in masked:
                    continue

                hints.append(
                    lsp.InlayHint(
                        position=lsp.Position(line=orig_line, character=orig_col),
                        label=hint.label,
                        kind=hint.kind,
                        text_edits=hint.text_edits,
                        tooltip=hint.tooltip,
                        padding_left=hint.padding_left,
                        padding_right=hint.padding_right,
                        data=hint.data,
                    )
                )

            return hints

        except Exception as e:
            logger.debug(f"Proxy inlay hints error: {e}")
            return []

    async def resolve_inlay_hint(
        self, hint: lsp.InlayHint, path: str | None = None
    ) -> lsp.InlayHint:
        """Resolve additional details for an inlay hint."""
        if not self._started or self._client is None:
            return hint

        try:
            return await self._client.inlay_hint_resolve_async(hint)
        except Exception as e:
            logger.debug(f"Proxy inlay hint resolve error: {e}")
            return hint

    async def get_workspace_symbols(self, query: str) -> list[lsp.WorkspaceSymbol]:
        """Search for symbols across the workspace via the child LSP server."""
        if not self._started or self._client is None:
            return []

        try:
            result = await self._client.workspace_symbol_async(
                lsp.WorkspaceSymbolParams(query=query)
            )

            if result is None:
                return []

            symbols: list[lsp.WorkspaceSymbol] = []
            for item in result:
                if isinstance(item, lsp.WorkspaceSymbol):
                    self._documents.remap_workspace_symbol_uri(item)
                    symbols.append(item)
                elif isinstance(item, lsp.SymbolInformation):
                    # Convert SymbolInformation to WorkspaceSymbol
                    original_uri = self._documents.uri_map.get(
                        item.location.uri, item.location.uri
                    )
                    symbols.append(
                        lsp.WorkspaceSymbol(
                            name=item.name,
                            kind=item.kind,
                            location=lsp.Location(
                                uri=original_uri,
                                range=item.location.range,
                            ),
                            container_name=item.container_name,
                        )
                    )

            return symbols

        except Exception as e:
            logger.debug(f"Proxy workspace symbols error: {e}")
            return []

    async def resolve_workspace_symbol(
        self, symbol: lsp.WorkspaceSymbol
    ) -> lsp.WorkspaceSymbol:
        """Resolve additional details for a workspace symbol."""
        if not self._started or self._client is None:
            return symbol

        try:
            resolved = await self._client.workspace_symbol_resolve_async(symbol)
            self._documents.remap_workspace_symbol_uri(resolved)
            return resolved
        except Exception as e:
            logger.debug(f"Proxy workspace symbol resolve error: {e}")
            return symbol

    async def get_semantic_tokens(
        self, source: str, path: str | None = None
    ) -> lsp.SemanticTokens | None:
        """Get semantic tokens for the full document from the child LSP server."""
        if not self._started or self._client is None:
            return None

        try:
            uri = self._documents.file_uri(path)
            self._sync_document(source, path)

            result = await self._client.text_document_semantic_tokens_full_async(
                lsp.SemanticTokensParams(
                    text_document=lsp.TextDocumentIdentifier(uri=uri),
                )
            )

            if result is None:
                return None

            state = self._documents.sync_state.get(uri)
            if state is None:
                return result

            return self._semantic_tokens.remap(result.data, state)

        except Exception as e:
            logger.debug(f"Proxy semantic tokens error: {e}")
            return None

    async def get_semantic_tokens_range(
        self,
        source: str,
        start_line: int,
        start_char: int,
        end_line: int,
        end_char: int,
        path: str | None = None,
    ) -> lsp.SemanticTokens | None:
        """Get semantic tokens for a range from the child LSP server."""
        if not self._started or self._client is None:
            return None

        try:
            preprocess_result = preprocess_with_mapping(source)
            uri = self._documents.file_uri(path)
            self._sync_document(source, path)

            preamble = self._documents.preamble_offset(uri)

            # Map range to preprocessed coordinates + preamble offset
            mapped_start_line, mapped_start_char = map_position_to_processed(
                preprocess_result, start_line, start_char
            )
            mapped_end_line, mapped_end_char = map_position_to_processed(
                preprocess_result, end_line, end_char
            )
            mapped_start_line += preamble
            mapped_end_line += preamble

            result = await self._client.text_document_semantic_tokens_range_async(
                lsp.SemanticTokensRangeParams(
                    text_document=lsp.TextDocumentIdentifier(uri=uri),
                    range=lsp.Range(
                        start=lsp.Position(line=mapped_start_line, character=mapped_start_char),
                        end=lsp.Position(line=mapped_end_line, character=mapped_end_char),
                    ),
                )
            )

            if result is None:
                return None

            state = self._documents.sync_state.get(uri)
            if state is None:
                return result

            return self._semantic_tokens.remap(result.data, state)

        except Exception as e:
            logger.debug(f"Proxy semantic tokens range error: {e}")
            return None

    def _handle_diagnostics(self, params: lsp.PublishDiagnosticsParams) -> None:
        """Forward diagnostics published by the child, mapped to the original doc."""
        if self._on_diagnostics is None:
            return
        self._on_diagnostics(*self._documents.remap_diagnostics(params))

    async def _handle_configuration_request(
        self, params: lsp.ConfigurationParams
    ) -> list[Any]:
        """Answer the child's workspace/configuration with shadow search paths added."""
        result = await self._editor.configuration(params)
        return [
            self._inject_extra_paths(item.section or "", value)
            for item, value in zip(params.items, result)
        ]


# ---------------------------------------------------------------------------
# Workaround for lsprotocol issue #430: the cattrs converter is missing a
# structure hook for the Optional variant of the notebook document filter
# union.  Backends like ty advertise notebookDocumentSync capabilities that
# trigger this.  Register the missing hook on any cattrs Converter.
# ---------------------------------------------------------------------------
_NotebookFilterUnion = Optional[
    Union[
        str,
        lsp.NotebookDocumentFilterNotebookType,
        lsp.NotebookDocumentFilterScheme,
        lsp.NotebookDocumentFilterPattern,
    ]
]


def _patch_converter(converter: Any) -> None:
    """Register missing lsprotocol cattrs hooks on *converter*."""

    def _notebook_filter_hook(obj: Any, _: Any) -> Any:
        if obj is None:
            return None
        if isinstance(obj, str):
            return obj
        if "notebookType" in obj:
            return converter.structure(obj, lsp.NotebookDocumentFilterNotebookType)
        if "scheme" in obj:
            return converter.structure(obj, lsp.NotebookDocumentFilterScheme)
        return converter.structure(obj, lsp.NotebookDocumentFilterPattern)

    converter.register_structure_hook(_NotebookFilterUnion, _notebook_filter_hook)
