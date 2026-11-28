"""Forwarding of child LSP server requests and notifications to the editor."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from lsprotocol import types as lsp

if TYPE_CHECKING:
    from pygls.lsp.server import LanguageServer

logger = logging.getLogger(__name__)


class EditorBridge:
    """Relays what the child server sends up to the editor."""

    def __init__(
        self, server: LanguageServer | None, backend_settings: dict[str, Any]
    ) -> None:
        self.server = server
        self.backend_settings = backend_settings

    def log_message(self, params: lsp.LogMessageParams) -> None:
        """Forward window/logMessage from child to parent logger."""
        level_map = {
            lsp.MessageType.Error: logging.ERROR,
            lsp.MessageType.Warning: logging.WARNING,
            lsp.MessageType.Info: logging.INFO,
            lsp.MessageType.Log: logging.DEBUG,
            lsp.MessageType.Debug: logging.DEBUG,
        }
        level = level_map.get(params.type, logging.DEBUG)
        logger.log(level, f"[backend] {params.message}")

    async def progress_create(
        self, params: lsp.WorkDoneProgressCreateParams
    ) -> None:
        """Forward window/workDoneProgress/create from child to editor."""
        if self.server is None:
            return
        try:
            token = params.token
            logger.debug(f"PROXY: forwarding progress create: token={token}")
            await self.server.work_done_progress.create_async(token)
        except Exception as e:
            logger.debug(f"PROXY: progress create forward failed: {e}")

    def progress(self, params: lsp.ProgressParams) -> None:
        """Forward $/progress notifications from child to editor."""
        if self.server is None:
            return
        try:
            token = params.token
            value = params.value
            logger.debug(f"PROXY: forwarding progress: token={token}")
            progress = self.server.work_done_progress
            if isinstance(value, lsp.WorkDoneProgressBegin):
                progress.begin(token, value)
            elif isinstance(value, lsp.WorkDoneProgressReport):
                progress.report(token, value)
            elif isinstance(value, lsp.WorkDoneProgressEnd):
                progress.end(token, value)
            else:
                # Raw dict from JSON — forward as-is via low-level notify
                self.server.protocol.notify(
                    lsp.PROGRESS,
                    lsp.ProgressParams(token=token, value=value),
                )
        except Exception as e:
            logger.debug(f"PROXY: progress forward failed: {e}")

    async def inlay_hint_refresh(self) -> None:
        """Forward workspace/inlayHint/refresh from child to editor."""
        if self.server is None:
            return
        try:
            await self.server.send_request_async(lsp.WORKSPACE_INLAY_HINT_REFRESH, None)
        except Exception as e:
            logger.debug(f"PROXY: inlay hint refresh forward failed: {e}")

    async def semantic_tokens_refresh(self) -> None:
        """Forward workspace/semanticTokens/refresh from child to editor."""
        if self.server is None:
            return
        try:
            await self.server.send_request_async(lsp.WORKSPACE_SEMANTIC_TOKENS_REFRESH, None)
        except Exception as e:
            logger.debug(f"PROXY: semantic tokens refresh forward failed: {e}")

    async def configuration(
        self, params: lsp.ConfigurationParams
    ) -> list[Any]:
        """Resolve a workspace/configuration request from the child backend.

        Forwards the request to the editor via the parent server. Falls back
        to backendSettings if the editor doesn't respond.
        """
        result = None
        # Try forwarding to the editor
        if self.server is not None:
            try:
                sections = [i.section for i in params.items]
                logger.debug(f"PROXY: forwarding config request to editor: {sections}")
                result = await self.server.send_request_async(
                    lsp.WORKSPACE_CONFIGURATION, params
                )
                logger.debug(f"PROXY: editor returned config: {result}")
            except Exception as e:
                logger.debug(f"PROXY: editor config request failed, using fallback: {e}")
                result = None

        # Fallback: resolve from backendSettings
        if result is None or len(result) != len(params.items):
            result = self.resolve_settings(params)

        return result

    def resolve_settings(self, params: lsp.ConfigurationParams) -> list[Any]:
        """Resolve configuration from backendSettings (fallback)."""
        results = []
        for item in params.items:
            section = item.section or ""
            value = self.backend_settings
            if section:
                for part in section.split("."):
                    if isinstance(value, dict) and part in value:
                        value = value[part]
                    else:
                        value = {}
                        break
            results.append(value)
        return results
