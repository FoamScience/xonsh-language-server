"""
Completion providers for xonsh LSP.

Provides intelligent code completions for:
- Environment variables
- Subprocess commands (from PATH)
- Xonsh builtins
- Python completions (via backend - Jedi or LSP proxy)
"""

from __future__ import annotations

import logging
import os
import shutil
from pathlib import Path
from typing import TYPE_CHECKING

from lsprotocol import types as lsp

from xonsh_lsp.completion_sources import (
    AtObjectCompletions,
    CommandCompletions,
    EnvVarCompletions,
    PathCompletions,
    XonshNameCompletions,
)
from xonsh_lsp.xonsh_builtins import XONSH_BUILTINS

if TYPE_CHECKING:
    from xonsh_lsp.server import XonshLanguageServer

logger = logging.getLogger(__name__)


def _text_before_cursor(source: str, line: int, col: int) -> str:
    # Get current line text
    lines = source.splitlines()
    current_line = lines[line] if line < len(lines) else ""

    # Get text before cursor
    return current_line[:col] if col <= len(current_line) else current_line


def _extend(
    items: list[lsp.CompletionItem], new_items: list[lsp.CompletionItem], kind: str
) -> None:
    logger.debug(f"Added {len(new_items)} {kind} completions")
    items.extend(new_items)


class XonshCompletionProvider:
    """Provides completions for xonsh files."""

    def __init__(self, server: XonshLanguageServer):
        self.server = server
        self._env = EnvVarCompletions()
        self._commands = CommandCompletions()
        self._paths = PathCompletions()
        self._names = XonshNameCompletions()
        self._at_objects = AtObjectCompletions(server)

    async def get_completions(self, params: lsp.CompletionParams) -> lsp.CompletionList | None:
        """Get completions at the given position."""
        uri = params.text_document.uri
        doc = self.server.get_document(uri)
        if doc is None:
            logger.debug(f"No document found for {uri}")
            return None

        line = params.position.line
        col = params.position.character
        source = doc.source

        logger.debug(f"Completion requested at line {line}, col {col}")

        text_before = _text_before_cursor(source, line, col)
        logger.debug(f"Text before cursor: '{text_before}'")

        items: list[lsp.CompletionItem] = []

        # Determine context and provide appropriate completions
        trigger_char = params.context.trigger_character if params.context else None
        logger.debug(f"Trigger character: {trigger_char}")

        self._add_trigger_completions(items, text_before, trigger_char)

        # Python evaluation completions
        if trigger_char == "@" or "@(" in text_before:
            _extend(
                items,
                await self._get_python_eval_completions(source, line, col),
                "python eval",
            )

        # @ object completions (@.env, @.imp, etc.)
        if "@." in text_before:
            _extend(items, self._at_objects.complete(text_before), "@ object")
            _extend(
                items,
                await self._at_objects.complete_imp_attributes(text_before, doc.path),
                "@.imp attribute",
            )

        # Xontrib completions
        if "xontrib" in text_before.lower():
            _extend(items, self._names.complete_xontribs(text_before), "xontrib")

        if self._is_in_subprocess_context(uri, line, col):
            # Subprocess command completions
            _extend(items, self._commands.complete(text_before), "command")
        else:
            # Python completions
            _extend(
                items,
                await self.server.python_delegate.get_completions(
                    source, line, col, doc.path
                ),
                "python",
            )

        # Always add xonsh builtins
        _extend(items, self._names.complete(text_before), "xonsh builtin")

        logger.debug(f"Returning {len(items)} total completions")
        return lsp.CompletionList(is_incomplete=False, items=items)

    def _add_trigger_completions(
        self, items: list[lsp.CompletionItem], text_before: str, trigger_char: str | None
    ) -> None:
        """Add env, path and glob completions triggered by the text before the cursor."""
        # Environment variable completions
        if trigger_char == "$" or "$" in text_before:
            _extend(items, self._env.complete(text_before), "env")

        # Environment variable method completions ($PATH.append, etc.)
        if "." in text_before and "$" in text_before:
            _extend(items, self._env.complete_methods(text_before), "env method")

        # Path completions
        if trigger_char == "/" or self._paths.is_path_context(text_before):
            _extend(items, self._paths.complete(text_before), "path")

        # Glob completions
        if trigger_char == "`":
            _extend(items, self._paths.complete_glob(), "glob")

    def _is_in_subprocess_context(self, uri: str, line: int, col: int) -> bool:
        """Check if the position is in a subprocess context."""
        parse_result = self.server.parse_document(uri)
        in_subprocess = False
        if parse_result and parse_result.tree:
            in_subprocess = self.server.parser.is_in_subprocess_context(
                parse_result.tree, line, col
            )
        logger.debug(f"In subprocess context: {in_subprocess}")
        return in_subprocess

    def resolve_completion(self, item: lsp.CompletionItem) -> lsp.CompletionItem:
        """Resolve additional completion item details."""
        # Add documentation based on item kind
        if item.data:
            data = item.data
            if isinstance(data, dict):
                if data.get("type") == "env_var":
                    var_name = data.get("name", "")
                    value = os.environ.get(var_name, "")
                    item.documentation = lsp.MarkupContent(
                        kind=lsp.MarkupKind.Markdown,
                        value=f"**Environment Variable**\n\n`${var_name}` = `{value}`",
                    )
                elif data.get("type") == "command":
                    cmd = data.get("name", "")
                    path = shutil.which(cmd)
                    item.documentation = lsp.MarkupContent(
                        kind=lsp.MarkupKind.Markdown,
                        value=f"**Command**\n\n`{cmd}`\n\nPath: `{path or 'not found'}`",
                    )
                elif data.get("type") == "xonsh_builtin":
                    name = data.get("name", "")
                    doc = XONSH_BUILTINS.get(name, {}).get("doc", "")
                    item.documentation = lsp.MarkupContent(
                        kind=lsp.MarkupKind.Markdown,
                        value=f"**Xonsh Builtin**\n\n{doc}",
                    )

        return item

    async def _get_python_eval_completions(
        self, source: str, line: int, col: int
    ) -> list[lsp.CompletionItem]:
        """Get completions inside @() Python evaluation."""
        # Delegate to Python completions
        return await self.server.python_delegate.get_completions(source, line, col, None)
