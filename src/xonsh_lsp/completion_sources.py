"""
Completion sources composed by XonshCompletionProvider, one per completion kind.
"""

from __future__ import annotations

import logging
import os
import pkgutil
import sys
from typing import TYPE_CHECKING

from lsprotocol import types as lsp

from xonsh_lsp.xonsh_builtins import (
    ENV_PATH_METHODS,
    XONSH_ALIASES,
    XONSH_AT_OBJECTS,
    XONSH_BUILTINS,
    XONSH_MAGIC_VARS,
    XONSH_XONTRIBS,
)

if TYPE_CHECKING:
    from xonsh_lsp.server import XonshLanguageServer

logger = logging.getLogger(__name__)


class EnvVarCompletions:
    """Environment variable and `$VAR.` method completions."""

    def complete(self, text_before: str) -> list[lsp.CompletionItem]:
        """Get environment variable completions."""
        items = []

        # Get prefix after $
        prefix = ""
        if "${" in text_before:
            prefix = text_before.split("${")[-1].rstrip("}")
        elif "$" in text_before:
            prefix = text_before.split("$")[-1]

        # Add environment variables
        for name, value in sorted(os.environ.items()):
            if prefix.lower() in name.lower():
                # Truncate long values
                display_value = value if len(value) < 50 else value[:47] + "..."
                items.append(
                    lsp.CompletionItem(
                        label=name,
                        kind=lsp.CompletionItemKind.Variable,
                        detail=display_value,
                        insert_text=name,
                        filter_text=name,
                        sort_text=f"0_{name}",
                        data={"type": "env_var", "name": name},
                    )
                )

        # Add xonsh magic variables
        for name, info in XONSH_MAGIC_VARS.items():
            if prefix.lower() in name.lower():
                items.append(
                    lsp.CompletionItem(
                        label=name,
                        kind=lsp.CompletionItemKind.Variable,
                        detail=info.get("type", ""),
                        documentation=info.get("doc", ""),
                        insert_text=name,
                        filter_text=name,
                        sort_text=f"1_{name}",
                    )
                )

        return items

    def complete_methods(self, text_before: str) -> list[lsp.CompletionItem]:
        """Get method completions for $VAR. patterns (e.g., $PATH.append)."""
        import re

        match = re.search(r'\$(\w+)\.\w*$', text_before)
        if not match:
            return []

        var_name = match.group(1)
        var_info = XONSH_MAGIC_VARS.get(var_name)
        if not var_info:
            return []

        var_type = var_info.get("type", "")
        if var_type != "EnvPath":
            return []

        items = []
        for name, info in ENV_PATH_METHODS.items():
            items.append(
                lsp.CompletionItem(
                    label=name,
                    kind=lsp.CompletionItemKind.Method,
                    detail=info.get("signature", ""),
                    documentation=info.get("doc", ""),
                    insert_text=name,
                    sort_text=f"0_{name}",
                )
            )

        return items


class CommandCompletions:
    """Subprocess command completions from PATH."""

    def __init__(self):
        self._command_cache: list[str] | None = None
        self._command_cache_time: float = 0

    def complete(self, text_before: str) -> list[lsp.CompletionItem]:
        """Get subprocess command completions from PATH."""
        items = []

        # Get command prefix
        parts = text_before.split()
        prefix = parts[-1] if parts else ""

        # Remove subprocess markers
        for marker in ["$(", "!(", "$[", "![", "@$("]:
            if prefix.startswith(marker):
                prefix = prefix[len(marker) :]
                break

        # Get commands from PATH
        commands = self.available_commands()

        for cmd in commands:
            if prefix.lower() in cmd.lower():
                items.append(
                    lsp.CompletionItem(
                        label=cmd,
                        kind=lsp.CompletionItemKind.Function,
                        detail="command",
                        sort_text=f"2_{cmd}",
                        data={"type": "command", "name": cmd},
                    )
                )

        return items

    def available_commands(self) -> list[str]:
        """Get list of available commands from PATH."""
        import time

        # Cache commands for 60 seconds
        now = time.time()
        if self._command_cache and (now - self._command_cache_time) < 60:
            return self._command_cache

        commands = set()
        path_dirs = os.environ.get("PATH", "").split(os.pathsep)

        for path_dir in path_dirs:
            try:
                if os.path.isdir(path_dir):
                    for entry in os.listdir(path_dir):
                        full_path = os.path.join(path_dir, entry)
                        if os.path.isfile(full_path) and os.access(full_path, os.X_OK):
                            commands.add(entry)
            except (PermissionError, OSError):
                continue

        self._command_cache = sorted(commands)
        self._command_cache_time = now

        return self._command_cache


class PathCompletions:
    """File path and glob pattern completions."""

    def complete(self, text_before: str) -> list[lsp.CompletionItem]:
        """Get file path completions."""
        directory, prefix = self._split_path_text(text_before)

        # List directory contents
        try:
            entries = os.listdir(directory)
        except (PermissionError, OSError):
            return []

        return [
            self._path_completion_item(directory, entry)
            for entry in entries
            if (prefix.startswith(".") or not entry.startswith("."))
            and prefix.lower() in entry.lower()
        ]

    @staticmethod
    def _split_path_text(text_before: str) -> tuple[str, str]:
        """Split the path being typed into (directory, basename prefix)."""
        # Extract path from text
        path_start = max(
            text_before.rfind(" "),
            text_before.rfind("("),
            text_before.rfind("["),
            text_before.rfind('"'),
            text_before.rfind("'"),
        )
        path_text = text_before[path_start + 1 :] if path_start >= 0 else text_before

        # Expand ~ and environment variables
        try:
            expanded = os.path.expanduser(os.path.expandvars(path_text))
        except Exception:
            expanded = path_text

        # Get directory and prefix
        if os.path.isdir(expanded):
            return expanded, ""
        return os.path.dirname(expanded) or ".", os.path.basename(expanded)

    @staticmethod
    def _path_completion_item(directory: str, entry: str) -> lsp.CompletionItem:
        is_dir = os.path.isdir(os.path.join(directory, entry))
        return lsp.CompletionItem(
            label=entry + ("/" if is_dir else ""),
            kind=(
                lsp.CompletionItemKind.Folder
                if is_dir
                else lsp.CompletionItemKind.File
            ),
            detail="directory" if is_dir else "file",
            insert_text=entry + ("/" if is_dir else ""),
            sort_text=f"{'0' if is_dir else '1'}_{entry}",
        )

    def complete_glob(self) -> list[lsp.CompletionItem]:
        """Get glob pattern completions."""
        patterns = [
            ("*", "Match any characters"),
            ("**", "Match recursively"),
            ("?", "Match single character"),
            ("[abc]", "Match character set"),
            ("[!abc]", "Match inverted set"),
            ("[a-z]", "Match character range"),
            ("*.py", "Python files"),
            ("**/*.py", "All Python files recursively"),
            (".*", "Hidden files"),
        ]

        return [
            lsp.CompletionItem(
                label=pattern,
                kind=lsp.CompletionItemKind.Snippet,
                detail=description,
                insert_text=pattern,
            )
            for pattern, description in patterns
        ]

    def is_path_context(self, text_before: str) -> bool:
        """Check if we're in a path completion context."""
        # Look for path indicators
        path_indicators = [
            "/",
            "~/",
            "./",
            "../",
            'p"',
            "p'",
            'pf"',
            "pf'",
        ]
        return any(indicator in text_before for indicator in path_indicators)


class XonshNameCompletions:
    """Xonsh builtin, alias and xontrib name completions."""

    def complete(self, text_before: str) -> list[lsp.CompletionItem]:
        """Get xonsh builtin completions."""
        items = []

        # Get prefix
        parts = text_before.split()
        prefix = parts[-1] if parts else ""

        # Add xonsh builtins
        for name, info in XONSH_BUILTINS.items():
            if prefix.lower() in name.lower():
                items.append(
                    lsp.CompletionItem(
                        label=name,
                        kind=lsp.CompletionItemKind.Function,
                        detail=info.get("signature", ""),
                        documentation=info.get("doc", ""),
                        insert_text=info.get("snippet", name),
                        insert_text_format=lsp.InsertTextFormat.Snippet,
                        sort_text=f"3_{name}",
                        data={"type": "xonsh_builtin", "name": name},
                    )
                )

        # Add xonsh aliases
        for name, info in XONSH_ALIASES.items():
            if prefix.lower() in name.lower():
                items.append(
                    lsp.CompletionItem(
                        label=name,
                        kind=lsp.CompletionItemKind.Keyword,
                        detail=info.get("description", "alias"),
                        documentation=info.get("doc", ""),
                        sort_text=f"4_{name}",
                    )
                )

        return items

    def complete_xontribs(self, text_before: str) -> list[lsp.CompletionItem]:
        """Get xontrib name completions."""
        items = []

        # Check if we're after "xontrib load"
        if "load" not in text_before.lower():
            # Just suggest "load" subcommand
            items.append(
                lsp.CompletionItem(
                    label="load",
                    kind=lsp.CompletionItemKind.Keyword,
                    detail="Load xontrib extension",
                    insert_text="load ",
                    sort_text="0_load",
                )
            )
            return items

        # Get prefix after "load"
        parts = text_before.split()
        prefix = ""
        if parts and parts[-1] not in ("load", "xontrib"):
            prefix = parts[-1]

        for name, info in XONSH_XONTRIBS.items():
            if prefix.lower() in name.lower():
                items.append(
                    lsp.CompletionItem(
                        label=name,
                        kind=lsp.CompletionItemKind.Module,
                        detail="xontrib",
                        documentation=info.get("doc", ""),
                        insert_text=name,
                        sort_text=f"1_{name}",
                    )
                )

        return items


class AtObjectCompletions:
    """`@.` object attribute and `@.imp` module completions."""

    def __init__(self, server: XonshLanguageServer):
        self.server = server
        self._imp_module_cache: list[str] | None = None

    def complete(self, text_before: str) -> list[lsp.CompletionItem]:
        """Get @ object attribute completions (@.env, @.imp, etc.)."""
        if "@." not in text_before:
            return []

        after_at = text_before.split("@.")[-1]

        if "." in after_at:
            head, _, tail = after_at.partition(".")
            if head == "imp" and "." not in tail:
                return self._complete_imp_modules(tail)
            return []

        prefix = after_at
        items = []
        for name, info in XONSH_AT_OBJECTS.items():
            if prefix.lower() in name.lower():
                items.append(
                    lsp.CompletionItem(
                        label=name,
                        kind=lsp.CompletionItemKind.Property,
                        detail="@ object attribute",
                        documentation=lsp.MarkupContent(
                            kind=lsp.MarkupKind.Markdown,
                            value=(
                                f"{info.get('doc', '')}\n\n"
                                f"**Example:** `{info.get('example', '')}`"
                            ),
                        ),
                        insert_text=name,
                        sort_text=f"0_{name}",
                    )
                )

        return items

    def top_level_modules(self) -> list[str]:
        """Return cached list of importable top-level Python modules."""
        if self._imp_module_cache is not None:
            return self._imp_module_cache

        names: set[str] = set(sys.builtin_module_names)
        try:
            for module_info in pkgutil.iter_modules():
                name = module_info.name
                if name and not name.startswith("_"):
                    names.add(name)
        except Exception as e:
            logger.debug(f"pkgutil.iter_modules failed: {e}")

        self._imp_module_cache = sorted(n for n in names if not n.startswith("_"))
        return self._imp_module_cache

    async def complete_imp_attributes(
        self, text_before: str, doc_path: str | None
    ) -> list[lsp.CompletionItem]:
        """Complete attributes of `@.imp.<dotted.path>.<prefix>` via the Python backend.

        We feed the backend a synthetic source `import <dotted>; <dotted>.<prefix>`
        so Jedi/Pyright/ty resolve the module's real attributes without us
        importing it ourselves.
        """
        if "@.imp." not in text_before:
            return []

        after_imp = text_before.rsplit("@.imp.", 1)[-1]
        if "." not in after_imp:
            # `@.imp.<prefix>` — handled by module-name completion.
            return []

        parts = after_imp.split(".")
        # Last entry is the prefix being typed (may be "" after a trailing dot).
        if not all(p == "" or p.isidentifier() for p in parts):
            return []

        *module_parts, prefix = parts
        if not module_parts or not all(module_parts):
            return []

        dotted = ".".join(module_parts)
        synthetic = f"import {dotted}\n{dotted}.{prefix}"
        line = 1
        col = len(dotted) + 1 + len(prefix)

        try:
            return await self.server.python_delegate.get_completions(
                synthetic, line, col, doc_path
            )
        except Exception as e:
            logger.debug(f"@.imp deep completion failed: {e}")
            return []

    def _complete_imp_modules(self, prefix: str) -> list[lsp.CompletionItem]:
        """Complete top-level Python module names after `@.imp.`."""
        items = []
        prefix_lower = prefix.lower()
        for name in self.top_level_modules():
            if name.lower().startswith(prefix_lower):
                items.append(
                    lsp.CompletionItem(
                        label=name,
                        kind=lsp.CompletionItemKind.Module,
                        detail="@.imp module",
                        documentation=lsp.MarkupContent(
                            kind=lsp.MarkupKind.Markdown,
                            value=f"Import `{name}` lazily via `@.imp.{name}`.",
                        ),
                        insert_text=name,
                        sort_text=f"0_{name}",
                    )
                )
        return items
