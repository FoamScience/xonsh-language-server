"""Child-side document state for the LSP proxy backend.

Turns xonsh sources into the Python text the child sees, tracks versions and
URIs per document, and maps child positions back to the original xonsh source.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from lsprotocol import types as lsp

from xonsh_lsp.preprocessing import (
    PreprocessResult,
    map_position_from_processed,
    preprocess_with_mapping,
)
from xonsh_lsp.python_backend_common import remap_text_edit

logger = logging.getLogger(__name__)

# Directories never scanned for sibling .xsh modules.
# Stub declarations prepended to preprocessed source so the child backend
# recognises xonsh placeholder variables (__xonsh_env__, etc.) and xonsh
# Path extensions (.cd(), .mkdir() returning self, etc.).
#
# __xonsh_env__ is generated per document as a TypedDict so that subscript
# access (__xonsh_env__["HOME"]) types as ``str``, __xonsh_env__["XONSH_DEBUG"]
# as ``int``, etc. — see build_xonsh_env_typed_dict_lines.
# File-level pragma suppresses the not-required-access warning on
# ``__xonsh_env__["X"]`` — xonsh treats env vars as defaulted, so flagging
# every subscript as "may be missing" is noise, not a real bug.
_XONSH_PREAMBLE_HEAD = [
    "# pyright: reportTypedDictNotRequiredAccess=false",
    "import typing as __xonsh_typing__",
    "import pathlib as __xonsh_pathlib__",
]
_XONSH_PREAMBLE_TAIL = [
    "__xonsh_env__: __xonsh_env_dict__ = {}  # type: ignore",
    "__xonsh_subproc__: __xonsh_typing__.Any = None",
    "__xonsh_at__: __xonsh_typing__.Any = None",
    "class __xonsh_Path__(__xonsh_pathlib__.Path):",
    "    def cd(self) -> '__xonsh_Path__': ...",
    "    def mkdir(self, *a: __xonsh_typing__.Any, "
    "**kw: __xonsh_typing__.Any) -> '__xonsh_Path__': ...",
    "    def __truediv__(self, o: __xonsh_typing__.Any) -> '__xonsh_Path__': ...",
    "    def __enter__(self) -> '__xonsh_Path__': ...",
    "    def __exit__(self, *a: __xonsh_typing__.Any) -> None: ...",
]


def _build_xonsh_preamble(user_env_vars: set[str]) -> tuple[str, int]:
    """Return (preamble_text, line_count) for the given doc's user env vars."""
    from .xonsh_types import build_xonsh_env_typed_dict_lines

    typed_dict_lines = build_xonsh_env_typed_dict_lines(user_env_vars)
    all_lines = _XONSH_PREAMBLE_HEAD + typed_dict_lines + _XONSH_PREAMBLE_TAIL
    return "\n".join(all_lines) + "\n", len(all_lines)


# Baseline line count for documents with no user-defined env vars. Variable
# (depends on the size of the env-var registry) but stable across runs.
_XONSH_PREAMBLE_LINE_COUNT = _build_xonsh_preamble(set())[1]


@dataclass
class _SyncState:
    """Per-document synchronization state stored after each sync."""

    preprocess_result: PreprocessResult
    preamble_lines: int = 0


class ProxyDocuments:
    """Per-document sync state and position/URI mapping for the child server."""

    def __init__(self) -> None:
        self.doc_versions: dict[str, int] = {}
        self.uri_map: dict[str, str] = {}  # py_uri -> original_uri
        self.sync_state: dict[str, _SyncState] = {}  # uri -> per-doc state

    def file_uri(self, path: str | None) -> str:
        """Convert a file path to a URI with .py extension.

        Backends like Pyright ignore files without a .py extension,
        so we rewrite .xsh/.xonshrc URIs to .py for the child.
        """
        if path is None:
            return "file:///untitled.py"
        p = Path(path)
        if p.suffix in (".xsh", ".xonshrc") or p.name in (".xonshrc", "xonshrc"):
            p = p.with_suffix(".py")
        return p.as_uri()

    def sync(self, source: str, path: str | None) -> tuple[str, str, int]:
        """Record a new revision of a document for the child LSP server.

        Preprocesses xonsh source to Python, masks xonsh-only lines,
        prepends stub declarations, and bumps the document version.

        Returns:
            Tuple of (uri, final_source_for_child, version); version 0 means
            the child has not seen the document yet.
        """
        preprocess_result = preprocess_with_mapping(source)
        masked_source = preprocess_result.source

        # Alias Path to __xonsh_Path__ so xonsh Path extensions
        # (.cd(), .mkdir() returning self, etc.) are available without
        # shifting column positions (which would break position mapping).
        has_xonsh_path = "Path(" in masked_source
        if has_xonsh_path:
            lines = masked_source.split("\n")
            for i, line in enumerate(lines):
                if line.strip() == "from pathlib import Path":
                    lines[i] = "Path = __xonsh_Path__"
                    break
            masked_source = "\n".join(lines)

        # Prepend stub declarations when xonsh placeholders or Path are present
        preamble_lines = 0
        if has_xonsh_path or any(
            p in preprocess_result.source
            for p in ("__xonsh_env__", "__xonsh_subproc__", "__xonsh_at__")
        ):
            preamble_text, preamble_lines = _build_xonsh_preamble(
                preprocess_result.user_env_vars
            )
            masked_source = preamble_text + masked_source

        uri = self.file_uri(path)

        # Store per-document state for position mapping in diagnostics
        self.sync_state[uri] = _SyncState(
            preprocess_result=preprocess_result,
            preamble_lines=preamble_lines,
        )

        # Track mapping from .py URI back to original URI
        if path is not None:
            original_uri = Path(path).as_uri()
            if uri != original_uri:
                self.uri_map[uri] = original_uri

        if uri not in self.doc_versions:
            self.doc_versions[uri] = 0
        else:
            self.doc_versions[uri] += 1

        return uri, masked_source, self.doc_versions[uri]

    def preamble_offset(self, uri: str) -> int:
        """Return the number of preamble lines added for a document."""
        state = self.sync_state.get(uri)
        return state.preamble_lines if state else 0

    def remap_workspace_edit(
        self,
        edit: lsp.WorkspaceEdit,
    ) -> lsp.WorkspaceEdit | None:
        """Remap a WorkspaceEdit from child coordinates to original xonsh.

        Edits targeting any document this proxy synced (every open xonsh doc,
        not just the current one) are in that document's preprocessed +
        preamble-shifted coordinates and are remapped with its own sync state.
        Edits to files the child read from disk pass through unchanged.

        Only `changes` and `TextDocumentEdit` entries in `document_changes` are
        kept. File-level operations (create/rename/delete file) are dropped.

        Fails closed: if any edit to a synced document cannot be mapped back
        (masked line, preamble region), the whole rename is refused — applying
        a partial rename would silently corrupt code.
        """

        def remap_edits(
            child_uri: str, edits: Sequence[lsp.TextEdit]
        ) -> tuple[str, list[lsp.TextEdit]] | None:
            original_uri = self.uri_map.get(child_uri, child_uri)
            state = self.sync_state.get(child_uri)
            remapped: list[lsp.TextEdit] = []
            for e in edits:
                text_edit = remap_text_edit(
                    state.preprocess_result if state else None,
                    e.range.start.line,
                    e.range.start.character,
                    e.range.end.line,
                    e.range.end.character,
                    e.new_text,
                    is_current=state is not None,
                    preamble_offset=state.preamble_lines if state else 0,
                )
                if text_edit is None:
                    logger.debug(
                        f"Unmappable rename edit in {child_uri}; refusing rename"
                    )
                    return None
                remapped.append(text_edit)
            return original_uri, remapped

        changes: dict[str, list[lsp.TextEdit]] = {}

        if edit.changes:
            for child_uri, edits in edit.changes.items():
                result = remap_edits(child_uri, edits)
                if result is None:
                    return None
                target_uri, remapped = result
                if remapped:
                    changes.setdefault(target_uri, []).extend(remapped)

        if edit.document_changes:
            for doc_change in edit.document_changes:
                if not isinstance(doc_change, lsp.TextDocumentEdit):
                    continue  # drop file-level operations for now
                child_uri = doc_change.text_document.uri
                text_edits = [
                    te for te in doc_change.edits if isinstance(te, lsp.TextEdit)
                ]
                result = remap_edits(child_uri, text_edits)
                if result is None:
                    return None
                target_uri, remapped = result
                if remapped:
                    changes.setdefault(target_uri, []).extend(remapped)

        if not changes:
            return None

        return lsp.WorkspaceEdit(changes=changes)

    def remap_workspace_symbol_uri(self, symbol: lsp.WorkspaceSymbol) -> None:
        """Remap .py URIs back to original .xsh URIs in a workspace symbol."""
        loc = symbol.location
        if isinstance(loc, lsp.Location):
            original_uri = self.uri_map.get(loc.uri, loc.uri)
            if original_uri != loc.uri:
                symbol.location = lsp.Location(
                    uri=original_uri,
                    range=loc.range,
                )

    def normalize_locations(
        self,
        result: Any,
        preprocess_result: Any,
        path: str | None,
    ) -> list[lsp.Location]:
        """Normalize definition/reference results to a list of Locations.

        Maps positions back from preprocessed to original coordinates for
        locations in the same file, accounting for the preamble offset.
        """
        if result is None:
            return []

        uri = self.file_uri(path)
        preamble = self.preamble_offset(uri)

        locations: list[lsp.Location] = []
        items = result if isinstance(result, list) else [result]

        for item in items:
            if isinstance(item, lsp.Location):
                loc = item
            elif isinstance(item, lsp.LocationLink):
                loc = lsp.Location(
                    uri=item.target_uri,
                    range=item.target_range,
                )
            else:
                continue

            # Map positions back if this is the same file
            if loc.uri == uri and preprocess_result is not None:
                start_line, start_col = map_position_from_processed(
                    preprocess_result,
                    loc.range.start.line - preamble,
                    loc.range.start.character,
                )
                end_line, end_col = map_position_from_processed(
                    preprocess_result,
                    loc.range.end.line - preamble,
                    loc.range.end.character,
                )
                loc = lsp.Location(
                    uri=loc.uri,
                    range=lsp.Range(
                        start=lsp.Position(line=start_line, character=start_col),
                        end=lsp.Position(line=end_line, character=end_col),
                    ),
                )

            locations.append(loc)

        return locations

    def remap_diagnostics(
        self, params: lsp.PublishDiagnosticsParams
    ) -> tuple[str, list[lsp.Diagnostic]]:
        """Map diagnostics published by the child LSP server to the original doc.

        Maps diagnostic positions back from preprocessed to original coordinates
        and filters out diagnostics on masked (xonsh-only) lines.

        Returns:
            Tuple of (original_uri, diagnostics).
        """
        # Map .py URI back to original .xsh URI
        original_uri = self.uri_map.get(params.uri, params.uri)
        raw_diagnostics = params.diagnostics or []

        state = self.sync_state.get(params.uri)
        if state is None:
            # No sync state — forward as-is (shouldn't normally happen)
            return original_uri, raw_diagnostics

        preamble = state.preamble_lines
        pp = state.preprocess_result
        masked = pp.masked_lines

        adjusted: list[lsp.Diagnostic] = []
        for diag in raw_diagnostics:
            # Subtract preamble offset
            start_line = diag.range.start.line - preamble
            end_line = diag.range.end.line - preamble
            if start_line < 0:
                continue  # diagnostic is on a preamble stub line — skip

            # Map from preprocessed coordinates back to original
            orig_start_line, orig_start_col = map_position_from_processed(
                pp, start_line, diag.range.start.character
            )
            orig_end_line, orig_end_col = map_position_from_processed(
                pp, end_line, diag.range.end.character
            )

            # Skip diagnostics whose start line falls on a masked xonsh line
            if orig_start_line in masked:
                continue

            adjusted.append(
                lsp.Diagnostic(
                    range=lsp.Range(
                        start=lsp.Position(line=orig_start_line, character=orig_start_col),
                        end=lsp.Position(line=orig_end_line, character=orig_end_col),
                    ),
                    message=diag.message,
                    severity=diag.severity,
                    code=diag.code,
                    source=diag.source,
                    related_information=diag.related_information,
                    tags=diag.tags,
                    code_description=diag.code_description,
                    data=diag.data,
                )
            )

        return original_uri, adjusted
