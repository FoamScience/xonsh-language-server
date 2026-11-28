"""Semantic token remapping from a child LSP server to xonsh documents."""

from __future__ import annotations

from typing import TYPE_CHECKING

from lsprotocol import types as lsp

from xonsh_lsp.preprocessing import PreprocessResult, map_position_from_processed

if TYPE_CHECKING:
    from xonsh_lsp.proxy_documents import _SyncState

# Mapping from xonsh node types to semantic token type names.
# Used to emit synthetic tokens for xonsh constructs that replace child tokens.
_XONSH_SEMANTIC_TOKEN_TYPES: dict[str, str] = {
    "env_variable": "variable",
    "env_variable_braced": "variable",
    "captured_subprocess": "macro",
    "captured_subprocess_object": "macro",
    "uncaptured_subprocess": "macro",
    "uncaptured_subprocess_object": "macro",
    "tokenized_substitution": "macro",
    "python_evaluation": "variable",
    "at_object": "variable",
    "path_string": "string",
    "macro_call": "function",
    "regex_glob": "string",
    "glob_pattern": "string",
    "formatted_glob": "string",
    "custom_function_glob": "string",
    "glob_path": "string",
    "regex_path_glob": "string",
}


def _token_in_replacement(
    mapping: list[tuple[int, int]], proc_start: int, proc_end: int
) -> bool:
    """Check if a token falls entirely within a non-1:1 mapping segment.

    Returns True when both proc_start and proc_end lie in the same segment
    whose processed range differs from its original range (i.e. a replacement).
    Tokens in such segments have no meaningful original position.
    """
    for i in range(len(mapping) - 1):
        seg_orig_start = mapping[i][0]
        seg_proc_start = mapping[i][1]
        seg_orig_end = mapping[i + 1][0]
        seg_proc_end = mapping[i + 1][1]

        if seg_proc_start <= proc_start and proc_end <= seg_proc_end:
            # Token is within this segment
            return (seg_proc_end - seg_proc_start) != (seg_orig_end - seg_orig_start)

    return False


def _decode_semantic_tokens(data: list[int]) -> list[tuple[int, int, int, int, int]]:
    """Decode delta-encoded groups of 5 into absolute positions.

    Format: [deltaLine, deltaStartChar, length, tokenType, tokenModifiers, ...]
    """
    absolute_tokens: list[tuple[int, int, int, int, int]] = []
    current_line = 0
    current_char = 0
    for i in range(0, len(data), 5):
        delta_line = data[i]
        delta_char = data[i + 1]
        length = data[i + 2]
        token_type = data[i + 3]
        token_modifiers = data[i + 4]

        if delta_line > 0:
            current_line += delta_line
            current_char = delta_char
        else:
            current_char += delta_char

        absolute_tokens.append(
            (current_line, current_char, length, token_type, token_modifiers)
        )
    return absolute_tokens


def _encode_semantic_tokens(tokens: list[tuple[int, int, int, int, int]]) -> list[int]:
    """Re-encode sorted absolute tokens to delta format."""
    encoded: list[int] = []
    prev_line = 0
    prev_char = 0
    for line, char, length, token_type, token_modifiers in tokens:
        delta_line = line - prev_line
        if delta_line > 0:
            delta_char = char
        else:
            delta_char = char - prev_char

        encoded.extend([delta_line, delta_char, length, token_type, token_modifiers])
        prev_line = line
        prev_char = char
    return encoded


def _original_line_of(pp: PreprocessResult, pre_line: int) -> int | None:
    """Map preprocessed line to original line, accounting for added import lines.

    Returns None for lines that are themselves added import lines.
    """
    if pp.added_lines_before <= 0:
        return pre_line
    if pre_line >= pp.added_line_position + pp.added_lines_before:
        return pre_line - pp.added_lines_before
    if pre_line >= pp.added_line_position:
        return None
    return pre_line


def _xonsh_replacement_tokens(
    pp: PreprocessResult,
) -> list[tuple[int, int, int, int, int]]:
    """Synthetic tokens for single-line xonsh replacement regions."""
    from xonsh_lsp.server import SEMANTIC_TOKEN_TYPES

    tokens: list[tuple[int, int, int, int, int]] = []
    for rr_start_line, rr_start_col, rr_end_line, rr_end_col, rr_type in pp.replacement_regions:
        if rr_start_line != rr_end_line:
            continue  # skip multi-line replacements
        if rr_start_line in pp.masked_lines:
            continue
        token_type_name = _XONSH_SEMANTIC_TOKEN_TYPES.get(rr_type)
        if token_type_name and token_type_name in SEMANTIC_TOKEN_TYPES:
            type_idx = SEMANTIC_TOKEN_TYPES.index(token_type_name)
            tokens.append(
                (rr_start_line, rr_start_col, rr_end_col - rr_start_col, type_idx, 0)
            )
    return tokens


class SemanticTokenRemapper:
    """Maps child semantic tokens to original coordinates and to our legend."""

    def __init__(self) -> None:
        self.type_remap: list[int] = []
        self.modifier_remap: list[int] = []

    def remap(
        self, data: list[int], state: _SyncState
    ) -> lsp.SemanticTokens | None:
        """Remap semantic token data from child coordinates to original.

        Decodes delta-encoded token positions to absolute, subtracts preamble,
        maps columns back via preprocessing, filters preamble/masked tokens,
        remaps type/modifier indices, and re-encodes to delta format.
        """
        if not data:
            return lsp.SemanticTokens(data=[])

        # Pass 1: remap non-replacement tokens from child
        remapped: list[tuple[int, int, int, int, int]] = []
        for token in _decode_semantic_tokens(data):
            remapped_token = self._remap_child_token(token, state)
            if remapped_token is not None:
                remapped.append(remapped_token)

        # Pass 2: emit synthetic tokens for xonsh replacement regions
        remapped.extend(_xonsh_replacement_tokens(state.preprocess_result))

        # Sort by (line, char) for proper delta encoding
        remapped.sort(key=lambda t: (t[0], t[1]))

        return lsp.SemanticTokens(data=_encode_semantic_tokens(remapped))

    def _remap_child_token(
        self, token: tuple[int, int, int, int, int], state: _SyncState
    ) -> tuple[int, int, int, int, int] | None:
        """Map one absolute child token to original coordinates, or None to drop it."""
        abs_line, abs_char, length, token_type, token_modifiers = token
        pp = state.preprocess_result

        # Subtract preamble
        pre_line = abs_line - state.preamble_lines
        if pre_line < 0:
            return None  # token is in preamble — skip

        orig_line = _original_line_of(pp, pre_line)
        if orig_line is None:
            return None  # token on added import line — skip

        # Get line mapping for column remapping
        mapping = (
            pp.line_mappings[orig_line]
            if orig_line < len(pp.line_mappings)
            else []
        )

        # Skip tokens that fall within a replacement region (e.g.
        # __xonsh_env__["PATH"] replacing $PATH) — handled by pass 2.
        if _token_in_replacement(mapping, abs_char, abs_char + length):
            return None

        # Map start and end positions back from preprocessed coordinates
        orig_line, orig_char = map_position_from_processed(
            pp, pre_line, abs_char
        )
        _, orig_end_char = map_position_from_processed(
            pp, pre_line, abs_char + length
        )

        # Recompute length in original coordinates
        orig_length = orig_end_char - orig_char
        if orig_length <= 0:
            return None  # token collapsed

        # Filter masked lines
        if orig_line in pp.masked_lines:
            return None

        token_type, token_modifiers = self._remap_token_legend(token_type, token_modifiers)
        return (orig_line, orig_char, orig_length, token_type, token_modifiers)

    def _remap_token_legend(self, token_type: int, token_modifiers: int) -> tuple[int, int]:
        """Remap token type and modifiers via legend remap arrays."""
        if self.type_remap and token_type < len(self.type_remap):
            token_type = self.type_remap[token_type]

        if self.modifier_remap and token_modifiers != 0:
            token_modifiers = self._remap_modifier_bitmask(token_modifiers)

        return token_type, token_modifiers

    def _remap_modifier_bitmask(self, bitmask: int) -> int:
        """Remap a modifier bitmask using the pre-computed remap array."""
        result = 0
        for child_bit in range(len(self.modifier_remap)):
            if bitmask & (1 << child_bit):
                our_bit = self.modifier_remap[child_bit]
                result |= 1 << our_bit
        return result

    def build_legend_remap(self, init_result: lsp.InitializeResult) -> None:
        """Build remap arrays from child's legend to our legend.

        If the child's legend matches ours exactly, the remap is identity.
        """
        from xonsh_lsp.server import SEMANTIC_TOKEN_MODIFIERS, SEMANTIC_TOKEN_TYPES

        caps = init_result.capabilities
        provider = getattr(caps, 'semantic_tokens_provider', None)
        if provider is None:
            self.type_remap = []
            self.modifier_remap = []
            return

        legend = provider.legend if hasattr(provider, 'legend') else None
        if legend is None:
            self.type_remap = []
            self.modifier_remap = []
            return

        # Build type remap: child_index -> our_index
        our_type_index = {name: i for i, name in enumerate(SEMANTIC_TOKEN_TYPES)}
        self.type_remap = [
            our_type_index.get(t, 0) for t in legend.token_types
        ]

        # Build modifier remap: child_bit -> our_bit
        our_mod_index = {name: i for i, name in enumerate(SEMANTIC_TOKEN_MODIFIERS)}
        self.modifier_remap = [
            our_mod_index.get(m, 0) for m in legend.token_modifiers
        ]
