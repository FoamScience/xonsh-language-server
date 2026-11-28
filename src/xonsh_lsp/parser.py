"""
Tree-sitter integration for xonsh parsing.

This module provides parsing capabilities using tree-sitter-xonsh grammar.
Falls back to basic parsing if xonsh grammar is not available.
"""

from __future__ import annotations

import logging
import pathlib
from dataclasses import dataclass
from typing import Iterator

from lsprotocol import types as lsp

try:
    from tree_sitter import Language, Parser, Node, Tree, Query, QueryCursor

    TREE_SITTER_AVAILABLE = True
except ImportError:
    TREE_SITTER_AVAILABLE = False
    Node = object  # type: ignore
    Tree = object  # type: ignore
    Language = object  # type: ignore
    Parser = object  # type: ignore
    Query = object  # type: ignore
    QueryCursor = object  # type: ignore

try:
    import tree_sitter_xonsh

    XONSH_GRAMMAR_AVAILABLE = True
except ImportError:
    XONSH_GRAMMAR_AVAILABLE = False
    tree_sitter_xonsh = None  # type: ignore

logger = logging.getLogger(__name__)


# Tree-sitter highlights.scm capture → LSP semantic token, ordered by descending
# priority. When multiple captures match the same node, the first listed wins.
# Indices must match SEMANTIC_TOKENS_LEGEND in server.py (both derive from
# lsprotocol's enum order).
_TYPE_INDEX: dict[str, int] = {t.value: i for i, t in enumerate(lsp.SemanticTokenTypes)}
_MOD_INDEX: dict[str, int] = {m.value: i for i, m in enumerate(lsp.SemanticTokenModifiers)}


def _mod_bits(*names: str) -> int:
    return sum(1 << _MOD_INDEX[n] for n in names)


_CAPTURES_ORDERED: list[tuple[str, str, tuple[str, ...]]] = [
    ("function.builtin",      "function",  ("defaultLibrary",)),
    ("function.method.call",  "method",    ()),
    ("variable.parameter",    "parameter", ()),  # flags (^-) beat function.call
    ("function.call",         "function",  ()),
    ("function",              "function",  ()),
    ("type",                  "type",      ()),
    ("module",                "namespace", ()),
    ("property",              "property",  ()),
    ("variable.builtin",      "variable",  ("defaultLibrary",)),
    ("constant.builtin",      "variable",  ("readonly", "defaultLibrary")),
    ("boolean",               "keyword",   ("readonly",)),
    ("keyword.exception",     "keyword",   ()),
    ("keyword.import",        "keyword",   ()),
    ("keyword.operator",      "keyword",   ()),
    ("keyword",               "keyword",   ()),
    ("operator",              "operator",  ()),
    ("string.regexp",         "regexp",    ()),
    ("string.special.path",   "string",    ()),
    ("string.special.symbol", "string",    ()),
    ("string.special",        "string",    ()),
    ("string.escape",         "string",    ()),
    ("string",                "string",    ()),
    ("number.float",          "number",    ()),
    ("number",                "number",    ()),
    ("comment",               "comment",   ()),
    ("attribute",             "decorator", ()),
    ("variable",              "variable",  ()),
]

# capture_name → (priority, type_index, modifier_bits)
_CAPTURE_INFO: dict[str, tuple[int, int, int]] = {
    name: (i, _TYPE_INDEX[t], _mod_bits(*mods))
    for i, (name, t, mods) in enumerate(_CAPTURES_ORDERED)
    if t in _TYPE_INDEX
}

_Token = tuple[int, int, int, int, int]


def _best_capture_per_range(
    captures: dict[str, list[Node]],
) -> dict[tuple[int, int], tuple[int, Node, int, int]]:
    # For each node range, keep the highest-priority capture only.
    best_per_range: dict[tuple[int, int], tuple[int, Node, int, int]] = {}
    for capture_name, nodes in captures.items():
        info = _CAPTURE_INFO.get(capture_name)
        if info is None:
            continue
        priority, type_idx, mod_bits = info
        for node in nodes:
            key = (node.start_byte, node.end_byte)
            existing = best_per_range.get(key)
            if existing is None or priority < existing[0]:
                best_per_range[key] = (priority, node, type_idx, mod_bits)
    return best_per_range


def _single_line_tokens(
    best_per_range: dict[tuple[int, int], tuple[int, Node, int, int]],
) -> list[_Token]:
    tokens: list[_Token] = []
    for _, node, type_idx, mod_bits in best_per_range.values():
        row, col = node.start_point
        end_row, end_col = node.end_point
        if row != end_row:
            continue
        length = end_col - col
        if length <= 0:
            continue
        tokens.append((row, col, length, type_idx, mod_bits))
    return tokens


def _drop_nested_tokens(tokens: list[_Token]) -> list[_Token]:
    # Drop tokens nested inside the previous one (e.g. string_content inside
    # string — highlights.scm captures both, but we want a single outer span).
    deduped: list[_Token] = []
    for tok in tokens:
        if deduped:
            prev = deduped[-1]
            if tok[0] == prev[0] and tok[1] < prev[1] + prev[2]:
                continue
        deduped.append(tok)
    return deduped


def _encode_tokens(tokens: list[_Token]) -> list[int]:
    data: list[int] = []
    prev_line = prev_col = 0
    for line, col, length, type_idx, mod_bits in tokens:
        delta_line = line - prev_line
        delta_col = col if delta_line else col - prev_col
        data.extend([delta_line, delta_col, length, type_idx, mod_bits])
        prev_line, prev_col = line, col
    return data


@dataclass
class NodeInfo:
    """Information about a parsed node."""

    type: str
    text: str
    start_point: tuple[int, int]  # (row, col)
    end_point: tuple[int, int]  # (row, col)
    start_byte: int
    end_byte: int
    children: list[NodeInfo]


@dataclass
class ParseResult:
    """Result of parsing a document."""

    tree: Tree | None
    errors: list[NodeInfo]
    env_variables: list[NodeInfo]
    subprocesses: list[NodeInfo]
    python_regions: list[tuple[int, int]]  # (start_byte, end_byte)
    macro_calls: list[NodeInfo]
    xontrib_statements: list[NodeInfo]
    at_objects: list[NodeInfo]
    globs: list[NodeInfo]
    path_literals: list[NodeInfo]


class XonshParser:
    """Parser for xonsh files using tree-sitter."""

    # Node types for xonsh-specific constructs
    ENV_VAR_TYPES = {"env_variable", "env_variable_braced"}
    SUBPROCESS_TYPES = {
        "captured_subprocess",
        "captured_subprocess_object",
        "uncaptured_subprocess",
        "uncaptured_subprocess_object",
        "background_command",
        "bare_subprocess",  # Scanner-detected bare subprocess commands
    }
    PYTHON_EVAL_TYPES = {"python_evaluation", "tokenized_substitution"}
    GLOB_TYPES = {"regex_glob", "glob_pattern", "formatted_glob"}
    PATH_TYPES = {"path_string"}
    XONSH_STATEMENT_TYPES = {
        "env_assignment",
        "env_deletion",
        "xonsh_statement",
        "xontrib_statement",
    }
    # @ object access: @.env, @.imp, @.lastcmd, etc.
    AT_OBJECT_TYPES = {"at_object"}
    # Macro calls: func!(args)
    MACRO_TYPES = {"macro_call"}
    # Help expressions: expr? and expr??
    HELP_TYPES = {"help_expression", "super_help_expression"}
    # All xonsh expression types combined
    XONSH_EXPRESSION_TYPES = {"xonsh_expression"}

    def __init__(self):
        self._parser: Parser | None = None
        self._language: Language | None = None
        self._initialized = False
        self._highlights_query: Query | None = None

        if TREE_SITTER_AVAILABLE:
            self._init_parser()

    def _init_parser(self) -> None:
        """Initialize the tree-sitter parser."""
        if self._initialized:
            return

        try:
            self._parser = Parser()

            # Load xonsh language from tree-sitter-xonsh package
            if XONSH_GRAMMAR_AVAILABLE and tree_sitter_xonsh is not None:
                self._language = Language(tree_sitter_xonsh.language())
                logger.info("Loaded tree-sitter-xonsh from Python bindings")
            else:
                logger.warning(
                    "tree-sitter-xonsh not available, install with: pip install tree-sitter-xonsh"
                )
                return

            self._parser.language = self._language
            self._initialized = True

        except Exception as e:
            logger.error(f"Failed to initialize parser: {e}")
            self._parser = None
            self._language = None

    def _get_highlights_query(self) -> Query | None:
        if self._highlights_query is not None:
            return self._highlights_query
        if self._language is None or not XONSH_GRAMMAR_AVAILABLE:
            return None
        try:
            scm = (
                pathlib.Path(tree_sitter_xonsh.__file__).parent
                / "queries"
                / "highlights.scm"
            ).read_text()
            self._highlights_query = Query(self._language, scm)
        except Exception as e:
            logger.warning(f"Failed to load highlights query: {e}")
        return self._highlights_query

    def get_semantic_tokens(
        self,
        parse_result: ParseResult | None,
        range: lsp.Range | None = None,
    ) -> lsp.SemanticTokens | None:
        if not self._initialized or parse_result is None or parse_result.tree is None:
            return None

        query = self._get_highlights_query()
        if query is None:
            return None
        cursor = QueryCursor(query)
        if range is not None:
            cursor.set_point_range((range.start.line, 0), (range.end.line + 1, 0))
        captures: dict[str, list[Node]] = cursor.captures(parse_result.tree.root_node)

        tokens = _single_line_tokens(_best_capture_per_range(captures))
        tokens.sort(key=lambda t: (t[0], t[1]))
        return lsp.SemanticTokens(data=_encode_tokens(_drop_nested_tokens(tokens)))

    @staticmethod
    def _node_text(node: Node) -> str:
        """Extract text from a tree-sitter node.

        Uses ``node.text`` (bytes) instead of slicing the source string with
        byte offsets, which breaks when the source contains multi-byte UTF-8
        characters (emoji, accented letters, etc.).
        """
        return node.text.decode("utf-8") if node.text else ""

    def parse(self, source: str) -> ParseResult:
        """Parse xonsh source code."""
        if not TREE_SITTER_AVAILABLE or self._parser is None:
            return ParseResult(
                tree=None,
                errors=[],
                env_variables=[],
                subprocesses=[],
                python_regions=[],
                macro_calls=[],
                xontrib_statements=[],
                at_objects=[],
                globs=[],
                path_literals=[],
            )

        try:
            tree = self._parser.parse(source.encode("utf-8"))
            return self._analyze_tree(tree, source)
        except Exception as e:
            logger.error(f"Parse error: {e}")
            return ParseResult(
                tree=None,
                errors=[],
                env_variables=[],
                subprocesses=[],
                python_regions=[],
                macro_calls=[],
                xontrib_statements=[],
                at_objects=[],
                globs=[],
                path_literals=[],
            )

    def _analyze_tree(self, tree: Tree, source: str) -> ParseResult:
        """Analyze the parsed tree and extract xonsh constructs."""
        errors: list[NodeInfo] = []
        env_variables: list[NodeInfo] = []
        subprocesses: list[NodeInfo] = []
        python_regions: list[tuple[int, int]] = []
        macro_calls: list[NodeInfo] = []
        xontrib_statements: list[NodeInfo] = []
        at_objects: list[NodeInfo] = []
        globs: list[NodeInfo] = []
        path_literals: list[NodeInfo] = []

        def visit(node: Node) -> None:
            node_info = self._node_to_info(node, source)

            # Check for errors
            if node.type == "ERROR" or node.is_missing:
                errors.append(node_info)

            # Check for environment variables
            elif node.type in self.ENV_VAR_TYPES:
                env_variables.append(node_info)

            # Check for subprocess constructs
            elif node.type in self.SUBPROCESS_TYPES:
                subprocesses.append(node_info)

            # Check for macro calls: func!(args)
            elif node.type in self.MACRO_TYPES:
                macro_calls.append(node_info)

            # Check for xontrib statements: xontrib load ...
            elif node.type == "xontrib_statement":
                xontrib_statements.append(node_info)

            # Check for @ object access: @.env, @.imp, etc.
            elif node.type in self.AT_OBJECT_TYPES:
                at_objects.append(node_info)

            # Check for glob patterns
            elif node.type in self.GLOB_TYPES:
                globs.append(node_info)

            # Check for path literals: p"...", pf"...", etc.
            elif node.type in self.PATH_TYPES:
                path_literals.append(node_info)

            # Track Python regions (everything that's not subprocess)
            elif node.type in {"expression_statement", "assignment", "function_definition", "class_definition"}:
                # Mark as Python region if not inside subprocess
                if not self._is_inside_subprocess(node):
                    python_regions.append((node.start_byte, node.end_byte))

            # Recurse
            for child in node.children:
                visit(child)

        visit(tree.root_node)

        return ParseResult(
            tree=tree,
            errors=errors,
            env_variables=env_variables,
            subprocesses=subprocesses,
            python_regions=python_regions,
            macro_calls=macro_calls,
            xontrib_statements=xontrib_statements,
            at_objects=at_objects,
            globs=globs,
            path_literals=path_literals,
        )

    def _node_to_info(self, node: Node, source: str) -> NodeInfo:
        """Convert a tree-sitter node to NodeInfo."""
        return NodeInfo(
            type=node.type,
            text=self._node_text(node),
            start_point=(node.start_point[0], node.start_point[1]),
            end_point=(node.end_point[0], node.end_point[1]),
            start_byte=node.start_byte,
            end_byte=node.end_byte,
            children=[self._node_to_info(c, source) for c in node.children],
        )

    def _is_inside_subprocess(self, node: Node) -> bool:
        """Check if a node is inside a subprocess construct."""
        current = node.parent
        while current is not None:
            if current.type in self.SUBPROCESS_TYPES:
                return True
            current = current.parent
        return False

    def get_node_at_position(
        self, tree: Tree, row: int, col: int
    ) -> Node | None:
        """Get the smallest node at a given position."""
        if tree is None:
            return None

        def find_node(node: Node) -> Node | None:
            # Check if position is within this node
            if not (
                (node.start_point[0], node.start_point[1])
                <= (row, col)
                <= (node.end_point[0], node.end_point[1])
            ):
                return None

            # Check children for more specific match
            for child in node.children:
                result = find_node(child)
                if result is not None:
                    return result

            return node

        return find_node(tree.root_node)

    def get_nodes_by_type(
        self, tree: Tree, node_types: set[str]
    ) -> Iterator[Node]:
        """Get all nodes of specific types."""
        if tree is None:
            return

        def visit(node: Node) -> Iterator[Node]:
            if node.type in node_types:
                yield node
            for child in node.children:
                yield from visit(child)

        yield from visit(tree.root_node)

    def extract_identifier_at_position(
        self, source: str, row: int, col: int
    ) -> str | None:
        """Extract the identifier at a given position."""
        result = self.parse(source)
        if result.tree is None:
            return None

        node = self.get_node_at_position(result.tree, row, col)
        if node is None:
            return None

        # Walk up to find identifier or env variable
        while node is not None:
            if node.type == "identifier":
                return self._node_text(node)
            elif node.type in self.ENV_VAR_TYPES:
                # Extract variable name from env variable
                text = self._node_text(node)
                if text.startswith("${") and text.endswith("}"):
                    return text[2:-1]
                elif text.startswith("$"):
                    return text[1:]
                return text
            node = node.parent

        return None

    def is_in_subprocess_context(self, tree: Tree, row: int, col: int) -> bool:
        """Check if position is inside a subprocess context."""
        if tree is None:
            return False

        node = self.get_node_at_position(tree, row, col)
        return self._is_inside_subprocess(node) if node else False

    def get_parent_context(self, tree: Tree, row: int, col: int) -> str | None:
        """Get the context type at position (python, subprocess, etc.)."""
        if tree is None:
            return None

        node = self.get_node_at_position(tree, row, col)
        if node is None:
            return None

        # Walk up to find context
        current = node
        while current is not None:
            if current.type in self.SUBPROCESS_TYPES:
                return "subprocess"
            elif current.type in self.PYTHON_EVAL_TYPES:
                return "python_eval"
            elif current.type in self.GLOB_TYPES:
                return "glob"
            elif current.type in self.MACRO_TYPES:
                return "macro"
            elif current.type in self.AT_OBJECT_TYPES:
                return "at_object"
            elif current.type in self.PATH_TYPES:
                return "path_literal"
            elif current.type == "xontrib_statement":
                return "xontrib"
            elif current.type == "function_definition":
                return "function"
            elif current.type == "class_definition":
                return "class"
            current = current.parent

        return "module"

    def get_env_var_name(self, node_info: NodeInfo) -> str | None:
        """Extract the environment variable name from a node."""
        text = node_info.text
        if text.startswith("${") and text.endswith("}"):
            # ${expr} - for now just extract simple identifiers
            inner = text[2:-1].strip()
            if inner.isidentifier() or inner.startswith('"') or inner.startswith("'"):
                return inner.strip("'\"")
            return None
        elif text.startswith("$"):
            return text[1:]
        return None

    def is_xonsh_language(self) -> bool:
        """Check if xonsh language is loaded (vs fallback to Python)."""
        if self._language is None:
            return False
        try:
            return self._language.name == "xonsh"
        except Exception:
            return False

    # Node types that produce folding ranges
    FOLDABLE_BLOCK_TYPES = {
        "function_definition", "class_definition",
        "if_statement", "elif_clause", "else_clause",
        "for_statement", "while_statement", "with_statement",
        "try_statement", "except_clause", "finally_clause",
        "match_statement", "case_clause",
        "block_macro_statement", "decorated_definition",
    }
    FOLDABLE_BRACKET_TYPES = {
        "argument_list", "parameters", "parenthesized_expression",
        "list", "dictionary", "set", "tuple",
    }

    def get_folding_ranges(self, parse_result: ParseResult | None) -> list[dict]:
        """Extract folding ranges from a parsed document.

        Returns a list of dicts with keys:
        - start_line: 0-based start line
        - end_line: 0-based end line
        - kind: "region", "comment", or "imports"
        """
        if parse_result is None or parse_result.tree is None:
            return []

        ranges: list[dict] = []
        comment_lines: list[int] = []

        def flush_comments() -> None:
            if len(comment_lines) >= 2:
                ranges.append({
                    "start_line": comment_lines[0],
                    "end_line": comment_lines[-1],
                    "kind": "comment",
                })
            comment_lines.clear()

        def visit(node: Node) -> None:
            node_type = node.type
            start_line = node.start_point[0]
            end_line = node.end_point[0]

            # Group consecutive comment lines
            if node_type == "comment":
                if comment_lines and start_line == comment_lines[-1] + 1:
                    comment_lines.append(start_line)
                else:
                    flush_comments()
                    comment_lines.append(start_line)
                return

            # Flush any pending comment group when we hit a non-comment
            if comment_lines and node_type not in ("module", "block", "expression_statement"):
                flush_comments()

            if end_line > start_line:
                if node_type in self.FOLDABLE_BLOCK_TYPES or node_type in self.FOLDABLE_BRACKET_TYPES:
                    ranges.append({
                        "start_line": start_line,
                        "end_line": end_line,
                        "kind": "region",
                    })
                elif node_type == "import_from_statement":
                    ranges.append({
                        "start_line": start_line,
                        "end_line": end_line,
                        "kind": "imports",
                    })
                elif node_type == "string":
                    ranges.append({
                        "start_line": start_line,
                        "end_line": end_line,
                        "kind": "comment",
                    })

            for child in node.children:
                visit(child)

        visit(parse_result.tree.root_node)
        flush_comments()
        return ranges

    def get_document_symbols(self, parse_result: ParseResult | None) -> list[dict]:
        """Extract document symbols from a parsed document.

        Returns a list of symbol dicts with keys:
        - name: symbol name
        - kind: symbol kind (variable, function, class, etc.)
        - line: 0-based line number
        - col: 0-based column
        - end_line: 0-based end line
        - end_col: 0-based end column
        - detail: optional detail string
        """
        if parse_result is None or parse_result.tree is None:
            return []

        symbols = []

        def visit(node: Node) -> None:
            # Function definitions
            if node.type == "function_definition":
                name_node = node.child_by_field_name("name")
                if name_node:
                    symbols.append({
                        "name": self._node_text(name_node),
                        "kind": "function",
                        "line": node.start_point[0],
                        "col": node.start_point[1],
                        "end_line": node.end_point[0],
                        "end_col": node.end_point[1],
                        "detail": "function",
                    })

            # Class definitions
            elif node.type == "class_definition":
                name_node = node.child_by_field_name("name")
                if name_node:
                    symbols.append({
                        "name": self._node_text(name_node),
                        "kind": "class",
                        "line": node.start_point[0],
                        "col": node.start_point[1],
                        "end_line": node.end_point[0],
                        "end_col": node.end_point[1],
                        "detail": "class",
                    })

            # Assignments (variable definitions)
            elif node.type == "assignment":
                left = node.child_by_field_name("left")
                if left and left.type == "identifier":
                    name = self._node_text(left)
                    # Get right side for detail
                    right = node.child_by_field_name("right")
                    detail = ""
                    if right:
                        right_text = self._node_text(right)
                        # Truncate long values
                        if len(right_text) > 30:
                            right_text = right_text[:27] + "..."
                        detail = right_text
                    symbols.append({
                        "name": name,
                        "kind": "variable",
                        "line": left.start_point[0],
                        "col": left.start_point[1],
                        "end_line": left.end_point[0],
                        "end_col": left.end_point[1],
                        "detail": detail,
                    })

            # Import statements
            elif node.type == "import_statement":
                for child in node.children:
                    if child.type == "dotted_name":
                        name = self._node_text(child)
                        symbols.append({
                            "name": name,
                            "kind": "module",
                            "line": child.start_point[0],
                            "col": child.start_point[1],
                            "end_line": child.end_point[0],
                            "end_col": child.end_point[1],
                            "detail": "import",
                        })

            # Import from statements
            elif node.type == "import_from_statement":
                # Get imported names
                for child in node.children:
                    if child.type == "dotted_name":
                        name = self._node_text(child)
                        symbols.append({
                            "name": name,
                            "kind": "module",
                            "line": child.start_point[0],
                            "col": child.start_point[1],
                            "end_line": child.end_point[0],
                            "end_col": child.end_point[1],
                            "detail": "from import",
                        })

            # Environment variable assignments: $VAR = value
            elif node.type == "env_assignment":
                left = node.child_by_field_name("left")
                if left:
                    name = self._node_text(left)
                    right = node.child_by_field_name("right")
                    detail = ""
                    if right:
                        right_text = self._node_text(right)
                        if len(right_text) > 30:
                            right_text = right_text[:27] + "..."
                        detail = right_text
                    symbols.append({
                        "name": name,
                        "kind": "variable",
                        "line": left.start_point[0],
                        "col": left.start_point[1],
                        "end_line": left.end_point[0],
                        "end_col": left.end_point[1],
                        "detail": f"env: {detail}" if detail else "env",
                    })

            # Xontrib statements: xontrib load name1 name2 ...
            elif node.type == "xontrib_statement":
                for child in node.children:
                    if child.type == "xontrib_name":
                        name = self._node_text(child)
                        symbols.append({
                            "name": f"xontrib:{name}",
                            "kind": "module",
                            "line": child.start_point[0],
                            "col": child.start_point[1],
                            "end_line": child.end_point[0],
                            "end_col": child.end_point[1],
                            "detail": "xontrib",
                        })

            # Macro calls: func!(args)
            elif node.type == "macro_call":
                name_node = node.child_by_field_name("name")
                if name_node:
                    name = self._node_text(name_node)
                    arg_node = node.child_by_field_name("argument")
                    detail = ""
                    if arg_node:
                        arg_text = self._node_text(arg_node)
                        if len(arg_text) > 30:
                            arg_text = arg_text[:27] + "..."
                        detail = f"!({arg_text})"
                    symbols.append({
                        "name": f"{name}!",
                        "kind": "function",
                        "line": node.start_point[0],
                        "col": node.start_point[1],
                        "end_line": node.end_point[0],
                        "end_col": node.end_point[1],
                        "detail": f"macro{detail}",
                    })

            # Recurse into children
            for child in node.children:
                visit(child)

        visit(parse_result.tree.root_node)
        return symbols

    def get_macro_name(self, node_info: NodeInfo) -> str | None:
        """Extract the macro function name from a macro_call node."""
        # macro_call format: name!(argument)
        text = node_info.text
        if "!" in text:
            return text.split("!")[0]
        return None

    def get_xontrib_names(self, node_info: NodeInfo) -> list[str]:
        """Extract xontrib names from a xontrib_statement node."""
        # xontrib_statement format: xontrib load name1 name2 ...
        names = []
        for child in node_info.children:
            if child.type == "xontrib_name":
                names.append(child.text)
        return names

    def get_at_object_attribute(self, node_info: NodeInfo) -> str | None:
        """Extract the attribute name from an at_object node."""
        # at_object format: @.attribute
        text = node_info.text
        if text.startswith("@."):
            return text[2:]
        return None

    def is_in_macro_context(self, tree: Tree, row: int, col: int) -> bool:
        """Check if position is inside a macro call."""
        if tree is None:
            return False

        node = self.get_node_at_position(tree, row, col)
        if node is None:
            return False

        current = node
        while current is not None:
            if current.type in self.MACRO_TYPES:
                return True
            current = current.parent
        return False

    def is_in_xontrib_context(self, tree: Tree, row: int, col: int) -> bool:
        """Check if position is inside a xontrib statement."""
        if tree is None:
            return False

        node = self.get_node_at_position(tree, row, col)
        if node is None:
            return False

        current = node
        while current is not None:
            if current.type == "xontrib_statement":
                return True
            current = current.parent
        return False

    def is_in_path_literal(self, tree: Tree, row: int, col: int) -> bool:
        """Check if position is inside a path literal."""
        if tree is None:
            return False

        node = self.get_node_at_position(tree, row, col)
        if node is None:
            return False

        current = node
        while current is not None:
            if current.type in self.PATH_TYPES:
                return True
            current = current.parent
        return False
