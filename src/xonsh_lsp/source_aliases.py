"""Find xonsh aliases defined in source code.

Recognised patterns:
- Pattern A: aliases['name'] = ...
- Pattern B: @aliases.register + def _name()  (leading underscores stripped)
- Pattern C: @aliases.register("name") + def _name()
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any


def iter_alias_definitions(source: str, root: Any) -> Iterator[tuple[str, Any]]:
    """Yield (alias_name, defining_node) pairs in document order."""
    stack = [root]
    while stack:
        node = stack.pop()
        for name in _names_defined_by(source, node):
            yield name, node
        stack.extend(reversed(node.children))


def _text(source: str, node: Any) -> str:
    return source[node.start_byte : node.end_byte]


def _is_aliases_register(source: str, node: Any) -> bool:
    if node.type != "attribute":
        return False
    obj = node.child_by_field_name("object")
    attr = node.child_by_field_name("attribute")
    return (
        obj is not None
        and attr is not None
        and _text(source, obj) == "aliases"
        and _text(source, attr) == "register"
    )


def _string_content(source: str, node: Any) -> str | None:
    if node.type != "string":
        return None
    for child in node.children:
        if child.type == "string_content":
            return _text(source, child)
    return None


def _names_defined_by(source: str, node: Any) -> list[str]:
    if node.type == "assignment":
        name = _assignment_alias(source, node)
        return [name] if name else []
    if node.type == "decorated_definition":
        return _decorated_aliases(source, node)
    return []


def _assignment_alias(source: str, node: Any) -> str | None:
    left = node.child_by_field_name("left")
    if left is None or left.type != "subscript":
        return None
    value = left.child_by_field_name("value")
    subscript = left.child_by_field_name("subscript")
    if value is None or subscript is None or _text(source, value) != "aliases":
        return None
    return _string_content(source, subscript)


def _decorated_aliases(source: str, node: Any) -> list[str]:
    names = []
    for child in node.children:
        if child.type != "decorator":
            continue
        # The decorator's expression is its child (skip the '@')
        for expr in child.children:
            if expr.type == "comment" or _text(source, expr) == "@":
                continue
            name = _decorator_alias(source, node, expr)
            if name:
                names.append(name)
    return names


def _decorator_alias(source: str, node: Any, expr: Any) -> str | None:
    if _is_aliases_register(source, expr):
        fname = _decorated_function_name(source, node)
        return fname.lstrip("_") if fname is not None else None
    if expr.type == "call":
        return _register_call_alias(source, expr)
    return None


def _decorated_function_name(source: str, node: Any) -> str | None:
    func_def = node.child_by_field_name("definition")
    if func_def is None:
        func_def = next(
            (c for c in node.children if c.type == "function_definition"), None
        )
    if func_def is None:
        return None
    name_node = func_def.child_by_field_name("name")
    return _text(source, name_node) if name_node is not None else None


def _register_call_alias(source: str, call: Any) -> str | None:
    func = call.child_by_field_name("function")
    if func is None or not _is_aliases_register(source, func):
        return None
    args = call.child_by_field_name("arguments")
    if args is None:
        return None
    for arg in args.children:
        name = _string_content(source, arg)
        if name:
            return name
    return None
