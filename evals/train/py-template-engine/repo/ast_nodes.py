from dataclasses import dataclass


@dataclass
class TextNode:
    text: str


@dataclass
class VarNode:
    expr: str
    safe: bool = False


@dataclass
class IfNode:
    branches: list[tuple[str | None, list]]


@dataclass
class ForNode:
    var_name: str
    iterable_expr: str
    body: list
