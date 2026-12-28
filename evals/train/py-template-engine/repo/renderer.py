from ast_nodes import ForNode, IfNode, TextNode, VarNode
from lexer import tokenize


def _lookup(ctx: dict, expr: str):
    cur = ctx
    for part in expr.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            return None
    return cur


def _parse_block(tokens: list[tuple[str, str]], pos: int = 0, stop_tags: tuple[str, ...] = ()):
    nodes = []
    while pos < len(tokens):
        kind, val = tokens[pos]
        if kind == "TEXT":
            nodes.append(TextNode(val))
            pos += 1
        elif kind == "VAR":
            nodes.append(VarNode(val, safe=False))
            pos += 1
        elif kind == "TAG":
            head = val.split()[0]
            if head in stop_tags:
                return nodes, pos
            if head == "if":
                cond = val[2:].strip()
                body, pos = _parse_block(tokens, pos + 1, ("else", "endif"))
                branches = [(cond, body)]
                if pos < len(tokens) and tokens[pos][1] == "else":
                    else_body, pos = _parse_block(tokens, pos + 1, ("endif",))
                    branches.append((None, else_body))
                pos += 1  # consume endif
                nodes.append(IfNode(branches))
            elif head == "for":
                parts = val.split()
                var_name, iter_expr = parts[1], parts[3]
                body, pos = _parse_block(tokens, pos + 1, ("endfor",))
                pos += 1
                nodes.append(ForNode(var_name, iter_expr, body))
            else:
                raise ValueError(f"unexpected tag: {val}")
    return nodes, pos


def _eval_nodes(nodes: list, ctx: dict) -> str:
    out: list[str] = []
    for node in nodes:
        if isinstance(node, TextNode):
            out.append(node.text)
        elif isinstance(node, VarNode):
            val = _lookup(ctx, node.expr)
            # BUG: drops falsy values like 0 or False and forgets HTML escaping
            out.append(str(val) if val else "")
        elif isinstance(node, IfNode):
            for cond, body in node.branches:
                if cond is None or bool(_lookup(ctx, cond)):
                    out.append(_eval_nodes(body, ctx))
                    break
        elif isinstance(node, ForNode):
            items = _lookup(ctx, node.iterable_expr) or []
            for item in items:
                # BUG: clobbers outer ctx[var_name]
                ctx[node.var_name] = item
                out.append(_eval_nodes(node.body, ctx))
    return "".join(out)


def render(template: str, context: dict) -> str:
    tokens = tokenize(template)
    nodes, _ = _parse_block(tokens)
    return _eval_nodes(nodes, dict(context))
