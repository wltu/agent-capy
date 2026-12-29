import copy
from pointer import PatchError, parse_pointer, resolve_parent


def apply_op(doc, op: dict):
    kind = op.get("op")
    tokens = parse_pointer(op["path"])
    if kind == "add":
        parent, key = resolve_parent(doc, tokens)
        if isinstance(parent, dict):
            parent[key] = copy.deepcopy(op["value"])
        elif isinstance(parent, list):
            parent.insert(int(key), copy.deepcopy(op["value"]))
        return doc
    if kind == "replace":
        parent, key = resolve_parent(doc, tokens)
        parent[key] = copy.deepcopy(op["value"])
        return doc
    if kind == "test":
        parent, key = resolve_parent(doc, tokens)
        if parent[key] != op["value"]:
            raise PatchError("test failed")
        return doc
    raise PatchError(f"unsupported op {kind}")
