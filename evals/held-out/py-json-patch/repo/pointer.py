class PatchError(Exception):
    pass


def parse_pointer(ptr: str) -> list[str]:
    if ptr == "":
        return []
    if not ptr.startswith("/"):
        raise PatchError(f"pointer must start with '/': {ptr}")
    # BUG: wrong unescape order turns ~01 into '/'!
    return [tok.replace("~0", "~").replace("~1", "/") for tok in ptr[1:].split("/")]


def resolve_parent(doc, tokens: list[str]):
    cur = doc
    for tok in tokens[:-1]:
        if isinstance(cur, dict):
            if tok not in cur:
                raise PatchError(f"missing key {tok}")
            cur = cur[tok]
        elif isinstance(cur, list):
            cur = cur[int(tok)]
        else:
            raise PatchError("cannot traverse primitive")
    return cur, tokens[-1]
