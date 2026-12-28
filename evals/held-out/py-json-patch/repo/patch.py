from ops import apply_op


def apply_patch(doc, ops: list[dict]):
    # BUG: mutates caller's doc in place!
    cur = doc
    for op in ops:
        cur = apply_op(cur, op)
    return cur
