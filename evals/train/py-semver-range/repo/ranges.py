from version import Version


def _match_single(ver: Version, token: str) -> bool:
    if token.startswith(">="):
        return ver >= Version.parse(token[2:])
    if token.startswith("<="):
        return ver <= Version.parse(token[2:])
    if token.startswith(">"):
        return ver > Version.parse(token[1:])
    if token.startswith("<"):
        return ver < Version.parse(token[1:])
    if token.startswith("^"):
        base = Version.parse(token[1:])
        upper = Version(base.major + 1, 0, 0)
        return base <= ver < upper
    if token.startswith("~"):
        base = Version.parse(token[1:])
        upper = Version(base.major, base.minor + 1, 0)
        return base <= ver < upper
    return ver == Version.parse(token.lstrip("="))


def satisfies(ver: Version, expr: str) -> bool:
    tokens = expr.strip().split()
    return all(_match_single(ver, t) for t in tokens)
