import re


def glob_to_regex(pat: str) -> re.Pattern:
    # BUG: treats '*' as matching '/' and ignores '**' and '[!...]'
    escaped = re.escape(pat).replace(r"\*", ".*").replace(r"\?", ".")
    return re.compile("^" + escaped + "$")
