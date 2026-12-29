import re

TOKEN_RE = re.compile(r"(\{\{.*?\}\}|\{%.*?%\})", re.DOTALL)


def tokenize(template: str) -> list[tuple[str, str]]:
    tokens: list[tuple[str, str]] = []
    for part in TOKEN_RE.split(template):
        if not part:
            continue
        if part.startswith("{{") and part.endswith("}}"):
            tokens.append(("VAR", part[2:-2].strip()))
        elif part.startswith("{%") and part.endswith("%}"):
            tokens.append(("TAG", part[2:-2].strip()))
        else:
            tokens.append(("TEXT", part))
    return tokens
