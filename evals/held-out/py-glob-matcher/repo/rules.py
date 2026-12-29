from dataclasses import dataclass
import re
from pattern import glob_to_regex


@dataclass
class Rule:
    raw: str
    negated: bool
    dir_only: bool
    anchored: bool
    regex: re.Pattern


def parse_rules(text: str) -> list[Rule]:
    rules: list[Rule] = []
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        neg = s.startswith("!")
        if neg:
            s = s[1:]
        dir_only = s.endswith("/")
        if dir_only:
            s = s[:-1]
        anchored = s.startswith("/")
        if anchored:
            s = s[1:]
        rules.append(Rule(line, neg, dir_only, anchored, glob_to_regex(s)))
    return rules
