from rules import Rule, parse_rules


class IgnoreMatcher:
    def __init__(self, rules_text: str) -> None:
        self.rules: list[Rule] = parse_rules(rules_text)

    def is_ignored(self, path: str, is_dir: bool = False) -> bool:
        norm = path.strip("/")
        ignored = False
        for rule in self.rules:
            if rule.dir_only and not is_dir:
                continue
            target = norm if rule.anchored else norm.rsplit("/", 1)[-1]
            if rule.regex.match(target):
                ignored = not rule.negated
        return ignored
