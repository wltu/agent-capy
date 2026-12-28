from trie import WeightedTrie


def suggest(trie: WeightedTrie, prefix: str, k: int = 5, fuzzy: bool = False) -> list[str]:
    cur = trie.root
    for ch in prefix:
        if ch not in cur.children:
            return []
        cur = cur.children[ch]
    found: list[tuple[str, int]] = []
    def walk(n) -> None:
        if n.word is not None:
            found.append((n.word, n.weight))
        for c in n.children.values():
            walk(c)
    walk(cur)
    found.sort(key=lambda item: -item[1])
    return [w for w, _ in found[:k]]
