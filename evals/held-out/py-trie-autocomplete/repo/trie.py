from node import TrieNode


class WeightedTrie:
    def __init__(self) -> None:
        self.root = TrieNode()

    def insert(self, word: str, weight: int = 1) -> None:
        cur = self.root
        for ch in word:
            cur = cur.children.setdefault(ch, TrieNode())
        cur.word = word
        cur.weight = weight

    def remove(self, word: str) -> bool:
        cur = self.root
        for ch in word:
            if ch not in cur.children:
                return False
            cur = cur.children[ch]
        if cur.word is None:
            return False
        # BUG: leaves orphan nodes behind
        cur.word = None
        cur.weight = 0
        return True

    def node_count(self) -> int:
        def count(n: TrieNode) -> int:
            return 1 + sum(count(c) for c in n.children.values())
        return count(self.root)

    def all_entries(self) -> list[tuple[str, int]]:
        out: list[tuple[str, int]] = []
        def walk(n: TrieNode) -> None:
            if n.word is not None:
                out.append((n.word, n.weight))
            for c in n.children.values():
                walk(c)
        walk(self.root)
        return out
