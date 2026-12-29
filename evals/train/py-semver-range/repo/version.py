from dataclasses import dataclass
from functools import total_ordering


@total_ordering
@dataclass(frozen=True)
class Version:
    major: int
    minor: int
    patch: int
    prerelease: tuple[str, ...] = ()
    build: str = ""

    @classmethod
    def parse(cls, raw: str) -> "Version":
        s = raw.strip().lstrip("v")
        build = ""
        if "+" in s:
            s, build = s.split("+", 1)
        pre: tuple[str, ...] = ()
        if "-" in s:
            s, pre_str = s.split("-", 1)
            pre = tuple(pre_str.split("."))
        parts = s.split(".")
        if len(parts) != 3:
            raise ValueError(f"invalid semver: {raw}")
        return cls(int(parts[0]), int(parts[1]), int(parts[2]), pre, build)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Version):
            return NotImplemented
        return (self.major, self.minor, self.patch, self.prerelease) == (
            other.major,
            other.minor,
            other.patch,
            other.prerelease,
        )

    def __lt__(self, other: "Version") -> bool:
        # BUG: treats prerelease tuple lexicographically and ranks non-empty > empty!
        return (self.major, self.minor, self.patch, self.prerelease) < (
            other.major,
            other.minor,
            other.patch,
            other.prerelease,
        )
