import unittest
from ranges import satisfies
from resolver import select_highest
from version import Version


class SemverEvalTests(unittest.TestCase):
    def test_prerelease_and_build_ordering(self):
        ordered = [
            "1.0.0-alpha",
            "1.0.0-alpha.1",
            "1.0.0-alpha.2",
            "1.0.0-alpha.10",
            "1.0.0-alpha.beta",
            "1.0.0-beta",
            "1.0.0-rc.1",
            "1.0.0",
        ]
        parsed = [Version.parse(v) for v in ordered]
        for i in range(len(parsed) - 1):
            self.assertLess(parsed[i], parsed[i + 1], f"{parsed[i]} vs {parsed[i+1]}")
        self.assertEqual(Version.parse("1.0.0+build.1"), Version.parse("1.0.0+build.2"))

    def test_zero_major_caret_and_or_ranges(self):
        self.assertTrue(satisfies(Version.parse("0.2.9"), "^0.2.3"))
        self.assertFalse(satisfies(Version.parse("0.3.0"), "^0.2.3"))
        self.assertTrue(satisfies(Version.parse("0.0.3"), "^0.0.3"))
        self.assertFalse(satisfies(Version.parse("0.0.4"), "^0.0.3"))
        self.assertTrue(satisfies(Version.parse("3.1.0"), ">=1.0.0 <2.0.0 || ^3.0.0"))
        self.assertFalse(satisfies(Version.parse("2.5.0"), ">=1.0.0 <2.0.0 || ^3.0.0"))

    def test_prerelease_opt_in_rule(self):
        # Prereleases must NOT match unless a comparator in the AND-set mentions a prerelease on the same tuple
        self.assertFalse(satisfies(Version.parse("1.3.0-alpha.1"), "^1.2.0"))
        self.assertTrue(satisfies(Version.parse("1.2.3-beta.2"), ">=1.2.3-alpha.1 <2.0.0"))
        self.assertFalse(satisfies(Version.parse("1.2.4-alpha.1"), ">=1.2.3-alpha.1 <2.0.0"))
        self.assertEqual(
            select_highest(["1.2.0", "1.5.0-rc.1", "1.4.0"], "^1.2.0"),
            Version.parse("1.4.0"),
        )
