import unittest
from matcher import IgnoreMatcher


class GlobEvalTests(unittest.TestCase):
    def test_doublestar_charclass_and_anchored_rules(self):
        m = IgnoreMatcher(
            "\n".join(
                [
                    "*.log",
                    "!important.log",
                    "docs/**/*.tmp",
                    "/root_only.txt",
                    "item_[!0-9].dat",
                ]
            )
        )
        self.assertTrue(m.is_ignored("a/b/debug.log"))
        self.assertFalse(m.is_ignored("a/b/important.log"))
        self.assertTrue(m.is_ignored("docs/x.tmp"))
        self.assertTrue(m.is_ignored("docs/a/b/c.tmp"))
        self.assertFalse(m.is_ignored("src/docs/x.tmp"))
        self.assertTrue(m.is_ignored("root_only.txt"))
        self.assertFalse(m.is_ignored("sub/root_only.txt"))
        self.assertTrue(m.is_ignored("item_a.dat"))
        self.assertFalse(m.is_ignored("item_5.dat"))

    def test_directory_only_and_ignored_parent_blocks_reinclude(self):
        m = IgnoreMatcher("build/\n!build/keep.txt\n")
        # Regular file named 'build' is NOT ignored by 'build/'
        self.assertFalse(m.is_ignored("build", is_dir=False))
        self.assertTrue(m.is_ignored("build", is_dir=True))
        # Parent 'build' is ignored, so '!build/keep.txt' cannot un-ignore child!
        self.assertTrue(m.is_ignored("build/keep.txt", is_dir=False))

        # Re-including parent dir DOES allow re-including child
        m2 = IgnoreMatcher("build/*\n!build/keep.txt\n")
        self.assertFalse(m2.is_ignored("build/keep.txt", is_dir=False))
        self.assertTrue(m2.is_ignored("build/drop.txt", is_dir=False))
