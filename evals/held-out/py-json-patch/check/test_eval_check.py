import unittest
from patch import apply_patch
from pointer import PatchError, parse_pointer


class JsonPatchEvalTests(unittest.TestCase):
    def test_pointer_unescape_order_and_array_append(self):
        self.assertEqual(parse_pointer("/a~1b/m~0n/x~01y"), ["a/b", "m~n", "x~1y"])
        doc = {"arr": [1, 2], "a/b": {"~1": "old"}}
        out = apply_patch(
            doc,
            [
                {"op": "add", "path": "/arr/-", "value": 3},
                {"op": "replace", "path": "/a~1b/~01", "value": "new"},
            ],
        )
        self.assertEqual(out, {"arr": [1, 2, 3], "a/b": {"~1": "new"}})
        # Caller doc untouched
        self.assertEqual(doc["arr"], [1, 2])

    def test_strict_bool_vs_int_test_and_move_copy_remove(self):
        doc = {"flag": True, "n": 1, "nested": {"x": [10, 20]}}
        with self.assertRaises(PatchError):
            apply_patch(doc, [{"op": "test", "path": "/flag", "value": 1}])
        with self.assertRaises(PatchError):
            apply_patch(doc, [{"op": "test", "path": "/n", "value": True}])

        out = apply_patch(
            doc,
            [
                {"op": "test", "path": "/flag", "value": True},
                {"op": "copy", "from": "/nested/x", "path": "/copied"},
                {"op": "move", "from": "/nested/x/0", "path": "/copied/-"},
                {"op": "remove", "path": "/n"},
            ],
        )
        self.assertEqual(out["copied"], [10, 20, 10])
        self.assertEqual(out["nested"]["x"], [20])
        self.assertNotIn("n", out)

    def test_atomic_failure_and_invalid_move_into_self(self):
        doc = {"a": {"b": 1}}
        with self.assertRaises(PatchError):
            apply_patch(
                doc,
                [
                    {"op": "add", "path": "/x", "value": 99},
                    {"op": "move", "from": "/a", "path": "/a/b/c"},
                ],
            )
        self.assertEqual(doc, {"a": {"b": 1}})
        with self.assertRaises(PatchError):
            apply_patch({"arr": [1, 2]}, [{"op": "add", "path": "/arr/01", "value": 9}])
