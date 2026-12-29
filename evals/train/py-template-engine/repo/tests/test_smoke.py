import unittest
from renderer import render


class SmokeTests(unittest.TestCase):
    def test_simple_var(self):
        self.assertEqual(render("Hi {{ name }}!", {"name": "Capy"}), "Hi Capy!")
