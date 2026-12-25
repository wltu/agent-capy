import unittest
from port_validator import parse_port, parse_port_range


class TestPorts(unittest.TestCase):
    def test_happy_path(self):
        self.assertEqual(parse_port("8080"), 8080)
        self.assertEqual(parse_port_range("8000-8080"), (8000, 8080))
