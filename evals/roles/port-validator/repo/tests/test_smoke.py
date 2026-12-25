import unittest
from port_validator import DEFAULT_PORT


class TestSmoke(unittest.TestCase):
    def test_default_port(self):
        self.assertEqual(DEFAULT_PORT, 8080)
