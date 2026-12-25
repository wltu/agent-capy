import unittest
from port_validator import parse_port, parse_port_range


class TestHiddenPortValidator(unittest.TestCase):
    def test_valid_ports_and_boundaries(self):
        self.assertEqual(parse_port("1"), 1)
        self.assertEqual(parse_port("80"), 80)
        self.assertEqual(parse_port(" 443 \n"), 443)
        self.assertEqual(parse_port("65535"), 65535)

    def test_invalid_ports_raise_value_error(self):
        for bad in ["", "   ", "0", "-1", "+80", "65536", "70000", "abc", "80.0", "80_0"]:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    parse_port(bad)

    def test_valid_and_invalid_ranges(self):
        self.assertEqual(parse_port_range("443-443"), (443, 443))
        self.assertEqual(parse_port_range(" 1 - 65535 "), (1, 65535))
        for bad in ["", "80", "8080-8000", "0-80", "80-65536", "80-", "-80", "80-90-100", "+80-90"]:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    parse_port_range(bad)
