import unittest
from scanner import parse_csv
from table import load_records
from writer import write_csv


class CsvEvalTests(unittest.TestCase):
    def test_multiline_quotes_escaped_quotes_crlf_and_trailing_empty(self):
        raw = 'name,note,extra\r\n"Alice","line1\n""quoted"", still in field",\r\nBob,"a,b",ok\r\n'
        rows = parse_csv(raw)
        self.assertEqual(
            rows,
            [
                ["name", "note", "extra"],
                ["Alice", 'line1\n"quoted", still in field', ""],
                ["Bob", "a,b", "ok"],
            ],
        )

    def test_roundtrip_writer_and_scanner(self):
        original = [
            ["k", "v"],
            ["plain", 'has "quotes", comma, and\nnewline'],
            ["empty", ""],
        ]
        encoded = write_csv(original)
        self.assertEqual(parse_csv(encoded), original)

    def test_errors_on_malformed_csv_and_bad_table(self):
        with self.assertRaises(ValueError):
            parse_csv('a,"unterminated\n')
        with self.assertRaises(ValueError):
            parse_csv('a,"ok"junk,c\n')
        with self.assertRaises(ValueError):
            load_records("a,a\n1,2\n")
        with self.assertRaises(ValueError):
            load_records("a,b\n1,2,3\n")
