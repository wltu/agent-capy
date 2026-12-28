import unittest
from renderer import render


class TemplateEvalTests(unittest.TestCase):
    def test_escaping_safe_filter_and_falsy_values(self):
        tpl = "{{ html }}|{{ html|safe }}|{{ zero }}|{{ flag }}"
        out = render(tpl, {"html": "<b>a & 'b'</b>", "zero": 0, "flag": False})
        self.assertEqual(out, "&lt;b&gt;a &amp; &#x27;b&#x27;&lt;/b&gt;|<b>a & 'b'</b>|0|False")

    def test_nested_if_elif_else_and_loop_scoping(self):
        tpl = (
            "{% for x in items %}"
            "{% if x.a %}A{% elif x.b %}B{% else %}C{% endif %}"
            "{% endfor %}:{{ x }}"
        )
        ctx = {
            "x": "OUTER",
            "items": [{"a": True, "b": False}, {"a": False, "b": True}, {"a": False, "b": False}],
        }
        self.assertEqual(render(tpl, ctx), "ABC:OUTER")

    def test_unclosed_tag_raises(self):
        with self.assertRaises(ValueError):
            render("{% if flag %}hello", {"flag": True})
