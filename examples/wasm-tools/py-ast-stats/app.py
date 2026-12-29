"""Python WASM tool implementing `capy:tools@0.1.0` via `componentize-py`."""

import ast
import json

import wit
from componentize_py_types import Err
from wit.imports.capy.tools_v0_1 import host

SCHEMA = json.dumps(
    {
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": (
                    "Repo-relative path to a Python (.py) file inside an allowed directory."
                ),
            }
        },
        "required": ["path"],
    }
)


def _collect_stats(tree: ast.AST) -> tuple[int, int, int, list[str]]:
    functions = 0
    classes = 0
    imports = 0
    function_names: list[str] = []

    def visit(node: ast.AST) -> None:
        nonlocal functions, classes, imports
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            functions += 1
            function_names.append(node.name)
        elif isinstance(node, ast.ClassDef):
            classes += 1
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            imports += 1
        for child in ast.iter_child_nodes(node):
            visit(child)

    visit(tree)
    return functions, classes, imports, function_names


@wit.guest
class PyAstStats(wit.WorldExports):
    def name(self) -> str:
        return "py-ast-stats"

    def description(self) -> str:
        return (
            "Parse a Python file with stdlib ast and return counts of functions, "
            "classes, imports, lines, and function names."
        )

    def schema(self) -> str:
        return SCHEMA

    def is_read_only(self) -> bool:
        return True

    def run(self, args_json: str) -> str:
        raw = args_json.strip() or "{}"
        try:
            args = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise Err(f"invalid JSON arguments for tool `py-ast-stats`: {exc}")

        if not isinstance(args, dict):
            raise Err("expected a JSON object with a `path` string field")

        path = args.get("path")
        if not isinstance(path, str) or not path.strip():
            raise Err("missing required non-empty string field `path`")

        host.log("info", f"py-ast-stats parsing `{path}`")

        try:
            with open(path, "r", encoding="utf-8") as fh:
                source = fh.read()
        except OSError as exc:
            raise Err(f"failed to read `{path}`: {exc}")

        try:
            tree = ast.parse(source, filename=path)
        except SyntaxError as exc:
            raise Err(f"failed to parse Python AST for `{path}`: {exc}")

        functions, classes, imports, function_names = _collect_stats(tree)
        return json.dumps(
            {
                "functions": functions,
                "classes": classes,
                "imports": imports,
                "lines": len(source.splitlines()),
                "function_names": function_names,
            }
        )
