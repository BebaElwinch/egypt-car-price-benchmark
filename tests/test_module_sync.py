"""Guard against drift between the portable notebook and the importable package."""

import ast
import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]


def definitions(source):
    return {
        node.name: ast.dump(node)
        for node in ast.parse(source).body
        if isinstance(node, (ast.FunctionDef, ast.ClassDef))
    }


class PortableNotebookTests(unittest.TestCase):
    def test_package_matches_portable_notebook(self):
        book = json.loads((ROOT / "Egypt_Car_Price_Benchmark.ipynb").read_text())
        shared = {}
        for cell in book["cells"]:
            if cell["cell_type"] == "code":
                shared.update(definitions("".join(cell["source"])))
        checked = set()
        for path in (ROOT / "carbench").glob("*.py"):
            for name, definition in definitions(path.read_text()).items():
                if name == "prepare":  # Package wrapper around the notebook's data setup.
                    continue
                with self.subTest(module=path.name, definition=name):
                    self.assertIn(name, shared)
                    self.assertTrue(shared[name] == definition, f"{name} differs in {path.name}")
                    checked.add(name)
        self.assertTrue(
            {
                "TrainingMedians",
                "make_fold",
                "search_cat",
                "run_kumo",
                "run_pfn",
                "run_tree",
                "paired_bootstrap",
            }
            <= checked
        )
