"""Keep research Python modules small and navigable."""
from pathlib import Path
import unittest


class SourceSizeTests(unittest.TestCase):
    def test_python_files_at_most_200_lines(self):
        root = Path(__file__).resolve().parents[1]
        files = [*root.glob("*.py")]
        for folder in ("src", "tests", "report"):
            files.extend((root / folder).rglob("*.py"))
        oversized = {str(p.relative_to(root)): n for p in files
                     if (n := len(p.read_text(encoding="utf-8").splitlines())) > 200}
        self.assertEqual(oversized, {}, "Python files must not exceed 200 lines")
