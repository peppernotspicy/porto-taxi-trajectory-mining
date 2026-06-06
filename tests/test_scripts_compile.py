import py_compile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = [
    "data_utils.py",
    "task1_retrieval.py",
    "task2_anomaly.py",
    "task3_destination.py",
    "task4_duration.py",
]


class ScriptCompileTest(unittest.TestCase):
    def test_project_scripts_compile(self):
        for script in SCRIPTS:
            with self.subTest(script=script):
                py_compile.compile(str(ROOT / script), doraise=True)


if __name__ == "__main__":
    unittest.main()
