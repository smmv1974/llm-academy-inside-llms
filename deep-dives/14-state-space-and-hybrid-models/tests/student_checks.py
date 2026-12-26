"""Run the same test suite against the student implementation."""
import os
from pathlib import Path
import subprocess
import sys
os.environ["CW_TARGET"] = "exercise"
raise SystemExit(subprocess.call([sys.executable, "-m", "unittest", "discover", "-s", str(Path(__file__).resolve().parent), "-p", "test_14.py", "-v"]))
