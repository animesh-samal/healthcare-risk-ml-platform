"""Job entry point: run an mlops module with MLOPS_TARGET=databricks.  argv: <module> [args...]"""
import os
import runpy
import sys
from pathlib import Path

os.environ.setdefault("MLOPS_TARGET", "databricks")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # healthcare_mock_data/
module, sys.argv = sys.argv[1], [sys.argv[1], *sys.argv[2:]]
runpy.run_module(module, run_name="__main__")
