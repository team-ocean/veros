"""Run the declared global seasonal geometry study."""

from pathlib import Path
import runpy
import sys

script = Path(__file__).with_name("global_geometry_adjustment_residuals.py")
sys.argv = [str(script), "seasonal"]
runpy.run_path(str(script), run_name="__main__")
