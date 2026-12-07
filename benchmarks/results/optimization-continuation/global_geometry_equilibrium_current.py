"""Run the declared global equilibrium geometry study."""

from pathlib import Path
import runpy
import sys

script = Path(__file__).with_name("global_geometry_adjustment_current.py")
sys.argv = [str(script), "equilibrium"]
runpy.run_path(str(script), run_name="__main__")
