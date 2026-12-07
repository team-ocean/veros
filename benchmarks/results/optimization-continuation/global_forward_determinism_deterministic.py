from pathlib import Path
import os
import runpy
os.environ['VEROS_FORWARD_DETERMINISM_PROBE']='deterministic'
runpy.run_path(str(Path(__file__).with_name('global_forward_determinism_probe.py')),run_name='__main__')
