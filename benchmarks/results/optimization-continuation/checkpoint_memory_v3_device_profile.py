"""Run one isolated native checkpoint storage profile."""
import os, runpy
from pathlib import Path
os.environ["VEROS_CHECKPOINT_PROFILE_STORAGE"] = 'device'
runpy.run_path(str(Path(__file__).resolve().parent / "checkpoint_device_memory_v3_profile.py"), run_name="__main__")
