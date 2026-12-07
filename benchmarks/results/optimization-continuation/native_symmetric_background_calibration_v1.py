import runpy,sys
from pathlib import Path
B=Path(__file__).resolve().parent
sys.argv=[str(B/'native_symmetric_background_audit_v1.py'),str(B/'native-symmetric-background-calibration-v1-specification.json'),str(B/'native-symmetric-background-calibration-v1-cpu')]
runpy.run_path(sys.argv[0],run_name='__main__')
