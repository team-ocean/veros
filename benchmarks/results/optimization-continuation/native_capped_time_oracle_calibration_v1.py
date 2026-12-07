import runpy,sys
from pathlib import Path
B=Path(__file__).resolve().parent
sys.argv=[str(B/'native_capped_current_state_audit_v1.py'),str(B/'native-capped-time-oracle-calibration-v1-specification.json'),str(B/'native-capped-time-oracle-calibration-v1-cpu')]
runpy.run_path(sys.argv[0],run_name='__main__')
