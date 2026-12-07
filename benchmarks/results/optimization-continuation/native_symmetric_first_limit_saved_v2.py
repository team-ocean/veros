import runpy,sys
from pathlib import Path
B=Path(__file__).resolve().parent
sys.argv=[str(B/'native_symmetric_background_audit_v2.py'),str(B/'native-symmetric-first-limit-saved-v2-specification.json'),str(B/'native-symmetric-first-limit-saved-v2-cpu')]
runpy.run_path(sys.argv[0],run_name='__main__')
