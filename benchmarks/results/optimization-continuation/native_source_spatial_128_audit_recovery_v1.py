"""Audit the retained first128endpoint after correcting a duplicate provenance hash."""
from pathlib import Path
import hashlib,json,runpy,sys
B=Path(__file__).resolve().parent;SP=B/'native-source-spatial-128-audit-recovery-v1-specification.json';s=json.loads(SP.read_text())
def ref(p):return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
assert ref(Path(__file__))==s['recovery_launcher']
assert ref(Path(s['producer']['path']))==s['producer']
for v in s['sources']:assert ref(Path(v['path']))==v
sys.argv=[s['producer']['path'],str(SP),str(B/'native-source-spatial-128-audit-recovery-v1-cpu')]
runpy.run_path(sys.argv[0],run_name='__main__')
