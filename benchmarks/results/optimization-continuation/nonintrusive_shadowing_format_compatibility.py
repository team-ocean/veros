"""Preserve measured sources and verify mechanical formatting compatibility."""
from pathlib import Path
import ast
import hashlib
import inspect
import json

import black

root=Path(__file__).resolve().parent
output=root/'nonintrusive-shadowing-format-compatibility.json'
assert not output.exists()
parent_path=root/'nonintrusive-shadowing-verification.json'
parent=json.loads(parent_path.read_text())
assert parent['status']=='passed'

def normalized(source):
    tree=ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node,(ast.Module,ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef)) and node.body and isinstance(node.body[0],ast.Expr) and isinstance(node.body[0].value,ast.Constant) and isinstance(node.body[0].value.value,str):
            node.body[0].value.value=inspect.cleandoc(node.body[0].value.value)
    return ast.dump(tree,include_attributes=False)

rows=[]
for name in ('benchmarks/ad_demos/nonintrusive_shadowing.py','test/nonintrusive_shadowing_test.py'):
    path=Path(name)
    before=path.read_text()
    if name.startswith('test/'):
        assert hashlib.sha256(before.encode()).hexdigest()==parent['current_test_source_sha256']
    else:
        assert hashlib.sha256(before.encode()).hexdigest()==json.loads(Path(parent['parent']['path']).read_text())['source_sha256'][name]
    after=black.format_str(before,mode=black.Mode(line_length=120))
    assert normalized(before)==normalized(after)
    target=root/'nonintrusive-shadowing-format-sources'/name
    target.parent.mkdir(parents=True,exist_ok=True)
    target.write_text(before)
    path.write_text(after)
    rows.append(dict(path=name,before=dict(path=str(target),sha256=hashlib.sha256(target.read_bytes()).hexdigest()),after_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),executable_ast_identical=True,docstrings_equal_after_standard_dedent=True))
output.write_text(json.dumps(dict(status='passed',producer=dict(path=str(Path(__file__).resolve()),sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),parent=dict(path=str(parent_path),sha256=hashlib.sha256(parent_path.read_bytes()).hexdigest()),sources=rows,scope='Black formatting only. Preserve both pre-format sources and prove identical executable AST and standard-dedented docstrings. Numerical comparison and fifty-regression results remain bound to their exact measured sources.'),indent=2)+'\n')
