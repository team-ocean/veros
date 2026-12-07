"""Incremental, source-keyed pytest records that survive a guarded time stop."""
from pathlib import Path
import hashlib,json,time,zipfile

def run(destination,arguments):
    from benchmarks.ad_demos.baseline import configure
    configure('cpu')
    import pytest
    from benchmarks.ad_demos.provenance import collect
    from benchmarks.ad_demos.__main__ import write_result

    path=Path(destination);assert not path.exists()
    started=time.perf_counter()
    sources={str(p):p.read_bytes() for p in Path('test').rglob('*.py')}
    hashes={name:hashlib.sha256(data).hexdigest() for name,data in sources.items()}
    key=hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest()
    archive=path.parent/'sources'/('tests-'+key+'.zip');archive.parent.mkdir(exist_ok=True,parents=True)
    if not archive.exists():
        with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as target:
            for name,data in sorted(sources.items()):target.writestr(name,data)
    record=dict(runner=dict(path=__file__,sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),status='running',arguments=arguments,provenance=collect(dict(setup='adjusted_basin'),source_directory=archive.parent),test_sources=hashes,test_source_snapshot=dict(path=str(archive),sha256=hashlib.sha256(archive.read_bytes()).hexdigest()),tests={})
    def save():
        record['seconds']=time.perf_counter()-started;write_result(path,record)
    class Recorder:
        def pytest_runtest_logreport(self,report):
            item=report
            row=record['tests'].setdefault(item.nodeid,{})
            row[item.when]=dict(outcome=item.outcome,seconds=item.duration)
            if item.failed:row[item.when]['failure']=str(item.longrepr)
            save()
    save()
    status=pytest.main(arguments,plugins=[Recorder()])
    record.update(status='passed' if status==0 else 'failed',exit_code=int(status));save()
    raise SystemExit(status)
