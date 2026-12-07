def main():
    from pathlib import Path
    import hashlib,json,time,zipfile
    from benchmarks.ad_demos.baseline import configure
    configure()
    import pytest
    from benchmarks.ad_demos.provenance import collect
    from benchmarks.ad_demos.__main__ import write_result
    root=Path('benchmarks/results/optimization-m2/verification-tests')
    args=json.loads((root/'tests-final.json').read_text())['arguments']
    path=root/'tests-compiled-equilibrium.json'
    report=dict(status='running',arguments=args,provenance=collect(dict(setup='adjusted_basin'),source_directory=root/'sources'))
    files=sorted(Path('test').rglob('*.py'))
    report['test_source_sha256']={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    snapshot=root/'tests-compiled-equilibrium-sources.zip'
    with zipfile.ZipFile(snapshot,'w',zipfile.ZIP_DEFLATED) as z:
     for p in files:z.write(p,str(p))
    report['test_source_snapshot']=str(snapshot)
    report['test_source_snapshot_sha256']=hashlib.sha256(snapshot.read_bytes()).hexdigest()
    write_result(path,report)
    start=time.perf_counter(); result=pytest.main(args)
    report.update(status='passed' if result==0 else 'failed',returncode=int(result),seconds=time.perf_counter()-start)
    write_result(path,report)
    raise SystemExit(int(result))

if __name__ == "__main__":
    main()
