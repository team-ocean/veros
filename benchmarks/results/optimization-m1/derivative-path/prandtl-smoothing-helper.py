def install_prandtl_smoothing(width):
    import hashlib
    import inspect
    from pathlib import Path
    from veros.core import tke

    source = inspect.getsource(tke.set_tke_diffusivities_kernel.function)
    old = 'vs.Prandtlnumber = npx.maximum(1.0, npx.minimum(10, 6.6 * Rinumber))'
    assert old in source
    new = '''def smooth_positive(value):
            bounded = npx.clip(value, -width, width)
            return npx.where(value >= width, value, npx.where(value <= -width, 0, (bounded + width) ** 2 / (4 * width)))

        lower = 1 + smooth_positive(6.6 * Rinumber - 1)
        vs.Prandtlnumber = 10 - smooth_positive(10 - lower)'''
    patched = source.replace(old, new)
    namespace = dict(tke.__dict__, width=width)
    exec(compile(patched, '<prandtl-smoothing-probe>', 'exec'), namespace)
    tke.set_tke_diffusivities_kernel = namespace['set_tke_diffusivities_kernel']
    target = Path('benchmarks/results/optimization-m1/derivative-path/prandtl-smoothing-kernel.py')
    target.write_text(patched)
    return dict(source_snapshot=str(target), source_sha256=hashlib.sha256(target.read_bytes()).hexdigest(), transition_half_width=width, maximum_prandtl_change=width/4)
