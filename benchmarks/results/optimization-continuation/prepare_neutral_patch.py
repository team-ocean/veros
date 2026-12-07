from pathlib import Path
root=Path('/tmp/veros-partial-neutral');root.mkdir(exist_ok=True)
p=Path('veros/core/isoneutral/isoneutral.py');s=p.read_text()
s=s.replace('            sumx = (\n', '            fraction = vs.hfacU[1 + ip : -3 + ip, 2:-2, kr : -1 + kr or None] if settings.enable_partial_cells else 1.0\n            sumx = (\n',1)
pos=s.index('            fraction = vs.hfacU')
s=s[:pos]+s[pos:].replace('* vs.maskW[2:-2, 2:-2, :-1]\n', '* vs.maskW[2:-2, 2:-2, :-1]\n                * fraction\n',1)
s=s.replace('            sumy = (\n', '            fraction = vs.hfacV[2:-2, 1 + jp : -3 + jp, kr : -1 + kr or None] if settings.enable_partial_cells else 1.0\n            sumy = (\n',1)
pos=s.index('            fraction = vs.hfacV')
s=s[:pos]+s[pos:].replace('* vs.maskW[2:-2, 2:-2, :-1]\n', '* vs.maskW[2:-2, 2:-2, :-1]\n                * fraction\n',1)
(root/'isoneutral.py').write_text(s)
p=Path('veros/core/isoneutral/diffusion.py');s=p.read_text().replace('from veros.core import utilities, diffusion','from veros.core import utilities, diffusion, geometry')
s=s.replace('    vs = state.variables\n\n    tr_pad', '    vs = state.variables\n    settings = state.settings\n\n    tr_pad',1)
s=s.replace('            sumx = sumx + diffloc * vs.Ai_bx[2:-2, 2:-2, :-1, ip, kr] / vs.cost[npx.newaxis, 2:-2, npx.newaxis] * (', '''            slope = vs.Ai_bx[2:-2, 2:-2, :-1, ip, kr]
            if settings.enable_partial_cells:
                slope = slope * vs.hfacU[1 + ip : -3 + ip, 2:-2, kr : -1 + kr or None]
            sumx = sumx + diffloc * slope / vs.cost[npx.newaxis, 2:-2, npx.newaxis] * (''')
s=s.replace('            sumy = sumy + diffloc * vs.Ai_by[2:-2, 2:-2, :-1, jp, kr] * vs.cosu[', '''            slope = vs.Ai_by[2:-2, 2:-2, :-1, jp, kr]
            if settings.enable_partial_cells:
                slope = slope * vs.hfacV[2:-2, 1 + jp : -3 + jp, kr : -1 + kr or None]
            sumy = sumy + diffloc * slope * vs.cosu[''')
s=s.replace('    return flux_east, flux_north, flux_top','''    if settings.enable_partial_cells:
        flux_east = flux_east * vs.hfacU
        flux_north = flux_north * vs.hfacV
    return flux_east, flux_north, flux_top''',1)
s=s.replace('    return explicit_part','''    if state.settings.enable_partial_cells:
        explicit_part = explicit_part / npx.where(vs.maskT, vs.hfacT, 1.0)
    return explicit_part''',1)
a=s.index('def _calc_implicit_part');b=s.index('@veros_kernel(static_args=("iso", "skew"))',a)
part=s[a:b].replace('    _, water_mask', '    thickness = geometry.cell_thickness(state)[2:-2, 2:-2]\n\n    _, water_mask')
part=part.replace('vs.dzt[npx.newaxis, npx.newaxis, 1:]','thickness[:, :, 1:]').replace('vs.dzt[npx.newaxis, npx.newaxis, 1:-1]','thickness[:, :, 1:-1]').replace('vs.dzt[npx.newaxis, npx.newaxis, -1]','thickness[:, :, -1]').replace('vs.dzt[npx.newaxis, npx.newaxis, :]','thickness').replace('vs.dzt[npx.newaxis, npx.newaxis, :-1]','thickness[:, :, :-1]')
s=s[:a]+part+s[b:];(root/'diffusion.py').write_text(s)
p=Path('veros/settings.py');s=p.read_text().replace('            "enable_neutral_diffusion",\n','').replace('            "enable_skew_diffusion",\n','');(root/'settings.py').write_text(s)
