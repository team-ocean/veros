"""A bound on discrete channel resolution in the declared adjusted basin grid."""
from pathlib import Path
import hashlib,json,math,time
start=time.perf_counter();root=Path(__file__).parent;path=root/'geometry-realization-bounds.json';assert not path.exists()
sources={name:Path(name).read_bytes() for name in ('benchmarks/ad_demos/adjusted_basin.py','benchmarks/ad_demos/research_ocean.py','veros/wet_geometry.py')}
# These recorded constants and formulas are checked against the current source.
assert b'nz=4,' in sources['benchmarks/ad_demos/adjusted_basin.py']
assert b'2000 / settings.nz' in sources['benchmarks/ad_demos/adjusted_basin.py']
assert b'0.15 * full[14]' in sources['benchmarks/ad_demos/research_ocean.py']
assert b'opening_m=100 * jnp.exp(0.5 * full[15])' in sources['benchmarks/ad_demos/research_ocean.py']
assert b'interfaces[jnp.argmin(abs(interfaces - depth))]' in sources['veros/wet_geometry.py']
total_depth=2000.;levels=4;grid_log_amplitude=.15;opening_scale=100.;opening_log_amplitude=.5
minimum_top_layer=total_depth/levels*math.exp(-2*grid_log_amplitude)
maximum_opening=opening_scale*math.exp(opening_log_amplitude)
record=dict(status='measured',seconds=time.perf_counter()-start,source_sha256={name:hashlib.sha256(data).hexdigest() for name,data in sources.items()},configuration='adjusted_basin geometry controls, original four uniform 500-m levels and individual design coordinates in [-1,1]',minimum_top_layer_lower_bound_m=minimum_top_layer,minimum_first_rounding_threshold_m=minimum_top_layer/2,maximum_admissible_opening_m=maximum_opening,all_realizations_closed=maximum_opening<minimum_top_layer/2,derivation='For every vertical-width exponent in [-a,a], the normalized top width is at least (D/n)*exp(-2a). The maximum opening is opening_scale*exp(opening_log_amplitude). If that opening is below half the smallest possible top layer, nearest-interface realization always chooses zero.',scope='The four-level adjusted basin study geometry. This does not cover the global grid or prove failure of a transport check that might be insensitive to a closed passage. It excludes demonstrating an actually open discrete passage within these study coordinates.')
path.write_text(json.dumps(record,indent=2)+'\n');print(json.dumps(record))
