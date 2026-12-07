"""Localize the annual wind even response using retained ordinary evidence."""
import hashlib
import json
from pathlib import Path
import time
import traceback

import numpy as np

B = Path(__file__).resolve().parent
SP = B / 'annual-prescribed-salt-wind3-even-growth-v1-specification.json'
S = json.loads(SP.read_text())
OUT = B / 'annual-prescribed-salt-wind3-even-growth-v1.json'
assert not OUT.exists()
LD = np.longdouble
EPS = np.finfo(LD).eps
START = time.perf_counter()
report = dict(status='running', model_calls=0, AD_calls=0, GPU_calls=0, checks=0)

def ref(path):
    path = Path(path).resolve()
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())

def checked(item):
    assert ref(item['path']) == item, item['path']
    return Path(item['path'])

def load(item, names=None):
    with np.load(checked(item), allow_pickle=False) as z:
        return {n: z[n] for n in (z.files if names is None else names)}

def check(value, message):
    report['checks'] += 1
    assert bool(value), message

def norm(value):
    return np.sqrt(np.sum(value * value, dtype=LD))

def even(values):
    return ((values[1] - values[0]) + (values[2] - values[0])) / 2

def profiles(field):
    return np.stack([np.sum(field[2:-2, 2:-2] * w, axis=(0, 1), dtype=LD) / den
                     for w, den in weights])

def serialize(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    raise TypeError(type(value).__name__)

try:
    check(np.finfo(LD).nmant == 63, 'same extended precision')
    decision = json.loads(checked(S['decision']).read_text())
    obstruction = json.loads(checked(S['obstruction']).read_text())
    check(decision['all_fifteen_groups_pass'] and obstruction['status'] == 'verified_obstruction',
          'verified group result and fixed Taylor obstruction')
    native = json.loads(checked(S['native']).read_text())
    settings = native['settings']
    for name in ('enable_partial_cells', 'enable_hor_diffusion', 'enable_biharmonic_mixing',
                 'enable_tempsalt_sources', 'enable_tke'):
        check(not settings[name], 'fixed thermal scope ' + name)
    check(settings['enable_neutral_diffusion'] and settings['enable_skew_diffusion'],
          'active neutral/skew stages')
    for item in S['sources']:
        checked(item)
    paths, daily, checkpoints, journals, initial_refs = [], [], [], [], []
    for segments in S['paths']:
        observations, frames, rows = [], {}, {}
        for index, entry in enumerate(segments):
            parent = json.loads(checked(entry['parent']).read_text())
            proof = json.loads(checked(entry['verification']).read_text())
            check(parent['status'] == 'measured' and proof['parent'] == entry['parent'],
                  'independently verified ordinary parent')
            check(proof['status'] == ('verified_prefix' if index == 0 else 'verified_continuation'),
                  'verified segment scope')
            check(parent['native_calls_completed'] == (120 if index == 0 else 240), 'complete segment')
            if index == 0:
                initial_refs.append(parent['initial_extended'])
            else:
                check(parent['resume_input'] == prior['final_checkpoint'], 'exact day120 restart')
            observations.append(load(parent['observations'])['values'])
            frames.update({x['day']: x['arrays'] for x in parent['checkpoints']})
            rows.update({x['day']: x for x in (json.loads(line) for line in checked(parent['journal']).read_text().splitlines())})
            prior = parent
        o = np.concatenate(observations)
        check(o.shape == (360, 64) and o.dtype == np.dtype(LD), 'lossless daily observation series')
        check(sorted(rows) == list(range(1, 361)), 'complete source chronology')
        daily.append(o)
        checkpoints.append(frames)
        journals.append(rows)
        paths.append(segments)
    geometry = load(initial_refs[0], ('area_t', 'dzt', 'maskT', 'xt', 'yt', 'qnec'))
    area = geometry['area_t'][2:-2, 2:-2]
    volume = area[..., None] * geometry['dzt'] * geometry['maskT'][2:-2, 2:-2]
    lon = (geometry['xt'][2:-2] + 180) % 360 - 180
    lat = geometry['yt'][2:-2]
    north = (lon[:, None] > -80) & (lon[:, None] < 20) & (lat[None, :] > 15) & (lat[None, :] < 65)
    south = np.broadcast_to((lat[None, :] > -65) & (lat[None, :] < -30), north.shape)
    weights = [(volume * region[..., None], np.maximum(np.sum(volume * region[..., None], axis=(0, 1), dtype=LD), 1))
               for region in (north, south)]
    owned = geometry['maskT'].copy()
    owned[:2] = owned[-2:] = False
    owned[:, :2] = owned[:, -2:] = False
    wet_surface = owned[..., -1]
    initial = [load(item, ('temp', 'tau')) for item in initial_refs]
    check(all(np.array_equal(a['temp'][..., int(a['tau'])], initial[0]['temp'][..., int(initial[0]['tau'])])
              for a in initial), 'same incoming tracer on three controlled paths')
    observation_even = even(np.stack(daily))
    temperature_even = np.stack((observation_even[:, :15], observation_even[:, 30:45]), axis=1) * LD(.05)
    terminal = temperature_even[-1, 1]
    terminal_norm = norm(terminal)
    check(terminal_norm > 0, 'nonzero terminal Southern temperature response')
    direction = terminal / terminal_norm
    southern_norms = np.sqrt(np.sum(temperature_even[:, 1] ** 2, axis=1, dtype=LD))
    along = np.sum(temperature_even[:, 1] * direction, axis=1, dtype=LD)
    increments = np.diff(np.concatenate((np.zeros(1, dtype=LD), along)))
    check(abs(np.sum(increments, dtype=LD) - terminal_norm) <= 128 * EPS * terminal_norm,
          'daily growth telescopes')
    largest_days = (np.argsort(abs(increments))[-10:][::-1] + 1).tolist()
    chronology = dict(terminal_southern_profile_norm_K=str(terminal_norm),
                      maximum_southern_profile_norm_K=str(np.max(southern_norms)),
                      maximum_norm_day=int(np.argmax(southern_norms)) + 1,
                      largest_projected_daily_increments=[dict(day=i, increment_K=str(increments[i-1]),
                                                               fraction_of_terminal=float(increments[i-1] / terminal_norm))
                                                          for i in largest_days],
                      first_day_reaching_fraction={str(f): int(np.flatnonzero(along >= LD(str(f)) * terminal_norm)[0]) + 1
                                                  for f in (.1, .5, .9)},
                      final_direction_fraction_after_day={str(day): float((terminal_norm - along[day-1]) / terminal_norm)
                                                          for day in (120, 180, 240, 270, 300, 330)},
                      interpretation='Euclidean norm of the 15 physical depth-mean temperatures in K. Daily increments are projections onto the terminal Southern temperature direction. These are localization diagnostics, not the annual correlated-whitening Taylor gate.')
    names = ('temp', 'dtemp', 'dtemp_iso', 'dtemp_vmix', 'kappaH', 'tau', 'taum1', 'taup1', 'time', 'itt')
    days = sorted(checkpoints[0])
    check(all(sorted(x) == days for x in checkpoints), 'same retained checkpoint days')
    stage_profiles, budget_rows = [], []
    dt = LD(settings['dt_tracer'])
    for day in days:
        states = [load(frames[day], names) for frames in checkpoints]
        terms, before_profiles, after_profiles, bounds = [], [], [], []
        for case, state in enumerate(states):
            check(int(state['itt']) == 360 + day, 'retained checkpoint clock')
            t, old, history = (int(state[n]) for n in ('tau', 'taum1', 'taup1'))
            first, last = state['temp'][..., old], state['temp'][..., t]
            advection = dt * ((LD(1.5) + LD(settings['AB_eps'])) * state['dtemp'][..., old]
                              - (LD(.5) + LD(settings['AB_eps'])) * state['dtemp'][..., history]) * geometry['maskT']
            stages = np.stack((advection, dt * state['dtemp_iso'], dt * state['dtemp_vmix']))
            residual = last - first - np.sum(stages, axis=0, dtype=LD)
            bound = 500 * EPS * (abs(first) + abs(last) + np.sum(abs(stages), axis=0, dtype=LD) + 1)
            check(np.all(abs(residual[owned]) <= bound[owned]), 'complete owned thermal budget')
            check(all(np.isfinite(state[n]).all() and state[n].dtype == np.dtype(LD)
                      for n in ('temp', 'dtemp', 'dtemp_iso', 'dtemp_vmix', 'kappaH')), 'complete extended thermal fields')
            if day in (1, 120, 121, 240, 360):
                prior_ref = initial_refs[case] if day == 1 else checkpoints[case][day-1]
                previous = load(prior_ref, ('temp', 'dtemp', 'tau', 'taum1'))
                check(np.array_equal(first, previous['temp'][..., int(previous['tau'])]), 'retained incoming T history equals explicit adjacent state')
                check(np.array_equal(state['dtemp'][..., history], previous['dtemp'][..., int(previous['taum1'])]),
                      'retained AB history equals explicit adjacent state')
            p = profiles(last)
            observed = np.stack((daily[case][day-1, :15], daily[case][day-1, 30:45])) * LD(.05)
            check(np.all(abs(p - observed) <= 500 * EPS * (abs(p) + abs(observed) + 1)),
                  'independent physical observation reconstruction')
            terms.append(stages)
            before_profiles.append(first)
            after_profiles.append(last)
            bounds.append(float(np.max(abs(residual[owned]) / bound[owned])))
        coefficient_changes = [int(np.count_nonzero(states[0]['kappaH'][owned] != a['kappaH'][owned])) for a in states[1:]]
        incoming = profiles(even(np.stack(before_profiles)))
        outgoing = profiles(even(np.stack(after_profiles)))
        increments_by_stage = np.stack([profiles(even(np.stack([a[j] for a in terms]))) for j in range(3)])
        projected_residual = outgoing - incoming - np.sum(increments_by_stage, axis=0, dtype=LD)
        # Propagate the unchanged cell-budget input bound through the exact linear observation.
        average_bound = 500 * EPS * (sum(profiles(abs(a)) for a in before_profiles)
                                    + sum(profiles(abs(a)) for a in after_profiles) + 1)
        check(np.all(abs(projected_residual) <= average_bound), 'projected even thermal budget')
        observed = temperature_even[day-1]
        check(np.all(abs(outgoing-observed) <= 1000 * EPS * (sum(profiles(abs(a)) for a in after_profiles) + 1)),
              'independent even field/series reconstruction')
        stage_profiles.append(np.concatenate((incoming[None], outgoing[None], increments_by_stage), axis=0))
        budget_rows.append(dict(day=day,maximum_cell_budget_fraction=max(bounds),vertical_coefficient_different_owned_cells=coefficient_changes,
                               incoming_southern_K=str(norm(incoming[1])),outgoing_southern_K=str(norm(outgoing[1])),
                               southern_stage_norms_K={n: str(norm(a[1])) for n, a in zip(('advection','neutral_skew','vertical_surface'), increments_by_stage)},
                               southern_stage_projections_K={n: str(np.sum(a[1]*direction,dtype=LD)) for n, a in zip(('advection','neutral_skew','vertical_surface'), increments_by_stage)},
                               southern_projected_increment_K=str(np.sum((outgoing[1]-incoming[1])*direction,dtype=LD)),
                               field_to_observation_error_K=float(np.max(abs(outgoing-observed)))))
    # A fixed captured active set makes the imposed surface map affine in T.
    source_rows = []
    for day in range(1, 361):
        witnesses = [load(rows[day]['source'], ('temperature_before','heat_flux','cooling','capacity_limited','empty_capacity','time_before'))
                     for rows in journals]
        for name in ('cooling','capacity_limited','empty_capacity'):
            check(all(np.array_equal(witnesses[0][name], a[name]) for a in witnesses[1:]), 'same daily heat active set')
        base = witnesses[0]
        check(all(a['time_before'] == base['time_before'] for a in witnesses[1:]), 'same source phase')
        phase = base['time_before'] % (360*86400.)
        month = int(phase // (30*86400.))
        w = (phase-month*30*86400.) / (30*86400.)
        qnec = (1-w)*geometry['qnec'][...,month]+w*geometry['qnec'][...,(month+1)%12]
        unpack = lambda n: np.unpackbits(base[n],count=wet_surface.size).reshape(wet_surface.shape).astype(bool)
        limited, empty = unpack('capacity_limited'), unpack('empty_capacity')
        beta = np.where(limited, np.where(empty, LD(0), -geometry['dzt'][-1]/dt),
                        -qnec*geometry['maskT'][...,-1]/LD(3991.86795711963)/LD(settings['rho_0']))
        temperatures = np.stack([a['temperature_before'] for a in witnesses])
        fluxes = np.stack([a['heat_flux'] for a in witnesses])
        actual, predicted = even(fluxes), beta * even(temperatures)
        bound = 128 * EPS * (np.sum(abs(fluxes),axis=0,dtype=LD)
                             + abs(beta)*np.sum(abs(temperatures),axis=0,dtype=LD) + LD('1e-30'))
        check(np.all(abs(actual[wet_surface]-predicted[wet_surface]) <= bound[wet_surface]),
              'independent complete fixed-active-set heat affinity')
        source_rows.append(dict(day=day,maximum_backward_bound_fraction=float(np.max(abs(actual[wet_surface]-predicted[wet_surface])/bound[wet_surface])),
                                maximum_even_heat_flux=float(np.max(abs(actual[wet_surface])))))
    arrays_path = B / 'annual-prescribed-salt-wind3-even-growth-v1.npz'
    check(not arrays_path.exists(), 'new evidence arrays')
    np.savez_compressed(arrays_path,days=np.arange(1,361),temperature_even_K=temperature_even,
                        southern_norm_K=southern_norms,terminal_direction_projection_K=along,
                        projected_daily_increment_K=increments,checkpoint_days=np.asarray(days),
                        stage_profiles_K=np.stack(stage_profiles))
    report.update(status='verified_saved_localization',producer=ref(__file__),specification=ref(SP),
                  chronology=chronology,retained_step_budgets=budget_rows,source_affinity=source_rows,
                  evidence_arrays=ref(arrays_path),
                  scope='Daily chronology from three previously verified independent ordinary paths. Complete owned T budgets reconstructed at all 17 saved checkpoint steps using retained histories, explicitly matched against full previous states at five adjacent transitions per path. Daily heat affinity independently checked on owned wet support. These stage budgets diagnose contribution and propagation, not intrinsic operator curvature or all unsaved neutral branches. No new model evaluations, acceptance changes, Taylor/fit or physical-source adoption.')
except Exception as error:
    report.update(status='failed',error=f'{type(error).__name__}: {error}',traceback=traceback.format_exc())
report['seconds']=time.perf_counter()-START
OUT.write_text(json.dumps(report,indent=2,default=serialize)+'\n')
print(json.dumps({n:report.get(n) for n in ('status','seconds','chronology','error')},default=serialize),flush=True)
if report['status'] != 'verified_saved_localization':
    raise SystemExit(1)
