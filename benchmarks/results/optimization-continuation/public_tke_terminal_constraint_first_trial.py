"""Measure the original solver's first nonlinear feasibility trial without a new adjoint."""

from pathlib import Path
import runpy

runpy.run_path(
    str(Path(__file__).with_name("public_tke_terminal_constraint_optimization.py")),
    init_globals=dict(first_trial_only=True, entrypoint=__file__),
)
