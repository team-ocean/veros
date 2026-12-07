from benchmarks.ad_demos.baseline import configure
configure('cpu')
import pytest
raise SystemExit(pytest.main(['test/wet_geometry_test.py::test_pressure_constraints_preserve_each_connected_basin_mean','--backend','jax','-v','-s']))
