from benchmarks.ad_demos.baseline import configure
configure('cpu')
import pytest
raise SystemExit(pytest.main(['test/wet_geometry_test.py::test_adjusted_coordinates_retain_new_wet_topology_and_prognostic_fields','--backend','jax','-v','-s']))
