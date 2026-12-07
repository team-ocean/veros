from benchmarks.ad_demos.baseline import configure
configure('cpu')
import pytest
raise SystemExit(pytest.main(['-q','test/wgrid_transport_test.py::test_native_energy_advection_preserves_constant']))
