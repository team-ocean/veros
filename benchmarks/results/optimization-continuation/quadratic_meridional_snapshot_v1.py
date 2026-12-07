"""Dimension-general saved snapshot adapter for the quadratic EOS reference."""
import numpy as np
from meridional_symmetric_saved_reference_v1 import from_snapshot as general_snapshot
from quadratic_thermodynamics_v1 import stratification
def from_snapshot(a,s):
 data=general_snapshot(a,s);n=stratification(data['pre']['temp'],data['pre']['salt'],a['dzw'],s);data['npre']=np.concatenate((n,n[:,-1:]),axis=-1);return data
