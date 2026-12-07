"""Process-local derivatives of the existing stable density-anomaly expression."""
import hashlib,inspect
from pathlib import Path

def install(directory):
 import jax
 import jax.numpy as jnp
 from veros import veros_kernel
 from veros.core.density import gsw
 original={name:getattr(gsw,name) for name in ('gsw_drhodT','gsw_drhodS')}
 rho=gsw.gsw_rho
 @veros_kernel
 def anomaly_drhodT(sa,ct,p):
  ct=jnp.asarray(ct)
  return jax.jvp(lambda temp:rho(sa,temp,p),(ct,),(jnp.ones_like(ct),))[1]
 @veros_kernel
 def anomaly_drhodS(sa,ct,p):
  sa=jnp.asarray(sa)
  return jax.jvp(lambda salt:rho(salt,ct,p),(sa,),(jnp.ones_like(sa),))[1]
 replacements=dict(gsw_drhodT=anomaly_drhodT,gsw_drhodS=anomaly_drhodS)
 for name,value in replacements.items():setattr(gsw,name,value)
 assert gsw.gsw_rho is rho
 source=Path(inspect.getsourcefile(rho)).resolve();own=Path(__file__).resolve()
 return dict(original_source=dict(path=str(source),sha256=hashlib.sha256(source.read_bytes()).hexdigest()),override=dict(path=str(own),sha256=hashlib.sha256(own.read_bytes()).hexdigest()),replaced=sorted(replacements),unchanged_density_identity=True,scope='Only two module derivative entry points replaced inside this process. Both differentiate the existing stable anomaly kernel; all source files and other EOS/energy functions remain unchanged.')
