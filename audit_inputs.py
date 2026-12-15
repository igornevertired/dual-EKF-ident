"""Two hold-out manoeuvres. No wind. Identical IMU and GNSS draws across manoeuvres."""
from still_inputs import *
from validation_inputs import prepare,tag
import numpy as np
SEEDS=range(14000,14020)
TEST=[(w,k,1) for k in SEEDS for w in (0,9100)]
def build(c):
    if not (OUT/f'obs_{tag(c,True)}.npz').exists():
        prepare(c,historical=True)
    return c

if __name__=='__main__':
    CACHE.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)
    if not all((CACHE/f'{key}120.npy').exists() for key in ('states','sensors')):
        flight(120)
    if not (OUT/'flight0.npz').exists():
        generate(0)
    if not (OUT/'flight9100.npz').exists():
        generate(9100,(1.,0.,0.,0.),maneuver='3211')
    for w in (0,9100):
        with np.load(OUT/f'flight{w}.npz') as f:
            assert not np.any(f['wind']) and not np.any(f['states'][:,19:22])
    with ProcessPoolExecutor(10) as pool:
        for i,c in enumerate(pool.map(build,DIP_CAL+TEST)):
            if (i+1)%10==0:print(i+1,flush=True)
