"""Recreate corrected measurements, using a distinct cache from the legacy run."""
from audit_inputs import TEST,DIP_CAL,OUT,ProcessPoolExecutor
from validation_inputs import prepare,tag
import numpy as np


def checked(c):
    dest=OUT/f'checked_{tag(c,True)}.npz'
    if not dest.exists():
        prepare(c)
        with np.load(OUT/f'obs_{tag(c)}.npz') as raw:
            np.savez(dest,samples=raw['samples'])
    return c


if __name__=='__main__':
    with ProcessPoolExecutor(10) as pool:
        for i,c in enumerate(pool.map(checked,TEST+DIP_CAL)):
            if (i+1)%10==0:print(i+1,flush=True)
