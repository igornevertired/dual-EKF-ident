"""Reproducible corrected FX1 sensor records for classical estimation."""
from validation_inputs import prepare,tag,OUT,ProcessPoolExecutor
from validation_flights import generate, CACHE, flight

PROFILES = [(0.8,.2,.10,1.),(5.,.55,.28,-1.)]
DEV = [(200+i,3000+i,1) for i in range(16)]
DIP_CAL = [(0,k,1) for k in range(20)]
MEMS_CAL = [(0,k,'adis') for k in range(16)]
WIND = [(400+k,6000+k,1) for k in range(40)]
SEQUENCE = [(800+k,6000+k,1) for k in range(16)]
MEMS = [(400+k,6000+k,'adis') for k in range(16)]
CALM = [(0,3000+k,1) for k in range(16)]


def make(record):
    w,k,_ = record
    if w and not (OUT/f'flight{w}.npz').exists():
        generate(w,PROFILES[w%2],wind_seed=w-100 if w<400 else k-5600,
                 maneuver='3211' if w>=800 else 'doublet')
    if not (OUT/f'obs_{tag(record)}.npz').exists():
        prepare(record)
    return record


if __name__ == '__main__':
    CACHE.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)
    if not all((CACHE/f'{key}120.npy').exists() for key in ('states','sensors')):
        flight(120)
    if not (OUT/'flight0.npz').exists():
        generate(0)
    with ProcessPoolExecutor(8) as pool:
        for batch in (DEV+DIP_CAL+WIND+CALM,MEMS_CAL+MEMS,SEQUENCE):
            print(len(list(pool.map(make,batch))),flush=True)
