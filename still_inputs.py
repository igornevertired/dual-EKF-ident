from classic_inputs import make, ProcessPoolExecutor, DIP_CAL, OUT, CACHE, generate, flight
CASES=[(0,k,1) for k in range(3000,3040)]
if __name__=='__main__':
    CACHE.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)
    if not all((CACHE/f'{key}120.npy').exists() for key in ('states','sensors')):
        flight(120)
    if not (OUT/'flight0.npz').exists():
        generate(0)
    with ProcessPoolExecutor(8) as pool:
        for i,c in enumerate(pool.map(make, DIP_CAL+CASES)):
            if (i+1)%8==0: print(i+1,flush=True)
