from flight_cache import sim, DT, CACHE, flight, np, ProcessPoolExecutor, Path
from paired_inputs import setup
ROOT=Path("maneuvers")
CASES={f"d{a}":("doublet",a,1,True) for a in (2,2.5,3,3.5,4,5,10)}
CASES.update({"s1":("3211",3,1,True),"s15":("3211",3,1.5,True),
              "s5_1":("3211",5,1,True),"s5_15":("3211",5,1.5,True),
              "auto3":("doublet",3,1,False),"auto5":("doublet",5,1,False)})
def generate(name):
    kind,amp,unit,hold=CASES[name]
    model,trim,ref=setup()
    states=np.load(CACHE/'states120.npy')[12000:].copy()
    sensors=np.empty((50000,6))
    def rhs(x,u,t):
        return sim.fx1_func(x,u,t,model["la"])
    x=states[0].copy()
    derivative=rhs(x,model["u0"],120)[0]
    for i in range(120000,170000):
        t=i*DT
        if i%10==0:
            u=sim.autopilot(x,derivative,t,model["u0"],model["htr"],model["vtr"],model["tettr"],
                elevator_maneuver=kind,elevator_doublet_amp_deg=amp,elevator_doublet_t0=120,
                elevator_3211_t0=120,elevator_3211_unit=unit)
            if hold and t<140:
                u[0]=model["u0"][0]
        x,derivative,accel,gyro,*_=sim.rk4_step(rhs,(i+1)*DT-DT,DT,x,u)
        sensors[i-120000,:3]=gyro
        sensors[i-120000,3:]=accel
        if (i+1)%10==0:
            states[(i+1)//10-12000]=x
    if name=="d5":
        np.testing.assert_array_equal(states,np.load(CACHE/"states120.npy")[12000:])
    assert np.isfinite(states).all()
    np.savez(ROOT/(name+".npz"),states=states,sensors=sensors)
    return name

if __name__=="__main__":
    ROOT.mkdir(exist_ok=True)
    CACHE.mkdir(exist_ok=True)
    if not (CACHE/"sensors120.npy").exists() or not (CACHE/"states120.npy").exists():
        flight(120)
    with ProcessPoolExecutor(7) as pool:
        for name in pool.map(generate,CASES):
            print(name,flush=True)
