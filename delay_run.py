from delay_flights import *
from paired_inputs import DiplomaIMU,G,nav_filter,_quat_to_cbn
import ctypes as ct
lib=ct.CDLL(str((DATA/'delay_bins.dll').resolve()))
ptr=np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS')
lib.advance.argtypes=[ct.c_int,ptr,ptr,ptr,ptr]
lib.drift.argtypes=[ct.c_int,ptr,ct.c_double,ptr]
lib.advance.restype=lib.drift.restype=None
model,trim,ref=setup()
cr=np.load(DATA/'cruise.npz')
route,readings=cr['nav'],cr['imu']
def initial():
    return route[0].copy(),model['ivk']['Qu'].reshape(4).copy()
def check():
    n,q=initial()
    c=_quat_to_cbn(q)
    inp=np.load(DATA/'fx10.npz')['imu'][10000:13000].copy()
    out=np.empty((30,15))
    lib.advance(len(inp),n.copy(),q.copy(),inp,out)
    for i,r in enumerate(inp,1):
        q,c,n,_=sim.bins_step(r[3:],r[:3],n,c,q,.001)
        if i%100==0:np.testing.assert_allclose(out[i//100-1],np.r_[n,c.ravel()],rtol=1e-10,atol=1e-10)
    print('matched 3000 steps',flush=True)
dph=np.pi/180/3600
ug=1e-6*G
sd=np.repeat([.005*dph,20*ug],3)
white=np.repeat([np.deg2rad(.003)/60,20*ug],3)/np.sqrt(.001)
process=np.diag(np.repeat([2e-4,8.7e-7],3)**2/.1)
def trial(k, cases=None, outfile=None, trace=None):
    rng=np.random.default_rng(18000+k)
    matrices=DiplomaIMU(61000+k,.01,50,1).matrices
    bias=rng.normal(size=6)*np.repeat([.01*dph,50*ug],3)
    gps=np.random.default_rng(19000+k)
    def block(state,imu,path,rng,gps,x=None):
        n,q,d,err,p=state
        e=rng.standard_normal(imu.shape)*(sd*np.sqrt(-np.expm1(-.002/300)))
        lib.drift(len(e),d,np.exp(-.001/300),e)
        e+=bias+rng.standard_normal(e.shape)*white
        for sl,m in zip((slice(3),slice(3,6)),matrices):e[:,sl]+=imu[:,sl]@m.T
        out=np.empty((len(e)//100,15))
        lib.advance(len(e),n,q,e,out)
        z=[]
        for i,(row,r,s) in enumerate(zip(out,e[99::100],path),1):
            nav,c=row[:6],row[6:].reshape(3,3)
            pos,sig=sim.gnss(s[4],s[5],s[3],s[0],s[2],s[1],rng=gps)
            f,g,h,_=nav_filter.ofk_matrices(r[3:],c,nav,.1)
            pred,cov=nav_filter.kf_predict(f,g,process,err,p,.1)
            err,p=nav_filter.kf_update(h,nav_filter.build_measurement_covariance(sig),pred,cov,sim.build_innovation(nav,pos))
            if x is not None and i%2==0:
                if trace is not None:
                    idx=[3,13,4,14]
                    trace.append(np.array([s[:4],nav[:4],nav[:4]-err[idx],pos[[3,5,4,2]],3*np.sqrt(p.diagonal()[idx])]))
                pair=[]
                for b in (False,True):
                    nc,wc,cc,ac=sim.consumer_outputs(nav,r[:3],c,r[3:],err,feedback=b)
                    u=sim.signals_from_sensors(nc,cc,wc,ac,x[i,16],trim,throttle=x[i,15])
                    pair.append([u.da,u.dq,u.dv,u.dtheta,nc[1]-s[1],nc[3]-s[3]])
                z.append(pair)
        return (n,q,d,err,p),np.array(z)
    p=nav_filter.initial_covariance(sig_gyro=np.hypot(.01,.005)*dph,sig_accel=np.hypot(50.,20.)*ug)
    st=(*initial(),rng.normal(size=6)*sd,nav_filter.initial_state(),p)
    j=0
    results=[]
    for delay,flight in (cases or [(d, DATA/f'fx{d}.npz') for d in DELAYS]):
        end=(delay-10)*10
        while j<end:
            l=min(end,j+500)
            st,_=block(st,np.repeat(readings[j:l],100,axis=0),route[j+1:l+1],rng,gps)
            j=l
        a=np.load(flight)
        x=a['x'][::10]
        v=np.array([sim.c_gb(s[8],s[6],s[7]).T@s[:3] for s in x])
        path=np.c_[v,x[:,10],x[:,12:14]]
        _,z=block(tuple(t.copy() for t in st),a['imu'],path[1:],np.random.default_rng(20000+k),np.random.default_rng(21000+k),x)
        results.append(z)
        if k==0:print(delay,z[49,:,2:],flush=True)
    np.savez(outfile or DATA/f'trial{k}.npz',z=results)
    return k
if __name__=='__main__':
    check()
    with ProcessPoolExecutor(10) as pool:
        for i in pool.map(trial,range(NTRIAL)):print(i,flush=True)



