"""Navigation, parameter histories, sensitivity and free response in section 1.8."""
from thesis_validation import *
from classic_run import propagate
def truth(s):
    v=np.array([sim.c_gb(a[8],a[6],a[7]).T@a[:3] for a in s])
    return np.c_[-np.arctan2(s[:,1],s[:,0])-tr['alpha0'],s[:,5]-tr['q0'],np.linalg.norm(s[:,:3],axis=1)-tr['v0'],np.arctan2(v[:,1],np.hypot(v[:,0],v[:,2]))-tr['theta0']]
def forward(s,par):
    u=controls_from(s,tr)
    x=np.c_[par,np.tile(truth(s[1000:1001]),(len(par),1))]
    ys=[]
    for j in range(1000,3000,20):
        x=propagate(x,np.tile(u[j:j+21],(len(par),1,1)))
        ys.append(x[:,20:].copy())
    return np.stack(ys,1)
if __name__=='__main__':
    from delay_run import trial
    log=[]
    trial(7900,[(1200,DATA/'confirm1.npz')],DATA/'recorded.npz',trace=log)
    z=np.load(DATA/'recorded.npz')['z'][0]
    np.testing.assert_allclose(z,np.load(DATA/'test7900.npz')['z'][1],atol=1e-10)
    m,tr,_=setup()
    s=np.load(DATA/'confirm1.npz')['x']
    r=sim.theory_vector(sim.ofk2_jacobian_at_trim(s[0],m['u0'],m['la'],thetatr=float(m['thetatr'])))
    ref=r[ACTIVE]
    a=np.load(D/'results.npz')['runs']
    error=z[:,1,:4]-truth(s[20::20])
    spectrum=[]
    for i in [0,1]:
        states=np.load(DATA/f'confirm{i}.npz')['x']
        pair=[]
        for h in [1e-4,5e-5]:
            par=np.tile(r,(16,1))
            for j,k in enumerate(ACTIVE):
                par[2*j,k]+=h*abs(r[k]);par[2*j+1,k]-=h*abs(r[k])
            y=forward(states,par)
            jac=(y[::2]-y[1::2])/(2*h*np.sqrt(ekf.measurement_covariance().diagonal()))
            _,sv,v=np.linalg.svd(jac.reshape(8,-1).T,full_matrices=False)
            pair.append(sv)
        print('spectrum',sv,sv[0]/sv[-1],abs(v[-1]),np.max(abs(pair[0]/pair[1]-1)))
        spectrum.append(pair[0])
    segment(1200,'3211',3.,file=DATA/'check3211.npz')
    other=np.load(DATA/'check3211.npz')['x']
    par=np.tile(r,(4,20,1))
    for j,k in enumerate(SEEDS):par[0,j,ACTIVE]=prior(r,k)[ACTIVE]
    for j in (2,3):par[j][:,ACTIVE]=ref+a[:,j,-1,0]*abs(ref)/100
    y=forward(other,par.reshape(-1,20)).reshape(4,20,100,4)
    exact=truth(other[1020:3001:20])
    rms=np.sqrt(np.mean((y-exact)**2,2)).mean(1)*[180/np.pi,180/np.pi,1,180/np.pi]
    np.savez_compressed(D/'detail.npz',nav=log,errors=error,ref=ref,spectrum=spectrum,forecast=y[:,0],exact=exact,rms=rms)
    print(rms)
