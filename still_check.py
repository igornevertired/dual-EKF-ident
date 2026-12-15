"""Still-air diagnostics, using exact actuator states sampled at 100 Hz."""
from still_inputs import CASES,DIP_CAL,ProcessPoolExecutor
from classic_run import (np,OUT,read,ref,target,TIME,ACTIVE,NAMES,prior,trim,controls_from,
                         truth,linear_truth,propagate,ekf)
from pathlib import Path
import csv
D=Path('docs/still')
D.mkdir(parents=True,exist_ok=True)
AUX=[3,8,13,16,17,19]
NAV=[0,2,3]
# Rounded nominal model uncertainty per 0.2 s, common to all channels and tests.
SD=np.array([1e-5,2.5e-5,5e-4,1e-5])
MODES=['clean','paired','separate','aux','low','high','bias_off','linear_nav','exact_aux','white','white_individual']

def hist():
    with np.load(OUT/'flight0.npz') as data:
        assert not np.any(data['wind']) and not np.any(data['states'][:,19:22])
        u=controls_from(data['states'][1000:],trim)
    return u[20*np.arange(1,300)[:,None]+np.arange(21)]

def cov(a):
    v=a.reshape(-1,3)
    return v.T@v/len(v)

def calibration():
    assert not set(CASES)&set(DIP_CAL)
    e=np.stack([read(c)[0] for c in DIP_CAL])-truth(0)[None,:,None]
    b=e[:,:,:,NAV]
    init=np.stack([cov(b[:,0,j]) for j in (0,1)])
    walk=np.stack([cov(np.diff(b[:,:,j],axis=1)) for j in (0,1)])
    r=np.diag([1e-7,e[:,:,:,1].std(),1e-5,1e-7])**2
    return init,walk,r

def jac(x,h,cols):
    eps=1e-6*np.maximum(1,abs(x[:,cols]))
    j=2*np.arange(len(cols))
    m=1+len(j)*2
    pack=np.repeat(x[:,None],m,axis=1)
    pack[:,1+j,cols]+=eps
    pack[:,2+j,cols]-=eps
    y=propagate(pack.reshape(-1,24),np.repeat(h,m,axis=0)).reshape(pack.shape)
    f=((y[:,1::2,20:]-y[:,2::2,20:])/(2*eps[:,:,None])).swapaxes(1,2)
    return y[:,0].copy(),f

def solve(z,init,idx,mode,*,u=None,cal_errors=None,logs=None):
    n=len(z)
    cols=ACTIVE+(AUX if mode=='aux' else [])+list(range(20,24))
    # Compact covariance order: parameters, four motion channels, three nav drifts.
    l=len(cols)
    dim=l+3
    x=np.column_stack((init,z[:,0]))
    b=np.zeros((n,3))
    if cal_errors is None:
        c0,cw,r=calibration()
    else:
        bias=cal_errors[:,:,:,NAV]
        c0=np.stack([cov(bias[:,0,j]) for j in (0,1)])
        cw=np.stack([cov(np.diff(bias[:,:,j],axis=1)) for j in (0,1)])
        r=np.diag([1e-7,cal_errors[:,:,:,1].std(),1e-5,1e-7])**2
    if mode!='separate':
        c0[:]=c0.mean(0)
        cw[:]=cw.mean(0)
    if mode.startswith('white'):
        e=cal_errors if cal_errors is not None else np.stack([read(c)[0] for c in DIP_CAL])-truth(0)[None,:,None]
        rr=np.einsum('ntia,ntib->iab',e,e)/(e.shape[0]*e.shape[1])
        r=rr.mean(0) if mode=='white' else rr[idx]
    if mode=='bias_off' or mode.startswith('white'):
        c0*=0
        cw*=0
    p=np.zeros((n,dim,dim))
    p[:,:8,:8]=[ekf.initial_covariance(v)[np.ix_(ACTIVE,ACTIVE)] for v in init]
    if mode=='aux':
        p[:,range(8,14),range(8,14)]=(.05*init[:,AUX])**2
    p[:,l-4:l,l-4:l]=r
    g=np.zeros((dim,3))
    g[l:]=np.eye(3)
    g[np.array(NAV)+l-4]=-np.eye(3)
    p+=g@c0[idx]@g.T
    q=np.zeros_like(p)
    q[:,l:,l:]=cw[idx]
    q[:,l-4:l,l-4:l]=np.diag(SD**2)*{'low':.1,'high':10}.get(mode,1.)
    H=np.zeros((4,dim))
    H[:,l-4:l]=np.eye(4)
    H[NAV,l:]=np.eye(3)
    f=np.tile(np.eye(dim),(n,1,1))
    trajectory,unc,nis=[],[],[]
    if u is None:
        u=hist()
    for i in range(len(TIME)):
        if i:
            x,f[:,l-4:l,:l]=jac(x,np.broadcast_to(u[i-1],(n,21,2)),cols)
            pp=f@p@f.transpose(0,2,1)+q
            ph=pp@H.T
            s=H@ph+r
            v=z[:,i]-x[:,20:]
            v[:,NAV]-=b
            v=v[:,:,None]
            nis.append((np.linalg.solve(np.linalg.cholesky(s),v)**2).sum((1,2)))
            k=np.linalg.solve(s,ph.transpose(0,2,1)).transpose(0,2,1)
            dx=(k@v)[:,:,0]
            x[:,cols]+=dx[:,:l]
            b+=dx[:,l:]
            m=np.eye(dim)-k@H
            p=m@pp@m.transpose(0,2,1)+k@r@k.transpose(0,2,1)
            p=(p+p.transpose(0,2,1))/2
        if logs is not None:
            logs.append((x[:,20:].copy(),b.copy()))
        trajectory.append(x[:,ACTIVE]-target)
        unc.append(p[:,:8,:8].copy())
    np.linalg.cholesky(np.array(unc))
    assert np.isfinite(trajectory).all()
    return [np.stack(a,axis=1) for a in (trajectory,unc,nis)]

def run(mode):
    initial=np.stack([prior(ref,c[1]) for c in CASES])
    if mode=='exact_aux':
        initial[:,AUX]=ref[AUX]
    if mode=='clean':
        z=np.broadcast_to(np.stack([linear_truth(),truth(0)]),(len(CASES),2,300,4))
    else:
        z=np.stack([read(c)[0] for c in CASES]).transpose(0,2,1,3)
        if mode=='linear_nav':
            z+=(linear_truth()-truth(0))[None,None]
    if mode=='clean':
        # identical weighting to paired; second pass isolates nuisance uncertainty
        z=np.tile(z,(1,2,1,1))
        initial=np.repeat(initial,4,0)
        initial.reshape(-1,4,20)[:,:2,AUX]=ref[AUX]
    else:
        initial=np.repeat(initial,2,0)
    n,m=z.shape[:2]
    result=solve(z.reshape(-1,300,4),initial,np.tile(np.arange(m)%2,n),mode)
    e,p,nis=[a.reshape(n,m,*a.shape[1:]) for a in result]
    np.savez_compressed(OUT/f'still_{mode}.npz',err=e,p=p,nis=nis)
    print(mode,abs(e[:,:,-1]/target).mean((0,2))*100,flush=True)

def batch_check():
    # Offline independent inverse check using consecutive exact states, no initial prior in cost.
    rows=[]
    for name,y in [('linear',linear_truth()),('FX1',truth(0))]:
        a=prior(ref,3000)
        a[AUX]=ref[AUX]
        h=hist()
        for i in range(6):
            x=np.column_stack((np.tile(a,(299,1)),y[:-1]))
            pred,f=jac(x,h,ACTIVE)
            v=((y[1:]-pred[:,20:])/SD).ravel()
            J=(f*abs(target)/SD[:,None]).reshape(-1,8)
            delta,_,rank,_=np.linalg.lstsq(J,v,rcond=None)
            assert rank==8
            a[ACTIVE]+=delta*abs(target)
        err=100*abs(a[ACTIVE]/target-1)
        if name=='linear': assert err.max()<1e-6
        rows.append([name,rank,err.mean(),*err])
    print(rows[0][:3],rows[1][:3],flush=True)
    with (D/'batch.csv').open('w',encoding='utf-8-sig',newline='') as fp:
        csv.writer(fp).writerows([['model','rank','MAPE',*NAMES],*rows])

if __name__=='__main__':
    batch_check()
    with ProcessPoolExecutor(4) as pool:
        list(pool.map(run,MODES))
