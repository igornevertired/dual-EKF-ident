"""Error dynamics of bins_common in its actual N,up,E frame.

Attitude vector is stored in NED, left multiplicative error C_est=(I+[e]x)C.
Biases and sensor noises stay in native body axes. Position/velocity errors
are estimate minus reference, matching loosely_coupled_ofk.build_innovation.
"""
import numpy as np
from ..common.earthmodel import earthmodel

NED=np.array([[1.,0.,0.],[0.,0.,1.],[0.,-1.,0.]])
NAV=[3,13,4,14,5,6]
OMEGA=7.292115e-5
E2=1-(6356856./6378245.)**2

def skew(v):
    x,y,z=v
    return np.array([[0.,-z,y],[z,0.,-x],[-y,x,0.]])

def env(nav):
    vn,vh,ve,h,lat,lon=nav
    gg,r1,r2,_=earthmodel(h,lat,lon)
    c,s=np.cos(lat),np.sin(lat)
    omega=OMEGA*np.array([c,s,0.])
    transport=np.array([ve/r1,ve*s/(c*r1),-vn/r2])
    radius=r1*np.array([-E2*s*c,1-E2*s*s,0.])
    earth=skew(omega)
    dv=gg-earth@(earth@radius)-skew(2*omega+transport)@nav[:3]
    return np.r_[omega+transport,dv,vh,vn/r2,ve/(r1*c)]

def matrices(a,cbn,nav,dt):
    c=np.asarray(cbn,dtype=float)
    nav=np.asarray(nav,dtype=float)
    f=np.zeros((15,15))
    g=np.zeros((15,6))
    h=np.zeros((6,15))
    h[np.arange(6),[5,6,3,4,13,14]]=1.
    vn,vh,ve,alt,lat,lon=nav
    _,r1,r2,_=earthmodel(alt,lat,lon)
    omega=OMEGA*np.array([np.cos(lat),np.sin(lat),0.])
    T=np.array([[0.,0.,1/r1],[0.,0.,np.tan(lat)/r1],[-1/r2,0.,0.]])
    transport=T@nav[:3]
    f[:3,:3]=-skew(NED@(omega+transport))
    f[:3,NAV[:3]]=-NED@T
    f[:3,10:13]=g[:3,3:]=NED@c
    f[NAV[:3],:3]=-skew(c@a)@NED.T
    f[np.ix_(NAV[:3],NAV[:3])]=-skew(2*omega+transport)+skew(nav[:3])@T
    f[NAV[:3],7:10]=g[NAV[:3],:3]=c
    f[14,13]=1.
    f[5,3]=1/r2
    f[6,4]=1/(r1*np.cos(lat))
    for j,eps in [(3,.5),(4,1e-6)]:
        delta=np.zeros(6)
        delta[j]=eps
        grad=(env(nav+delta)-env(nav-delta))/(2*eps)
        f[:3,NAV[j]]=-NED@grad[:3]
        f[NAV,NAV[j]]=grad[3:]
    # Accelerometer then gyro, as in G. Defaults for the diploma IMU.
    q=np.diag(np.repeat([20e-6*9.80665,np.deg2rad(.003)/60],3)**2/dt)
    return f,g,h,q
