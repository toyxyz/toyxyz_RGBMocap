from .assets import asset
import numpy as np
def tr(x):return x.swapaxes(-2,-1)
def unit(a):return a/np.maximum(np.linalg.norm(a,axis=-1,keepdims=True),1.e-10)
def norm(a):return np.linalg.norm(a,axis=-1)
def apply(r,v):return (r@v[...,None])[...,0]
def delta(x):return x[...,1:,:]-x[...,p[1:],:]
def world(v):
    a=unit(v[...,::2].astype(float))
    z=unit(np.cross(a,v[...,1::2]))
    r=np.stack((a,np.cross(z,a),z),axis=-1)
    for j,k in enumerate(p[1:],1):r[...,j,:,:]=r[...,k,:,:]@r[...,j,:,:]
    return r
def fk(g,d,root):
    x=np.empty(g.shape[:-1])
    x[...,0,:]=root
    for j,k in enumerate(p[1:],1):
        x[...,j,:]=x[...,k,:]+apply(g[...,k,:,:],d[...,j-1,:])
    return x
def rig(d,g,root):
    rest=np.empty_like(B)
    baseline=np.eye(3)
    rest[m]=fk(np.tile(baseline,(52,1,1)),d,np.zeros(3))
    rot=np.empty((len(g),len(B),3,3))
    rot[:,m]=g
    helpers={}
    for j,i in enumerate(m[1:],1):
        if q[i]!=m[p[j]]:
            h=q[i]
            assert q[h]==m[p[j]]
            helpers[h]=i
    for i,k in enumerate(q[1:],1):
        if i not in m:
            rot[:,i]=rot[:,k]
            if i in helpers:
                j=helpers[i]
                ratio=norm(B[i]-B[k])/(norm(B[i]-B[k])+norm(B[j]-B[i]))
                rest[i]=rest[k]+ratio*(rest[j]-rest[k])
            else:rest[i]=rest[k]+B[i]-B[k]
    W=rot@T
    L=W.copy()
    L[:,1:]=tr(W[:,q[1:]])@W[:,1:]
    off=apply(tr(T[q[1:]]),rest[1:]-rest[q[1:]])
    pos=np.zeros((len(g),len(B),3))
    pos[:,0]=root
    for j,k in enumerate(q[1:],1):
        pos[:,j]=pos[:,k]+apply(W[:,k],off[j-1])
        W[:,j]=W[:,k]@L[:,j]
    assert np.max(abs(W[:,m]@tr(T[m])-g))<1.e-9
    assert np.max(abs(pos[:,m]-fk(g,d,root)))<1.e-9
    return rest,pos,W,L

with np.load(asset("soma.npz"),allow_pickle=False) as z:
    q,m,p,B,T,endids,names,pad=[z[k] for k in ("q","m","p","B","T","endids","names","pad")]
names=names.tolist()
tips=np.arange(24,52,3)
wrists=np.repeat([20,21],5)
neck,upper,head=[names.index(n) for n in ('Neck1','Neck2','Head')]
shoulders=m[[16,17]]
region=np.array([names.index(n) for n in ('Neck1','Neck2','Head','HeadEnd','Jaw','LeftEye','RightEye')])
assert q[neck]==m[9] and q[head]==upper and q[upper]==neck
def native(d):
    t=d.copy()
    # The original neck mount is preserved in the build step.
    t[14]=B[head]-B[neck]
    return t
def build(c,g,root):
    old=c[:51]
    d=native(old)
    b,x,W,L=rig(d,g,root)
    ends=c[51:]
    b[endids]=b[q[endids]]+ends
    x[:,endids]=x[:,m[tips]]+apply(g[:,tips],ends)
    # Keep both native neck segments (including sub-micron bind rounding).
    b[region]=b[neck]+(B[region]-B[neck])
    r=W@tr(T)
    for j in region[1:]:
        x[:,j]=x[:,q[j]]+apply(r[:,q[j]],b[j]-b[q[j]])
    return b,x,r
def features(g):
    ix=np.stack([wrists,tips-2,tips-1,tips],axis=-1)
    loc=tr(g[:,ix[:,:-1]])@g[:,ix[:,1:]]
    # Finger curvature and splay measured relative to the parent phalanx.
    bend=loc[:,:,:,1,0]
    spread=loc[:,:,:,2,0]
    roll=loc[:,:,:,2,1]-loc[:,:,:,1,2]
    f=np.concatenate([bend,spread,roll*.5,1.-loc[:,:,:,0,0],bend**2,bend*spread],-1)
    local=tr(g[:,wrists,None])@g[:,np.stack([tips-2,tips-1,tips,wrists-2],axis=1)]
    return np.concatenate([np.ones_like(f[:,:,:1]),f,local.reshape(len(g),10,-1)],-1)
def shift(g,w):

    y=np.einsum('tnk,nkj->tnj',features(g),w)
    return apply(g[:,wrists],y/np.maximum(1.,norm(y)[...,None]/.45))*.001
