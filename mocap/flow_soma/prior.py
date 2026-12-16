"""Clip-independent FlowHMR neutral skeleton. One population, no subject selection."""
from .skeleton import B, apply, asset, delta, endids, fk, head, m, native, neck, norm, np, shoulders, tips, unit
with np.load(asset("prior.npz"),allow_pickle=False) as z:P=dict(z)
mirror=np.array([-1.,1.,1.])
lower=[0,1,3,4,6,7]
upperbody=[2,5,8,12,13,15,16,17,18,19,20]
leg_ids=np.array([0,1,3,4,6,7,9,10])
arm_ids=np.array([12,13,15,16,17,18,19,20])
def rotation(v):
    x,y,z=np.moveaxis(unit(v),-1,0)
    o=np.zeros_like(x)
    K=np.stack([o,-z,y,z,o,-x,-y,x,o],axis=-1).reshape(x.shape+(3,3))
    a=norm(v)[...,None,None]
    return np.eye(3)+np.sin(a)*K+(1.-np.cos(a))*(K@K)
def source(ex):return P["source_c"],P["source_scale"],P["source_basis"]
def center(c):return P["avg"],P["base"]
def predict(tag,s):
    u=P[tag+"limit"]
    return P[tag+"base"]+(np.clip(s-P[tag+"c"],-u,u)@P[tag+"w"]).reshape(51,3)
def previous(c,a):
    s=a["shapes"][0]
    syn=predict("syn",s)
    d=sym(.8*predict("real",s[:4])+.2*syn,.7)
    ix=P["scale_ids"]
    f=norm(syn[ix]).sum()
    scale=np.clip(f/P["realspan"],.86,1.14)
    neutral=P["realmedian"].reshape(5,3,3)
    native=delta(B[m])[21:36].reshape(5,3,3)
    hand=neutral.copy()
    hand[:4,0]=.75*neutral[:4,0]+.25*native[:4,0]
    hand[:2,1:]=.5*neutral[:2,1:]+.5*native[:2,1:]
    hand[2:4,1:]=.6*neutral[2:4,1:]+.4*native[2:4,1:]
    hand[3,1:]=.65*hand[3,1:]+.35*(hand[1,1:]+hand[2,1:])/2
    d[21:]=np.vstack([hand,hand*mirror]).reshape(30,3)*scale*np.clip(norm(d[ix]).sum()/f,.96,1.04)
    return final(refined(c,None,d,s))
def proportion(c,bank,d,s,weight=.38):
    aug=sym(P["robustbase"]+((s[:4]-P["robustc"])@P["robustw"]).reshape(51,3),.7)
    b=sym(adjust((1-weight)*d+weight*aug,height=-.032,width=-.045,arm=.021,legspan=-.008,stance=.22,legline=.09),.55)
    b[21:]=d[21:]
    h=P["extramedian"]*np.clip(norm(d[P["scale_ids"]]).sum()/P["extraspan"],.9,1.1)
    return b,np.vstack([h,h*mirror])
def base(c,a):
    d=previous(c,a)
    avg,b=center(c)
    def mode(k):
        return b+sym(np.einsum("i,ijk->jk",a["shapes"][0,:4]-avg[:4],P[k+"proj"]),1.)
    return mixed(d,b,mode("pooled"),mode("synthetic"),mode("extra")),b,d
def parts(c,a):
    return sym(np.einsum("i,ijk->jk",a["shapes"][0,4:8]-P["avg"][4:8],P["pelvis"]),.8),None


blocks={'chest': [2, 5, 8], 'girdle': [12, 13, 15, 16], 'arms': [17, 18, 19, 20], 'hands': [21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50], 'toes': [9, 10]}

def sym(d,a):
    x=d.copy()
    l=np.array([1,4,7,10,13,16,18,20])-1
    r=l+1
    dlt=a*(x[r]*mirror-x[l])*.5
    x[l]+=dlt
    x[r]-=dlt*mirror
    x[[2,5,8,11,14],0]*=1-a
    return x

def refined(c,bank,d,s):
    b,h=proportion(c,bank,d,s,.35)
    t=adjust(b,armspan=-.010,arm=-.002,legspan=-.006,legline=.04,stance=-.03)
    for j in (21,36):
        f=t[j:j+15].reshape(5,3,3)
        obs=h[j-21:j-6].reshape(5,3,3)
        # Balance the two rays around their metacarpal joints.
        for idx,z in [(0,.026),(3,-.022)]:
            shift=f[idx,0,0]*z
            f[idx,0,0]+=shift
            f[idx,1,0]-=shift
        f[:2,:,2]*=1.045
        f[2,:,2]*=1.075
        f[2]=.78*f[2]+.22*obs[2]
        f[3,1:]=.85*f[3,1:]+.15*(f[1,1:]+f[2,1:])/2
        f[4]=(.75*f[4]+.25*obs[4])*1.035
    assert np.isfinite(t).all() and norm(t).min()>.002
    return t

def adjust(d,**args):
    for k,z in args.items():d=balance(d,k,z)
    return d

def balance(d,kind,a):
    x=d.copy()
    # Redistribute length between proximal and distal segments.
    if kind in ('arm','leg'):
        start=17 if kind=='arm' else 3
        i=np.arange(start,start+2)
        other=i+(2 if kind=='arm' else 3)
        amount=(norm(x[i])+norm(x[other]))*a
        x[i]+=unit(x[i])*amount[:,None]
        x[other]-=unit(x[other])*amount[:,None]
    if kind in ('armline','legline'):
        i=np.array([17,18]) if kind=='armline' else np.array([3,4])
        other=i+(2 if kind=='armline' else 3)
        diff=a*((x[i]+x[other])*.5-x[i])
        diff[:,0 if kind=='armline' else 1]=0
        x[i]+=diff;x[other]-=diff
    if kind=='stance':
        i=np.array([3,4])
        shift=x[i,0]*a
        x[i,0]-=shift;x[i+3,0]+=shift
    if kind=='width':
        i=[12,13,15,16]
        x[i,0]*=1+a
    if kind=='pelvis':
        x[:2,0]*=1+a
    if kind=='height':
        x[[2,5,8],1]*=1+a
    if kind=='armspan':
        x[17:21]*=1+a
    if kind=='legspan':
        x[[3,4,6,7]]*=1+a
    if kind=='straight':
        x[17:21,1:]*=1-a
    if kind=='neutral':
        i=[3,4,6,7]
        x[i]=unit((1-a)*unit(x[i])+a*unit(delta(B[m])[i]))*norm(x[i])[:,None]
    if kind=='fingers':
        for h in [21,36]:
            a0=x[h:h+12].reshape(4,3,3)
            a0[:,1:,1:]*=1-a
    if kind=='knuckles':
        for h in [21,36]:
            a0=x[h:h+12].reshape(4,3,3)
            offset=a*a0[:,0,0]
            a0[:,0,0]-=offset
            a0[:,1,0]+=offset
    if kind=='palm':
        x[21:]*=1+a
    if kind=='spread':
        for h in [21,36]:x[h:h+12,2]*=1+a
    if kind=='digits':
        for h in [21,36]:x[h:h+12].reshape(4,3,3)[:,1:]*=1+a
    return x

def final(d):
    x=modify(d,w=.83,leg=.103,fan=.042,flatten=.52,raise_kn=.215,spread=-.08,comp=.73,armline=-.065,legspan=-.003)
    # Preserve a small amount of subject-specific asymmetry in the foot rays.
    x[9:11]=sym(x,-.75)[9:11]
    x[9:11]*=.958
    x[9:11,1]*=.99
    return x

def modify(d,w=.87,leg=.10,fan=.025,flatten=.52,raise_kn=.29,spread=-.04,comp=.6,**extra):
    x=transform(d,dict(width=-.018,arm=-.004,pelvis=-.035,legline=.045))
    x[19:21,1:]*=1-w
    x[6:8,2]*=1-leg
    x=transform(x,dict(fan=fan,arch=-flatten,palm=-raise_kn,knuckle=spread))
    for h in (21,36):
        f=x[h:h+12].reshape(4,3,3)
        # Keep distal reach when adjusting orientation of the knuckles.
        diff=f[:,0]-d[h:h+12:3]
        f[:,1]-=comp*.65*diff
        f[:,2]-=comp*.35*diff
    return transform(x,extra)

def transform(d,settings):
    for k,t in settings.items():d=option(d,k,t)
    return d

def option(d,key,t):
    y=d.copy()
    if key in ('height','width','stance','legspan','armspan','pelvis','arm','leg','armline','legline','neutral'):
        return balance(y,key,t)
    if key=='sym':return sym(y,t)
    if key=='back':y[[2,5,8],2]*=1+t
    if key=='shoulder':y[[12,13,15,16],2]*=1+t
    if key=='lift':y[[15,16],1]*=1+t
    if key=='elbow':y[[17,18],2]*=1+t
    if key=='forearm':y[[19,20],1:]*=1+t
    if key=='elbowheight':y[[17,18],1]*=1+t
    if key=='hip':y[:2,1]*=1+t
    if key=='ankles':y[6:8,0]*=1+t
    if key=='shin':y[6:8,2]*=1+t
    if key=='toes':y[9:11,0]*=1+t
    if key=='instep':y[9:11,1]*=1+t
    if key=='sole':y[9:11]*=1+t
    if key=='foot':y[9:11,2]*=1+t
    for start in (21,36):
        f=y[start:start+12].reshape(4,3,3)
        if key=='palm':f[:,0,1]*=1+t
        if key=='knuckle':f[:,0,2]*=1+t
        if key=='arch':f[:,0,1]+=t*(f[:,0,1]-f[:,0,1].mean())
        if key=='fan':f[:,0,2]+=t*norm(f[:,0])
        if key=='cup':
            off=t*np.linspace(1,-1,4)*abs(f[:,0,0])
            f[:,0,1]+=off
        if key=='splay':f[:,0,0]+=t*np.linspace(-1,1,4)*f[:,0,0]
    return y

def mixed(d,b,pooled,sy,extra):
    x=d.copy()
    # Accumulate length variation from all samples. Use a separate estimate for axes.
    u=.35*d+.45*pooled+.2*sy
    a=.45*d+.35*pooled+.20*extra
    length=norm(b)+1.29*(norm(a)-norm(b))
    y=unit(.67*a+.33*b)*length[:,None]
    x[lower]=y[lower]
    x[upperbody]=u[upperbody]
    x[9:11]=unit(.42*d[9:11]+.58*b[9:11])*norm(d[9:11])[:,None]
    return x

def project(x,b,axis=.45,span=1.15,fan=.013,carry=.6):
    y=x.copy()
    y[17:21]=unit(b[17:21]+axis*(x[17:21]-b[17:21]))*norm(x[17:21])[:,None]
    y=transform(y,dict(shoulder=.04,forearm=-.26,legline=.035,stance=-.055,ankles=-.08))
    # Scale the hand with the arm. Preserve transverse span while rotating the palm fan.
    f=np.clip(1+span*(norm(y[17:21]).sum()/norm(b[17:21]).sum()-1),.89,1.11)
    y[21:]=b[21:]*f
    for i in (21,36):
        h=y[i:i+12].reshape(4,3,3)
        z=norm(h[:,0])*fan
        h[:,0,2]+=z
        h[:,1,2]-=.7*carry*z
        h[:,2,2]-=.3*carry*z
    return y

def fit(c,a):
    x,b,d=base(c,a)
    y=project(x,b,axis=.50,span=1.2,fan=.022,carry=1.15)
    y=transform(y,dict(arm=-.0015,elbowheight=.15,armline=.025,leg=-.001,legline=.015,palm=-.06,arch=.075))
    y[9:11]=b[9:11]+1.14*(y[9:11]-b[9:11])
    assert np.isfinite(y).all() and norm(y).min()>.003
    return d,y

def resolved(c,a):
    d,y=fit(c,a)
    # Shrink only the lower-limb response, once for the whole clip.
    s0,_=center(c)
    s=a['shapes'][0].copy()
    s[:4]=s0[:4]+(s[:4]-s0[:4])*np.array([1.,.925,.25,1.])
    _,z=fit(c,dict(a,shapes=s[None]))
    y[lower]=z[lower]
    return d,y

def refine_clip(c,a):
    _,x=resolved(c,a)
    s0,b=center(c)
    parts=[]
    for i in range(4):
        s=a['shapes'][0].copy()
        s[i]=s0[i]
        parts.append(x-fit(c,dict(a,shapes=s[None]))[1])
    y=mod(x,b,np.array(parts),body=.20,amount=.085)
    # Counter-translate the forearm in the neutral pose. Leave the pose channels alone.
    y=align(y,.36,1.04,0.,0.)
    y=hands_aligned(y,raiseby=.009,fan=.0,knuckles=.024,comp=.5,curl=.49,thumb=.09)
    y=transform(y,dict(stance=-.046,shin=-.011))
    y[9:11,0]=sym(y,.30)[9:11,0]
    assert np.isfinite(y).all() and norm(y).min()>.003
    return x,y

def align(y,elbow=.45,axis=.8,sag=.07,dist=.3):
    u=y.copy()
    h=u[17:19]
    shift=np.zeros_like(h)
    shift[:,1]=elbow*h[:,1]
    shift[:,2]=sag*h[:,2]
    u[17:19]+=shift
    u[19:21,1]-=axis*shift[:,1]
    u[19:21,2]-=dist*shift[:,2]
    return u

def mod(x,b,t,arm=1,shoulder=.16,body=.35,hand=.8,amount=.10):
    y=x.copy()
    for key,v in [('chest',[.04,-.09,body,.10]),('girdle',[shoulder,-.08,.12,.18]),('arms',[amount,-.08,-arm,-.12]),('hands',[.14,-hand,-.95,-.35])]:
        idx=blocks[key]
        y[idx]+=np.tensordot(v,t,axes=1)[idx]
    return y

def hands_aligned(x,raiseby=.008,fan=.02,knuckles=.026,comp=.5,curl=.75,thumb=.08):
    z=x.copy()
    for i in [21,36]:
        f=z[i:i+15].reshape(5,3,3)
        u=f[:4]
        shift=np.array([-.010,knuckles,knuckles,knuckles])*u[:,0,0]
        u[:,0,0]+=shift
        u[:,1,0]-=.6*comp*shift
        u[:,2,0]-=.4*comp*shift
        u[:,0,1]+=norm(u[:,0])*raiseby
        u[:,0,2]*=1+fan
        u[[0,2],1:,1]*=1-curl
        u[0,1:,2]*=.65
        u[3,1:,2]*=1.15
        f[4,0,1:]*=1+thumb
        f[4,1:,1:]*=1-thumb*.55
    return z

def revision(c,a,x):
    u,_=parts(c,a)
    d=pelvis(x,u)
    d=torso(d,up=-10.,fore=.5,carry=.91,slide=.15)
    return digits(d,fix=1.)

def axis_adjust(x,idx,axis,amt):
    y=x.copy()
    z=sym(x,amt)
    y[idx,axis]=z[idx,axis]
    return y

def pelvis(x,hi):
    y=equal(x,hi,weight=.245,center_weight=.94,drop=.94,leg=.92,back=.0)
    y=shifts(y,'hip_y',.011)
    y=joint_rotation(y,[3,4,6,7],1,-.32,False)
    y=joint_rotation(y,[9,10],1,.26,False)
    return y

def digits(y,fix=.9):
    d=shape(y,twist=-7,slide=.024,adjustment=.09,curve=.28)
    for i in [21,36]:
        h=d[i:i+12].reshape(4,3,3)
        u=y[i:i+12:3].mean(0)
        v=h[:,0].mean(0)
        offset=fix*(v-unit(u)*norm(v))
        h[:,0]-=offset
        h[:,1]+=offset
    return d

def torso(y,up=-6,fore=.44,carry=.84,slide=.15):
    z=steer(y,up,fore,carry,-.31,.003,-.13,slide)
    return joint_rotation(z,[12,13,15,16],1,-.23,False)

def equal(x,hi,weight=.22,center_weight=1.,drop=.75,leg=.8,back=.65):
    d=x.copy()
    d[[0,1,3,4,6,7,9,10]]+=weight*hi[[0,1,3,4,6,7,9,10]]
    d[:2]=sym(d,center_weight)[:2]
    d=axis_adjust(d,[3,4,6,7],0,drop)
    d=axis_adjust(d,[3,4],1,-leg)
    d=axis_adjust(d,[9,10],0,.5)
    d=axis_adjust(d,[12,13],1,back*.55)
    d=axis_adjust(d,[15,16],1,-back)
    d=axis_adjust(d,[17,18],1,.80)
    d=axis_adjust(d,[19,20],0,-.65)
    d=shifts(d,'hip_x',-.045)
    return d

def joint_rotation(y,idx,axis,amt,symmetry=True):
    d=y.copy()
    sign=np.ones(len(idx))
    if symmetry and axis!=0:sign[1::2]*=-1
    R=rotation(np.eye(3)[axis]*np.radians(amt)*sign[:,None])
    d[idx]=apply(R,y[idx])
    return d

def shifts(y,key,a):
    # Redistribute the offset between adjacent joints without changing the extended reach.
    t=y.copy()
    i,k=key.split('_')
    start={'collar':12,'upper':15,'elbow':17,'hip':0,'knee':3}[i]
    end=start+(3 if start in (0,3,12) else 2)
    u=t[start:start+2]
    axis='xyz'.index(k)
    diff=u[:,axis]*a
    u[:,axis]+=diff
    t[end:end+2,axis]-=diff
    return t

def steer(y,up=-3.5,fore=.42,carry=.7,shoulder=-.3,breadth=.004,common=0.,slide=.0):
    y=joint_rotation(y,[12,13],0,shoulder)
    y=transform(y,dict(width=breadth))
    z=joint_rotation(y,[17,18],0,up)
    z[19:21]-=(z[17:19]-y[17:19])*carry
    z=joint_rotation(z,[19,20],1,fore)
    z=joint_rotation(z,[19,20],1,common,False)
    return shifts(z,'upper_z',slide)

def shape(x,twist=-7,slide=.025,adjustment=.08,curve=.25,spread=.0):
    y=thumb(x,twist=twist)
    for start in [21,36]:
        f=y[start:start+15].reshape(5,3,3)
        # Let middle and ring fingers share a regular arch and retain curled reach.
        h=f[[1,3]]
        h[:,0,0]*=1+slide*.6
        h[:,1,0]*=1-2*slide
        z=adjustment*(h[:,1,1]-h[:,0,1])
        h[:,0,1]+=z
        h[:,1,1]-=z
        f[[1,3]]=h
        f[0,0,2]*=1-spread
        f[0,1,2]+=f[0,0,2]*spread
        diff=(f[:4,1,0]-f[:4,2,0])*curve*.25
        f[:4,1,0]-=diff
        f[:4,2,0]+=diff
    return y

def thumb(d,t=0,reach=0,twist=0,slope=0,bend=0,slide=0,tip=0):
    z=d.copy()
    for i in (33,48):
        h=z[i:i+3]
        off=t*(h[0]-h[1])
        h[0]+=off;h[1]-=off
        h[0]*=1+reach
        h[1:]*=1+slide
        axis=unit(h.sum(0))
        h[:]=h@rotation(np.radians(twist)*axis*np.sign(axis[0])).T
        v=h[1].copy()
        h[1,1]+=slope*norm(v);h[1,2]+=bend*norm(v)
        h[2]+=v-h[1]
        h[2,1]+=tip*norm(h[2])
    return z

def legs(d,f=.33,split=.15,off=.91,shin=.0):
    y=couple(d,f,split,off)
    y=shifts(y,'hip_x',-.013)
    y=shifts(y,'hip_y',.006)
    y=shifts(y,'knee_z',.055)
    y=axis_adjust(y,[6,7],1,shin)
    return y

def arms(d,upper=.007,elbow=-.003,span=-.0017,lift=.012,collar=.009,fore=-.25,amount=.50):
    y=couple(d,amount,1.,0.,False)
    y=shifts(y,'upper_x',upper)
    y=shifts(y,'elbow_x',elbow)
    y=shifts(y,'collar_y',collar)
    y=transform(y,dict(armspan=span,lift=lift,back=-.04))
    y=axis_adjust(y,[19,20],0,fore)
    return y

def couple(d,frac=.45,split=.7,offset=.0,leg=True):
    x=d.copy()
    ia=np.array([3,4]) if leg else np.array([17,18])
    ib=ia+(3 if leg else 2)
    ip=ia-(3 if leg else 2)
    reach=norm(d[ia])+norm(d[ib])
    delta=frac*(reach.mean()-reach)
    x[ia]+=unit(d[ia])*(delta*split)[:,None]
    x[ib]+=unit(d[ib])*(delta*(1.-split))[:,None]
    x[ip]-=offset*(x[ia]-d[ia]+x[ib]-d[ib])
    return x

def curve(e,val=.06,z=-.018):
    t=e.copy()
    for n in [0,5]:
        x=t[n:n+5]
        s=norm(x)
        x[2:4,1]+=val*s[2:4]
        x[1,2]+=z*s[1]
        x[:]=unit(x)*s[:,None]
    return t

def distal(d):
    e=end_vectors(d)
    # Longitudinal direction from two segments for the index and little fingers.
    for h in [0,5]:
        rays=[h,h+2]
        e[rays]=unit(d[tips[rays]-1]+d[tips[rays]-2])*norm(e[rays])[:,None]
        # Use native terminal proportions where the short penultimate segment is noisy.
        e[h+3]=unit(e[h+3])*norm(B[endids[h+3]]-B[m[tips[h+3]]])
        e[h+4]*=.95
    # Stabilize terminal proportions for digits with a shorter last segment.
    for i in (0,5):
        u=e[i:i+5]
        n=norm(u)
        u[:,2]+=n*np.array([.06,-.04,.05,-.02,0.])
        u[:]=unit(u)*(n*np.array([.98,1.15,1.21,1.19,1.045]))[:,None]
    # Keep the thumb length unchanged while relaxing its distal direction.
    t=e[[4,9]]
    e[[4,9]]=norm(t)[:,None]*unit(t*[1.,.5,1.12])
    e*=np.tile([1.,1.035,1.02,1.05,1.],2)[:,None]

    return curve(e,.08,-.018)

def end_vectors(d,old=False):
    dst=delta(B[m])
    v=B[endids]-B[m[tips]]
    if old:return v
    lengths=norm(d[(tips-1)])/norm(dst[tips-1])
    # Let the distal bones follow their own digit instead of the global X axis.
    return unit(d[tips-1])*norm(v)[:,None]*np.clip(lengths[:,None],.72,1.18)

def orbit_plus_design(x,ref,modes):
    e=distal(x)
    original=np.concatenate([x,e])
    options={}
    def add(key,y):
        if len(y)==51:y=np.vstack([y,e])
        options[key]=y-original
    def turn(tag,ids,axis,deg,mirror=True):
        y=original.copy()
        r=np.ones(len(ids))
        if mirror:r[1::2]*=-1.
        y[ids]=(rotation(np.eye(3)[axis]*np.radians(deg)*r[:,None])@y[ids,:,None])[...,0]
        add(tag,y)
    for key,amt in dict(armspan=.0025,arm=.002,width=.007,height=.003,back=.055,lift=.028,shoulder=.035,armline=.05,elbowheight=.14,legspan=.002,leg=.002,stance=.04,shin=.035,hip=.018,pelvis=.022,legline=.03,instep=.025).items():
        add(key,transform(x,{key:amt}))
    for key,amt in dict(upper_x=.012,upper_z=.13,collar_y=.012,collar_x=.02,elbow_x=.005,hip_x=.02,hip_y=.015,knee_z=.17).items():
        add(key,shifts(x,key,amt))
    for tag,ids,ax,amt,mir in [
      ('arm_plane',[17,18,19,20],1,.24,True),('carry',[19,20],2,.35,True),('arm_tilt',[17,18],2,.39,False),
      ('collar_pitch',[12,13],0,.6,False),('shoulder_yaw',[12,13,15,16],1,.5,False),
      ('swing',[3,4,6,7],0,.12,False),('shin_plane',[6,7],1,2.,True),('stand',[3,4],2,.2,True),
      ('toe_pitch',[9,10],0,.8,False),('toe_out',[9,10],1,1.,True),('toe_bank',[9,10],2,2.,False)]:
        turn(tag,ids,ax,amt,mir)
    for key,ids,amt in [('fore',[19,20],.5),('thigh',[3,4],.24),('toe',[9,10],.6),('belt',[0,1],.45),('clavicle',[12,13,15,16],.4)]:
        z=x.copy();z[ids]=sym(x,amt)[ids];add(key+'_even',z)
    parts={'spine':[2,5,8],'girdle':[12,13,15,16],'reach':[17,18,19,20],'legs':[0,1,3,4,6,7],'shoe':[9,10]}
    for name,ids in parts.items():
        for i,u in enumerate(modes):
            change=u[ids].copy()
            cap=.00165 if name!='shoe' else .001
            z=x.copy()
            z[ids]+=.32*change/(1+(.32*norm(change).max()/cap)**4)**.25
            add(name+str(i),z)
        for axis in range(3):
            z=x.copy()
            z[ids,axis]+=.24*np.clip(x[ids,axis]-ref[ids,axis],-.009,.009)
            add(name+'spread'+str(axis),z)
    # Rotate complete digit chains in pairs around their roots and adjust reach.
    fingers=[21,24,27,30,33]
    for idx,start in enumerate(fingers):
        name='f'+str(idx)
        root=[start,start+15]
        end=[51+idx,56+idx]
        mid=[start+1,start+16,start+2,start+17]
        chain=root+mid+end
        ray=mid+end
        for ids,scale,tag in [(chain,.013,'size'),(ray,.024,'reach')]:
            z=original.copy();z[ids]*=1+scale;add(name+tag,z)
        for ids,amt,tag in [(ray,1.8,'curl'),(chain,.9,'angle')]:
            turn(name+tag,ids,2,amt,True)
            turn(name+tag+'yaw',ids,1,amt,True)
        turn(name+'bank',chain,2,.8,False)
        turn(name+'bias',chain,1,.8,False)
        if idx==4:
            for axis in [1,2]:
                for single in [False,True]:
                    turn('f4knuckle'+str(axis)+str(single),root,axis,4.,single)
                    turn('f4end'+str(axis)+str(single),end,axis,5.,single)
            turn('f4roll',chain,0,1.8,False)
            turn('f4slope',chain,0,1.8,True)
            for ids,label in [(root,'base'),(ray,'dist')]:
                z=original.copy()
                z[ids[::2]]*=1.027;z[ids[1::2]]*=.973
                add('f4'+label,z)
    # Keep the palm shape tied to SOMA proportions as the subject's arm length changes.
    for name,idx in [('arm',[17,18,19,20]),('leg',[3,4,6,7]),('breadth',[12,13,15,16])]:
        ratio=norm(x[idx]).sum()/norm(ref[idx]).sum()
        y=original.copy()
        y[21:]*=1+.48*np.clip(ratio-1,-.065,.065)
        add('fscale'+name,y)
    for label,ids in [('hip',[0,1]),('bend',[3,4]),('calf',[6,7]),('shoe',[9,10])]:
        for axis in range(3):
            amp=1.4 if axis==1 else .20
            if label in ('shoe','hip'):amp=.8
            for mirror in [True,False]:
                turn('leg'+label+str(axis)+str(mirror),ids,axis,amp,mirror)
    for label,ids in [('pelvis',[0,1]),('lower',[3,4,6,7]),('femur',[3,4]),('shin',[6,7])]:
        for axis in range(3):
            z=x.copy();z[ids,axis]+=.36*np.clip(x[ids,axis]-ref[ids,axis],-.004,.004)
            add('leg'+label+'d'+str(axis),z)
    for axis in range(3):
        z=x.copy()
        z[3:5,axis]+=.32*(x[3:5,axis]-ref[3:5,axis]).clip(-.006,.006)
        z[6:8,axis]-=z[3:5,axis]-x[3:5,axis]
        add('legpole'+str(axis),z)
    return original,options

def orbit_plus_combine(x,opts,weights):
    y=x.copy()
    for key,t in weights.items():y+=t*opts[key]
    return y

def arc_design_design(x,ref,modes):
    q={}
    def add(tag,ids,change,counter=None,wt=1):
        y=np.zeros_like(x)
        y[ids]=change
        if counter is not None:y[counter]-=wt*change
        q[tag]=y
    def rotate(tag,ids,axis,deg,odd=False,counter=None,wt=1.):
        signs=np.ones(len(ids))
        if odd:signs[1::2]=-1
        R=rotation(np.eye(3)[axis]*np.radians(deg)*signs[:,None])
        diff=(R@x[ids,:,None])[...,0]-x[ids]
        add(tag,ids,diff,counter,wt)
    def varied(tag,ids,other=None):
        dev=x[ids]-ref[ids]
        axis=unit(x[ids])
        longitudinal=(dev*axis).sum(-1,keepdims=True)*axis
        for name,w in [('span',longitudinal),('aim',dev-longitudinal)]:
            v=.34*w/(1+(norm(w).max()/.005)**4)**.25
            add(tag+name,ids,v,other)
    def ratios(tag,a,b,other=None):
        for axis in range(3):
            amt=np.maximum(norm(x[a]).mean(),.035)*.006
            delta=.27*np.tanh((x[a,axis]-ref[a,axis])/(amt*4))*amt*4
            add(tag+'shape'+str(axis),a,delta[:,None]*np.eye(3)[axis],other)
            scale=min(.16,amt/max(abs(x[a,axis]).mean(),.004))
            add(tag+'slide'+str(axis),a,x[a,axis,None]*np.eye(3)[axis]*scale,b)
    def shape(tag,ids,other=None):
        for i,t in enumerate([*modes[:6],modes[6:10].sum(0),modes[10:].sum(0)]):
            shift=t[ids]
            cap=.0012 if tag[0]!='H' else .0006
            shift=.35*shift/(1+(.35*norm(shift).max()/cap)**4)**.25
            add(tag+'mode'+str(i),ids,shift,other)
    clav=[12,13];humerus=[15,16];elbow=[17,18];wrist=[19,20]
    hip=[0,1];knee=[3,4];ankle=[6,7];toe=[9,10]
    # The same displacement in a parent and its child acts in opposite directions in neutral.
    for tag,a,b in [('Aclav',clav,humerus),('Aarm',humerus,elbow),('Aelbow',elbow,wrist),('Lhip',hip,knee),('Lknee',knee,ankle)]:
        ratios(tag,a,b)
        varied(tag+'pivot',a,b)
        for axis in range(3):
            for odd in [True,False]:
                rotate(tag+'turn'+str(axis)+str(odd),a,axis,.0013*57.3/max(norm(x[a][:,np.arange(3)!=axis]).mean(),.025),odd,b,.88)
    for tag,ids in [('Achest',[2,5,8]),('Ashoulder',clav+humerus),('Adistal',elbow+wrist),('Lupper',hip+knee),('Llower',ankle),('Ltoe',toe)]:
        varied(tag,ids);shape(tag,ids)
    for tag,ids,axes in [('Agirdle',clav+humerus,[0,1,2]),('Apalm',wrist,[1,2]),('Lankle',ankle,[0,2]),('Lray',toe,[0,1])]:
        for axis in axes:
            for odd in [True,False]:
                rotate(tag+str(axis)+str(odd),ids,axis,.00105*57.3/norm(x[ids]).mean(),odd)
    for i in [0,1]:
        for axis in [0,1,2]:
            a=[2,5,8][i];b=a+3
            delta=(x[a,axis]-x[b,axis])*.035
            add('Aspine'+str(i)+str(axis),[a],delta*np.eye(3)[axis],[b])
    # Retune hand width and reach without independent per-frame translations.
    for i in range(5):
        root=[21+3*i,36+3*i]
        middle=[a+1 for a in root];dist=[a+2 for a in root];end=[51+i,56+i]
        tag='H'+str(i)
        ray=middle+dist+end
        for label,ids in [('base',root),('reach',ray)]:
            add(tag+label+'scale',ids,.012*x[ids])
            for axis in [1,2]:
                for odd in [True,False]:
                    rotate(tag+label+str(axis)+str(odd),ids,axis,.68 if label=='base' else 1.1,odd,middle if label=='base' else None,.65)
        for label,ids,dst in [('a',root,middle),('b',middle,dist)]:
            add(tag+label+'shift',ids,.013*x[ids],dst)
        for axis in [1,2]:
            rotate(tag+'tip'+str(axis),end,axis,2.5,True)
        if i==4:
            for odd in (False,True):
                for axis in range(3):rotate(tag+'sweep'+str(axis)+str(odd),root+ray,axis,.70,odd)
    for tag,ids in [('Hreach',elbow+wrist),('Hspan',clav+humerus),('Hlimb',knee+ankle)]:
        ratio=norm(x[ids]).sum()/norm(ref[ids]).sum()-1.
        add(tag,list(range(21,61)),x[21:]*.45*np.clip(ratio,-.06,.06))
    return x,q

def arc_design_combine(x,opts,weights):
    return x+sum(t*opts[k] for k,t in weights.items())

def native(d):
    t=d.copy()
    pos=fk(np.tile(np.eye(3),(52,1,1)),d,np.zeros(3))
    # Chest pivots differ. Use the line through the two upper-arm origins as
    # the anatomical anchor. Only the neck mount and its children can move.
    mount=pos[[16,17]].mean(0)+B[neck]-B[shoulders].mean(0)
    t[11]=mount-pos[9]
    t[14]=B[head]-B[neck]
    return t

def leg_options(c,a,d):
    ex=None
    mean,scale,resp=source(ex)
    s=(a['shapes'][0]-mean)/scale
    s=s/(1+(s/2.7)**4)**.25
    modes=resp[:,leg_ids]*s[:,None,None]
    x=d[leg_ids]
    dev=x-P["legpivot"]
    opts={}
    def add(k,ix,v,follow=0):
        y=np.zeros_like(x)
        v=v/(1+(norm(v).max()/.00125)**4)**.25
        y[ix]=v
        if follow:y[ix+2]-=v*follow
        opts[k]=y
    for i,name in enumerate(['hip','thigh','shin','foot']):
        ix=np.arange(i*2,i*2+2)
        z=x[ix]
        axis=unit(z)
        # Move the pivot against the adjacent segment to keep the neutral endpoint stationary.
        for kind,cascade in [('free',0),('pivot',1)]:
            if i==3 and cascade:continue
            tag=name+'_'+kind
            for j in [0,2] if i in [1,2] else [0,1,2]:
                for mirror in [0,1]:
                    sign=np.array([1,1-2*mirror])
                    step=.00085/max(.04,norm(z[:,np.arange(3)!=j]).mean())
                    rot=rotation(sign[:,None]*np.eye(3)[j]*step)
                    add(tag+f'_turn{j}_{mirror}',ix,(rot@z[...,None])[...,0]-z,cascade)
            add(tag+'_reach',ix,axis*.00085,cascade)
            add(tag+'_level',ix,axis*.00085*np.array([[1],[-1]]),cascade)
            spread=(dev[ix]*axis).sum(-1,keepdims=True)*axis
            add(tag+'_span',ix,spread*.14,cascade)
            add(tag+'_aim',ix,(dev[ix]-spread)*.27,cascade)
            even=(z+z[::-1]*[-1.,1.,1.])*.5
            add(tag+'_balance',ix,(even-z)*.32,cascade)
        # Change gain on measured shape responses, keeping both sides linked.
        for j,u in enumerate([*modes[:6],modes[6:10].sum(0),modes[10:].sum(0)]):
            change=u[ix]*.32
            add(name+f'_gain{j}',ix,change)
            if i<3:add(name+f'_share{j}',ix,change,1)
    for j in range(3):
        t=np.zeros_like(x);t[:,j]=(dev-modes.sum(0))[:,j]*.22
        add('regularize'+str(j),np.arange(8),t)
    # Low-gain leg and arch controls with common left/right response.
    mirror=np.array([-1.,1.,1.])
    for reg in [.035,.35]:
        m,st,w=(P["leg"+str(reg)+k] for k in ("c","sd","w"))
        u=(a['shapes'][0]-m)/st
        shape=w*(u/(1+(u/4.)**4)**.25)[:,None,None]
        l=shape.reshape(16,4,2,3)
        even=.5*(l+l[:,:,::-1]*mirror)
        odd=l-even
        for k,signal in [('curve',even.reshape(shape.shape)-modes),('split',odd.reshape(shape.shape))]:
            for band,(b,e) in enumerate([(0,2),(2,6),(6,16)]):
                v=signal[b:e].sum(0)
                for letter,ix in [('leg',np.arange(6)),('foot',np.arange(6,8))]:
                    add(f'{letter}_{reg}_{k}{band}',ix,.5*v[ix])
    pairs=dev.reshape(4,2,3)
    even=.5*(pairs+pairs[:,::-1]*mirror)
    for j,(ix,key) in enumerate([(np.arange(0,2),'base'),(np.arange(2,4),'knee'),(np.arange(4,6),'ankle'),(np.arange(6,8),'ray')]):
        # Move along the observed departure from the median, including rotations
        # of the observed proportion change rather than per-subject offsets.
        for group,val in [('proportion',even[j]),('observed',modes.sum(0)[ix])]:
            for r in range(3):
                rv=np.cross(np.eye(3)[r],val)
                if r:rv[1]*=-1
                add(f'{key}_{group}_axis{r}',ix,.16*rv)
            for r in range(3):
                t=np.eye(3)[r]*val[:,r:r+1]
                add(f'{key}_{group}_shift{r}',ix,.23*t)
        for band,v in enumerate([*modes[:6],modes[6:10].sum(0),modes[10:].sum(0)]):
            z=v[ix]
            par=(z*unit(x[ix])).sum(-1,keepdims=True)*unit(x[ix])
            add(f'{key}_transverse{band}',ix,.34*(z-par))
        add(key+'_uneven',ix,.45*(pairs[j]-even[j]))
    for j in range(2):
        # Simultaneous change to both segments for reach and knee flexion.
        side=np.array([[1.],[-1.]]) if j else np.ones((2,1))
        for k,wt in enumerate([.2,.65]):
            z=np.zeros_like(x)
            z[2:4]=unit(x[2:4])*.0008*wt*side
            z[4:6]=unit(x[4:6])*.0008*(1.-wt)*side
            z[:2]=-z[2:4]-z[4:6]
            opts[f'paired{j}_{k}']=z
    return opts

def leg_revise(c,a,d,weights):
    y=d.copy()
    opts=leg_options(c,a,d)
    delta=sum((v*opts[k] for k,v in weights.items()),np.zeros((8,3)))
    y[leg_ids]+=delta
    assert norm(delta).max()<.009 and norm(y).min()>.003 and np.isfinite(y).all()
    return y

leg_weights={'hip_free_turn0_0': 0.125, 'hip_free_turn0_1': -0.125, 'hip_free_turn1_0': -0.1875, 'hip_free_turn1_1': 0.125, 'hip_free_turn2_0': 0.375, 'hip_free_turn2_1': -0.0625, 'hip_free_reach': 0.0625, 'hip_free_level': 0.5625, 'hip_free_span': -0.1875, 'hip_free_aim': 0.0625, 'hip_free_balance': 0.1875, 'hip_pivot_turn0_0': 0.0625, 'hip_pivot_turn0_1': 0.0625, 'hip_pivot_turn2_0': 0.25, 'hip_pivot_reach': -0.25, 'hip_pivot_level': 0.625, 'hip_pivot_span': 0.0625, 'hip_pivot_aim': -0.25, 'hip_gain0': -0.0625, 'hip_share0': -0.4375, 'hip_gain1': 0.25, 'hip_share1': 0.4375, 'hip_gain2': 0.625, 'hip_share2': 0.25, 'hip_gain3': 0.1875, 'hip_share3': -0.0625, 'hip_gain4': 0.0625, 'hip_share4': 0.1875, 'hip_share5': -0.25, 'hip_gain6': -0.0625, 'hip_share6': 0.25, 'hip_gain7': -0.25, 'hip_share7': 0.0625, 'thigh_free_turn0_0': 0.125, 'thigh_free_turn0_1': 0.0625, 'thigh_free_turn2_1': 0.0625, 'thigh_free_reach': 0.375, 'thigh_free_level': -0.1875, 'thigh_free_span': 0.0625, 'thigh_free_aim': -0.125, 'thigh_free_balance': -0.0625, 'thigh_pivot_turn0_0': -0.0625, 'thigh_pivot_turn0_1': 0.125, 'thigh_pivot_turn2_1': 0.1875, 'thigh_pivot_reach': 0.5, 'thigh_pivot_level': -0.375, 'thigh_pivot_span': -0.125, 'thigh_pivot_aim': -0.625, 'thigh_pivot_balance': -0.125, 'thigh_gain0': -0.125, 'thigh_share0': 0.5, 'thigh_gain1': 0.4375, 'thigh_share1': -0.3125, 'thigh_gain2': -0.4375, 'thigh_share2': 0.0625, 'thigh_gain3': -0.25, 'thigh_share3': -0.0625, 'thigh_gain4': 0.1875, 'thigh_share4': -0.125, 'thigh_gain5': 0.0625, 'thigh_share5': -0.4375, 'thigh_gain6': 0.3125, 'thigh_share6': -0.625, 'thigh_gain7': -0.3125, 'thigh_share7': -0.1875, 'shin_free_turn0_0': 0.125, 'shin_free_turn0_1': -0.0625, 'shin_free_turn2_1': -0.1875, 'shin_free_reach': -0.125, 'shin_free_level': 0.1875, 'shin_free_span': 0.0625, 'shin_free_aim': -0.0625, 'shin_free_balance': 0.0625, 'shin_pivot_turn0_0': 0.0625, 'shin_pivot_turn0_1': 0.5, 'shin_pivot_turn2_0': -0.1875, 'shin_pivot_turn2_1': -0.1875, 'shin_pivot_reach': -0.125, 'shin_pivot_level': -0.375, 'shin_pivot_span': -0.1875, 'shin_pivot_aim': -0.125, 'shin_pivot_balance': 0.0625, 'shin_gain0': -0.25, 'shin_gain1': -0.375, 'shin_share1': -0.3125, 'shin_gain2': 0.0625, 'shin_share2': -0.1875, 'shin_gain3': 0.125, 'shin_share3': -0.3125, 'shin_gain4': 0.0625, 'shin_share4': 0.5, 'shin_share5': 0.3125, 'shin_gain6': -0.0625, 'shin_share6': -0.0625, 'shin_gain7': -0.3125, 'shin_share7': -0.375, 'foot_free_turn0_0': -0.0625, 'foot_free_turn0_1': 0.375, 'foot_free_turn1_0': 0.125, 'foot_free_turn1_1': 0.0625, 'foot_free_turn2_0': 0.0625, 'foot_free_turn2_1': 0.0625, 'foot_free_reach': -0.0625, 'foot_free_level': 0.6875, 'foot_free_span': -0.125, 'foot_free_aim': 0.0625, 'foot_free_balance': 0.125, 'foot_gain0': 0.625, 'foot_gain1': -0.1875, 'foot_gain2': -1.0, 'foot_gain3': -0.0625, 'foot_gain5': -0.125, 'foot_gain6': 0.0625, 'foot_gain7': -0.25, 'regularize0': -0.25, 'regularize1': 0.0625, 'regularize2': -0.5, 'leg_0.035_curve0': 0.5625, 'foot_0.035_curve0': 0.3125, 'leg_0.035_curve1': -0.3125, 'foot_0.035_curve1': 0.0625, 'leg_0.035_curve2': -0.25, 'foot_0.035_curve2': 0.0625, 'leg_0.035_split0': -0.1875, 'foot_0.035_split0': -0.5, 'leg_0.035_split1': 0.25, 'leg_0.035_split2': 0.4375, 'foot_0.035_split2': -0.1875, 'leg_0.35_curve0': -0.125, 'foot_0.35_curve0': -0.1875, 'leg_0.35_curve1': 0.125, 'foot_0.35_curve1': 0.125, 'leg_0.35_curve2': -0.0625, 'foot_0.35_curve2': -0.1875, 'leg_0.35_split0': 0.375, 'foot_0.35_split0': -0.1875, 'leg_0.35_split1': -0.1875, 'foot_0.35_split1': 0.1875, 'leg_0.35_split2': -0.3125, 'foot_0.35_split2': -0.125, 'base_proportion_axis0': -0.1875, 'base_proportion_axis1': 0.375, 'base_proportion_shift0': 0.4375, 'base_proportion_shift1': -0.5, 'base_proportion_shift2': -0.0625, 'base_observed_axis0': 0.125, 'base_observed_axis1': 0.625, 'base_observed_axis2': -0.125, 'base_observed_shift0': 0.5, 'base_observed_shift1': -0.1875, 'base_observed_shift2': 0.3125, 'base_transverse0': 0.625, 'base_transverse1': -0.125, 'base_transverse2': -0.125, 'base_transverse3': 0.1875, 'base_transverse4': 0.0625, 'base_transverse5': 0.0625, 'base_transverse6': -0.4375, 'base_transverse7': -0.0625, 'base_uneven': -0.1875, 'knee_proportion_axis0': -0.0625, 'knee_proportion_axis1': -0.0625, 'knee_proportion_axis2': 0.4375, 'knee_proportion_shift0': 0.1875, 'knee_proportion_shift1': -0.6875, 'knee_proportion_shift2': 0.0625, 'knee_observed_axis1': 0.0625, 'knee_observed_axis2': -0.1875, 'knee_observed_shift0': 0.1875, 'knee_observed_shift1': -0.0625, 'knee_observed_shift2': 0.625, 'knee_transverse0': 0.125, 'knee_transverse1': -0.25, 'knee_transverse2': -0.5, 'knee_transverse3': -0.0625, 'knee_transverse4': 0.4375, 'knee_transverse5': 0.4375, 'knee_transverse6': 0.125, 'knee_transverse7': 0.4375, 'knee_uneven': -0.3125, 'ankle_proportion_axis0': -0.0625, 'ankle_proportion_axis1': -0.0625, 'ankle_proportion_axis2': -0.1875, 'ankle_proportion_shift0': -0.375, 'ankle_proportion_shift1': 0.3125, 'ankle_proportion_shift2': 0.125, 'ankle_observed_axis0': 0.4375, 'ankle_observed_axis1': 0.25, 'ankle_observed_axis2': -0.125, 'ankle_observed_shift2': 0.0625, 'ankle_transverse0': 0.1875, 'ankle_transverse1': -0.5625, 'ankle_transverse2': 0.375, 'ankle_transverse3': 0.1875, 'ankle_transverse4': 0.125, 'ankle_transverse5': 0.0625, 'ankle_transverse6': -0.0625, 'ankle_transverse7': 0.0625, 'ankle_uneven': -0.0625, 'ray_proportion_axis0': -0.1875, 'ray_proportion_axis1': -0.125, 'ray_proportion_shift0': -0.125, 'ray_proportion_shift1': -0.0625, 'ray_proportion_shift2': 0.125, 'ray_observed_axis0': -0.3125, 'ray_observed_axis1': -0.125, 'ray_observed_shift0': -0.3125, 'ray_observed_shift1': -0.0625, 'ray_observed_shift2': -0.0625, 'ray_transverse1': -0.0625, 'ray_transverse2': 0.0625, 'ray_transverse4': -0.0625, 'ray_transverse5': -0.0625, 'ray_transverse6': -0.0625, 'ray_uneven': -0.25, 'paired0_0': -0.125, 'paired0_1': 0.0625, 'paired1_0': -0.125, 'paired1_1': -0.3125}

def arm_options(c,a,d):
    ex=None
    mean,scale,resp=source(ex)
    s=(a['shapes'][0]-mean)/scale
    s=s/(1+(s/2.7)**4)**.25
    modes=resp[:,arm_ids]*s[:,None,None]
    x=d[arm_ids]
    dev=x-P["armpivot"]
    opts={}
    def add(k,ix,v,follow=0):
        y=np.zeros_like(x)
        v=v/(1+(norm(v).max()/.00125)**4)**.25
        y[ix]=v
        if follow:y[ix+2]-=v*follow
        opts[k]=y
    for i,name in enumerate(['clavicle','shoulder','upper','forearm']):
        ix=np.arange(i*2,i*2+2)
        z=x[ix]
        axis=unit(z)
        # Move the pivot against the adjacent segment to keep the neutral endpoint stationary.
        for kind,cascade in [('free',0),('pivot',1)]:
            if i==3 and cascade:continue
            tag=name+'_'+kind
            for j in [1,2] if i in [2,3] else [0,1,2]:
                for mirror in [0,1]:
                    sign=np.array([1,1-2*mirror])
                    step=.00085/max(.04,norm(z[:,np.arange(3)!=j]).mean())
                    rot=rotation(sign[:,None]*np.eye(3)[j]*step)
                    add(tag+f'_turn{j}_{mirror}',ix,(rot@z[...,None])[...,0]-z,cascade)
            add(tag+'_reach',ix,axis*.00085,cascade)
            add(tag+'_level',ix,axis*.00085*np.array([[1],[-1]]),cascade)
            spread=(dev[ix]*axis).sum(-1,keepdims=True)*axis
            add(tag+'_span',ix,spread*.14,cascade)
            add(tag+'_aim',ix,(dev[ix]-spread)*.27,cascade)
            even=(z+z[::-1]*[-1.,1.,1.])*.5
            add(tag+'_balance',ix,(even-z)*.32,cascade)
        # Change gain on measured shape responses, keeping both sides linked.
        for j,u in enumerate([*modes[:6],modes[6:10].sum(0),modes[10:].sum(0)]):
            change=u[ix]*.32
            add(name+f'_gain{j}',ix,change)
            if i<3:add(name+f'_share{j}',ix,change,1)
    for j in range(3):
        t=np.zeros_like(x);t[:,j]=(dev-modes.sum(0))[:,j]*.22
        add('regularize'+str(j),np.arange(8),t)
    # Low-gain arm and shoulder controls with common left/right response.
    mirror=np.array([-1.,1.,1.])
    for reg in [.035,.35]:
        m,st,w=(P["arm"+str(reg)+k] for k in ("c","sd","w"))
        u=(a['shapes'][0]-m)/st
        shape=w*(u/(1+(u/4.)**4)**.25)[:,None,None]
        l=shape.reshape(16,4,2,3)
        even=.5*(l+l[:,:,::-1]*mirror)
        odd=l-even
        for k,signal in [('curve',even.reshape(shape.shape)-modes),('split',odd.reshape(shape.shape))]:
            for band,(b,e) in enumerate([(0,2),(2,6),(6,16)]):
                v=signal[b:e].sum(0)
                for letter,ix in [('girdle',np.arange(4)),('reach',np.arange(4,8))]:
                    add(f'{letter}_{reg}_{k}{band}',ix,.5*v[ix])
    pairs=dev.reshape(4,2,3)
    even=.5*(pairs+pairs[:,::-1]*mirror)
    for j,(ix,key) in enumerate([(np.arange(0,2),'base'),(np.arange(2,4),'humerus'),(np.arange(4,6),'elbow'),(np.arange(6,8),'wrist')]):
        # Move along the observed departure from the median, including rotations
        # of the observed proportion change rather than per-subject offsets.
        for group,val in [('proportion',even[j]),('observed',modes.sum(0)[ix])]:
            for r in range(3):
                rv=np.cross(np.eye(3)[r],val)
                if r:rv[1]*=-1
                add(f'{key}_{group}_axis{r}',ix,.16*rv)
            for r in range(3):
                t=np.eye(3)[r]*val[:,r:r+1]
                add(f'{key}_{group}_shift{r}',ix,.23*t)
        for band,v in enumerate([*modes[:6],modes[6:10].sum(0),modes[10:].sum(0)]):
            z=v[ix]
            par=(z*unit(x[ix])).sum(-1,keepdims=True)*unit(x[ix])
            add(f'{key}_transverse{band}',ix,.34*(z-par))
        add(key+'_uneven',ix,.45*(pairs[j]-even[j]))
    for j in range(2):
        # Simultaneous change to both segments for reach and elbow flexion.
        side=np.array([[1.],[-1.]]) if j else np.ones((2,1))
        for k,wt in enumerate([.2,.65]):
            z=np.zeros_like(x)
            z[4:6]=unit(x[4:6])*.0008*wt*side
            z[6:8]=unit(x[6:8])*.0008*(1.-wt)*side
            z[2:4]=-z[4:6]-z[6:8]
            opts[f'paired{j}_{k}']=z
    return opts

def arm_revise(c,a,d,weights):
    y=d.copy()
    opts=arm_options(c,a,d)
    delta=sum((v*opts[k] for k,v in weights.items()),np.zeros((8,3)))
    y[arm_ids]+=delta
    # Cache the original native neck attachment, independent of new arm width.
    y[11]=native(d)[11]
    assert norm(delta).max()<.009 and norm(y).min()>.003 and np.isfinite(y).all()
    return y

arm_weights={'clavicle_free_turn0_1': 0.0625, 'clavicle_free_turn1_0': 0.125, 'clavicle_free_turn2_0': 0.125, 'clavicle_free_turn2_1': -0.0625, 'clavicle_free_reach': -0.3125, 'clavicle_free_level': 0.0625, 'clavicle_free_span': -0.0625, 'clavicle_free_aim': -0.0625, 'clavicle_free_balance': 0.0625, 'clavicle_pivot_turn0_0': 0.0625, 'clavicle_pivot_turn0_1': 0.125, 'clavicle_pivot_turn1_0': -0.125, 'clavicle_pivot_turn1_1': 0.0625, 'clavicle_pivot_turn2_0': -0.0625, 'clavicle_pivot_turn2_1': 0.3125, 'clavicle_pivot_reach': -0.3125, 'clavicle_pivot_level': 0.25, 'clavicle_pivot_span': -0.3125, 'clavicle_pivot_aim': 0.1875, 'clavicle_pivot_balance': -0.1875, 'clavicle_share0': 0.375, 'clavicle_gain1': -0.1875, 'clavicle_share1': -0.5, 'clavicle_gain2': -0.4375, 'clavicle_gain3': 0.375, 'clavicle_share3': 0.3125, 'clavicle_gain4': 0.1875, 'clavicle_share4': 0.25, 'clavicle_gain5': 0.625, 'clavicle_share5': 0.4375, 'clavicle_share6': -0.3125, 'clavicle_gain7': -0.1875, 'clavicle_share7': -0.125, 'shoulder_free_turn0_0': -0.125, 'shoulder_free_turn0_1': 0.0625, 'shoulder_free_turn2_0': 0.125, 'shoulder_free_turn2_1': -0.25, 'shoulder_free_reach': 0.125, 'shoulder_free_level': -0.25, 'shoulder_free_span': -0.4375, 'shoulder_free_aim': -0.25, 'shoulder_free_balance': -0.0625, 'shoulder_pivot_turn0_0': -0.0625, 'shoulder_pivot_turn0_1': -0.1875, 'shoulder_pivot_turn2_0': -0.1875, 'shoulder_pivot_reach': 0.125, 'shoulder_pivot_level': -0.625, 'shoulder_pivot_span': 0.3125, 'shoulder_pivot_aim': -0.75, 'shoulder_pivot_balance': -0.3125, 'shoulder_gain0': -0.0625, 'shoulder_share0': -0.375, 'shoulder_gain1': 0.125, 'shoulder_share1': 0.75, 'shoulder_gain2': -1.0, 'shoulder_share2': 0.25, 'shoulder_gain3': -0.375, 'shoulder_share3': -0.3125, 'shoulder_gain4': 0.0625, 'shoulder_share4': 0.375, 'shoulder_gain5': -0.4375, 'shoulder_share5': -0.3125, 'shoulder_gain6': -0.0625, 'shoulder_share6': -0.1875, 'shoulder_gain7': 0.375, 'shoulder_share7': -0.5625, 'upper_free_turn1_0': -0.0625, 'upper_free_turn2_0': 0.5, 'upper_free_turn2_1': -0.1875, 'upper_free_reach': 0.125, 'upper_free_level': 0.3125, 'upper_free_span': 0.125, 'upper_free_aim': -0.25, 'upper_free_balance': -0.125, 'upper_pivot_turn1_0': 0.1875, 'upper_pivot_turn1_1': -0.625, 'upper_pivot_turn2_0': 0.125, 'upper_pivot_reach': -0.3125, 'upper_pivot_level': 0.375, 'upper_pivot_span': -0.5, 'upper_pivot_aim': 0.0625, 'upper_pivot_balance': -0.4375, 'upper_gain0': 0.3125, 'upper_share0': 0.375, 'upper_gain1': 0.0625, 'upper_share1': -0.375, 'upper_gain2': -0.8125, 'upper_share2': 0.5625, 'upper_gain3': -0.0625, 'upper_share3': -0.125, 'upper_gain4': -0.125, 'upper_share4': -0.1875, 'upper_gain5': 0.125, 'upper_share5': 1.0, 'upper_gain6': 0.25, 'upper_share6': 0.125, 'upper_gain7': -0.3125, 'upper_share7': 0.5625, 'forearm_free_turn1_0': -0.25, 'forearm_free_turn1_1': 0.625, 'forearm_free_turn2_0': 0.4375, 'forearm_free_turn2_1': -0.25, 'forearm_free_reach': 0.3125, 'forearm_free_level': -0.0625, 'forearm_free_span': -0.375, 'forearm_free_aim': -0.0625, 'forearm_free_balance': -0.125, 'forearm_gain0': -0.125, 'forearm_gain1': 0.0625, 'forearm_gain2': -0.3125, 'forearm_gain3': -0.1875, 'forearm_gain4': -0.1875, 'forearm_gain5': -0.3125, 'forearm_gain6': 0.875, 'forearm_gain7': 0.4375, 'regularize0': 0.125, 'regularize1': -0.125, 'regularize2': -0.3125, 'girdle_0.035_curve0': 0.1875, 'reach_0.035_curve0': 0.375, 'girdle_0.035_curve1': -0.0625, 'reach_0.035_curve1': 0.375, 'girdle_0.035_curve2': -0.125, 'reach_0.035_curve2': -0.3125, 'girdle_0.035_split0': 0.3125, 'reach_0.035_split0': 0.375, 'girdle_0.035_split1': -0.5625, 'reach_0.035_split1': -0.125, 'girdle_0.035_split2': 0.25, 'reach_0.035_split2': -0.0625, 'girdle_0.35_curve0': -0.1875, 'reach_0.35_curve0': -0.5625, 'reach_0.35_curve1': 0.125, 'girdle_0.35_curve2': -0.4375, 'reach_0.35_curve2': -0.0625, 'girdle_0.35_split0': -0.0625, 'reach_0.35_split0': -0.1875, 'girdle_0.35_split1': 0.3125, 'reach_0.35_split1': 0.1875, 'girdle_0.35_split2': -0.1875, 'reach_0.35_split2': 0.0625, 'base_proportion_axis0': -0.25, 'base_proportion_axis1': 0.125, 'base_proportion_axis2': -0.3125, 'base_proportion_shift0': 0.1875, 'base_proportion_shift1': -0.25, 'base_proportion_shift2': 0.125, 'base_observed_axis0': 0.0625, 'base_observed_axis1': 0.125, 'base_observed_axis2': 0.25, 'base_observed_shift0': -0.0625, 'base_observed_shift1': 0.125, 'base_observed_shift2': 0.6875, 'base_transverse0': 0.0625, 'base_transverse1': 0.375, 'base_transverse2': -0.125, 'base_transverse3': 0.3125, 'base_transverse4': 0.3125, 'base_transverse5': 0.3125, 'base_transverse6': -0.375, 'base_transverse7': -0.0625, 'base_uneven': -0.1875, 'humerus_proportion_axis0': -0.125, 'humerus_proportion_shift0': -0.1875, 'humerus_proportion_shift1': -0.1875, 'humerus_proportion_shift2': -0.375, 'humerus_observed_axis0': -0.0625, 'humerus_observed_axis1': -0.1875, 'humerus_observed_axis2': 0.0625, 'humerus_observed_shift0': 0.125, 'humerus_observed_shift1': 0.0625, 'humerus_observed_shift2': -0.5625, 'humerus_transverse0': -0.3125, 'humerus_transverse1': -0.125, 'humerus_transverse2': -0.375, 'humerus_transverse3': 0.25, 'humerus_transverse4': -0.1875, 'humerus_transverse5': -0.375, 'humerus_transverse6': 0.5625, 'humerus_transverse7': -0.3125, 'humerus_uneven': -0.0625, 'elbow_proportion_axis0': -0.25, 'elbow_proportion_axis1': 0.375, 'elbow_proportion_shift0': -0.1875, 'elbow_proportion_shift1': -0.125, 'elbow_proportion_shift2': -0.0625, 'elbow_observed_axis0': -0.0625, 'elbow_observed_axis1': 0.75, 'elbow_observed_axis2': 0.8125, 'elbow_observed_shift0': -0.5, 'elbow_observed_shift2': 0.25, 'elbow_transverse0': -0.5625, 'elbow_transverse1': 0.25, 'elbow_transverse2': 0.5, 'elbow_transverse3': 0.1875, 'elbow_transverse4': -0.125, 'elbow_transverse6': -0.5, 'elbow_transverse7': 0.3125, 'elbow_uneven': 0.0625, 'wrist_proportion_axis0': 0.125, 'wrist_proportion_axis1': 0.0625, 'wrist_proportion_axis2': -0.0625, 'wrist_proportion_shift1': 0.0625, 'wrist_proportion_shift2': -0.0625, 'wrist_observed_axis0': 0.375, 'wrist_observed_axis1': 0.375, 'wrist_observed_axis2': -0.1875, 'wrist_observed_shift0': -0.125, 'wrist_observed_shift1': -0.0625, 'wrist_observed_shift2': -0.3125, 'wrist_transverse0': -0.0625, 'wrist_transverse2': 0.1875, 'wrist_transverse3': -0.125, 'wrist_transverse5': -0.1875, 'wrist_transverse6': 0.0625, 'wrist_transverse7': -0.25, 'wrist_uneven': -0.1875, 'paired0_1': -0.0625, 'paired1_0': 0.25, 'paired1_1': 0.4375}

arc_weights={'Aclavpivotaim': -0.325, 'Aclavturn1False': -1.0, 'Aarmslide0': 1.0, 'Aarmpivotspan': -0.325, 'Aarmpivotaim': -0.9750000000000001, 'Aarmturn1False': -0.5, 'Aarmturn2False': 1.0, 'Aelbowshape0': 0.65, 'Aelbowshape2': -0.65, 'Aelbowpivotaim': -0.325, 'Aelbowturn0True': 0.5, 'Aelbowturn0False': -1.0, 'Achestmode1': -0.65, 'Achestmode5': 0.325, 'Ashouldermode2': -0.9750000000000001, 'Ashouldermode4': 0.9750000000000001, 'Ashouldermode6': 0.65, 'Ashouldermode7': -0.325, 'Adistalmode3': 0.325, 'Apalm2False': 1.0, 'Aspine01': -1.0, 'Aspine11': 1.0, 'Aspine12': 0.5, 'Lhipshape2': 0.52, 'Lhippivotaim': 0.52, 'Lhipturn1False': 0.5, 'Lkneepivotaim': -0.26, 'Lkneeturn2False': -1.0, 'Luppermode1': 0.26, 'Luppermode2': 0.26, 'Luppermode4': 0.26, 'Luppermode5': 0.26, 'Luppermode7': -0.26, 'Llowermode1': -0.52, 'Llowermode3': -0.52, 'Ltoeaim': -0.26, 'Ltoemode0': 0.26, 'Ltoemode1': -0.26, 'Ltoemode2': -0.78, 'Ltoemode3': 0.26, 'Ltoemode5': -0.52, 'Ltoemode6': 0.52, 'Ltoemode7': 0.26, 'Lankle0True': -0.5, 'Lray0True': 0.5, 'H0base1False': 1.5, 'H0reachscale': 1.0, 'H0reach1True': -0.5, 'H0reach1False': -1.0, 'H0ashift': -0.5, 'H0bshift': 1.0, 'H0tip1': 0.5, 'H1base1True': -0.5, 'H1base1False': 1.0, 'H1base2False': -1.0, 'H1reachscale': 1.0, 'H1reach1False': -1.0, 'H1ashift': 0.5, 'H1bshift': -1.0, 'H2reach2False': 0.5, 'H2bshift': -0.5, 'H2tip2': 0.5, 'H3base1True': -1.0, 'H3base2True': 0.5, 'H3base2False': -1.0, 'H3reachscale': 0.5, 'H3bshift': -1.0, 'H3tip1': 0.5}

orbit_weights={'elbowheight': 1.0, 'upper_x': 1.5, 'upper_z': -0.5, 'collar_y': -0.5, 'fore_even': -1.5, 'clavicle_even': -1.5, 'spine4': 0.5, 'spine5': 0.5, 'girdle1': 0.5, 'girdle4': -0.5, 'girdlespread2': 0.5, 'reach1': -0.5, 'reach2': -1.5, 'reach3': -1.5, 'reach4': 1.0, 'reachspread1': -1.0, 'reachspread2': -1.0, 'f0reach': -0.5, 'f0bias': 0.5, 'f1size': -0.5, 'f1angle': 0.5, 'f1bias': 0.5, 'f3reach': 0.5, 'f3curlyaw': 0.5, 'f3angle': 0.5, 'f4size': 0.5, 'f4bank': 1.0, 'f4knuckle1False': 1.0, 'f4end1False': 0.5, 'f4base': 0.5, 'fscaleleg': -1.0, 'fscalebreadth': 0.5, 'legspan': 0.5, 'legs2': -0.5, 'legs5': 0.5, 'shoe0': 0.5, 'shoe2': -0.5, 'leghip1False': 1.0, 'legbend0True': -0.5, 'legbend1False': -1.0, 'legcalf0True': 0.5, 'legshoe0True': 1.0, 'legshoe2True': -1.0, 'leglowerd0': -1.0, 'legfemurd2': 0.5, 'legshind1': -0.5, 'legshind2': -1.0, 'legpole1': 0.5, 'legpole2': -1.0}

def assemble(c,a):
    _,t=refine_clip(c,a)
    t=transform(t,dict(arch=.09))
    x=revision(c,a,t)
    ids=[0,1,3,4,6,7,9,10]
    u=parts(c,a)[0]
    weight=(1+(norm(u[ids]*.245).max()/.0022)**4)**(-.25)
    x[ids]=pelvis(t,weight*u)[ids]
    x=legs(x,.33,.15,.75,.08)
    x=axis_adjust(x,[9,10],1,-.75)
    x=arms(x,upper=.007,elbow=-.0015,span=-.001,lift=0.,collar=.013,fore=-.43,amount=.56)
    x=joint_rotation(x,[34,49],2,-2.5)

    s=a['shapes'][0]
    def response(lo,hi):
        u=s[lo:hi]-P["avg"][lo:hi]
        proj=lambda k:np.einsum('i,ijk->jk',u,P[k+str(lo)])
        return sym(.68*proj('u')+.32*proj('v'),1.)
    modes=[response(i,i+1) for i in range(4)]+[response(4,8),response(8,16)]
    d,opts=orbit_plus_design(x,P["anchor"],modes)
    y=orbit_plus_combine(d,opts,orbit_weights)
    y[:51]=couple(y[:51],.51,.60,0.,False)
    mean,sd,basis=source(None)
    s=(s-mean)/sd
    s/=(1+(s/2.6)**4)**.25
    bind,options=arc_design_design(y,P["central"],basis*s[:,None,None])
    out=arc_design_combine(bind,options,arc_weights)
    out[:51]=leg_revise(None,a,out[:51],leg_weights)
    out[:51]=arm_revise(None,a,out[:51],arm_weights)
    return out
