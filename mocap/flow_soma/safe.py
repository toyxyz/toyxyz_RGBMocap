from .skeleton import asset, norm, np, unit
import json
legs=np.array([0,1,3,4,6,7,9,10])
arms=np.array([12,13,15,16,17,18,19,20,2,5,8])
hands=np.array([[21+3*j,22+3*j,23+3*j,51+j] for j in range(5)]+[[36+3*j,37+3*j,38+3*j,56+j] for j in range(5)])
mirror=np.array([-1.,1.,1.])

with np.load(asset("common.npz"),allow_pickle=False) as data:
    origin,center,sd,proj,modes,palm=[data[k] for k in ("origin","center","sd","proj","modes","palm")]
def population():return origin,center,sd,None,proj,modes
def latent(a):
    origin,c,s,_,proj,modes=population()
    t=(a['shapes'][0]-c)/s@proj
    t=t/(1+(t/60.)**8)**.125
    return origin,t,modes
def limb(a,d,arms,leg=False):
    mean,t,field=latent(a)
    base=mean[arms]+np.einsum('k,kij->ij',t,field[:,arms])
    ops={}
    def add(k,i,step):
        q=np.zeros_like(base)
        q[2*i:2*i+2]=step
        ops[k]=q
    for i,key in enumerate(['pelvis','thigh','tibia','foot'] if leg else ['collar','socket','upper','fore']):
        pair=slice(2*i,2*i+2)
        u=mean[arms[pair]]*1000
        forward=unit(u)
        front=unit(np.cross(forward,[1.,0,0] if leg else [0,1.,0]))*np.array([[1],[-1]])
        if leg:front=front*np.array([[1.],[-1.]])
        up=unit(np.cross(front,forward))*np.array([[1],[-1]])
        for label,b in [('length',forward),('lift',up),('turn',front)]:
            for mode,sign in [('equal',np.ones((2,1))),('paired',np.array([[1.],[-1.]]))]:
                add(key+'_'+label+'_'+mode,i,sign*b*.9)
        # Common bilateral controls in a bone-oriented basis. Only the length,
        # elevation and sweep of a pair vary, never per-subject settings.
        for j,val in enumerate(t):
            mag=val*(1.12 if j<5 else .52)
            for label,b in [('reach',forward),('pitch',up),('sweep',front)]:
                add(f'{key}_{label}_{j}',i,mag*b)
            # Allow small differences in the paired limb lengths and joint planes.
            if j<8:
                add(f'{key}_offset_{j}',i,val*forward*np.array([[.16],[-.16]]))
                add(f'{key}_tilt_{j}',i,val*up*np.array([[.12],[-.12]]))
            if j<16:
                asym=field[j,arms[pair]]*1e3
                add(f'{key}_balance_{j}',i,val*(asym-asym[::-1]*mirror)*.85)
        add(key+'_retain',i,(d[arms[pair]]-base[pair])*500.)
    if leg:return base,ops
    # Share the torso contribution across both arms. Preserve the native neck.
    for r in [0,1,2]:
        for label,pat in [('stretch',[.43,.42,.15]),('curve',[.6,-.5,-.1]),('lift',[0.,.5,-.5])]:
            for j,val in enumerate([1.,*t]):
                if r==0 and j>8:continue
                q=np.zeros_like(base)
                q[8:,r]=np.array(pat)*val*(1.5 if j<6 else .62)
                ops[f'back_{label}{r}_{j}']=q
    return base,ops
def make_arm(a,d):return limb(a,d,arms)
def make_leg(a,d):return limb(a,d,legs,True)
def make_hand(a,d):
    mean,t,field=latent(a)
    neutral=mean[hands]
    base=neutral+np.einsum('k,kfij->fij',t,field[:,hands])
    ops={}
    def add(key,which,disp):
        q=np.zeros_like(base)
        q[which]=disp
        ops[key]=q
    sign=np.array([1.,-1.])[:,None]
    for j in range(5):
        pair=[j,j+5]
        fwd=unit(neutral[pair])
        side=unit(np.cross(fwd,[0,1.,0]))*sign[:,:,None]
        vertical=unit(np.cross(side,fwd))*sign[:,:,None]
        for label,axis in [('span',fwd),('arc',vertical),('spread',side)]:
            for k in range(4):
                v=np.zeros_like(fwd)
                v[:,k]=axis[:,k]*(.82 if k==0 else .52)
                add(f'{j}_{k}_{label}',pair,v)
                add(f'{j}_{k}_{label}_skew',pair,v*sign[:,:,None]*.80)
        for i,val in enumerate(t):
            # Finger size response is shared across homologous fingers.
            add(f'{j}_span{i}',pair,val*neutral[pair]*7.)
            for name,axis in [('spread',side),('pitch',vertical)]:
                add(f'{j}_{name}{i}',pair,val*axis*norm(neutral[pair])[...,None]*4.8)
            add(f'{j}_curl{i}',pair,val*vertical*np.array([.11,-.1,-.07,-.04])[None,:,None])
            add(f'{j}_length{i}',pair,val*fwd*np.array([.27,-.14,-.1,-.06])[None,:,None])
            add(f'{j}_fan{i}',pair,val*side*np.array([.23,-.10,-.08,-.06])[None,:,None])
            for label,axis in [('size',fwd),('arc',vertical),('spread',side)]:
                # Share the correction across the finger, preserving distal taper.
                add(f'{j}_pad_{label}{i}',pair,val*axis*np.array([.06,.10,-.08,-.18])[None,:,None])
        add(f'{j}_retain',pair,(d[hands[pair]]-base[pair])*500.)
    for i,val in enumerate(t):
        for name,axis in [('length',unit(neutral)),('up',np.array([0.,1.,0.])),('width',np.array([0.,0.,1.]))]:
            step=val*axis*norm(neutral)[...,None]*5.
            add('palm_'+name+str(i),slice(None),step)
            add('knuckle_'+name+str(i),slice(None),step*np.array([0.,1.75,1.75,1.75])[None,:,None])
    return base,ops
def revised(d,a,settings):
    y=d.copy()
    for key,func,ix in [('arm',make_arm,arms),('leg',make_leg,legs),('hand',make_hand,hands)]:
        x,options=func(a,d)
        y[ix]=x+sum(options[k]*v for k,v in settings[key].items())*.001
    assert norm(y).min()>.003 and np.isfinite(y).all()
    assert norm(y[legs]-d[legs]).max()<.035 and norm(y[arms]-d[arms]).max()<.035 and norm(y[hands]-d[hands]).max()<.012
    return y

settings=json.loads(asset("stride11.json").read_text(encoding="utf-8"))
