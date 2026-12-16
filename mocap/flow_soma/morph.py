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
    t=t/(1+(t/110.)**8)**.125
    return origin,t,modes
def common_limb(a,d,arms,leg=False):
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
            if j<15 or i>=2:
                add(f'{key}_splay_{j}',i,val*front*np.array([[.17],[-.17]]))
                add(f'{key}_offset_{j}',i,val*forward*np.array([[.16],[-.16]]))
                add(f'{key}_tilt_{j}',i,val*up*np.array([[.12],[-.12]]))
            else:
                # Retain upstream coupling for weak modes. Only change spread
                # and axial reach on the first two segments of these pairs.
                add(f'{key}_splay_{j}',i,val*front*np.array([[.17],[-.17]]))
                add(f'{key}_offset_{j}',i,val*forward*np.array([[.16],[-.16]]))
            if j<13:
                asym=field[j,arms[pair]]*1e3
                add(f'{key}_balance_{j}',i,val*(asym-asym[::-1]*mirror)*.85)
        add(key+'_retain',i,(d[arms[pair]]-base[pair])*500.)
    # High components: couple the paired socket and proximal bone.
    # This one degree of freedom shifts the pivot without stretching the chain.
    for j in range(15,16):
        u=unit(mean[arms[:2]])
        axis=np.array([1.,0.,0.] if leg else [0.,1.,0.])
        tilt=unit(axis-(u@axis)[:,None]*u)
        q=np.zeros_like(base)
        step=tilt*t[j]*.20
        if not leg:step*=np.array([[1.],[-1.]])
        q[:2]=step
        q[2:4]=-step
        ops[f'pivot_link_{j}']=q
    if leg:return base,ops
    # Share the torso contribution across both arms. Preserve the native neck.
    for r in [0,1,2]:
        for label,pat in [('stretch',[.43,.42,.15]),('curve',[.6,-.5,-.1]),('lift',[0.,.5,-.5])]:
            for j,val in enumerate([1.,*t]):
                if r==0 and j>15 and label=="lift":continue
                q=np.zeros_like(base)
                q[8:,r]=np.array(pat)*val*(1.5 if j<6 else .62)
                ops[f'back_{label}{r}_{j}']=q
    return base,ops
def common_hand(a,d):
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
                # Shift the middle knuckle while keeping total digit reach.
                add(f'{j}_knuckle_{label}{i}',pair,val*axis*np.array([0.,.15,-.15,0.])[None,:,None])
                if i<16:
                    add(f'{j}_side_{label}{i}',pair,sign[:,:,None]*val*axis*np.array([.11,.04,.02,.01])[None,:,None])
                if i<14:
                    add(f'{j}_distal_{label}{i}',pair,sign[:,:,None]*val*axis*np.array([0.,.11,-.12,.01])[None,:,None])
                if i<16:
                    add(f'{j}_arc_pair{label}{i}',pair,sign[:,:,None]*val*axis*np.array([.02,.09,.02,-.13])[None,:,None])
                if i<16:
                    # The pair may bend differently at the proximal knuckle.
                    add(f'{j}_fold_{label}{i}',pair,sign[:,:,None]*val*axis*np.array([.15,-.13,-.02,0.])[None,:,None])
        add(f'{j}_retain',pair,(d[hands[pair]]-base[pair])*500.)
    return base,ops
def limb(a,d,ids,leg=False):
    y,ops=common_limb(a,d,ids,leg)
    mean,t,_=latent(a)
    # Small independent correction of the shared upstream slope. Stronger
    # regularization than the pivot, which remains free to counter-rotate.
    f=unit(mean[ids[:4]])
    axis=np.array([1.,0.,0.] if leg else [0.,1.,0.])
    slope=unit(axis-(f@axis)[:,None]*f)
    if not leg:slope*=np.array([[1],[-1],[1],[-1]])
    z=np.zeros_like(y)
    z[:4]=slope*t[-1]*.025
    ops['paired_slope']=z
    if not leg:
        z=np.zeros_like(y)
        z[8:,0]=np.array([.0,.05,-.05])*t[-1]
        ops['upper_curve']=z
    return y,ops
def make_arm(a,d):return limb(a,d,arms)
def make_leg(a,d):return limb(a,d,legs,True)
def make_hand(a,d):
    y,ops=common_hand(a,d)
    mean,t,_=latent(a)
    for j in range(5):
        pair=[j,j+5]
        sign=np.array([1.,-1.])[:,None,None]
        fwd=unit(mean[hands[pair]])
        side=unit(np.cross(fwd,[0,1.,0]))*sign
        vert=unit(np.cross(side,fwd))*sign
        for i in [14,15]:
            for label,axis in [('span',fwd),('lift',vert),('spread',side)]:
                z=np.zeros_like(y)
                z[pair]=sign*t[i]*axis*np.array([0.,.033,-.033,0.])[None,:,None]
                ops[f'{j}_close_{label}{i}']=z
    return y,ops
def revised(d,a,settings):
    y=d.copy()
    for key,func,ix in [('arm',make_arm,arms),('leg',make_leg,legs),('hand',make_hand,hands)]:
        x,options=func(a,d)
        y[ix]=x+sum(options[k]*v for k,v in settings[key].items())*.001
    # Fall back smoothly to the conservative digit controls outside the
    # population's coverage, before an extrapolated joint collapses.
    # Extrapolate only while every phalanx has plausible native proportions.
    # Test paired fingers independently. A long metacarpal may move farther
    # than a short phalanx. Guard displacement, length and angular deviation.
    seg=y[hands];old=d[hands]
    span=norm(old)
    budget=np.minimum(.0115,.0055+.061*span)
    # Endpoint location also carries the offset from the tip bone to the pad.
    # It is not an articulating joint. Keep length and angle safeguards.
    budget[:,3]=np.minimum(.0115,budget[:,3]+.0015)
    angle=np.degrees(np.arccos(np.clip((unit(seg)*unit(old)).sum(-1),-1.,1.)))
    safety=np.minimum.reduce([(budget-norm(seg-old))/.0015,
         (norm(seg)-.010)/.005,(.41-abs(norm(seg)/span-1.))/.1,(19.-angle)/6.])
    pair=safety.reshape(2,5,4).min(0)
    chain=np.clip(pair[:,:3].min(axis=1),0.,1.)
    confidence=np.repeat(chain[:,None],4,axis=1)
    confidence[:,3]=np.minimum(chain,np.clip(pair[:,3],0.,1.))
    if confidence.min()<1.:
        from . import safe
        ref=safe.revised(d,a,safe.settings)
        y[hands]=ref[hands]+np.tile(confidence,(2,1))[...,None]*(seg-ref[hands])
    assert norm(y).min()>.003 and np.isfinite(y).all()
    assert norm(y[legs]-d[legs]).max()<.035 and norm(y[arms]-d[arms]).max()<.035 and norm(y[hands]-d[hands]).max()<.012
    return y

settings=json.loads(asset("review14.json").read_text(encoding="utf-8"))
