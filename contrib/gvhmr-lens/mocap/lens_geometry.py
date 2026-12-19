"""Pinhole camera, square pixels, CV axes right/down/forward, world +Y up."""
import json,os
import numpy as np
from scipy.spatial.transform import Rotation
ENV='RGB_MOCAP_LENS_V1'
def settings():
    return json.loads(os.environ.get(ENV,'null'))

def matrix(w,h,s):
    if not s:return np.array([[np.hypot(w,h),0,w/2],[0,np.hypot(w,h),h/2],[0,0,1]],np.float32)
    a=w/s['w'];b=h/s['h']
    if abs(a/b-1)>.002:raise ValueError('镜头设置和输入画幅不匹配。')
    f=s['f']*a
    k=np.array([[f,0,a*s['cx']],[0,f,b*s['cy']],[0,0,1]],np.float32)
    if not np.isfinite(k).all() or f<=0:raise ValueError('无效内参')
    return k
def angles(R):
    x,y,z=R[:,1]
    return np.degrees([np.arctan2(z,np.hypot(x,y)),np.arctan2(x,-y)])
def up(pitch,roll):
    a,r=np.radians([pitch,roll])
    return np.array([np.sin(r)*np.cos(a),-np.cos(r)*np.cos(a),np.sin(a)])
def horizon(k,pitch,roll):
    return np.linalg.solve(k.astype(float).T,up(pitch,roll))
def pitch_at(k,x,y,roll):
    ray=np.linalg.solve(k.astype(float),[x,y,1.])
    r=np.radians(roll)
    return np.degrees(np.arctan2(np.cos(r)*ray[1]-np.sin(r)*ray[0],ray[2]))
def correction(R,pitch,roll):
    # Rotate the world so that the same CV points have the new gravity vector.
    src=R[:,1];dst=up(pitch,roll)
    cross=np.cross(src,dst)
    if src@dst<-.999999:raise ValueError('竖直方向不可确定。')
    A=np.eye(3)
    if np.linalg.norm(cross)>1e-10:
        A=Rotation.from_rotvec(cross/np.linalg.norm(cross)*np.arctan2(np.linalg.norm(cross),src@dst)).as_matrix()
    return R.T@A.T@R
def project(X,K,R,t):
    cv=X@R.T+t
    if np.any(cv[...,2]<=0):raise ValueError('点在相机后方。')
    uv=cv@K.T
    return uv[...,:2]/uv[...,2:]
def apply_lens(result,s):
    if not s:return result
    import torch
    from .models import BY_KEY
    g=result['smpl_params_global'];c=result['smpl_params_incam']
    rot=lambda a:Rotation.from_rotvec(a['global_orient'].double().numpy()).as_matrix()
    rg=rot(g);R=rot(c)[0]@rg[0].T
    p,r=angles(R)
    meta=dict(settings=s,initial=[float(p),float(r)])
    result['lens_v1']=meta
    if s['mode']=='auto':return result
    Q=correction(R,s['pitch'],s['roll'])
    with np.load(BY_KEY['smplx'].path,allow_pickle=False) as d:
        reg=d['J_regressor'][0].astype(float)
        beta=g['betas'].double().numpy()
        pelvis=reg@d['v_template']+beta@np.einsum('v,vci->ic',reg,d['shapedirs'][:,:,:beta.shape[1]])
    roots=g['transl'].double().numpy()+pelvis
    center=roots[0]*[1,0,1]
    tr=(roots-center)@Q.T+center-pelvis
    orient=Rotation.from_matrix(Q@rg).as_rotvec()
    meta.update(Q=Q.tolist(),pivot=center.tolist())
    for key,data in [('global_orient',orient),('transl',tr)]:
        if not np.isfinite(data).all():raise ValueError('无效相机变换。')
        g[key]=torch.as_tensor(data,dtype=g[key].dtype)
        output=result.get('net_outputs',{}).get('pred_smpl_params_global')
        if output is not None:output[key]=g[key][None]
    return result
