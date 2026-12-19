from pathlib import Path
import numpy as np,sys,os,json
sys.path.insert(0,os.getcwd())
from mocap.lens_geometry import *
from mocap.pitch import Pitch,Sides
from PIL import Image
p=Path(os.environ['P']);w=Path(os.environ['W'])
b=Pitch(p); s=Sides(b)
R=np.array(b.cam['world_to_camera'])[:3,:3];pit,roll=angles(R)
print(pit,roll)
cfg=dict(f=2202.9072,w=1080,h=1920,cx=540,cy=960,pitch=13.,roll=0.,mode='manual')
K=matrix(1080,1920,cfg);a,d,e=horizon(K,13.,0.)
assert abs(pitch_at(K,540,-(a*540+e)/d,0.)-13)<1e-6
Q=correction(R,13,0);print('after',angles(R@Q.T))
b.extra=Q;b.set(0,False)
imgs=[]
for strength in [0,65,100]:
 b.posture(strength)
 print(strength, np.max(np.abs(b.j[:,[7,8,10,11]]-b.raw_j[:,[7,8,10,11]])))
 imgs.append(np.vstack([s.draw(i)[1][0][50:430,65:416] for i in (39,69,98,165)]))

import torch
res=torch.load(p/'hmr4d_results.pt',weights_only=True,map_location='cpu')
orig=res['smpl_params_global']['transl'].numpy().copy()
res=apply_lens(res,cfg)
print('output',res['lens_v1'])
t=np.array(b.cam['world_to_camera'])[:3,3]
center=np.array(res['lens_v1']['pivot'])
P=b.j.reshape(-1,3)
err=project(P,K,R,t)-project((P-center)@Q.T+center,K,R@Q.T,t+R@center-R@Q.T@center)
print('err',np.max(abs(err)))
