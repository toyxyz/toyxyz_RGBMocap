from pathlib import Path
import numpy as np,sys,os
sys.path.insert(0,os.getcwd())
from mocap import engines
from mocap.lens_geometry import *
from mocap.models import BY_KEY
import torch
p=Path(os.environ['P'])
engines.activate("GVHMR")
torch.set_num_threads(3)
from hmr4d.utils.geo.hmr_cam import get_bbx_xys_from_xyxy,normalize_kp2d
import hmr4d.network.gvhmr.relative_transformer
import hmr4d.model.gvhmr.utils.endecoder
from hmr4d.model.gvhmr.gvhmr_pl_demo import DemoPL
from hydra import compose,initialize_config_module
with initialize_config_module(version_base="1.3",config_module="hmr4d.configs"):cfg=compose(config_name="demo")
model=DemoPL(cfg.pipeline).eval()
model.load_pretrained_model(BY_KEY['gvhmr'].path)
tracking=np.load(p/'tracking.npz')
bbx=get_bbx_xys_from_xyxy(torch.from_numpy(tracking['boxes']),base_enlarge=1.2)
kp,feat=(torch.load(p/name,map_location='cpu',weights_only=True) for name in ['gvhmr_keypoints.pt','features.pt'])
def trial(f):
 s=dict(w=1080,h=1920,cx=540,cy=960,pitch=13,roll=0,f=f,mode='manual')
 K=torch.from_numpy(matrix(1080,1920,s))[None].expand(len(bbx),3,3)
 batch={'length':torch.tensor([len(bbx)]),'obs':normalize_kp2d(kp,bbx)[None],'bbx_xys':bbx[None],'K_fullimg':K[None],'cam_angvel':torch.tensor([1.,0,0,0,1,0])[None,None].expand(1,len(bbx),6),'f_imgseq':feat[None]}
 with torch.no_grad():out=model.pipeline.forward(batch,train=False,postproc=True,static_cam=True)
 res={'smpl_params_'+k:{a:v[0] for a,v in out['pred_smpl_params_'+k].items()} for k in ('incam','global')}
 res['net_outputs']=out
 t=res['smpl_params_incam']['transl'][:,2].median().item()
 res=apply_lens(res,s)
 rot=lambda k:Rotation.from_rotvec(res['smpl_params_'+k]['global_orient'][0].numpy()).as_matrix()
 measured=angles(rot('incam')@rot('global').T)
 print('f,medianZ,estimated,target',f,t,res['lens_v1']['initial'],measured,flush=True)
 assert np.allclose(measured,[13,0],atol=.0001)
 return t
assert abs(trial(2202.91)-trial(2600.))>.01
