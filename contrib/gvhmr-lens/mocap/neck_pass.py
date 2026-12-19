"""Optional bounded upper spine extension, independent of camera and leg poses."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation
from .mixamo_rig import points_from_world
from .rig_mesh import mesh_frames,JOINT_SOURCE
def adjust(b,strength):
    if not strength:return b.raw_j,b.raw_world,b.raw_mesh
    p=b.raw_j;world=b.raw_world.copy()
    axis=p[:,17]-p[:,16]
    axis/=np.maximum(1e-8,np.linalg.norm(axis,axis=1,keepdims=True))
    trunk=p[:,12]-p[:,0]
    back=np.cross(axis,trunk);back/=np.maximum(1e-8,np.linalg.norm(back,axis=1,keepdims=True))
    # Invariant under camera rotation. Measure forward head relative to the trunk.
    reach=np.sum((p[:,12]-p[:,15])*back,axis=1)
    weight=gaussian_filter1d(np.clip((reach-.027)/.070,0,1),max(.65,b.fps*.085))
    weight*=np.clip((trunk[:,1]/np.linalg.norm(trunk,axis=1)-.42)/.38,0,1)
    # Cap extension when the head is already behind the shoulders in side view.
    level_axis=(p[:,2]-p[:,1])@b.extra.T
    level_axis[:,1]=0
    level_axis/=np.maximum(np.linalg.norm(level_axis,axis=1,keepdims=True),1e-6)
    forward=np.sum(((p[:,16:18].mean(1)-p[:,15])@b.extra.T)*np.cross(level_axis,[0,1,0]),axis=1)
    gate=np.clip(forward/.046,0.,1.)
    strength=weight*gaussian_filter1d(gate,max(1.,b.fps*.07))*strength/100.
    for ids,degrees in [([6],3),([9,13,14],8),([12],17),([15],5)]:
        delta=Rotation.from_rotvec(axis*np.radians(degrees*strength)[:,None]).as_matrix()
        world[:,ids]=delta[:,None]@world[:,ids]
    joints=points_from_world(b.rig,p[:,0],world)
    canon={'rest':b.bind['rest'][list(JOINT_SOURCE)],'parents':b.rig['parents']}
    mesh,_=mesh_frames(None,canon,joints,world@b.rig['export_basis'].swapaxes(-1,-2),b.bind['betas'],b.bind)
    return joints,world,mesh
