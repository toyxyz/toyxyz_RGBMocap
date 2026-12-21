"""Bounded symmetric filters. Scrubbing and encoding use the same samples."""
import numpy as np
from scipy.spatial.transform import Rotation

FOCUS = {'Auto':(), 'Head':(15,), 'Chest':(9,), 'Hips':(0,),
         'Left hand':(20,), 'Right hand':(21,), 'Left foot':(7,10), 'Right foot':(8,11)}


PARENTS = (0,0,0,1,2,3,4,5,6,7,8,9,9,9,12,13,14,16,17,18,19)


def orbit_pose(pose,pivot,degrees):
    if not degrees or pivot is None:
        return pose
    r,eye,k,fy = pose
    angle = np.deg2rad(degrees)
    c,s = np.cos(angle),np.sin(angle)
    yaw = np.array([[c,0,s],[0,1,0],[-s,0,c]])
    return r@yaw.T,pivot+yaw@(eye-pivot),k,fy


def blend_poses(previous,current,pivot,u):
    a,x,k0,fy0 = previous
    b,y,k1,fy1 = current
    delta = Rotation.from_matrix(b@a.T).as_rotvec()
    r = Rotation.from_rotvec(u*delta).as_matrix()@a
    # Interpolate camera-relative offsets so opposite views travel around the actor.
    if pivot is not None and min(a[2]@(pivot-x),b[2]@(pivot-y))>.03:
        eye = pivot+r.T@((1-u)*(a@(x-pivot))+u*(b@(y-pivot)))
    else:
        eye = (1-u)*x+u*y
    return r,eye,(1-u)*k0+u*k1,(1-u)*fy0+u*fy1


def nearest_bone(xy,z,pos):
    """Snap to a projected limb, then undo perspective for the 3D fraction."""
    best = None
    distance = 36.**2
    for b,a in enumerate(PARENTS,1):
        if min(z[a],z[b])<=.03:
            continue
        d = xy[b]-xy[a]
        u = float(np.clip((pos-xy[a])@d/max(1.e-9,d@d),0.,1.))
        delta = pos-(xy[a]+u*d)
        if delta@delta < distance:
            distance = delta@delta
            best = (a,b,float(u*z[a]/((1-u)*z[b]+u*z[a])))
    return best


def window(index,count,fps,strength,*,camera=False):
    seconds = .34*(strength/100.)**2
    if camera:
        # Offer a long, steady glide at the upper end without altering the default.
        seconds += .46*(max(0,strength-65)/35.)**2
    sigma = min(60. if camera else 36.,seconds*fps)
    radius = int(np.ceil(3*sigma))
    start,end = max(0,index-radius),min(count,index+radius+1)
    weights = np.exp(-.5*((np.arange(start,end)-index)/max(.01,sigma))**2)
    return slice(start,end),weights


def stabilized_pose(shot,t,matrix):
    camera = shot.camera
    track = camera['matrices']
    if not shot.smooth or len(track)==1:
        r = matrix[:3,:3]
        return r,-r.T@matrix[:3,3]
    index = round((t-camera['start'])*camera['fps'])
    rows,weights = window(index,len(track),camera['fps'],shot.smooth,camera=True)
    rotations = track[rows,:3,:3]
    centers = -np.einsum('tji,tj->ti',rotations,track[rows,:3,3])
    if camera['displacement'] is not None:
        centers += camera['displacement'][rows]
    if shot.uncertain is not None:
        weights[shot.uncertain[rows]] *= .25
    # Ignore an isolated bad estimate. Keep sustained cuts as hard boundaries.
    steps = np.linalg.norm(np.diff(centers,axis=0),axis=1)
    turns = np.linalg.norm(np.diff(rotations,axis=0),axis=(1,2))
    jumps = (steps>1.) | (turns>.75)
    if jumps.any():
        spikes = (jumps[1:] & jumps[:-1] &
                  (np.linalg.norm(centers[2:]-centers[:-2],axis=1)<.5) &
                  (np.linalg.norm(rotations[2:]-rotations[:-2],axis=(1,2))<.4))
        weights[1:-1][spikes] *= .001
        jumps[:-1] &= ~spikes
        jumps[1:] &= ~spikes
        segment = np.r_[0,np.cumsum(jumps)]
        weights[segment!=segment[index-rows.start]] = 0.
    weights /= weights.sum()
    # Polar projection onto SO(3) keeps camera axes orthogonal and right handed.
    u,_,vt = np.linalg.svd(np.einsum('t,tij->ij',weights,rotations))
    if np.linalg.det(u@vt)<0:
        u[:,-1] *= -1
    return u@vt,weights@centers


def focus_center(shot,data,name,cm,*,point=None):
    joints,frame,transform = data
    strength = shot.smooth if shot.follow=='Auto' and cm is not None else shot.ease
    rows,weights = window(frame,len(joints),shot.fps,strength)
    points = joints[rows]
    if name=='Custom':
        a,b,u = point if point is not None else shot.point
        centers = (1-u)*points[:,a]+u*points[:,b]
    else:
        centers = points[:,FOCUS[name]].mean(axis=1)
        if name.endswith('hand'):
            centers += .30*(centers-points[:,FOCUS[name][0]-2])
    center = (weights/weights.sum())@centers
    if cm is not None:
        # In a close-up limit the offset so the subject stays in the frame.
        current = centers[frame-rows.start]
        delta = center-current
        limit = .00135*cm*min(1.,shot.size[0]/shot.size[1])
        center = current+delta/np.sqrt(1.+delta@delta/limit**2)
    if transform is not None:
        center = transform[:3,:3]@center+transform[:3,3]
    return center
