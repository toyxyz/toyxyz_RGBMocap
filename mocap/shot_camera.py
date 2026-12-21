"""Display-only tracked 3D framing. Original camera records are never changed."""
from bisect import bisect_left
import hashlib
import math
from pathlib import Path
import numpy as np
from .camera_tracks import at, intrinsics_at, read, valid_rotations
from .paths import HOME
from .shot_stabilizer import FOCUS,focus_center,nearest_bone,stabilized_pose


def guide_path(state):
    identity = [state.get('source_sha256') or state['source']['path'],state['pipeline']['model'],
                state['start'],state['frames'],state['fps'],state.get('person_fingerprint')]
    key = hashlib.sha256(repr(identity).encode()).hexdigest()[:32]
    return HOME/'config'/'camera_guides'/(key+'.json')


def original_track(project, group, state, cancelled):
    from .camera_tracks import reference_output
    output = reference_output(project,cancelled,'--track')
    count = state['frames']
    if len(output)!=count*13*8:
        raise ValueError('Original camera timing changed. Use Prepare Preview.')
    values = np.frombuffer(output,dtype='<f8').reshape(count,13)
    if not np.isfinite(values).all():
        raise ValueError('Non-finite camera track.')
    matrices = np.tile(np.eye(4),(count,1,1))
    matrices[:,:3,:3] = values[:,:9].reshape(count,3,3)
    matrices[:,:3,3] = values[:,9:12]
    valid_rotations(matrices[:,:3,:3])
    if group:
        from .scene_export import context
        placement = context(group,project)['transform']
    else:
        from .camera_alignment import read as alignment
        placement = alignment(project)
    if placement is not None:
        matrices = matrices @ np.linalg.inv(placement)
    return matrices, values[:,12].astype(bool)


def refine_track(matrices,original,refined,state):
    """Apply the validated background rotation delta about each estimated center."""
    if refined['matrices'] is original['matrices']:
        return
    first = round((state['start']-original['start'])*original['fps'])
    rows = slice(first,first+len(matrices))
    before = original['matrices'][rows,:3,:3]
    after = refined['matrices'][rows,:3,:3]
    if first<0 or len(before)!=len(matrices) or len(after)!=len(before):
        raise ValueError('Background correction does not cover this take.')
    matrices[:,:3] = (after@before.transpose(0,2,1))@matrices[:,:3]


def prepare(data, project, group, cancelled,original=None):
    state = read(project/'project.json')
    camera = data['cameras'][0]
    uncertain = None
    if data['model']=='exmr':
        matrices, uncertain = original_track(project, group, state, cancelled)
        if original is not None:
            refine_track(matrices,original,camera,state)
        camera = dict(camera, matrices=matrices, start=state['start'],fps=state['fps'],displacement=None)
    path = guide_path(state)
    keys = {}
    if not path.exists():
        return Shot(camera,uncertain,Path(project),state,path,{})
    try:
        settings = read(path)
        if not isinstance(settings,dict) or settings.get('version',1) not in (1,2,3):
            raise ValueError('Unknown camera guide format.')
        keys = {}
        for i,name,cm in settings.get('keys',[]):
            if name not in FOCUS or not 0<=int(i)<state['frames'] or not 10<=float(cm)<=600:
                raise ValueError('Invalid camera key.')
            keys[int(i)] = (name,float(cm))
        return Shot(camera,uncertain,Path(project),state,path,keys,settings)
    except (OSError,ValueError,TypeError,OverflowError) as error:
        # Keep the camera available but never overwrite an unreadable guide.
        shot = Shot(camera,uncertain,Path(project),state,path,{})
        shot.guide_error = f'Camera controls are read-only. Check {path.name}. {error}'
        return shot


class Shot:
    def __init__(self,camera,uncertain,project,state,path,keys,settings=None):
        self.camera,self.uncertain,self.project = camera,uncertain,project
        self.start,self.fps,self.count = state['start'],state['fps'],state['frames']
        self.guide_error = None
        self.path,self.keys = path,keys
        self.sorted_keys = sorted(keys)
        self.size = camera['size']
        settings = settings or {}
        self.smooth = max(0,min(100,int(settings.get('smooth',65))))
        self.span = max(10,min(600,int(settings.get('span',85))))
        self.framing = settings.get('framing','Pan only')
        if self.framing not in ('Pan only','Center','Zoom'):
            self.framing = 'Pan only'
        self.anchor = tuple(settings.get('anchor',(.5,.5)))
        if len(self.anchor)!=2 or not all(0<=x<=1 for x in self.anchor):
            self.anchor = (.5,.5)
        self.ease = max(0,min(100,int(settings.get('ease',60))))
        self.point = settings.get('point')
        if self.point is not None:
            a,b,u = self.point
            if not (isinstance(a,int) and isinstance(b,int) and 0<=a<22 and 0<=b<22 and 0<=u<=1):
                raise ValueError('Invalid camera follow point.')
        self.follow = settings.get('follow','Auto')
        if self.follow not in FOCUS and not (self.follow=='Custom' and self.point):
            self.follow = 'Auto'

    def index(self,t):
        # Match SceneTake.frame_at, including the final partial frame.
        return math.floor((t-self.start)*self.fps+1.e-6)

    def sample(self,t):
        i = self.index(t)
        if not 0<=i<self.count:
            return None
        instant = self.start+i/self.fps
        matrix = at(self.camera,instant,1.)
        if matrix is None:
            return None
        rotation,eye = stabilized_pose(self,instant,matrix)
        return i,rotation,eye,intrinsics_at(self.camera,instant)

    def configure(self,follow,span,smooth,point,*,framing='Pan only',anchor=(.5,.5),ease=60):
        self.write(self.keys,follow,span,smooth,point,framing,anchor,ease)
        self.follow,self.span,self.smooth,self.point = follow,span,smooth,point
        self.framing,self.anchor,self.ease = framing,anchor,ease

    def write(self,keys,follow,span,smooth,point,framing,anchor,ease):
        from .storage import atomic_json
        if self.guide_error:
            raise OSError(self.guide_error)
        atomic_json(self.path,dict(version=3,keys=[[i,*keys[i]] for i in sorted(keys)],
                                   follow=follow,span=span,smooth=smooth,point=point,
                                   framing=framing,anchor=anchor,ease=ease))

    def save(self,index,key):
        updated = self.keys.copy()
        if key is None:
            updated.pop(index,None)
        else:
            updated[index] = key
        ordered = sorted(updated)
        self.write(updated,self.follow,self.span,self.smooth,self.point,self.framing,self.anchor,self.ease)
        self.keys,self.sorted_keys = updated,ordered

    def weights(self,index):
        if self.follow!='Auto':
            return [(1.,(self.follow,self.span))]
        order = self.sorted_keys
        n = bisect_left(order,index)
        if n<len(order) and order[n]==index:
            return [(1., self.keys[index])]
        if n==0 or n==len(order):
            return [(1.,('Auto',180))]
        a,b = order[n-1:n+1]
        f = (index-a)/(b-a)
        return [(1-f,self.keys[a]),(f,self.keys[b])]

    def joints(self,view,i):
        if view.people_mode:
            for take,frame in view.scene_actors():
                if take.project==self.project:
                    points = take.arrays.get('raw_joints') if take.native_required else None
                    if points is None:
                        points = take.arrays['joints']
                    return points,frame,view.scene_draw_transform(take)
            return None
        if view.joints is not None and 0<=i<len(view.joints):
            return view.joints,i,None
        return None

    def pick(self,view,pos):
        data = self.joints(view,self.index(view.scene_time))
        if data is None:
            return None
        joints,frame,transform = data
        points = joints[frame][:22]
        if len(points)<22:
            return None
        if transform is not None:
            points = points@transform[:3,:3].T+transform[:3,3]
        if view.show_inset and view.inset_hit is not None and view.inset_hit.contains(pos.toPoint()):
            from .camera_inset import inset_rect
            area = inset_rect(view.width(),view.height(),self.size)
            if not area.contains(pos.toPoint()):
                return None
            w,h = area.width(),area.height()
            camera = self.project_view(view,(w,h))
            if camera is None:
                return None
            eye,basis = camera
            x,y,z = ((points-eye)@basis.T).T
            scale = h*.5/math.tan(math.radians(20))/np.maximum(.03,z)
            xy = np.column_stack((area.x()+w*.5+x*scale,area.y()+h*.5-y*scale))
        else:
            xy,z,_ = view.project(points)
        return nearest_bone(xy,z,np.array([pos.x(),pos.y()]))

    def pan_anchor(self,view,name,point):
        """Keep the original screen composition when following starts."""
        sample = self.sample(view.scene_time)
        if sample is None:
            return (.5,.5)
        i,rotation,eye,k = sample
        data = self.joints(view,i)
        if data is None or data[0].shape[1]<22:
            return (.5,.5)
        center = focus_center(self,data,name,None,point=point)
        projected = k@(rotation@(center-eye))
        if projected[2]<=.03:
            return (.5,.5)
        xy = projected[:2]/projected[2]/self.size
        # A target selected from the orbit view may be outside the video.
        return tuple(float(x) if 0<=x<=1 else .5 for x in xy)

    def pose(self,view):
        """One pose for the viewport, inset, picking and offscreen export."""
        sample = self.sample(view.scene_time)
        if sample is None:
            return None
        i,rotation,eye,k = sample
        blend = self.weights(i)
        if all(name=='Auto' for _,(name,_) in blend):
            return rotation,eye,k
        data = self.joints(view,i)
        if data is None or data[0].shape[1]<22:
            return rotation,eye,k
        pan = self.follow!='Auto' and self.framing!='Zoom'
        anchor = self.anchor if pan and self.framing=='Pan only' else (.5,.5)
        x,y = np.multiply(self.size,anchor)
        ray = np.linalg.solve(k,[x,y,1.])
        if pan:
            center = focus_center(self,data,self.follow,None)
            local = rotation@(center-eye)
            if local[2]>.03:
                # Translate only along the sensor axes to preserve camera depth.
                eye = eye+(local[:2]-ray[:2]*local[2])@rotation[:2]
            return rotation,eye,k
        target = np.zeros(3)
        for weight,(name,cm) in blend:
            if name=='Auto':
                target += weight*eye
            else:
                center = focus_center(self,data,name,cm)
                target += weight*(center-(ray@rotation)*(cm*.01*k[1,1]/self.size[1]))
        return rotation,target,k

    def project_view(self,view,viewport_size=None):
        pose = self.pose(view)
        if pose is None:
            return None
        rotation,eye,k = pose
        width,height = self.size
        vw,vh = viewport_size or (view.width(),view.height())
        fit = min(vw/width,vh/height)
        nominal = max(1,vh)*.5/math.tan(math.radians(20))
        basis = rotation.copy()
        basis[1] *= -1
        # Both Qt projections and OpenGL use the same normalized camera rays.
        basis[0] = (k[0,0]*basis[0]+(k[0,2]-width*.5)*basis[2])*fit/nominal
        basis[1] = (k[1,1]*basis[1]-(k[1,2]-height*.5)*basis[2])*fit/nominal
        return eye,basis

    def rect(self,width,height):
        from PySide6.QtCore import QRect
        w,h = self.size
        scale = min(width/w,height/h)
        w,h = round(w*scale),round(h*scale)
        return QRect((width-w)//2,(height-h)//2,w,h)
