"""Display-only tracked 3D framing. Original camera records are never changed."""
from bisect import bisect_left
import hashlib
import json
import math
from pathlib import Path
import numpy as np
from .camera_tracks import at, intrinsics_at, read, valid_rotations
from .camera_sequence import CameraSequence, equivalent_mm
from .paths import HOME
from .result_artifacts import file_stat
from .shot_stabilizer import FOCUS,blend_poses,focus_center,nearest_bone,orbit_pose,stabilized_pose


def guide_path(state,*,legacy=False):
    identity = [state.get('source_sha256') or state['source']['path'],state['pipeline']['model'],
                state['start'],state['frames'],state['fps'],state.get('person_fingerprint')]
    if not legacy and state.get('person_id') is not None:
        identity.append(state['person_id'])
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
    shot = load_guide(camera,uncertain,Path(project),state)
    if data['model']=='flowhmr' and not cancelled():
        from .sport_material import load_smplh
        shot.sport_template = load_smplh()
    return shot


def load_guide(camera,uncertain,project,state):
    source = path = guide_path(state)
    args = camera,uncertain,project,state,path
    try:
        # Older guides used the scene fingerprint for every person in a take.
        if not path.exists():
            source = guide_path(state,legacy=True)
            if source==path or not source.exists():
                return Shot(*args,{})
        stamp = file_stat(source)
        settings = read(source)
        if not isinstance(settings,dict):
            raise ValueError('Invalid camera guide.')
        version = settings.get('version',1)
        if type(version)!=int or version not in (1,2,3,4,5):
            raise ValueError('Unknown camera guide format.')
        if version>=4 and not isinstance(settings.get('sequence'),dict):
            raise ValueError('Missing camera sequence.')
        if version==5 and 'moves' not in settings['sequence']:
            raise ValueError('Missing camera motion.')
        if not isinstance(settings.get('keys',[]),list):
            raise ValueError('Invalid framing keys.')
        keys = {}
        for i,name,cm in settings.get('keys',[]):
            if (type(i)!=int or not 0<=i<state['frames'] or i in keys or name not in FOCUS
                    or type(cm) not in (int,float) or not 10<=cm<=600):
                raise ValueError('Invalid camera key.')
            keys[i] = (name,float(cm))
        shot = Shot(*args,keys,settings)
        if shot.guide_stamp != (stamp if source==path else None):
            raise ValueError('Camera edits changed while loading. Reopen the camera.')
        return shot
    except (OSError,ValueError,TypeError,OverflowError,KeyError,IndexError) as error:
        # Keep the camera available but never overwrite an unreadable guide.
        shot = Shot(*args,{})
        shot.guide_error = f'Camera controls are read-only. Check {source.name}. {error}'
        return shot


class Shot:
    def __init__(self,camera,uncertain,project,state,path,keys,settings=None):
        self.camera,self.uncertain,self.project = camera,uncertain,project
        self.start,self.fps,self.count = state['start'],state['fps'],state['frames']
        self.guide_error = None
        self.sport_template = None
        self.path,self.keys = path,keys
        self.guide_stamp = file_stat(path) if settings is not None and path.exists() else None
        self.revision = 0
        self.sorted_keys = sorted(keys)
        self.size = camera['size']
        settings = settings or {}
        self.sequence = CameraSequence(self.count,settings.get('sequence'))
        def integer(key,default,low,high):
            value = settings.get(key,default)
            if type(value) not in (int,float) or not low<=value<=high or int(value)!=value:
                raise ValueError(f'Invalid camera {key}.')
            return int(value)
        self.smooth = integer('smooth',65,0,100)
        self.span = integer('span',85,10,600)
        self.ease = integer('ease',60,0,100)
        self.framing = settings.get('framing','Pan only')
        if self.framing not in ('Pan only','Center','Zoom'):
            raise ValueError('Invalid camera framing.')
        self.anchor = tuple(settings.get('anchor',(.5,.5)))
        if len(self.anchor)!=2 or not all(type(x) in (int,float) and 0<=x<=1 for x in self.anchor):
            raise ValueError('Invalid camera anchor.')
        self.point = settings.get('point')
        if self.point is not None:
            a,b,u = self.point
            if not (type(a)==type(b)==int and 0<=a<22 and 0<=b<22 and type(u) in (int,float) and 0<=u<=1):
                raise ValueError('Invalid camera follow point.')
        self.follow = settings.get('follow','Auto')
        if self.follow not in FOCUS and not (self.follow=='Custom' and self.point):
            raise ValueError('Invalid camera follow mode.')

    def index(self,t):
        # Match SceneTake.frame_at, including the final partial frame.
        return math.floor((t-self.start)*self.fps+1.e-6)

    def base_pose(self,i):
        row = self.sequence.cameras.get(self.sequence.active(i))
        if row:
            rotation,eye,k = (np.asarray(row[key],float) for key in ('rotation','eye','lens'))
            base_fy = float(row.get('base_fy',k[1,1]))
        else:
            instant = self.start+i/self.fps
            matrix = at(self.camera,instant,1.)
            if matrix is None:
                return None
            rotation,eye = stabilized_pose(self,instant,matrix)
            k = intrinsics_at(self.camera,instant)
            base_fy = k[1,1]
        return rotation,eye,self.sequence.apply_lens(i,k,self.size),base_fy

    def sample(self,view):
        """Evaluate the clip independently of seek order, before follow and framing."""
        i = self.index(view.scene_time)
        if not 0<=i<self.count:
            return None
        pose = self.base_pose(i)
        if pose is None:
            return None
        start,blend,angle = self.sequence.motion(i)
        if blend==1 and not angle:
            return i,*pose
        data = self.joints(view,i)
        pivot = focus_center(self,data,'Hips',None) if data else None
        if blend<1:
            previous = self.base_pose(start-1)
            if previous is None:
                return None
            previous_angle = self.sequence.motion(start-1)[2]
            if previous_angle and data:
                joints,frame,transform = data
                last = focus_center(self,(joints,frame+start-1-i,transform),'Hips',None)
                previous = orbit_pose(previous,last,previous_angle)
            pose = blend_poses(previous,pose,pivot,blend)
        return i,*orbit_pose(pose,pivot,angle)

    def native_mm(self,i):
        row = self.sequence.cameras.get(self.sequence.active(i))
        k = np.asarray(row['lens'],float) if row else intrinsics_at(self.camera,self.start+i/self.fps)
        return equivalent_mm(k,self.size)

    def focal_mm(self,i):
        start,blend,_ = self.sequence.motion(i)
        mm = self.sequence.focal(i,self.native_mm(i))
        if blend<1:
            previous = self.sequence.focal(start-1,self.native_mm(start-1))
            return (1-blend)*previous+blend*mm
        return mm

    def configure(self,follow,span,smooth,point,*,framing='Pan only',anchor=(.5,.5),ease=60):
        self.write(follow=follow,span=span,smooth=smooth,point=point,framing=framing,anchor=anchor,ease=ease)
        self.follow,self.span,self.smooth,self.point = follow,span,smooth,point
        self.framing,self.anchor,self.ease = framing,anchor,ease

    def write(self,*,keys=None,sequence=None,**changes):
        from .storage import atomic_json
        if self.guide_error:
            raise OSError(self.guide_error)
        if keys is None:
            keys = self.keys
        sequence = sequence or self.sequence
        guide = dict(version=5 if sequence.moves else 4,keys=[[i,*keys[i]] for i in sorted(keys)],
                     follow=self.follow,span=self.span,smooth=self.smooth,point=self.point,
                     framing=self.framing,anchor=self.anchor,ease=self.ease,
                     sequence=sequence.settings())
        guide.update(changes)
        # Keep the guide readable by camera_tracks.read, including Windows CRLF.
        if len(json.dumps(guide,ensure_ascii=False,indent=2).replace('\n','\r\n').encode())>2*1024**2:
            raise OSError('Camera guide exceeds the 2 MiB limit.')
        current = file_stat(self.path) if self.path.exists() else None
        if current!=self.guide_stamp:
            raise OSError('Camera edits changed on disk. Reopen the camera before editing.')
        atomic_json(self.path,guide)
        self.guide_stamp = file_stat(self.path)
        self.revision += 1

    def edit_sequence(self,i,action,value=None):
        proposed = self.sequence.edited(i,action,value)
        self.write(sequence=proposed)
        self.sequence = proposed

    def save(self,index,key):
        self.sequence.check_index(index)
        updated = self.keys.copy()
        if key is None:
            updated.pop(index,None)
        else:
            updated[index] = key
        self.write(keys=updated)
        self.keys,self.sorted_keys = updated,sorted(updated)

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
        if not view.people_mode and not getattr(view,'single_actor_visible',True):
            return None
        if view.tracking and not self.rect(view.width(),view.height()).contains(pos.toPoint()):
            return None
        inset = view.show_inset and view.inset_hit is not None and view.inset_hit.contains(pos.toPoint())
        i = self.index(view.scene_time)
        if not (inset or view.tracking or view.people_mode) and view.joints is not None:
            i = min(view.index,len(view.joints)-1)
        data = self.joints(view,i)
        if data is None:
            return None
        joints,frame,transform = data
        points = joints[frame][:22]
        if len(points)<22:
            return None
        if transform is not None:
            points = points@transform[:3,:3].T+transform[:3,3]
        if inset:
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
        pose = self.pose(view)
        if pose is None:
            return (.5,.5)
        rotation,eye,k = pose
        i = self.index(view.scene_time)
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
        sample = self.sample(view)
        if sample is None:
            return None
        i,rotation,eye,k,base_fy = sample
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
                # Set distance from the native lens so a keyed zoom remains visible.
                target += weight*(center-(ray@rotation)*(cm*.01*base_fy/self.size[1]))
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
        # Preserve both cross-axis terms for calibrated, non-axis-aligned lenses.
        basis = rotation.copy()
        basis[:2] = k[:2]@rotation
        basis[0] -= width*.5*rotation[2]
        basis[1] -= height*.5*rotation[2]
        basis[0] *= fit/nominal
        basis[1] *= -fit/nominal
        return eye,basis

    def rect(self,width,height):
        from PySide6.QtCore import QRect
        w,h = self.size
        scale = min(width/w,height/h)
        w,h = round(w*scale),round(h*scale)
        return QRect((width-w)//2,(height-h)//2,w,h)
