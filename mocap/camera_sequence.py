"""Take-local camera clips, motion and focal-length animation."""
from bisect import bisect_right
import math
import numpy as np
from .camera_tracks import valid_rotations

TRANSITIONS = ('Step','Linear','Smooth')
PRESETS = (8,10,12,14,16,18,20,21,24,25,28,30,32,35,40,45,50,55,58,65,70,75,80,
           85,90,100,105,120,135,150,180,200,250,300,400,500,600,800,1000)


def equivalent_mm(k,size):
    """36 mm along the long edge. Preserve the source lens until requested."""
    axis = 0 if size[0]>=size[1] else 1
    return float(k[axis,axis])*36/max(size)


def smoothstep(u):
    return u*u*(3-2*u)


def capture(view,shot):
    if view.tracking:
        sample = shot.sample(view)
        if sample is None:
            raise ValueError('Choose a frame inside the take.')
        _,rotation,eye,k,base_fy = sample
    else:
        eye,basis = view.camera()
        rotation = basis.copy()
        rotation[1] *= -1
        w,h = shot.size
        # The orbit view has a 40 degree vertical field of view. Fit its
        # complete frame inside the output aspect ratio at the same distance.
        f = .5*min(h,w*view.height()/max(1,view.width()))/math.tan(math.radians(20))
        k = np.array([[f,0,w/2],[0,f,h/2],[0,0,1.]])
        base_fy = f
    return dict(rotation=rotation.tolist(),eye=eye.tolist(),lens=k.tolist(),base_fy=float(base_fy))


def _settings(cameras,cuts,lenses,moves):
    return dict(cameras=list(cameras.values()),
                cuts=[[i,cuts[i]] for i in sorted(cuts)],
                lenses=[[i,*lenses[i]] for i in sorted(lenses)],
                moves=[[i,*moves[i]] for i in sorted(moves)])


class CameraSequence:
    def __init__(self,count,settings=None):
        self.count = count
        if settings is None:
            settings = {}
        if not isinstance(settings,dict):
            raise ValueError('Invalid camera sequence.')
        for field in ('cameras','cuts','lenses','moves'):
            if not isinstance(settings.get(field,[]),list):
                raise ValueError('Invalid camera sequence entries.')
        self.cameras = {}
        names = {'video'}
        for row in settings.get('cameras',[]):
            ident = row['id']
            if type(ident)!=int or ident<=0 or ident in self.cameras:
                raise ValueError('Invalid camera number.')
            if not isinstance(row['name'],str) or not 1<=len(row['name'].strip())<=32:
                raise ValueError('Invalid camera name.')
            name = row['name'].strip().casefold()
            if name in names:
                raise ValueError('Choose a different camera name.')
            names.add(name)
            r,eye,k = (np.asarray(row[key],float) for key in ('rotation','eye','lens'))
            if r.shape!=(3,3) or eye.shape!=(3,) or k.shape!=(3,3):
                raise ValueError('Invalid camera dimensions.')
            valid_rotations(r[None])
            base_fy = float(row.get('base_fy',k[1,1]))
            if (not np.isfinite(eye).all() or not np.isfinite(k).all()
                    or not math.isfinite(base_fy) or base_fy<=0
                    or min(k[0,0],k[1,1])<=0 or not np.allclose(k[2],[0,0,1])
                    or abs(np.linalg.det(k))<1.e-9):
                raise ValueError('Invalid camera transform.')
            self.cameras[ident] = dict(row)
        self.cuts = {}
        for i,ident in settings.get('cuts',[]):
            self.check_index(i)
            if i in self.cuts or type(ident)!=int or (ident!=0 and ident not in self.cameras):
                raise ValueError('Unknown camera in cut.')
            self.cuts[i] = ident
        self.lenses = {}
        for i,mm,transition in settings.get('lenses',[]):
            self.check_index(i)
            if (i in self.lenses or transition not in TRANSITIONS
                    or (mm is not None and (type(mm) not in (int,float) or not 1<=mm<=1000))):
                raise ValueError('Invalid lens key.')
            self.lenses[i] = (None if mm is None else float(mm),transition)
        self.moves = {}
        for i,frames,degrees in settings.get('moves',[]):
            self.check_index(i)
            if (i in self.moves or (i and i not in self.cuts)
                    or type(frames)!=int or not 0<=frames<count or (not i and frames)
                    or type(degrees) not in (int,float) or not -360<=degrees<=360):
                raise ValueError('Invalid camera motion.')
            self.moves[i] = frames,degrees
        self.edges = sorted({0,count,*self.cuts})
        self.lens_frames = sorted(self.lenses)

    def check_index(self,i):
        if type(i)!=int or not 0<=i<self.count:
            raise ValueError('Choose a frame inside the take.')

    def settings(self):
        return _settings(self.cameras,self.cuts,self.lenses,self.moves)

    def edge_range(self,edge,slide=False):
        """A shared edge can consume only an unedited outer Video pad."""
        n = bisect_right(self.edges,edge)-1
        if type(edge)!=int or n<0 or self.edges[n]!=edge:
            raise ValueError('Unknown camera edge.')
        low = self.edges[n-1]+1 if n else 0
        if low==1 and edge<self.count and not self.has_clip(0):
            low = 0
        if slide:
            if not self.has_clip(edge):
                raise ValueError('Choose a camera clip to move.')
            end = self.edges[n+1]
            return low,self.edge_range(end)[1]-(end-edge)
        high = self.edges[n+1]-1 if edge<self.count else self.count
        if high==self.count-1 and edge>0 and not self.has_clip(edge):
            high = self.count
        return low,high

    def has_clip(self,start):
        return bool(self.cuts.get(start) or start in self.moves)

    def resized(self,edge,target,slide=False):
        low,high = self.edge_range(edge,slide)
        if type(target)!=int or not low<=target<=high:
            raise ValueError('Camera clips cannot overlap or cross another cut.')
        if edge==target:
            return self
        cuts,moves = self.cuts.copy(),self.moves.copy()
        edges = self.segment(edge) if slide else (edge,)
        for old in edges:
            cuts.pop(old,None)
            moves.pop(old,None)
        for old in edges:
            new = old+target-edge
            if new==self.count:
                continue
            cuts[new] = self.cuts.get(old,0)
            frames,degrees = self.moves.get(old,(0,0))
            if not new:
                frames = 0
            if frames or degrees:
                moves[new] = frames,degrees
        return CameraSequence(self.count,_settings(self.cameras,cuts,self.lenses,moves))

    def edited(self,i,action,value=None):
        """Install the validated edit only after the atomic save succeeds."""
        if action in ('resize','slide'):
            return self.resized(i,value,slide=action=='slide')
        self.check_index(i)
        cameras = self.cameras.copy()
        cuts = self.cuts.copy()
        lenses = self.lenses.copy()
        moves = self.moves.copy()
        ident = self.active(i)
        if action=='add':
            ident = max(cameras,default=0)+1
            names = {row['name'].strip().casefold() for row in cameras.values()}
            while f'cam {ident}' in names:
                ident += 1
            cameras[ident] = dict(value,id=ident,name=f'Cam {ident}')
            cuts[i] = ident
            moves.pop(i,None)
        elif action=='cut':
            cuts[i] = value
        elif action=='remove_cut':
            cuts.pop(i,None)
            moves.pop(i,None)
        elif action=='motion':
            start,_ = self.segment(i)
            if value==(0,0):
                moves.pop(start,None)
            else:
                moves[start] = value
        elif action=='lens':
            lenses[i] = value
        elif action=='remove_lens':
            lenses.pop(i,None)
        elif action in ('rename','update') and ident:
            changes = dict(name=value) if action=='rename' else value
            cameras[ident] = cameras[ident] | changes
        elif action=='delete' and ident:
            del cameras[ident]
            cuts = {frame:0 if cam==ident else cam for frame,cam in cuts.items()}
        else:
            raise ValueError('Choose a saved camera first.')
        return CameraSequence(self.count,_settings(cameras,cuts,lenses,moves))

    def segment(self,i):
        n = bisect_right(self.edges,i)
        return self.edges[n-1],self.edges[n]

    def motion(self,i):
        start,end = self.segment(i)
        frames,degrees = self.moves.get(start,(0,0))
        duration = min(frames+1,end-start)
        blend = smoothstep(min(1.,(i-start+1)/duration))
        orbit = degrees*smoothstep((i-start)/max(1,end-start-1))
        return start,blend,orbit

    def active(self,i):
        start,_ = self.segment(i)
        return self.cuts.get(start,0)

    def name(self,i):
        ident = self.active(i)
        return self.cameras[ident]['name'] if ident else 'Video'

    def label(self,i):
        name = self.name(i)
        if i not in self.lenses:
            return name
        mm,mode = self.lenses[i]
        lens = 'Native' if mm is None else f'{mm:g} mm'
        return f'{name} · {lens} · {mode}'

    def focal(self,i,native):
        """Transition into a key from the previous key in the same cut."""
        start,end = self.segment(i)
        n = bisect_right(self.lens_frames,i)
        if not n or self.lens_frames[n-1]<start:
            return native
        a = self.lens_frames[n-1]
        left = self.lenses[a][0] or native
        if n==len(self.lens_frames) or self.lens_frames[n]>=end:
            return left
        b = self.lens_frames[n]
        right,mode = self.lenses[b]
        if mode=='Step':
            return left
        u = (i-a)/(b-a)
        if mode=='Smooth':
            u = smoothstep(u)
        return left+u*((right or native)-left)

    def apply_lens(self,i,k,size):
        native = equivalent_mm(k,size)
        mm = self.focal(i,native)
        if mm!=native:
            k = k.copy()
            k[:2,:2] *= mm/native
        return k
