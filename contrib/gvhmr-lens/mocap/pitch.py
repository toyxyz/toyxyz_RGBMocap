"""Fixed-camera GVHMR pitch trial. Only the root transform is edited."""
from pathlib import Path
import json,ctypes as C
from functools import lru_cache
import numpy as np
from scipy.spatial.transform import Rotation
from . import rig_mesh
from .mixamo_data import current
from .camera_tracks import paired_reference
from .source_bvh import continuous_angles
from .paths import MODELS

def basis(j):
    x=(j[2]-j[1])*[1,0,1]
    if np.linalg.norm(x)<.001:raise ValueError('无法确定骨盆朝向')
    x=x/np.linalg.norm(x)
    return np.stack((x,[0,1,0],np.cross(x,[0,1,0])),1)

def lean(j):
    v=(j[16:18].mean(0)-j[0])@basis(j)
    return np.rad2deg(np.arctan2(v[2],v[1]))

class Pitch:
    def __init__(self,project,cancelled=lambda:False):
        self.p=p=Path(project)
        state=json.loads((p/'project.json').read_text())
        if state['pipeline']['model']!='gvhmr' or not current(p,'initial'):
            raise ValueError('请先完成 GVHMR 重建，并为 Initial 准备预览。')
        self.cam=cam=paired_reference(p,cancelled,{})
        # Static camera right vector from original world / camera root pair.
        self.axis=np.array(cam['world_to_camera'][0][:3],float)
        self.axis[1]=0
        if np.linalg.norm(self.axis)<.1:raise ValueError('相机接近竖直，无法校正。')
        self.axis/=np.linalg.norm(self.axis)
        info=json.loads((p/'initial_mixamo.json').read_text())
        self.info=info
        self.n=int(info['frames']);self.fps=float(info['fps'])
        read=lambda key:np.load(p/Path(info[key]).name,allow_pickle=False)
        frames=read('frames_file')
        self.raw_j=self.j=frames[:,:,:3,3].astype(float)
        self.raw_world=self.world=frames[:,:,:3,:3].astype(float)
        with read('asset_file') as a:
            self.rig={k:a[k].astype(float) for k in ('rest','export_basis','ends')}
            self.rig['parents']=a['parents'].astype(int)
        self.neck=0
        self.extra=np.eye(3)
        self.raw_mesh=self.mesh=read('display_mesh_file')
        with read('display_binding_file') as f:self.bind=dict(f)
        file=Path(json.loads((p/'initial_mesh.json').read_text())['asset'])
        local=MODELS/'body_models'/'smplx'/file.name
        with np.load(local if local.is_file() else file,allow_pickle=False) as a:
            self.packed=a['packed']
            self.count=int(a['vertex_count'].item())
            self.faces=np.ascontiguousarray(a['faces'],dtype='i')
        if (self.j.shape!=(self.n,52,3) or self.mesh.shape[0]!=self.n or self.count!=10475 or self.faces.shape!=(20908,3)
           or self.faces.min()<0 or self.faces.max()>=self.count or not np.isfinite(self.j).all() or not 0<self.fps<=240):
            raise ValueError('预览帧或网格格式不一致。')
        weights=self.packed[-self.count*55:].reshape(self.count,55)
        self.feet=[weights[:,[7+s,10+s]].sum(1)>.5 for s in (0,1)]
        self.pivot=np.median(self.j[:,7:9].mean(1),axis=0)
        self.pivot[1]=np.percentile(self.j[:,7:9,1],10)-.08
        self.seed=(p/Path(info['bvh_file']).name).read_bytes()
        self.vertices=lru_cache(14)(self._vertices)
        self.rot=np.eye(3)
        self.set(0,True)

    def posture(self,value):
        from .neck_pass import adjust
        if value==self.neck:return
        self.j,self.world,self.mesh=adjust(self,value)
        self.neck=value
        self.vertices.cache_clear()
    def _vertices(self,i):
        v=rig_mesh.reference_vertices(self.packed,self.mesh[i],self.bind,self.count)
        if v.shape!=(self.count,3) or not np.isfinite(v).all():raise ValueError('网格含无效值。')
        return v.astype(float)

    def set(self,degrees,height=True):
        if not -15<=degrees<=15:raise ValueError('俯仰补偿限 ±15°')
        self.degrees=degrees;self.height=height
        self.rot=Rotation.from_rotvec(np.deg2rad(degrees)*self.axis).as_matrix()@self.extra
    def apply(self,v):
        return (v-self.pivot)@self.rot.T+self.pivot
    def shift(self,i):
        if not self.height or np.allclose(self.rot,np.eye(3)):return 0.
        v=self.vertices(i)
        a=v[self.feet[0]|self.feet[1]]
        return a[:,1].min()-self.apply(a)[:,1].min()
    def pair(self,i):
        j=self.j[i];v=self.vertices(i)
        raw=rig_mesh.reference_vertices(self.packed,self.raw_mesh[i],self.bind,self.count).astype(float) if self.neck else v
        dy=np.array([0.,self.shift(i),0.])
        return (raw,self.raw_j[i]),(self.apply(v)+dy,self.apply(j)+dy)
    def gap(self,v):
        return abs(v[self.feet[0],1].min()-v[self.feet[1],1].min())*100
    def export(self,target,advance=lambda i:None):
        path=Path(target)
        if path.exists():raise FileExistsError('文件已存在，请另取文件名。')
        if not current(self.p,'initial'):raise ValueError('工程已更新，请重新打开面板。')
        lines=self.seed.decode('ascii').splitlines()
        top=lines.index('MOTION')+3
        if len(lines)-top!=self.n:raise ValueError('BVH 帧数不符')
        if not self.neck and np.allclose(self.rot,np.eye(3)):
            with path.open('xb') as f:f.write(self.seed)
            return
        data=np.loadtxt(lines[top:])
        if data.shape!=(self.n,159) or not np.isfinite(data).all():raise ValueError('原动作数据不完整。')
        order=self.info['export_bind']['joint_rotation_orders'][self.info['names'][0]]
        if not np.allclose(data[:,:3],self.j[:,0],atol=2.e-6):raise ValueError('BVH 根位置与预览不符。')
        roots=self.apply(data[:,:3])
        r=self.rot@Rotation.from_euler(order,data[:,3:6],degrees=True).as_matrix()
        angles=np.rad2deg(continuous_angles(Rotation.from_matrix(r).as_euler(order)))
        if not np.allclose(Rotation.from_euler(order,angles,degrees=True).as_matrix(),r,atol=1e-6):raise ValueError('根旋转验证失败。')
        for i in range(self.n):
            if i%10==0:advance(i)
            roots[i,1]+=self.shift(i)
            lines[top+i]=' '.join(f'{a:.9f}' for a in (*roots[i],*angles[i]))+' '+lines[top+i].split(None,6)[6]
        advance(self.n)
        if not current(self.p,'initial'):raise ValueError('工程已更新，导出已取消。')
        if self.neck:
            from .source_bvh import write_channels
            names=self.info['names']
            orders=[self.info['export_bind']['joint_rotation_orders'][name] for name in names]
            local=self.world.copy()
            local[:,0]=r
            for k,parent in enumerate(self.rig['parents']):
                if parent>=0:local[:,k]=self.world[:,parent].swapaxes(1,2)@self.world[:,k]
            a=np.stack([np.degrees(continuous_angles(Rotation.from_matrix(local[:,i]).as_euler(order))) for i,order in enumerate(orders)],1)
            write_channels(path,names,self.rig['parents'],self.rig['rest'],self.rig['ends'],roots,a,orders,self.fps,exclusive=True)
            return
        with path.open('xb') as f:f.write(('\n'.join(lines)+'\n').encode('ascii'))

class Sides:
    def __init__(self,b):
        self.b=b
        fn=C.CDLL(str(Path(__file__).with_name('pitch_render.dylib'))).render
        P,I,F=C.c_void_p,C.c_int,C.c_float
        fn.restype=None;fn.argtypes=[P,I,I,P,I,P,I,F,F,F]
        self.render=fn
    def draw(self,i,yaw=0):
        import cv2
        b=self.b;both=b.pair(i)
        j=b.raw_j[i];axis=basis(j)@Rotation.from_euler('y',yaw,degrees=True).as_matrix()
        origin=j[7:9].mean(0);origin[1]=both[0][0][:,1].min()
        pts=[((v-origin)@axis,(q-origin)@axis) for v,q in both]
        limit=max(.9,max(abs(v[:,2]).max() for v,q in pts))
        y=min(0,min(v[:,1].min() for v,q in pts))
        scale=min(223/limit,560/(max(v[:,1].max() for v,q in pts)-y))
        base=608+scale*y
        out=[]
        for idx,(v,q) in enumerate(pts):
            a=np.zeros((1280,960,3),np.uint8)
            mesh=np.ascontiguousarray(v,dtype='f')
            self.render(a.ctypes.data,960,1280,mesh.ctypes.data,len(mesh),b.faces.ctypes.data,len(b.faces),480,base*2,scale*2)
            a=cv2.resize(a,(480,640),interpolation=cv2.INTER_AREA)
            a[a.max(2)==0]=(21,33,49)
            cv2.line(a,(0,round(base)),(479,round(base)),(85,109,131),1)
            def xy(v):return (round(240+scale*v[2]),round(base-scale*v[1]))
            hip=xy(q[0]);sh=xy(q[[16,17]].mean(0))
            color=(71,230,192) if idx else (255,180,83)
            for t in range(min(sh[1],hip[1])-30,hip[1],10):
                cv2.line(a,(hip[0],t),(hip[0],t+5),(12,19,30),4)
                cv2.line(a,(hip[0],t),(hip[0],t+5),(242,246,251),2)
            for thick,col in [(7,(12,19,30)),(4,color)]:
                cv2.line(a,hip,sh,col,thick,cv2.LINE_AA)
                for pt in (hip,sh):cv2.circle(a,pt,thick+2,col,-1,cv2.LINE_AA)
            out.append((a,lean(both[idx][1]),b.gap(both[idx][0])))
        return out
