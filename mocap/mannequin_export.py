"""Offscreen, source-sized mannequin capture for Track Camera and its inset."""

from bisect import bisect_left
from typing import NamedTuple


def tracked_range(shot, first, end, offset, fps):
    """Intersect [first, end) with the take using its presentation clock."""
    frames = range(first,end)
    def sample(frame):
        return shot.index(offset+frame/fps)
    start = first+bisect_left(frames,0,key=sample)
    stop = first+bisect_left(frames,shot.count,key=sample)
    if start>=stop:
        raise ValueError('The timeline trim is outside the tracked take.')
    return start,stop


class Surface(NamedTuple):
    asset: dict
    frame: object
    binding: object
    native: bool
    transform: object
    tint: object
    key: tuple


def selected_surface(v):
    """Resolve the selected source once for the live camera and both exports."""
    from PySide6.QtGui import QColor
    hidden = 'Show the selected mannequin in the Track tab.'
    if v.people_mode:
        selected = next(((take,i) for take,i in v.scene_actors() if take.project==v.shot.project),None)
        if selected is None:
            raise ValueError(hidden)
        take,i = selected
        tint = QColor(v.scene_colors.get(take.ident,'#b5b5b5'))
        transform = take.transform
        native = take.native_required or 'native' in take.arrays
        frames = take.arrays.get('native' if native else 'mesh')
        asset = take.raw_asset if native else take.asset
        binding = None
    else:
        if not v.single_actor_visible:
            raise ValueError(hidden)
        i = v.shot.index(v.scene_time)
        if not 0<=i<v.shot.count:
            raise ValueError('Outside the selected take.')
        tint,transform = v.body_color,None
        native = v.native_required or v.native_vertices is not None
        frames = v.native_vertices if native else v.mesh_frames
        asset = v.raw_asset if native else v.mesh_asset
        binding = None if native else v.mesh_binding
    if native and asset is not None:
        asset = asset.get('raw_asset')
    if asset is None or frames is None or not 0<=i<len(frames):
        raise ValueError('Use Prepare Preview to load the mannequin mesh.')
    return Surface(asset,frames[i],binding,native,transform,tint,(id(frames),i))


class CameraMesh:
    """A private renderer for the same selected mesh in preview and export."""
    def __init__(self,view):
        self.sport = view.camera_style=='Sport'
        self.template = view.shot.sport_template if self.sport else None
        self.renderer = None

    def prepare(self,sample):
        from .mesh_gl import MeshRenderer
        from .bound_mesh_gl import BoundMeshRenderer
        from .rig_gl import RigRenderer
        asset = sample.asset
        cls = RigRenderer if sample.native else BoundMeshRenderer if sample.binding is not None else MeshRenderer
        if type(self.renderer) is not cls or self.renderer.asset_key!=asset['key']:
            self.close()
            if self.sport:
                from .sport_material import attach,garment_coordinates
                rest = garment_coordinates(asset,self.template)
            r = cls()
            try:
                r.load(asset)
                if self.sport:
                    attach(r,rest)
            except Exception:
                r.close()
                raise
            self.renderer = r
        r = self.renderer
        if sample.binding is not None:
            r.bind_skin(sample.binding)
        r.deform(sample.frame,sample.key)
        return r

    def draw(self,camera,size,sample):
        tint = sample.tint
        self.renderer.draw(*camera,*size,(tint.redF(),tint.greenF(),tint.blueF()),transform=sample.transform)

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None


class MannequinCapture:
    def __init__(self, view):
        self.view = view
        shot = view.shot
        if shot is None:
            raise ValueError('Wait for the camera track to load before exporting.')
        self.mesh = CameraMesh(view)
        w,h = shot.size
        scale = min(1.,3840/w,2160/h)
        self.size = tuple(max(2,round(value*scale/2)*2) for value in (w,h))
        self.buffer = None

    def render(self):
        from PySide6.QtOpenGL import QOpenGLFramebufferObject, QOpenGLFramebufferObjectFormat
        v = self.view
        camera = v.shot.project_view(v,self.size)
        if camera is None or not v.isValid():
            raise ValueError('The tracked camera or 3D viewport is unavailable.')
        sample = selected_surface(v)
        w,h = self.size
        v.makeCurrent()
        try:
            r = self.mesh.prepare(sample)
            if self.buffer is None:
                fmt = QOpenGLFramebufferObjectFormat()
                fmt.setAttachment(QOpenGLFramebufferObject.CombinedDepthStencil)
                fmt.setSamples(4)
                self.buffer = QOpenGLFramebufferObject(w,h,fmt)
            if not self.buffer.isValid() or not self.buffer.bind():
                raise RuntimeError('Cannot allocate a framebuffer for camera export.')
            gl = r.gl
            gl.glViewport(0,0,w,h)
            gl.glDisable(0x0C11)  # GL_SCISSOR_TEST
            gl.glClearColor(56/255.,56/255.,56/255.,1.)
            gl.glClear(0x4000)  # GL_COLOR_BUFFER_BIT
            self.mesh.draw(camera,self.size,sample)
            image = self.buffer.toImage()
            if image.isNull():
                raise RuntimeError('Cannot capture the tracked mannequin.')
            return image
        finally:
            if self.buffer is not None:
                self.buffer.release()
            if self.mesh.renderer is not None:
                dpr = v.devicePixelRatioF()
                self.mesh.renderer.gl.glViewport(0,0,round(v.width()*dpr),round(v.height()*dpr))
            v.doneCurrent()

    def close(self):
        if self.mesh.renderer is not None or self.buffer is not None:
            self.view.makeCurrent()
            try:
                self.buffer = None
                self.mesh.close()
            finally:
                self.view.doneCurrent()
