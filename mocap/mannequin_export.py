"""Offscreen, source-sized mannequin capture for Track Camera and its inset."""

from bisect import bisect_left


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


class MannequinCapture:
    def __init__(self, view):
        self.view = view
        shot = view.shot
        if shot is None:
            raise ValueError('Wait for the camera track to load before exporting.')
        w,h = shot.size
        scale = min(1.,3840/w,2160/h)
        self.size = tuple(max(2,round(value*scale/2)*2) for value in (w,h))
        self.buffer = self.renderer = None

    def surface(self):
        from PySide6.QtGui import QColor
        v = self.view
        missing = 'Use Prepare Preview to load the mannequin mesh.'
        if v.people_mode:
            for take,i in v.scene_actors():
                if take.project != v.shot.project:
                    continue
                tint = QColor(v.scene_colors.get(take.ident,'#b5b5b5'))
                if take.native_required or 'native' in take.arrays:
                    if not take.raw_asset or 'native' not in take.arrays:
                        raise ValueError(missing)
                    return take.raw_asset['raw_asset'],take.arrays['native'][i],None,True,take.transform,tint
                if 'mesh' not in take.arrays:
                    raise ValueError(missing)
                return take.asset,take.arrays['mesh'][i],None,False,take.transform,tint
        elif v.single_actor_visible:
            i = v.shot.index(v.scene_time)
            if v.native_required or v.native_vertices is not None:
                if not v.raw_asset or v.native_vertices is None:
                    raise ValueError(missing)
                return v.raw_asset['raw_asset'],v.native_vertices[i],None,True,None,v.body_color
            if v.mesh_frames is None:
                raise ValueError(missing)
            return v.mesh_asset,v.mesh_frames[i],v.mesh_binding,False,None,v.body_color
        raise ValueError('Show the selected mannequin in the Track tab before exporting.')

    def render(self):
        from PySide6.QtOpenGL import QOpenGLFramebufferObject, QOpenGLFramebufferObjectFormat
        from .mesh_gl import MeshRenderer
        from .bound_mesh_gl import BoundMeshRenderer
        from .rig_gl import RigRenderer
        v = self.view
        camera = v.shot.project_view(v,self.size)
        if camera is None or not v.isValid():
            raise ValueError('The tracked camera or 3D viewport is unavailable.')
        asset,frame,binding,native,transform,tint = self.surface()
        if asset is None or frame is None:
            raise ValueError('Use Prepare Preview to load the mannequin mesh.')
        w,h = self.size
        v.makeCurrent()
        try:
            if self.renderer is None:
                cls = RigRenderer if native else BoundMeshRenderer if binding is not None else MeshRenderer
                self.renderer = cls()
                fmt = QOpenGLFramebufferObjectFormat()
                fmt.setAttachment(QOpenGLFramebufferObject.CombinedDepthStencil)
                fmt.setSamples(4)
                self.buffer = QOpenGLFramebufferObject(w,h,fmt)
            if not self.buffer.isValid() or not self.buffer.bind():
                raise RuntimeError('Cannot allocate a framebuffer for camera export.')
            r = self.renderer
            gl = r.gl
            gl.glViewport(0,0,w,h)
            gl.glDisable(0x0C11)  # GL_SCISSOR_TEST
            gl.glClearColor(56/255.,56/255.,56/255.,1.)
            gl.glClear(0x4000)  # GL_COLOR_BUFFER_BIT
            r.load(asset)
            if binding is not None:
                r.bind_skin(binding)
            r.deform(frame,v.index)
            r.draw(*camera,w,h,(tint.redF(),tint.greenF(),tint.blueF()),transform=transform)
            image = self.buffer.toImage()
            if image.isNull():
                raise RuntimeError('Cannot capture the tracked mannequin.')
            return image
        finally:
            if self.buffer is not None:
                self.buffer.release()
            if self.renderer is not None:
                dpr = v.devicePixelRatioF()
                self.renderer.gl.glViewport(0,0,round(v.width()*dpr),round(v.height()*dpr))
            v.doneCurrent()

    def close(self):
        if self.renderer is not None:
            self.view.makeCurrent()
            try:
                self.buffer = None
                self.renderer.close()
                self.renderer = None
            finally:
                self.view.doneCurrent()
