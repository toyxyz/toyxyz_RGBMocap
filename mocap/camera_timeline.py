"""A camera row in media time, with edits stored in take frames."""
from bisect import bisect_left
from dataclasses import dataclass
from math import ceil
from PySide6.QtCore import Qt, QPointF, QRectF
from PySide6.QtGui import QColor, QPolygonF
from .theme import theme_color, ui_px


@dataclass
class CameraDrag:
    edge: int
    anchor: int
    length: int = 0
    target: int | None = None


class CameraTrack:
    def __init__(self,shot,offset):
        self.sequence = shot.sequence
        self.shot = shot
        self.offset = offset
        self.drag = None
        seq = self.sequence
        self.handles = seq.edges[1:-1]
        if seq.has_clip(0):
            self.handles.insert(0,0)
        if seq.has_clip(seq.edges[-2]):
            self.handles.append(seq.count)
        self.handles = [i for i in self.handles if self.can_move(i)]

    def can_move(self,edge,slide=False):
        low,high = self.sequence.edge_range(edge,slide)
        return low<high

    def media_frame(self,i,fps):
        # Invert index() with its tolerance expressed in take frames.
        return ceil((self.shot.start-self.offset+(i-1.e-6)/self.shot.fps)*fps)

    def index(self,frame,fps):
        return self.shot.index(self.offset+frame/fps)

    def tooltip(self,frame,fps):
        i = self.index(frame,fps)
        seq = self.sequence
        if not 0<=i<seq.count:
            return 'Outside the selected take'
        return seq.label(i)+'\nDrag the clip to move it or an edge to change IN or OUT. Right-click to edit.'

    def edge_x(self,slider,i):
        frame = self.media_frame(i,slider.fps)
        if i==self.sequence.count and frame==slider.maximum()+1:
            frame -= 1
        return slider.frame_x(frame)

    def edge_at(self,slider,x):
        best,limit = None,ui_px(6)
        n = bisect_left(self.handles,x,key=lambda i:self.edge_x(slider,i))
        for i in self.handles[max(0,n-1):n+1]:
            px = self.edge_x(slider,i)
            distance = abs(px-x)
            if slider.LEFT<=px<=slider.width()-slider.RIGHT and distance<=limit:
                best,limit = i,distance
        return best

    def hit(self,slider,event):
        if self.shot.guide_error:
            return None
        frame = slider._position(event)
        edge = self.edge_at(slider,event.position().x())
        if edge is not None:
            return CameraDrag(edge,frame)
        i = self.index(frame,slider.fps)
        if 0<=i<self.sequence.count:
            start,end = self.sequence.segment(i)
            if self.sequence.has_clip(start) and self.can_move(start,slide=True):
                return CameraDrag(start,frame,end-start)

    def move(self,slider,frame):
        drag = self.drag
        target = self.index(frame,slider.fps)
        if drag.length:
            if drag.target is None and abs(slider.frame_x(frame)-slider.frame_x(drag.anchor))<ui_px(4):
                return
            target += drag.edge-self.index(drag.anchor,slider.fps)
        elif frame==drag.anchor:
            target = drag.edge
        elif frame==slider.maximum() and self.media_frame(self.sequence.count,slider.fps)==frame+1:
            target = self.sequence.count
        low,high = self.sequence.edge_range(drag.edge,slide=bool(drag.length))
        drag.target = max(low,min(high,target))
        slider.update()

    def paint_drag(self,p,slider):
        drag = self.drag
        if drag.target is None:
            return
        edge,target = drag.edge,drag.target
        a = self.edge_x(slider,target+drag.length if drag.length else edge)
        b = self.edge_x(slider,target)
        h = slider.TRACK_HEIGHT
        y = slider._fixed_contact_y()-h
        p.save()
        p.setClipRect(QRectF(slider.LEFT,y,slider.width()-slider.RIGHT-slider.LEFT,h))
        p.fillRect(QRectF(min(a,b),y,abs(b-a),h),QColor(208,181,255,90))
        p.fillRect(QRectF(b-1,y,2,h),QColor('#ffcd75'))
        frame = self.media_frame(target,slider.fps)
        if drag.length:
            p.fillRect(QRectF(a-1,y,2,h),QColor('#ffcd75'))
            text = f'IN {frame+1}   OUT {self.media_frame(target+drag.length,slider.fps)}'
        elif target==0 or edge==0:
            text = f'IN {frame+1}'
        elif target==self.sequence.count or edge==self.sequence.count:
            text = f'OUT {frame}'
        else:
            text = f'OUT {frame}   IN {frame+1}'
        width = p.fontMetrics().horizontalAdvance(text)+ui_px(12)
        x = b+3 if b+width+3<=slider.width()-slider.RIGHT else b-width-3
        rect = QRectF(x,y,width,h)
        p.fillRect(rect,QColor('#382955'))
        p.setPen(QColor('white'))
        p.drawText(rect,Qt.AlignCenter,text)
        p.restore()

    def paint(self,p,slider):
        seq = self.sequence
        h = slider.TRACK_HEIGHT
        y = slider._fixed_contact_y()-h
        left,right = slider.LEFT,slider.width()-slider.RIGHT
        p.save()
        p.setPen(QColor(theme_color('#aaaaaa')))
        p.drawText(QRectF(ui_px(8),y,left-ui_px(12),h),Qt.AlignVCenter,'Camera')
        p.setClipRect(QRectF(left,y,max(1,right-left),h))
        def x(i):
            return slider.frame_x(self.media_frame(i,slider.fps))
        for a,b in zip(seq.edges,seq.edges[1:]):
            l,r = max(left,x(a)),min(right,x(b))
            if r<=l:
                continue
            tint = QColor('#9670cf' if seq.active(a) else '#6289ad')
            tint.setAlpha(96)
            p.fillRect(QRectF(l,y+2,r-l,h-5),tint)
            frames,angle = seq.moves.get(a,(0,0))
            if frames:
                end = x(min(b-1,a+frames))
                p.setPen(Qt.NoPen)
                p.setBrush(QColor(192,163,252,95))
                p.drawPolygon(QPolygonF([QPointF(x(a),y+h-3),QPointF(end,y+2),QPointF(end,y+h-3)]))
            width = int(r-l-ui_px(18))
            if width>0:
                p.setPen(QColor(theme_color('#e9e1fa','#372654')))
                label = seq.name(a)+(f'  {angle:+g}°' if angle else '')
                text = p.fontMetrics().elidedText(label,Qt.ElideRight,width)
                p.drawText(QRectF(l+ui_px(9),y,width,h-4),Qt.AlignVCenter,text)
        grip = QColor(theme_color('#ceb4ff','#61318d'))
        for i in self.handles:
            cx = self.edge_x(slider,i)
            if left<=cx<=right:
                p.fillRect(QRectF(cx-1,y+2,2,h-5),grip)
                p.fillRect(QRectF(cx-ui_px(4),y+2,ui_px(8),ui_px(4)),grip)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(theme_color('#ffcd75','#ab5500')))
        d = ui_px(4)
        cy = y+h-d-1
        for i in seq.lens_frames:
            cx = x(i)
            if left-d<=cx<=right+d:
                p.drawPolygon(QPolygonF([QPointF(cx-d,cy),QPointF(cx,cy-d),
                                         QPointF(cx+d,cy),QPointF(cx,cy+d)]))
        p.restore()
