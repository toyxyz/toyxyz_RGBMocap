"""Render a live second camera using this frame's already deformed GPU meshes."""
from PySide6.QtCore import QRect, Qt
from PySide6.QtGui import QColor, QPen
from .theme import ui_px


def inset_rect(width, height, size):
    w, h = size
    scale = min(width*.34/w, height*.46/h, ui_px(420)/max(w,h))
    w,h = max(1,round(w*scale)), max(1,round(h*scale))
    return QRect(width-w-ui_px(14), height-h-ui_px(39), w,h)


def draw_inset(view, painter, surfaces):
    shot = view.shot
    area = inset_rect(view.width(), view.height(), shot.size if shot else (4,3))
    outer = area.adjusted(-2,-ui_px(25),2,2)
    camera = shot.project_view(view, (area.width(),area.height())) if shot else None
    painter.save()
    painter.setClipping(False)
    painter.fillRect(outer.adjusted(-1,-1,1,1), QColor('#8192a3'))
    painter.fillRect(outer, QColor('#1a222b'))
    painter.fillRect(area, QColor('#383838'))
    font = painter.font()
    font.setPixelSize(ui_px(11))
    font.setBold(True)
    painter.setFont(font)
    painter.setPen(QColor('#edf4fc'))
    title = QRect(outer.x()+ui_px(7),outer.y(),outer.width()-ui_px(14),ui_px(25))
    painter.drawText(title,Qt.AlignLeft | Qt.AlignVCenter,'Camera')
    if camera is not None:
        x,y = title.right()-1,title.center().y()-4
        painter.setPen(QPen(QColor('#a9cefa'),1.5))
        painter.drawLine(x-8,y+8,x,y)
        painter.drawLine(x-6,y,x,y)
        painter.drawLine(x,y,x,y+6)
    message = ''
    if shot is None:
        message = view.camera_message or 'Loading camera…'
    elif camera is None:
        message = 'Outside the selected take'
    elif not surfaces:
        message = 'No visible mesh'
    else:
        gl = surfaces[0][0].gl
        dpr = view.devicePixelRatioF()
        painter.beginNativePainting()
        try:
            gl.glViewport(round(area.x()*dpr), round((view.height()-area.y()-area.height())*dpr),
                          round(area.width()*dpr),round(area.height()*dpr))
            for renderer,args,kwargs in surfaces:
                renderer.draw(*camera, area.width(), area.height(), *args, **kwargs)
        except (RuntimeError, ValueError) as error:
            message = 'Camera preview unavailable. '+str(error)
        finally:
            gl.glViewport(0,0,round(view.width()*dpr),round(view.height()*dpr))
            painter.endNativePainting()
    if message:
        font.setBold(False)
        painter.setFont(font)
        painter.drawText(area.adjusted(6,5,-6,-5),Qt.AlignCenter | Qt.TextWordWrap,message)
    painter.restore()
    return outer if camera is not None else None
