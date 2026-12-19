"""Lens confirmation before a fixed-camera take. Settings travel with worker jobs."""
from pathlib import Path
import numpy as np
import json
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage,QPixmap
from PySide6.QtWidgets import (QDialog,QVBoxLayout,QHBoxLayout,QLabel,QDoubleSpinBox,QCheckBox,
    QFormLayout,QPushButton,QMessageBox,QSlider,QSizePolicy)
from .lens_geometry import matrix,horizon,pitch_at

class Preview(QLabel):
    def mousePressEvent(self,ev):
        pm=self.pixmap()
        if pm is None:return
        x=ev.position().x()-(self.width()-pm.width())/2
        y=ev.position().y()-(self.height()-pm.height())/2
        if 0<=x<pm.width() and 0<=y<pm.height():self.select(x/pm.width(),y/pm.height())

class LensDialog(QDialog):
    def __init__(self,parent,path,prior,demo=False):
        super().__init__(parent)
        import cv2
        self.cv=cv2
        self.cap=cv2.VideoCapture(str(path))
        self.count=max(1,int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        self.frame=None
        self.setWindowTitle('RGB MoCap Lens   /   01  镜头确认')
        self.resize(925,min(750,self.screen().availableGeometry().height()-60))
        self.setMinimumSize(802,580)
        self.setStyleSheet("""QDialog{background:#101a28} QLabel,QCheckBox{color:#dbe8f5;font-size:14px}
        QPushButton,QDoubleSpinBox{padding:5px 8px;background:#233448;border:1px solid #41566e;color:white;font-size:14px;border-radius:5px}
        QPushButton:hover{background:#38506a} QDoubleSpinBox:disabled{color:#8498ac}
        QSlider::groove:horizontal{height:5px;background:#344b63}
        QSlider::handle:horizontal{width:14px;margin:-5px 0;border-radius:7px;background:#59dfc1}""")
        root=QHBoxLayout(self);root.setContentsMargins(18,18,18,18);root.setSpacing(22)
        left=QVBoxLayout();root.addLayout(left,1)
        self.img=Preview();self.img.setAlignment(Qt.AlignCenter)
        self.img.setSizePolicy(QSizePolicy.Ignored,QSizePolicy.Ignored);self.img.select=self.pick
        left.addWidget(self.img,1)
        self.seek=QSlider(Qt.Horizontal);self.seek.setRange(0,self.count-1)
        self.seek.setValue(min(39,self.count-1) if demo else 0);left.addWidget(self.seek)
        self.legend=QLabel();left.addWidget(self.legend)
        self.read()
        self.h,self.w=self.frame.shape[:2]
        controls=QVBoxLayout();root.addLayout(controls)
        def note(text,big=False):
            q=QLabel(text);q.setFixedWidth(401);q.setWordWrap(True)
            q.setStyleSheet('font-size:21px;font-weight:600' if big else 'font-size:14px;color:#aec3d8')
            controls.addWidget(q);return q
        note('01   确认镜头与地平线',True)
        note('固定镜头  /  GVHMR   ·   蓝色十字为主点，橙线为假设地平线。')
        controls.addSpacing(8)
        grid=QFormLayout();controls.addLayout(grid)
        def field(name,lo,hi,n,suffix):
            box=QDoubleSpinBox();box.setDecimals(2);box.setRange(lo,hi)
            box.setValue(n);box.setSuffix(suffix);box.setKeyboardTracking(False)
            box.setSingleStep(.5 if suffix=='°' else 5)
            grid.addRow(name,box);return box
        start=prior or dict(f=np.hypot(self.w,self.h),cx=self.w/2,cy=self.h/2,pitch=13 if demo else 0,roll=0,mode='manual' if demo else 'auto')
        self.f=field('焦距  f',max(1,self.w*.15),30*max(self.w,self.h),start['f'],' px')
        self.cx=field('主点  X',0,self.w,start['cx'],' px')
        self.cy=field('主点  Y',0,self.h,start['cy'],' px')
        self.pitch=field('总仰角  ↑ 正',-60,60,start['pitch'],'°')
        self.roll=field('地平线倾角  ↘ 正',-35,35,start['roll'],'°')
        self.auto=QCheckBox('方向由模型估计');self.auto.setChecked(start['mode']=='auto');controls.addWidget(self.auto)
        self.measure=note('');self.measure.setStyleSheet('font-size:14px;color:#59dfc1')
        note('可点击画面中已知的地平线，也可以直接填总仰角。墙地交界线通常不等于地平线。没有可靠参照时建议勾选自动估计。')
        if demo:note('示例采用 13° 总仰角试算，约等于原估计 5° 加 8°。该值未经实测。')
        note('默认焦距为画面对角线的像素长度。改焦距或主点后须重新做三维重建。按针孔模型计算，不含镜头畸变。')
        controls.addStretch()
        row=QHBoxLayout();controls.addLayout(row)
        for label,slot in [('默认',self.reset),('取消',self.reject),('确认并看侧面' if demo else '确认镜头',self.accept)]:
            btn=QPushButton(label);btn.setAutoDefault(False);btn.clicked.connect(slot);row.addWidget(btn)
        btn.setStyleSheet('background:#53dcc1;color:#062322;font-weight:bold')
        self.seek.valueChanged.connect(self.read)
        for q in (self.f,self.cx,self.cy,self.pitch,self.roll):q.valueChanged.connect(self.refresh)
        self.auto.toggled.connect(self.refresh);self.refresh()
    def read(self,*args):
        self.cap.set(self.cv.CAP_PROP_POS_FRAMES,self.seek.value())
        ok,image=self.cap.read()
        if ok:self.frame=self.cv.cvtColor(image,self.cv.COLOR_BGR2RGB)
        elif self.frame is None:raise ValueError('无法解码视频，请先选择有效的视频。')
        if hasattr(self,'measure'):self.refresh()
    def values(self):
        return dict(w=self.w,h=self.h,f=self.f.value(),cx=self.cx.value(),cy=self.cy.value(),pitch=self.pitch.value(),roll=self.roll.value(),mode='auto' if self.auto.isChecked() else 'manual')
    def reset(self):
        self.f.setValue(np.hypot(self.w,self.h));self.cx.setValue(self.w/2);self.cy.setValue(self.h/2)
        self.pitch.setValue(0);self.roll.setValue(0);self.auto.setChecked(True)
    def pick(self,x,y):
        k=matrix(self.w,self.h,self.values())
        a=pitch_at(k,x*self.w,y*self.h,self.roll.value())
        if abs(a)>60:return
        self.pitch.setValue(float(a));self.auto.setChecked(False)
    def resizeEvent(self,event):
        super().resizeEvent(event)
        if hasattr(self,'measure'):self.refresh()
    def refresh(self,*args):
        s=self.values();k=matrix(self.w,self.h,s)
        auto=self.auto.isChecked();self.pitch.setEnabled(not auto);self.roll.setEnabled(not auto)
        a=self.frame.copy();w,h=self.w,self.h;t=max(2,round(h/600))
        cx,cy=s['cx'],s['cy'];f=s['f'];cv=self.cv
        hfov=np.degrees(np.arctan(cx/f)+np.arctan((w-cx)/f))
        extra='重建时估计方向'
        if not auto:
            m,n,c=horizon(k,s['pitch'],s['roll'])
            yy=lambda x:round(-(m*x+c)/n)
            cv.line(a,(0,yy(0)),(w-1,yy(w-1)),(255,176,65),t,cv.LINE_AA)
            extra='主点处地平线 Y = %d px'%yy(cx)
        cv.drawMarker(a,(round(cx),round(cy)),(79,205,255),cv.MARKER_CROSS,12*t,t)
        self.measure.setText(f'水平视场 {hfov:.1f}°   ·   {extra}')
        self.legend.setText(f'{w} × {h}     /     第 {self.seek.value()+1} 帧')
        image=QImage(a.data,w,h,a.strides[0],QImage.Format_RGB888)
        self.img.setPixmap(QPixmap.fromImage(image.scaled(self.img.size(),Qt.KeepAspectRatio,Qt.SmoothTransformation)))

def source(w):
    return w.project/'input.mp4' if w.project and (w.project/'input.mp4').is_file() else w.video_path
def active(w):
    if w.model_choice.currentData()!='gvhmr':return None
    return getattr(w,'lens_config',None) if getattr(w,'lens_key',None)==str(w.video_path) else None
def confirm(w,demo=False,force=False):
    if w.busy:return False
    path=source(w)
    if not path:
        w.status.setText('请先打开视频或工程。');return False
    if w.model_choice.currentData()!='gvhmr':
        w.status.setText('镜头确认仅用于固定机位 GVHMR。');return False
    prior=active(w)
    if prior and not force:return True
    w.stop_playback()
    try:
        d=LensDialog(w,path,prior,demo)
        try:
            if not d.exec():return False
            w.lens_config=d.values();w.lens_key=str(w.video_path)
            w.status.setText('镜头已确认。焦距或主点变更将在下一次重建时使用。')
            return True
        finally:d.cap.release();d.deleteLater()
    except Exception as exc:
        QMessageBox.warning(w,'镜头确认失败',str(exc));return False
