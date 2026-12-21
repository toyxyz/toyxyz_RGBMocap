from pathlib import Path
from PySide6.QtCore import QTimer,Qt
from PySide6.QtGui import QImage,QPixmap
from PySide6.QtWidgets import (QApplication,QDialog,QLabel,QVBoxLayout,QHBoxLayout,
    QSlider,QPushButton,QDoubleSpinBox,QSpinBox,QCheckBox,QMessageBox,QFileDialog,
    QSizePolicy,QProgressDialog,QComboBox)
from .pitch import Pitch,Sides

def show_pitch(w,first=False):
    if w.busy or w.contact_saving or w.project is None or w._pear_active:
        QMessageBox.information(w,'视角校正','请先载入已完成重建的单人 GVHMR 工程。')
        return
    w.stop_playback()
    progress=QProgressDialog('正在读取初始骨架和相机方向…','取消',0,0,w)
    progress.setWindowTitle('视角校正');progress.setWindowModality(Qt.WindowModal)
    progress.setMinimumDuration(0);progress.show()
    def cancel():
        QApplication.processEvents()
        return progress.wasCanceled()
    try:
        b=Pitch(w.project,cancel)
        if progress.wasCanceled():return
        progress.close()
        from .lens_ui import active
        from .lens_geometry import angles,correction,matrix
        import numpy as np
        cfg=active(w)
        R=np.array(b.cam['world_to_camera'])[:3,:3]
        p,r=angles(R)
        if cfg:
            state=__import__('json').loads((b.p/'project.json').read_text())
            k=matrix(state['width'],state['height'],cfg)
            if not np.allclose(k,b.cam['K'],rtol=0,atol=.02):
                QMessageBox.information(w,'请先重新重建','焦距或主点已改变，请点击 Reconstruct 3D 生成新的透视结果。')
                return
            if cfg['mode']=='manual':
                b.extra=correction(R,cfg['pitch'],cfg['roll'])
        b.confirmed=float(angles(R@b.extra.T)[0])
        d=PitchDialog(w,b,min(39,b.n-1) if first else w.slider.value(),0)
        try:d.exec()
        finally:d.timer.stop();d.cap.release();d.deleteLater()
    except Exception as exc:
        if not progress.wasCanceled():QMessageBox.warning(w,'无法打开视角校正',str(exc))
    finally:progress.close();progress.deleteLater()

class PitchDialog(QDialog):
    def __init__(self,parent,b,index,angle):
        super().__init__(parent)
        import cv2
        self.b=b;self.views=Sides(b);self.cv=cv2
        self.cap=cv2.VideoCapture(str(b.p/'input.mp4'));self.last=-1;self.src=None
        self.setWindowTitle('RGB MoCap Lens   /   02  视角与体态')
        screen=self.screen().availableGeometry()
        self.resize(min(1170,screen.width()-40),min(850,screen.height()-60))
        self.setMinimumSize(890,590)
        self.setStyleSheet("""QDialog{background:#0c131e}
        QLabel,QCheckBox{color:#dbe6f5;font-size:14px}
        QPushButton,QSpinBox,QDoubleSpinBox,QComboBox{padding:6px 10px;background:#223246;
        color:#eff8ff;border:1px solid #40576e;border-radius:6px;font-size:14px}
        QPushButton:hover{background:#38506a}
        QSlider::groove:horizontal{height:5px;background:#344b63}
        QSlider::handle:horizontal{width:14px;margin:-5px 0;border-radius:7px;background:#59dfc1}""")
        layout=QVBoxLayout(self);layout.setContentsMargins(18,16,18,16);layout.setSpacing(11)
        def row():
            r=QHBoxLayout();r.setSpacing(10);layout.addLayout(r);return r
        def btn(r,label,slot):
            q=QPushButton(label);q.setAutoDefault(False);q.clicked.connect(slot);r.addWidget(q);return q
        top=row();heading=QLabel('视角与体态');heading.setStyleSheet('font-size:22px;font-weight:600')
        top.addWidget(heading);top.addStretch()
        top.addWidget(QLabel(f'初始重建    /    基准仰角 {b.confirmed:+.2f}°    /    正交侧视    ·    全片试调'))
        panes=QHBoxLayout();layout.addLayout(panes,1)
        self.img=[];self.notes=[]
        for name,color,factor in [('原视频','#aac6e7',3),('原始侧面','#ffb454',4),('补偿后','#47e6c0',4)]:
            col=QVBoxLayout();panes.addLayout(col,factor)
            t=QLabel(name);t.setAlignment(Qt.AlignCenter);t.setStyleSheet('font-size:17px;font-weight:600;color:'+color);col.addWidget(t)
            view=QLabel();view.setStyleSheet('background:#152131');view.setAlignment(Qt.AlignCenter)
            view.setSizePolicy(QSizePolicy.Ignored,QSizePolicy.Ignored);col.addWidget(view,1);self.img.append(view)
            note=QLabel();note.setAlignment(Qt.AlignCenter);col.addWidget(note);self.notes.append(note)
        self.seek=QSlider(Qt.Horizontal);self.seek.setRange(0,b.n-1);self.seek.setValue(index);layout.addWidget(self.seek)
        nav=row();self.play=btn(nav,'播放',self.toggle)
        btn(nav,'上一帧',lambda:self.seek.setValue(self.seek.value()-1))
        btn(nav,'下一帧',lambda:self.seek.setValue(self.seek.value()+1))
        self.number=QSpinBox();self.number.setRange(1,b.n);self.number.setValue(self.seek.value()+1);self.number.setKeyboardTracking(False)
        nav.addWidget(self.number);nav.addWidget(QLabel(f'/ {b.n} 帧'))
        self.speed=QComboBox();self.speed.addItems(['原速','半速','1/4 倍速']);nav.addWidget(self.speed)
        nav.addStretch()
        self.keep=QCheckBox('保留最低脚底高度');self.keep.setChecked(False);nav.addWidget(self.keep)
        self.save=btn(nav,'另存校正 BVH',self.save_file)
        self.save.setStyleSheet('background:#53dcc1;color:#062322;font-weight:bold')
        adjust=row();adjust.addWidget(QLabel('额外微调'))
        self.slide=QSlider(Qt.Horizontal);self.slide.setRange(-150,150);self.slide.setValue(angle*10);adjust.addWidget(self.slide,1)
        self.angle=QDoubleSpinBox();self.angle.setRange(-15,15);self.angle.setDecimals(1);self.angle.setSingleStep(.5)
        self.angle.setSuffix('°');self.angle.setValue(angle);self.angle.setKeyboardTracking(False);adjust.addWidget(self.angle)
        for val in (0,-2,2):
            btn(adjust,'微调归零' if not val else f'{val:+d}°',lambda checked=False,k=val:self.angle.setValue(k))
        body=row()
        self.neck=QCheckBox('头颈与上背调整');self.neck.setChecked(True);body.addWidget(self.neck)
        self.power=QSlider(Qt.Horizontal);self.power.setRange(0,100);self.power.setValue(80)
        self.power.setTracking(False);body.addWidget(self.power,1)
        self.amount=QLabel('80%');body.addWidget(self.amount)
        self.neck.toggled.connect(self.redraw);self.power.valueChanged.connect(self.redraw)
        tip=QLabel('取消勾选可单看镜头效果。仰角微调叠加在确认值上。体态和脚底选项仅影响右侧预览和面板另存的 BVH。')
        tip.setStyleSheet('color:#9fb6ce;font-size:13px');tip.setWordWrap(True);layout.addWidget(tip)
        self.timer=QTimer(self);self.timer.timeout.connect(self.tick)
        self.speed.currentIndexChanged.connect(self.rate);self.rate()
        self.seek.valueChanged.connect(self.seek_to)
        self.number.valueChanged.connect(lambda n:self.seek.setValue(n-1))
        self.slide.valueChanged.connect(lambda n:self.angle.setValue(n/10))
        self.angle.valueChanged.connect(self.update_angle);self.keep.toggled.connect(self.redraw)
        QTimer.singleShot(0,self.redraw)
    def rate(self,*args):
        self.timer.setInterval(max(1,round(1000*(2**self.speed.currentIndex())/self.b.fps)))
    def toggle(self):
        if self.timer.isActive():self.timer.stop();self.play.setText('播放')
        else:self.timer.start();self.play.setText('暂停')
    def tick(self):
        self.seek.setValue((self.seek.value()+1)%self.b.n)
    def update_angle(self,a):
        self.slide.setValue(round(a*10));self.redraw()
    def seek_to(self,i):
        self.number.setValue(i+1);self.redraw()
    def resizeEvent(self,e):
        super().resizeEvent(e)
        if hasattr(self,'timer'):self.redraw()
    def redraw(self,*args):
        b=self.b;i=self.seek.value();b.set(self.angle.value(),self.keep.isChecked())
        strength=self.power.value() if self.neck.isChecked() else 0
        b.posture(strength);self.amount.setText(f'{strength}%')
        if self.last!=i:
            if self.last+1!=i:self.cap.set(self.cv.CAP_PROP_POS_FRAMES,i)
            ok,fr=self.cap.read();self.last=i
            self.src=self.cv.cvtColor(fr,self.cv.COLOR_BGR2RGB) if ok else None
        def paint(view,img):
            if img is None:view.setText('缺少原片');return
            pix=QImage(img.data,img.shape[1],img.shape[0],img.strides[0],QImage.Format_RGB888)
            view.setPixmap(QPixmap.fromImage(pix.scaled(view.size(),Qt.KeepAspectRatio,Qt.SmoothTransformation)))
        paint(self.img[0],self.src)
        self.notes[0].setText(f'{i/b.fps:.2f} 秒   ·   {b.fps:g} fps')
        for k,(img,a,h) in enumerate(self.views.draw(i),1):
            paint(self.img[k],img)
            name='后倾' if a>=0 else '前倾'
            self.notes[k].setText(f'{name} {abs(a):.1f}°    ·    两脚高差 {h:.1f} cm')
    def save_file(self):
        if self.timer.isActive():self.toggle()
        file,_=QFileDialog.getSaveFileName(self,'另存全片 BVH',str(Path.home()/f'Lens_{self.b.confirmed+self.b.degrees:+.1f}_Neck{self.b.neck}.bvh'),'BVH (*.bvh)',options=QFileDialog.DontConfirmOverwrite)
        if not file:return
        path=Path(file)
        if path.suffix.lower()!='.bvh':path=Path(file+'.bvh')
        bar=QProgressDialog('正在计算全片，原工程保持不变…','取消',0,self.b.n,self)
        bar.setAutoReset(False);bar.setWindowModality(Qt.WindowModal);bar.setMinimumDuration(0)
        def advance(n):
            bar.setValue(n)
            if bar.wasCanceled():raise InterruptedError()
        try:
            self.b.export(path,advance);bar.close()
            QMessageBox.information(self,'导出完成',str(path))
        except InterruptedError:pass
        except Exception as exc:QMessageBox.warning(self,'未导出',str(exc))
        finally:bar.close()
