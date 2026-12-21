"""Optional camera guides, independent of the motion and correction tracks."""
from PySide6.QtWidgets import QWidget,QVBoxLayout,QSlider,QHBoxLayout,QComboBox,QSpinBox,QPushButton,QLabel
from PySide6.QtCore import Qt
from .shot_stabilizer import FOCUS
from .camera_sequence_ui import SequenceControls


def percent_slider(value,tooltip):
    slider = QSlider(Qt.Horizontal)
    slider.setRange(0,100)
    slider.setValue(value)
    slider.setTracking(False)
    slider.setMinimumWidth(75)
    slider.setToolTip(tooltip)
    label = QLabel(f'{value}%')
    label.setMinimumWidth(label.fontMetrics().horizontalAdvance('100%')+3)
    slider.sliderMoved.connect(lambda n:label.setText(f'{n}%'))
    return slider,label


class ShotControls(QWidget):
    def __init__(self,w):
        super().__init__()
        self.w = w
        self.binding = False
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0,0,0,0)
        layout.setSpacing(0)
        self.sequence = SequenceControls(w)
        layout.addWidget(self.sequence)
        tools = QHBoxLayout()
        tools.setContentsMargins(8,4,8,4)
        tools.setSpacing(6)
        layout.addLayout(tools)
        self.style_choice = QComboBox()
        self.style_choice.addItems(['Original','Sport'])
        self.style_choice.setAccessibleName('Camera mannequin style')
        self.style_choice.setToolTip('Choose the selected person’s appearance in the camera inset, Track Camera and camera MP4. Sport applies an opaque athletic top and shorts directly to the original mesh.')
        self.style_choice.currentIndexChanged.connect(self.style_changed)
        self.style_choice.setCurrentText('Sport')
        tools.addWidget(self.style_choice)
        self.follow = QComboBox()
        self.follow.addItem('Video / Keys','Auto')
        for name in FOCUS:
            if name!='Auto':
                self.follow.addItem(name,name)
        self.follow.setToolTip('Follow this point for the whole take. Video / Keys restores the estimated shot and your framing keys.')
        self.pick = QPushButton('Pick')
        self.pick.setCheckable(True)
        self.pick.setToolTip('Click a point on the mannequin in the main view or inset. It snaps to the nearest body segment.')
        self.follow_row = QWidget()
        layout.addWidget(self.follow_row)
        movement = QHBoxLayout(self.follow_row)
        movement.setContentsMargins(8,2,8,4)
        movement.setSpacing(6)
        self.framing = QComboBox()
        self.framing.addItems(['Pan only','Center','Zoom'])
        self.framing.setToolTip('Pan only keeps the point at its initial screen position. Center moves it to the middle. Both preserve video scale. Zoom lets you choose a close-up.')
        self.anchor_xy = [QSpinBox(),QSpinBox()]
        for axis,control in zip('XY',self.anchor_xy):
            control.setRange(0,100)
            control.setPrefix(axis+' ')
            control.setSuffix('%')
            control.setKeyboardTracking(False)
            control.setToolTip('Screen position of the tracked point from the left (X) or top (Y). Move the framing without zooming.')
            control.valueChanged.connect(self.apply)
        self.ease,self.ease_percent = percent_slider(60,
            'How softly the camera follows the point. 0 follows every movement exactly. The animation stays unchanged.')
        self.size_cm = QSpinBox()
        self.size_cm.setRange(10,600)
        self.size_cm.setSuffix(' cm')
        self.size_cm.setValue(85)
        self.size_cm.setKeyboardTracking(False)
        self.size_cm.setToolTip('Vertical span at the tracked point. Try Head at 85 cm for a close-up or Hips at 260 cm for dancing.')
        self.smooth,self.percent = percent_slider(65,
            'Stabilize the video camera path and rotation only. 0 uses raw motion. Higher values smooth longer movements. Release to apply.')
        for widget in (QLabel('Follow'),self.follow,self.pick,QLabel('Camera smooth'),self.smooth,self.percent):
            tools.addWidget(widget)
        for widget in (QLabel('Framing'),self.framing,*self.anchor_xy,self.size_cm,QLabel('Follow ease'),self.ease,self.ease_percent):
            movement.addWidget(widget)
        self.follow.currentIndexChanged.connect(self.apply)
        self.framing.currentIndexChanged.connect(self.apply)
        self.ease.valueChanged.connect(self.apply)
        self.size_cm.valueChanged.connect(self.apply)
        self.smooth.valueChanged.connect(self.apply)
        self.pick.toggled.connect(self.picking)
        w.motion_view.focus_picked.connect(self.picked)
        self.key_row = QWidget()
        layout.addWidget(self.key_row)
        row = QHBoxLayout(self.key_row)
        row.setContentsMargins(8,2,8,4)
        row.setSpacing(5)
        self.note = QLabel()
        self.note.setToolTip('Estimated uses the original ExMR camera poses. Low confidence means few body landmarks are reliable. Guided uses your focus keys.')
        self.focus = QComboBox()
        self.focus.addItems(list(FOCUS))
        self.focus.setToolTip('Aim at a body part for a close-up. Auto returns to estimated framing.')
        self.span = QSpinBox()
        self.span.setRange(10,600)
        self.span.setSuffix(' cm')
        self.span.setValue(60)
        self.span.setToolTip('Vertical span at the focus point. Smaller numbers zoom in.')
        self.focus.currentTextChanged.connect(lambda name:self.span.setEnabled(name!='Auto'))
        self.span.setEnabled(False)
        save = QPushButton('Set key')
        save.setToolTip('Save framing at this frame. Add a second key to animate between them. Outside the keys the camera uses Auto.')
        save.clicked.connect(lambda:self.change((self.focus.currentText(),self.span.value())))
        self.remove = QPushButton('Delete key')
        self.remove.clicked.connect(lambda:self.change(None))
        self.list = QComboBox()
        self.list.setPlaceholderText('Jump to key')
        self.list.setToolTip('Jump to a saved camera key.')
        self.list.activated.connect(self.jump)
        for widget in (self.note,self.focus,self.span,save,self.remove,self.list):
            row.addWidget(widget)
        row.addStretch()
        self.hide()
        w.video_view.frame_presented.connect(self.refresh)

    def style_changed(self,index):
        view = self.w.motion_view
        view.camera_style = self.style_choice.itemText(index) if index else None
        if not view.camera_style:
            view.release_camera_body()
        view.update()

    def picking(self,enabled):
        view = self.w.motion_view
        view.picking_focus = enabled
        if enabled:
            self.w.stop_playback()
            view.setCursor(Qt.CrossCursor)
            self.w.status.setText('Click the mannequin to follow a point. Right-click to cancel.')
        else:
            view.unsetCursor()
            self.w.status.setText('')

    def picked(self,pos):
        shot = self.w.motion_view.shot
        if pos is None or shot is None:
            self.pick.setChecked(False)
            return
        point = shot.pick(self.w.motion_view,pos)
        if point is None:
            self.w.status.setText('Click closer to the mannequin, or right-click to cancel.')
            return
        self.pick.setChecked(False)
        self.apply(point=point)

    def apply(self,*args,point=None):
        w = self.w
        shot = w.motion_view.shot
        if self.binding or not shot:
            return
        if getattr(w,'_preview_export',None):
            self.bind(shot)
            return
        follow = 'Custom' if point is not None else self.follow.currentData()
        changed = point is not None or follow!=shot.follow
        framing = 'Pan only' if changed else self.framing.currentText()
        anchor = shot.anchor
        if self.sender() in self.anchor_xy:
            anchor = tuple(c.value()*.01 if c is self.sender() else x
                           for c,x in zip(self.anchor_xy,shot.anchor))
        if follow!='Auto' and framing=='Pan only' and (changed or framing!=shot.framing):
            anchor = shot.pan_anchor(w.motion_view,follow,point or shot.point)
        try:
            shot.configure(follow,self.size_cm.value(),self.smooth.value(),point or shot.point,
                           framing=framing,anchor=anchor,ease=self.ease.value())
        except OSError as error:
            self.bind(shot)
            w.status.setText('Cannot save camera framing: '+str(error))
            return
        self.sync_controls(shot)
        self.refresh()
        w.motion_view.update()

    def sync_controls(self,shot):
        self.binding = True
        self.pick.setChecked(False)
        custom = self.follow.findData('Custom')
        if shot and shot.point is not None:
            if custom<0:
                self.follow.addItem('Custom','Custom')
        elif custom>=0:
            self.follow.removeItem(custom)
        if shot:
            self.follow.setCurrentIndex(self.follow.findData(shot.follow))
            self.size_cm.setValue(shot.span)
            self.framing.setCurrentText(shot.framing)
            for control,value in zip(self.anchor_xy,shot.anchor):
                control.setVisible(shot.framing=='Pan only')
                control.setValue(round(100*value))
            self.size_cm.setVisible(shot.framing=='Zoom')
            self.ease.setValue(shot.ease)
            self.ease_percent.setText(f'{shot.ease}%')
            self.smooth.setValue(shot.smooth)
            self.percent.setText(f'{shot.smooth}%')
        self.binding = False

    def bind(self,shot):
        if shot is None:
            self.w.motion_view.release_camera_body()
        self.sequence.bind(shot)
        self.sync_controls(shot)
        self.list.clear()
        self.setEnabled(shot is not None)
        if shot:
            for i in shot.sorted_keys:
                self.list.addItem(f'{i/shot.fps:.2f}s · {shot.keys[i][0]}',i)
        self.refresh()

    def refresh(self,*args):
        v = self.w.motion_view
        shot = v.shot
        self.follow_row.setVisible(shot is not None and shot.follow!='Auto')
        self.key_row.setVisible(v.tracking and shot is not None and shot.follow=='Auto')
        if shot is None:
            self.note.setText('Track Camera')
            return
        i = shot.index(v.scene_time)
        valid = 0<=i<shot.count
        # A damaged guide must never block the session-only appearance switch.
        self.setEnabled(valid)
        for control in (self.sequence,self.follow,self.pick,self.smooth,self.follow_row,self.key_row):
            control.setEnabled(shot.guide_error is None)
        if valid:
            self.sequence.refresh(shot,i)
        else:
            self.sequence.current = None
            self.pick.setChecked(False)
        label = 'Estimated' if shot.uncertain is not None else 'Saved camera'
        if not valid:
            label = 'Outside take'
        elif any(k[0]!='Auto' for _,k in shot.weights(i)):
            label = 'Guided'
        elif shot.sequence.active(i):
            label = 'Virtual'
        elif shot.uncertain is not None and shot.uncertain[i]:
            label = 'Low confidence'
        self.note.setText(label)
        self.list.setCurrentIndex(self.list.findData(i))
        self.remove.setEnabled(i in shot.keys)
        if i in shot.keys:
            name,cm = shot.keys[i]
            self.focus.setCurrentText(name)
            self.span.setValue(round(cm))

    def jump(self,row):
        shot = self.w.motion_view.shot
        if shot and row>=0:
            self.w.stop_playback()
            track = self.w.slider.camera_track
            self.w.slider.setValue(track.media_frame(self.list.itemData(row),self.w.slider.fps))

    def change(self,key):
        w = self.w
        shot = w.motion_view.shot
        if not shot or getattr(w,'_preview_export',None):
            return
        w.stop_playback()
        i = shot.index(w.motion_view.scene_time)
        if not 0<=i<shot.count:
            return
        try:
            shot.save(i,key)
        except OSError as error:
            w.status.setText('Cannot save camera framing: '+str(error))
            return
        self.bind(shot)
        w.motion_view.update()
        w.status.setText('Camera key saved locally.' if key else 'Camera key removed.')
