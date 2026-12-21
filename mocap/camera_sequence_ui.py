"""Shot and focal-length edits shared by the toolbar and timeline."""
from PySide6.QtWidgets import (QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox,
                               QFormLayout, QHBoxLayout, QInputDialog, QLabel, QMenu,
                               QMessageBox, QPushButton, QSpinBox, QToolButton, QWidget)
from .camera_sequence import PRESETS, TRANSITIONS, capture
from .camera_timeline import CameraTrack


class SequenceControls(QWidget):
    def __init__(self,w):
        super().__init__()
        self.w = w
        self.current = None
        row = QHBoxLayout(self)
        row.setContentsMargins(8,2,8,4)
        row.setSpacing(5)
        self.add = QPushButton('+ Camera')
        self.add.setToolTip('Save the current 3D angle and cut to it here. Orbit with Camera Preview checked to choose another angle.')
        self.add.clicked.connect(lambda:self.edit('add'))
        self.camera = QComboBox()
        self.camera.setMinimumContentsLength(7)
        self.camera.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.camera.setToolTip('Cut to this camera at the current frame. Video restores the moving or fixed source camera.')
        self.camera.activated.connect(lambda row:self.edit('cut',self.camera.itemData(row)))
        self.more = QToolButton()
        self.more.setText('…')
        self.more.setToolTip('Manage cameras, remove cuts and jump to edits')
        self.more.clicked.connect(self.options)
        self.motion = QPushButton('Move…')
        self.motion.setToolTip('Ease into this shot and orbit the selected person over the clip.')
        self.motion.clicked.connect(lambda:self.edit_motion())
        self.mm = QDoubleSpinBox()
        self.mm.setDecimals(2)
        self.mm.setRange(1,1000)
        self.mm.setKeyboardTracking(False)
        self.mm.setToolTip('Full-frame equivalent focal length in mm. Choose Set lens to save a key.')
        self.presets = QToolButton()
        self.presets.setText('mm')
        self.presets.setToolTip('Choose a focal length preset, then click Set lens.')
        self.presets.setPopupMode(QToolButton.InstantPopup)
        menu = QMenu(self.presets)
        for mm in PRESETS:
            menu.addAction(f'{mm} mm',lambda checked=False,n=mm:self.mm.setValue(n))
        self.presets.setMenu(menu)
        self.mode = QComboBox()
        self.mode.addItems(TRANSITIONS)
        self.mode.setToolTip('Transition from the previous lens key in this shot. Step changes instantly. Smooth eases in and out.')
        self.set_lens = QPushButton('Set lens')
        self.set_lens.clicked.connect(lambda:self.edit('lens',(self.mm.value(),self.mode.currentText())))
        self.set_lens.setToolTip('Save this focal length at the displayed frame. Use two keys for an animated zoom.')
        for widget in (self.add,self.camera,self.more,self.motion,self.mm,self.presets,self.mode,self.set_lens):
            row.addWidget(widget)
        row.setStretch(1,1)

    def bind(self,shot):
        self.current = None
        self.camera.clear()
        self.camera.addItem('Video',0)
        if shot:
            for ident,row in shot.sequence.cameras.items():
                self.camera.addItem(row['name'],ident)
        self.w.slider.set_camera_track(CameraTrack(shot,self.w.source_offset) if shot else None)

    def refresh(self,shot,i):
        seq = shot.sequence
        if self.current==(seq,i):
            return
        self.current = seq,i
        self.camera.setCurrentIndex(self.camera.findData(seq.active(i)))
        self.camera.setToolTip(seq.name(i)+' · Select a camera to cut here.')
        self.mm.setValue(shot.focal_mm(i))
        keyed = i in seq.lenses
        if keyed:
            self.mode.setCurrentText(seq.lenses[i][1])
        self.set_lens.setToolTip('Replace the lens key at this frame.' if keyed else
                                 'Save this focal length. Use two keys for an animated zoom.')

    def edit(self,action,value=None,*,index=None,sequence=None):
        w = self.w
        v = w.motion_view
        shot = v.shot
        if not shot or getattr(w,'_preview_export',None):
            return
        # A modal menu can outlive a take change or a camera loader response.
        if sequence is not None and sequence is not shot.sequence:
            w.status.setText('The active camera changed. Open the menu again.')
            return
        w.stop_playback()
        i = shot.index(v.scene_time) if index is None else index
        try:
            if action in ('add','update'):
                value = capture(v,shot)
            shot.edit_sequence(i,action,value)
        except (OSError,ValueError) as error:
            w.status.setText('Cannot save camera edit. '+str(error))
        else:
            w.status.setText('Camera edit saved locally.')
        self.bind(shot)
        w.shot_controls.refresh()
        v.update()

    def edit_motion(self,index=None,sequence=None):
        w = self.w
        shot = w.motion_view.shot
        if not shot or shot.guide_error or getattr(w,'_preview_export',None):
            return
        seq = shot.sequence
        i = shot.index(w.motion_view.scene_time) if index is None else index
        if not 0<=i<seq.count or (sequence is not None and sequence is not seq):
            return
        w.stop_playback()
        start,end = seq.segment(i)
        frames,degrees = seq.moves.get(start,(0,0))
        dialog = QDialog(self)
        dialog.setWindowTitle('Camera motion')
        form = QFormLayout(dialog)
        form.addRow(QLabel(f'{seq.name(i)}  ·  {end-start} motion frames'))
        smooth = QSpinBox()
        smooth.setRange(0,max(frames,end-start-1))
        smooth.setSpecialValueText('Cut')
        smooth.setSuffix(' frames')
        smooth.setValue(frames)
        smooth.setEnabled(start>0 and end-start>1)
        form.addRow('Smooth in',smooth)
        orbit = QDoubleSpinBox()
        orbit.setRange(-360,360)
        orbit.setDecimals(1)
        orbit.setSuffix('°')
        orbit.setValue(degrees)
        orbit.setEnabled(end-start>1)
        form.addRow('Orbit',orbit)
        form.addRow(QLabel('Smooth in blends from the previous shot.' if start else
                           'The first shot has no incoming transition.'))
        form.addRow(QLabel('Orbit turns around the hips. Use negative degrees to reverse.'))
        buttons = QDialogButtonBox(QDialogButtonBox.Ok|QDialogButtonBox.Cancel|QDialogButtonBox.Reset)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        def reset():
            smooth.setValue(0)
            orbit.setValue(0)
        buttons.button(QDialogButtonBox.Reset).clicked.connect(reset)
        form.addRow(buttons)
        if dialog.exec() and (smooth.value(),orbit.value())!=(frames,degrees):
            self.edit('motion',(smooth.value(),orbit.value()),index=i,sequence=seq)
        dialog.deleteLater()

    def edit_menu(self,menu,seq,i):
        def apply(action,value=None):
            self.edit(action,value,index=i,sequence=seq)
        cut = menu.addMenu('Cut to')
        for row in range(self.camera.count()):
            ident = self.camera.itemData(row)
            cut.addAction(self.camera.itemText(row).replace('&','&&'),
                          lambda checked=False,n=ident:apply('cut',n))
        menu.addAction('Camera motion…',lambda:self.edit_motion(i,seq))
        menu.addAction('Remove cut',lambda:apply('remove_cut')).setEnabled(i in seq.cuts)
        menu.addSeparator()
        menu.addAction('Key native lens',lambda:apply('lens',(None,self.mode.currentText())))
        menu.addAction('Remove lens key',lambda:apply('remove_lens')).setEnabled(i in seq.lenses)

    def menu_at(self,frame,pos):
        w = self.w
        track = w.slider.camera_track
        shot = w.motion_view.shot
        if not track or not shot or shot.guide_error or getattr(w,'_preview_export',None):
            return
        i = track.index(frame,w.slider.fps)
        if not 0<=i<track.sequence.count:
            return
        w.stop_playback()
        w.slider.setValue(frame)
        menu = QMenu(w.slider)
        self.edit_menu(menu,track.sequence,i)
        menu.exec(pos)
        menu.deleteLater()

    def options(self):
        w = self.w
        v = w.motion_view
        shot = v.shot
        if not shot or getattr(w,'_preview_export',None):
            return
        w.stop_playback()
        seq = shot.sequence
        i = shot.index(v.scene_time)
        menu = QMenu(self)
        self.edit_menu(menu,seq,i)
        menu.addSeparator()
        jump = menu.addMenu('Jump to edit')
        frames = sorted(seq.cuts.keys() | seq.lenses.keys() | seq.moves.keys())
        jump.setEnabled(bool(frames))
        for j in frames:
            frame = w.slider.camera_track.media_frame(j,w.slider.fps)
            label = seq.label(j).replace('&','&&')
            jump.addAction(f'{frame+1} · {label}',lambda checked=False,n=frame:w.slider.setValue(n))
        rename = menu.addAction('Rename camera…')
        update = menu.addAction('Replace with orbit view…')
        delete = menu.addAction('Delete camera…')
        for action in (rename,update,delete):
            action.setEnabled(bool(seq.active(i)))
        update.setEnabled(bool(seq.active(i)) and not v.tracking)
        choice = menu.exec(self.more.mapToGlobal(self.more.rect().bottomLeft()))
        menu.deleteLater()
        name = seq.name(i)
        if choice==rename:
            text,ok = QInputDialog.getText(self,'Rename camera','Name (up to 32 characters)',text=name)
            if ok and v.shot is shot:
                self.edit('rename',text.strip(),index=i,sequence=seq)
        elif choice in (update,delete):
            question = (f'Replace every use of {name} with the current orbit angle?'
                        if choice==update else f'Delete {name} and switch its shots to Video?')
            if QMessageBox.question(self,'Camera',question,QMessageBox.Yes|QMessageBox.No,
                                    QMessageBox.No)==QMessageBox.Yes and v.shot is shot:
                self.edit('update' if choice==update else 'delete',index=i,sequence=seq)
