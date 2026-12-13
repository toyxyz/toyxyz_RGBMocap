"""Export choices for an already baked character."""
from PySide6.QtWidgets import QDialog,QVBoxLayout,QFormLayout,QComboBox,QCheckBox,QLabel,QDialogButtonBox,QMessageBox

from .face_export_ui import FaceExportControls
from .local_choices import apply_choices, control_values, remember, saved

CHOICES = 'character_export'


class CharacterExportDialog(QDialog):
    def __init__(self,kind,parent=None):
        super().__init__(parent)
        self.setWindowTitle('Export Character')
        self.setMinimumWidth(max(440,self.fontMetrics().horizontalAdvance('M')*32))
        layout=QVBoxLayout(self);form=QFormLayout();layout.addLayout(form)
        self.format=QComboBox();self.format.addItem('FBX (.fbx)','fbx')
        if kind=='pmx':self.format.addItem('VMD (.vmd)','vmd')
        form.addRow('Format',self.format)
        self.fbx_profile=QComboBox()
        self.fbx_profile.addItem('Generic / Blender','generic')
        self.fbx_profile.addItem('Cascadeur (Quick Rigging)','cascadeur')
        self.fbx_profile.setToolTip('Cascadeur makes elbows, knees and the middle neck joint bend on one axis, shows a '
                                    'slightly bent rest pose and writes a matching .qrigcasc template beside the file '
                                    'for the Quick Rigging Tool. The character mesh keeps its bind pose.')
        self.fbx_profile_label=QLabel('FBX profile')
        form.addRow(self.fbx_profile_label,self.fbx_profile)
        self.position_label = QLabel('Position')
        self.vmd_placement = QComboBox()
        self.vmd_placement.addItem('Keep original position', 'original')
        self.vmd_placement.addItem('Place at origin', 'origin')
        self.vmd_placement.addItem('In Place', 'in-place')
        self.position_label.setBuddy(self.vmd_placement)
        self.vmd_placement.setToolTip('Place at origin centers the first frame and keeps travel. In Place removes horizontal root travel. Both keep height and rotation.')
        form.addRow(self.position_label, self.vmd_placement)
        self.root_motion_label = QLabel('Root Motion Bone')
        self.vmd_root_bone = QComboBox()
        self.vmd_root_bone.addItem('Automatic', 'auto')
        self.vmd_root_bone.addItem('Current root', 'root')
        self.vmd_root_bone.addItem('Center (センター)', 'center')
        self.root_motion_label.setBuddy(self.vmd_root_bone)
        self.vmd_root_bone.setToolTip(
            'Automatic uses Center when Foot IK is enabled and the PMX supports independent foot goals. '
            'Otherwise it uses Current root. Center puts root motion on センター and leaves the master root free for placement.'
        )
        form.addRow(self.root_motion_label, self.vmd_root_bone)
        self.vmd_foot_ik = QCheckBox('Export Foot IK (Experimental)')
        self.vmd_foot_ik.setToolTip('Keep foot IK enabled for the entire take on compatible PMX legs. Check the resulting knee and foot poses after import.')
        form.addRow(self.vmd_foot_ik)
        self.mesh=QCheckBox('Include character mesh');self.mesh.setChecked(True)
        self.mesh.setToolTip('Checked: save the character mesh and skeleton animation. Unchecked: save only the skeleton and animation.')
        layout.addWidget(self.mesh)
        self.face_export = FaceExportControls(shape_keys=True, pmx_morphs=kind=='pmx')
        self.face_export.format.activated.connect(self.face_format_chosen)
        layout.addWidget(self.face_export)
        self.note=QLabel();self.note.setWordWrap(True);layout.addWidget(self.note)
        buttons=QDialogButtonBox(QDialogButtonBox.Save|QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept);buttons.rejected.connect(self.reject);layout.addWidget(buttons)
        self.defaults_button = buttons.addButton('Defaults', QDialogButtonBox.ResetRole)
        self.defaults_button.clicked.connect(self.reset_defaults)
        self.initial_choices = control_values(self.remembered_controls())
        choices = saved(CHOICES)
        self.kept_choices = apply_choices(self.remembered_controls(), choices)
        self._explicit_face_format = isinstance(choices, dict) and choices.get('face_format') in (
            'txt', 'livelink_csv', 'shape_keys', 'pmx_morphs')
        self.format.currentIndexChanged.connect(self.update_format)
        self.fbx_profile.currentIndexChanged.connect(self.update_format);self.update_format()

    def accept(self):
        options=self.options()
        if options['export_face'] and options['face_format']=='shape_keys' and not options['include_mesh']:
            QMessageBox.warning(self,'Export Character','Character shape keys need FBX with the character mesh.');return
        if options['export_face'] and options['face_format']=='shape_keys' and options.get('fbx_profile')=='cascadeur':
            QMessageBox.warning(self,'Export Character','Character shape keys are not baked with the Cascadeur FBX profile. Use the Generic profile or another face format.');return
        try:remember(self.remembered_controls(),CHOICES,self.kept_choices)
        except (OSError,ValueError) as error:
            log=getattr(self.parent(),'log',None)
            if log is not None:log.append('Cannot save export options: '+str(error))
        super().accept()

    def face_format_chosen(self):
        self._explicit_face_format = True

    def reset_defaults(self):
        self._explicit_face_format = False
        apply_choices(self.remembered_controls(), self.initial_choices)
        self.kept_choices.clear()
        self.update_format()

    def remembered_controls(self):
        return dict(format=self.format, fbx_profile=self.fbx_profile, include_mesh=self.mesh, vmd_placement=self.vmd_placement,
                    vmd_root_bone=self.vmd_root_bone, vmd_foot_ik=self.vmd_foot_ik, **self.face_export.controls())

    def update_format(self):
        vmd=self.format.currentData()=='vmd';self.mesh.setVisible(not vmd)
        self.fbx_profile_label.setVisible(not vmd)
        self.fbx_profile.setVisible(not vmd)
        self.position_label.setVisible(vmd)
        self.vmd_placement.setVisible(vmd)
        self.root_motion_label.setVisible(vmd)
        self.vmd_root_bone.setVisible(vmd)
        self.vmd_foot_ik.setVisible(vmd)
        face_format = self.face_export.format
        for value, enabled in (('shape_keys', not vmd), ('pmx_morphs', vmd)):
            index = face_format.findData(value)
            if index >= 0:
                face_format.model().item(index).setEnabled(enabled)
        current = face_format.currentData()
        if vmd and (current == 'shape_keys' or (current == 'txt' and not self._explicit_face_format)):
            face_format.setCurrentIndex(face_format.findData('pmx_morphs'))
        elif not vmd and current == 'pmx_morphs':
            face_format.setCurrentIndex(face_format.findData('shape_keys'))
        if vmd:
            note='Motion only, sampled at 30 fps for the same PMX model. Select Export Face to include mapped facial expressions and eye motion.'
        elif self.fbx_profile.currentData()=='cascadeur':
            note=('Save the retargeted motion and a .qrigcasc template with the same name. In Cascadeur, import the FBX '
                  'as a model, load the template in the Quick Rigging Tool, generate the rig, then import the same FBX '
                  'as animation.')
        else:
            note='Save the retargeted motion. Each take is saved as a separate file.'
        self.note.setText(note)
        self.layout().activate()
        self.fit_note()
        self.adjustSize()

    def fit_note(self):
        self.note.setMinimumHeight(self.note.heightForWidth(max(1,self.note.width())))

    def resizeEvent(self,event):
        super().resizeEvent(event)
        self.fit_note()

    def options(self):
        fmt = self.format.currentData()
        options = dict(format=fmt, include_mesh=fmt=='fbx' and self.mesh.isChecked(), **self.face_export.options())
        if fmt == 'fbx':
            options['fbx_profile'] = self.fbx_profile.currentData()
        if fmt == 'vmd':
            options['vmd_placement'] = self.vmd_placement.currentData()
            options['vmd_root_bone'] = self.vmd_root_bone.currentData()
            options['vmd_foot_ik'] = self.vmd_foot_ik.isChecked()
        return options
