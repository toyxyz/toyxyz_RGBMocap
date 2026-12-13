"""Shared options for exporting facial expression tracks beside motion files."""
from PySide6.QtWidgets import QCheckBox, QComboBox, QHBoxLayout, QWidget


class FaceExportControls(QWidget):
    def __init__(self, parent=None, shape_keys=False, pmx_morphs=False):
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.checkbox = QCheckBox('Export Face')
        self.checkbox.setToolTip('Save ARKit-style expressions from the source person beside the motion file.')
        layout.addWidget(self.checkbox)
        self.format = QComboBox()
        self.format.addItem('RGB MoCap Face (.txt)', 'txt')
        self.format.addItem('Unreal Live Link Face (.csv)', 'livelink_csv')
        if shape_keys:
            self.format.addItem('Character shape keys (FBX)', 'shape_keys')
        if pmx_morphs:
            self.format.addItem('PMX Face and Eye Motion (VMD)', 'pmx_morphs')
        self.format.setAccessibleName('Face export format')
        self.format.setToolTip('TXT includes tracking status and source timing. Unreal CSV is imported as a Level Sequence.'
                               + (' Character shape keys stores facial animation in the FBX.' if shape_keys else '')
                               + (' PMX Face and Eye Motion saves mapped expressions and eye bone rotations in the VMD.' if pmx_morphs else ''))
        self.format.hide()
        self.checkbox.toggled.connect(self.format.setVisible)
        layout.addWidget(self.format, 1)
        self.smooth = QCheckBox('Smooth Face')
        self.smooth.setChecked(True)
        self.smooth.setToolTip('Reduce expression jitter using channel-specific One Euro filtering. Uncheck to export unsmoothed values. Saved neutral-face calibration still applies.')
        self.smooth.hide()
        self.checkbox.toggled.connect(self.smooth.setVisible)
        layout.addWidget(self.smooth)
        layout.addStretch(1)

    def options(self):
        return dict(export_face=self.checkbox.isChecked(), face_format=self.format.currentData(),
                    smooth_face=self.smooth.isChecked())

    def controls(self):
        # Remembered by the export windows under the same names as options().
        return dict(export_face=self.checkbox, face_format=self.format, smooth_face=self.smooth)
