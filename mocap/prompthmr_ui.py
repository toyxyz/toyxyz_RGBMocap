"""Lightweight PromptHMR controls and worker queue; no model imports in Qt."""
import json,uuid
from pathlib import Path
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QWidget,QVBoxLayout,QGroupBox,QLabel,QSpinBox,QCheckBox,QComboBox


class PromptHMRWorkspace:
    def build_prompthmr_settings(self):
        from .prompthmr_fastcam import SOURCE_URL

        page=QWidget();page.setProperty('motion_tool','prompthmr')
        layout=QVBoxLayout(page);layout.setContentsMargins(0,0,0,0);layout.setSpacing(10);layout.setAlignment(Qt.AlignTop)
        group=QGroupBox('PromptHMR Settings');box=QVBoxLayout(group);box.setSpacing(7);layout.addWidget(group)
        box.addWidget(QLabel('Camera'))
        self.prompthmr_camera=QComboBox();self.prompthmr_camera.addItem('Fixed Camera','static');self.prompthmr_camera.addItem('Moving Camera / DroidCalib + Metric3D','moving')
        self.prompthmr_camera.addItem('Fixed Camera + GeoCalib','static_geocalib')
        self.prompthmr_camera.addItem('Moving Camera + GeoCalib','moving_geocalib')
        self.prompthmr_camera.setItemData(2, 'Fixed camera with background vertical from GeoCalib.', Qt.ToolTipRole)
        self.prompthmr_camera.setItemData(3, 'DroidCalib + Metric3D trajectory with background vertical from GeoCalib.', Qt.ToolTipRole)
        self.prompthmr_camera.setToolTip('Fixed and Moving use SPEC by default. Choose a GeoCalib variant to estimate vertical from multiple background frames. Moving uses DroidCalib + Metric3D in either variant. Reconstruct 3D to apply.')
        box.addWidget(self.prompthmr_camera)
        box.addWidget(QLabel('People'))
        self.prompthmr_people=QSpinBox();self.prompthmr_people.setRange(0,8);self.prompthmr_people.setValue(2)
        self.prompthmr_people.setToolTip('Maximum number of people to track together. 0 detects automatically, up to 8 in this app. Start with 2 for a two-person interaction. The intended people should be visible near the beginning; this is not an identity selector. Applies on Reconstruct 3D.')
        box.addWidget(self.prompthmr_people)
        self.prompthmr_interaction=QCheckBox('Interaction Prompt');self.prompthmr_interaction.setChecked(True)
        self.prompthmr_interaction.setToolTip('Ask PromptHMR to consider the people together. May improve relative placement during interaction; it does not guarantee hand contact or prevent body intersections. Off follows the official default video path. Applies on Reconstruct 3D.')
        box.addWidget(self.prompthmr_interaction)
        self.prompthmr_fastcam=QCheckBox('FastCam World Correction (Experimental)')
        self.prompthmr_fastcam.setToolTip('Use the WorldHMR-FastCam trajectory and camera optimizer with the inferred PromptHMR people. Uses the installed PromptHMR models. Run Setup_FastCam.cmd once to install the optimizer. Official source: '+SOURCE_URL)
        box.addWidget(self.prompthmr_fastcam)
        self.prompthmr_fastcam.toggled.connect(self.prompthmr_settings_changed)
        self.prompthmr_notice=QLabel();self.prompthmr_notice.setWordWrap(True);self.prompthmr_notice.setTextFormat(Qt.PlainText);box.addWidget(self.prompthmr_notice)
        group.setToolTip('Single-video fixed or moving camera. SAM2 tracking, PromptHMR image/video inference and native world post-optimization. No animated finger inference. Low Memory retains bounded image/depth batches; additional offloading is not implemented.')
        self.prompthmr_camera.currentIndexChanged.connect(self.prompthmr_settings_changed)
        self.prompthmr_people.valueChanged.connect(self.prompthmr_settings_changed)
        self.prompthmr_interaction.toggled.connect(self.prompthmr_settings_changed)
        self.model_pages.addWidget(page)
        self.model_choice.setItemData(self.model_choice.findData('prompthmr'),'PromptHMR: shared-scene single-video capture, especially for people interacting. Fixed or moving camera; no animated fingers. Separate optional runtime.',Qt.ToolTipRole)

    def prompthmr_options(self):
        from .prompthmr_pipeline import options
        return options(dict(people=self.prompthmr_people.value(),interaction=self.prompthmr_interaction.isChecked(),
                            camera=self.prompthmr_camera.currentData(),fastcam=self.prompthmr_fastcam.isChecked()))

    def restore_prompthmr_options(self,value):
        from .prompthmr_pipeline import options
        value=options(value)
        mode = value.get('camera','static')
        if value.get('gravity')=='geocalib':
            mode += '_geocalib'
        self.prompthmr_camera.blockSignals(True)
        self.prompthmr_camera.setCurrentIndex(self.prompthmr_camera.findData(mode))
        self.prompthmr_camera.blockSignals(False)
        for control,setting in ((self.prompthmr_people,value['people']),(self.prompthmr_interaction,value['interaction']),
                                (self.prompthmr_fastcam,value.get('fastcam',False))):
            control.blockSignals(True)
            if isinstance(control,QCheckBox):control.setChecked(setting)
            else:control.setValue(setting)
            control.blockSignals(False)

    def prompthmr_settings_changed(self,*_):
        if hasattr(self,'readiness'):self.update_readiness()

    def sync_prompthmr_controls(self):
        if self.model_choice.currentData()!='prompthmr':return
        self.find_person_button.hide()
        self.people_help_dialog.setText('PromptHMR tracks people together during Reconstruct 3D; Find person is not needed. Select Fixed or Moving Camera and set People to 2 for a two-person interaction, or 0 for automatic detection (up to 8). The intended people should be visible near the start.\n\nAfter reconstruction, check rows to show people and select a row to edit contacts. All people keep one inferred world. Interaction Prompt does not guarantee contact or prevent intersections. No animated fingers are generated.')
        self.prompthmr_people.setEnabled(not self.busy);self.prompthmr_interaction.setEnabled(not self.busy);self.prompthmr_camera.setEnabled(not self.busy)
        self.prompthmr_fastcam.setEnabled(not self.busy)
        message=''
        try:
            from .prompthmr_runtime import configuration
            configuration()
            selected = self.prompthmr_options()
            if selected.get('camera')=='moving':
                from .prompthmr_camera_runtime import configuration as camera_configuration
                camera_configuration()
            if selected.get('gravity')=='geocalib':
                from .camera_alignment_support import configuration as gravity_configuration
                gravity_configuration()
            if self.prompthmr_fastcam.isChecked():
                from .prompthmr_fastcam import source_files
                from .prompthmr_fastcam_install import source_folder
                source_files(source_folder())
            if self.project is not None:
                state=json.loads((self.project/'project.json').read_text(encoding='utf8'));saved=state.get('prompthmr_options',{})
                if saved!=self.prompthmr_options():message='PromptHMR settings changed. Reconstruct 3D to apply; previous motion is still displayed.'
                elif state.get('pipeline',{}).get('model')=='prompthmr':
                    receipt=self.project/'prompthmr_source.json'
                    if receipt.is_file() and not json.loads(receipt.read_text(encoding='utf8')).get('native',{}).get('hand_pose_policy'):
                        message='Legacy PromptHMR finger placeholders. Reconstruct 3D to refresh hands; verified inference caches will be reused.'
        except (OSError,ValueError,RuntimeError) as error:
            message=str(error);self.run_button.setEnabled(False)
        self.prompthmr_notice.setText(message);self.prompthmr_notice.setVisible(bool(message))
        self.run_button.setToolTip('Track and reconstruct people together from one video using the selected camera mode. Preserves the shared inferred scene, then optionally applies Motion Correction. No finger tracking.')

    def run_prompthmr(self):
        if self.busy or self.contact_saving or not self.video_path or not self.info:return
        try:
            from .prompthmr_runtime import configuration
            from .models import BY_KEY,ready
            from .prompthmr_models import required_keys
            from .offline_jobs import single_root, write_jobs
            configuration()
            selected = self.prompthmr_options()
            if selected.get('camera')=='moving':
                from .prompthmr_camera_runtime import configuration as camera_configuration
                camera_configuration()
            if selected.get('gravity')=='geocalib':
                from .camera_alignment_support import configuration as gravity_configuration
                gravity_configuration()
            if any(not ready(BY_KEY[key]) for key in required_keys(selected)):
                self.status.setText('Prepare the required PromptHMR camera and body files in Model Manager.')
                self.open_model_manager()
                return
            interpolation = self.selected_interpolation()
            if not self.ready_for_interpolation(interpolation):
                return
            first,end=self.processing_range()
            root = self.workspace_root or single_root(self.video_path, self.info)
            _, jobs = write_jobs('prompthmr', dict(root=str(root), video=str(self.video_path), start=first,
                                 end=end, interpolation=interpolation, options=selected,
                                 fps_mode=self.motion_fps.currentData(),
                                 correction_enabled=self.motion_correction.isChecked(), correction=self.selected_correction_options()))
            self.start_jobs(jobs)
        except (OSError,ValueError,RuntimeError) as error:self.status.setText('Cannot start PromptHMR: '+str(error))
