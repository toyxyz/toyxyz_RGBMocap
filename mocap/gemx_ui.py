"""Settings and launch for the optional GEM-X worker."""

import json
import uuid

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QComboBox, QGroupBox, QLabel, QMessageBox, QVBoxLayout, QWidget

from .gemx_runtime import configuration


class GemXWorkspace:

    def build_gemx_settings(self):
        from .gemx_options import SMOOTHING, SMOOTHING_HELP
        from .tooltips import tooltip_text
        from .workspace_ui import WrappedLabel

        page = QWidget()
        page.setProperty('motion_tool', 'gemx')
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(10)
        layout.setAlignment(Qt.AlignTop)
        group = QGroupBox('GEM-X Settings')
        box = QVBoxLayout(group)
        box.setSpacing(7)
        layout.addWidget(group)
        box.addWidget(QLabel('Smoothing'))
        self.gemx_smoothing = QComboBox()
        for key, label in SMOOTHING.items():
            self.gemx_smoothing.addItem(label, key)
        self.gemx_smoothing.setToolTip(tooltip_text(SMOOTHING_HELP))
        self.gemx_smoothing.currentIndexChanged.connect(self.gemx_settings_changed)
        box.addWidget(self.gemx_smoothing)
        self.gemx_notice = WrappedLabel()
        self.gemx_notice.setObjectName('muted')
        self.gemx_notice.hide()
        box.addWidget(self.gemx_notice)
        self.model_pages.addWidget(page)

    def gemx_options(self):
        from .gemx_options import options
        return options({'smoothing': self.gemx_smoothing.currentData()})

    def restore_gemx_options(self, value):
        from .gemx_options import options
        try:
            value = options(value)
        except ValueError:
            value = options()
        self.gemx_smoothing.blockSignals(True)
        self.gemx_smoothing.setCurrentIndex(self.gemx_smoothing.findData(value['smoothing']))
        self.gemx_smoothing.blockSignals(False)

    def gemx_settings_changed(self, *_):
        if hasattr(self, 'readiness'):
            self.update_readiness()

    def restore_gemx_tracker(self, project, manifest):
        saved = manifest.get('gemx_tracking')
        self._gemx_track_project = project if saved else None
        sam = saved or manifest.get('person_preview') or manifest.get('gemx_discovery')
        if sam or 'gemx_options' in manifest:
            blocked = self.people_tracker.blockSignals(True)
            self.people_tracker.setCurrentIndex(self.people_tracker.findData('sam31' if sam else 'default'))
            self.people_tracker.blockSignals(blocked)

    def gemx_saved_track(self):
        return self.project is not None and getattr(self, '_gemx_track_project', None) == self.project

    def gemx_track_request(self):
        if self.people_root is not None and self.people_state.get('method') == 'SAM 3.1':
            selected = self.checked_people()
            if len(selected) != 1:
                raise ValueError('Check exactly one person for GEM-X.')
            return dict(project=str(self.people_root), person=selected[0]['id'],
                        fingerprint=self.people_state['fingerprint'])
        if self.gemx_saved_track():
            return dict(project=str(self.project))
        raise ValueError('Run Find person with SAM 3.1 first, then check one person.')

    def sync_gemx_target(self):
        if self.people_root is None:
            return
        if self.people_tracker.currentData() != 'sam31':
            self.set_people_note('GEM-X target: Auto')
            return
        targets = self.checked_people()
        self.set_people_note(f"GEM-X target: {targets[0]['name']}" if len(targets) == 1 else
                             'Check one person for GEM-X.')

    def sync_gemx_controls(self):
        self.gemx_smoothing.setEnabled(not self.busy)
        if self.model_choice.currentData() != 'gemx':
            return
        message = ''
        if self.project is not None:
            try:
                state = json.loads((self.project / 'project.json').read_text(encoding='utf-8'))
                from .gemx_options import options
                if (state.get('pipeline', {}).get('model') == 'gemx'
                        and options(state.get('gemx_options')) != self.gemx_options()):
                    message = 'Reconstruct 3D to apply smoothing.'
            except (OSError, ValueError, AttributeError):
                pass
        sam = self.people_tracker.currentData() == 'sam31'
        if sam and self.people_root is None and not self.gemx_saved_track():
            message = 'Click Find person to choose a SAM 3.1 track.'
        elif not sam and self.people_root is not None:
            message = 'Default detects the primary person automatically. Select SAM 3.1 to use the checked track.'
        self.gemx_notice.setText(message)
        self.gemx_notice.setVisible(bool(message))
        self.sync_gemx_target()
        self.find_person_button.setVisible(sam)
        self.people_help_dialog.setText(
            'Choose SAM 3.1, click Find person, then check one person to reconstruct. '
            'Run Find person again after changing the trim or interpolation.' if sam else
            'GEM-X automatically chooses the primary person from one fixed-camera video. '
            'Use a clip where the intended person is clearly visible. Check the row to show the reconstructed person.')
        self.run_button.setToolTip('Reconstruct one fixed-camera clip as a native SOMA surface and skeleton.')
        self.export_action.setToolTip('Export native SOMA as FBX, BVH or a portable Blender bundle. Select a retargeted character to export its motion.')
        self.run_button.setEnabled(not self.busy and not self.contact_saving)

    def show_gemx_start_error(self, reason):
        message = 'Cannot start GEM-X: ' + reason
        self.status.setText(message)
        self.log.append(message)
        QMessageBox.warning(self, 'GEM-X', reason)

    def run_gemx(self):
        if self.busy or self.contact_saving:
            return
        if not self.info or not self.video_path:
            self.show_gemx_start_error('Open a video before reconstructing.')
            return
        from .models import ready, BY_KEY
        from .gemx_models import reconstruction_keys
        from .offline_jobs import single_root, write_jobs

        try:
            configuration()
            track = self.gemx_track_request() if self.people_tracker.currentData() == 'sam31' else None
            if any(not ready(BY_KEY[k]) for k in reconstruction_keys(track is not None)):
                self.status.setText('Prepare the missing GEM-X files in Model Manager.')
                self.open_model_manager()
                return
            interpolation = self.selected_interpolation()
            if not self.ready_for_interpolation(interpolation):
                return
            start, end = self.processing_range()
            if end - start > 60.001 or round((end - start) * 30) < 4:
                raise ValueError('Trim to 4–1,800 frames at 30 fps (up to 60 seconds).')
            root = self.workspace_root or single_root(self.video_path, self.info)
            _, jobs = write_jobs('gemx', dict(root=str(root), video=str(self.video_path),
                                 start=start, end=end, interpolation=interpolation,
                                 correct=self.motion_correction.isChecked(), correction=self.selected_correction_options(),
                                 sam31=track, gemx_options=self.gemx_options()))
            self.start_jobs(jobs)
        except (OSError, ValueError, RuntimeError) as error:
            self.show_gemx_start_error(str(error))
