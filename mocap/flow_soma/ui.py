"""Experimental FlowHMR path in the Windows workspace."""
import json
from pathlib import Path
import uuid

from PySide6.QtWidgets import QComboBox, QLabel, QFileDialog, QMessageBox, QPushButton

from ..storage import atomic_json
from . import session
from .view import open_take, bind_view


BODY = (('SMPL-H', 'smplh'), ('SOMA-X (Experimental)', 'soma_x'))
CAMERA = (('VGGT-Omega', 'vggt_omega'), ('VGGT-1B-Commercial', 'vggt_commercial'))
ERRORS = (OSError, ValueError, RuntimeError, TypeError, KeyError, IndexError)


def fill(box, items, value):
    blocked = box.blockSignals(True)
    try:
        box.clear()
        for label, key in items:
            box.addItem(label, key)
        if value not in dict(items).values():
            box.addItem('Unsupported — reselect', value)
        box.setCurrentIndex(box.count()-1 if value not in dict(items).values() else box.findData(value))
    finally:
        box.blockSignals(blocked)


class FlowBodyWorkspace:
    _soma = None
    _soma_job = None

    def build_flow_body(self, layout):
        self.flow_body = QComboBox()
        self.flow_camera_model = QComboBox()
        self.restore_flow_models({})
        for label, box in (('Body Model', self.flow_body), ('Camera Model', self.flow_camera_model)):
            layout.addWidget(QLabel(label))
            layout.addWidget(box)
            box.currentIndexChanged.connect(self.flow_model_changed)
        self.flow_hint = QLabel()
        self.flow_hint.setWordWrap(True)
        self.flow_hint.hide()
        layout.addWidget(self.flow_hint)
        self.soma_import = QPushButton('Import SOMA-X Calibration...')
        self.soma_import.setToolTip('Select the folder containing the five matching calibration files.')
        self.soma_import.hide()
        self.soma_import.clicked.connect(self.import_soma_calibration)
        layout.addWidget(self.soma_import)

    def import_soma_calibration(self):
        from .assets import install_calibration
        folder = QFileDialog.getExistingDirectory(self, 'Select SOMA-X calibration folder')
        if not folder:
            return
        try:
            path = install_calibration(folder)
        except (ValueError, OSError) as exc:
            QMessageBox.warning(self, 'SOMA-X calibration', str(exc))
            return
        self.status.setText('SOMA-X calibration verified in ' + str(path))
        self.update_readiness()

    def restore_flow_models(self, options):
        fill(self.flow_body, BODY, options.get('body_model', 'smplh'))
        fill(self.flow_camera_model, CAMERA, options.get('camera_model', 'vggt_omega'))

    def soma_active(self):
        return (self.model_choice.currentData() == 'flowhmr' and
                self.flow_body.currentData() == 'soma_x')

    def soma_required_models(self):
        from .assets import required_models
        camera = 'static' if self.flow_sampling.currentData() == -1 else self.flow_camera_model.currentData()
        # Unknown settings are blocked by flow_limit until reselected.
        if camera not in ('static', 'vggt_omega', 'vggt_commercial'):
            camera = 'static'
        tracked = self.project is not None and (self.project / 'tracking.npz').is_file()
        keys = list(required_models(camera, tracked=tracked))
        if self.flow_hamer.isChecked():
            from ..flow_hamer import MODEL_KEYS
            keys.extend(MODEL_KEYS)
        return keys

    def missing_for_stages(self, stages):
        from ..models import BY_KEY, missing, ready
        from ..flow_backend import camera_asset
        is_flow = self.model_choice.currentData() == 'flowhmr'
        result = []
        for stage in stages:
            if is_flow and stage == 'flow_soma':
                result.extend(BY_KEY[k] for k in self.soma_required_models() if not ready(BY_KEY[k]))
            elif is_flow and stage == 'flow_camera':
                key = camera_asset(self.selected_flow_options())
                if key and not ready(BY_KEY[key]):
                    result.append(BY_KEY[key])
            else:
                result.extend(missing('flow_export' if is_flow and stage in ('correct', 'export') else stage))
        return result

    def flow_limit(self):
        if self.model_choice.currentData() != 'flowhmr':
            return ''
        if self.flow_body.currentData() not in ('smplh', 'soma_x'):
            return 'Select a supported body model.'
        if self.flow_camera_model.currentData() not in ('vggt_omega', 'vggt_commercial'):
            return 'Select a supported camera model.'
        if self.flow_sampling.currentData() not in (-1,0,1,2,5,10,30):
            return 'Select a supported camera sampling interval.'
        if self.soma_active():
            from .assets import calibration_issue
            issue = calibration_issue()
            if issue:
                return issue
        return ''

    def sync_flow_models(self):
        enabled = not self.busy and not self.contact_saving
        self.flow_body.setEnabled(enabled)
        moving = self.flow_sampling.currentData() != -1
        self.flow_camera_model.setEnabled(enabled and (moving or self.flow_camera_model.currentData()
                                                      not in ('vggt_omega', 'vggt_commercial')))
        self.flow_vggt_opt.setVisible(moving and self.flow_camera_model.currentData() == 'vggt_omega')
        self.people_tabs.setTabEnabled(1, True)
        from .assets import INSTALLED, calibration_issue
        self.soma_import.setVisible(self.soma_active() and bool(calibration_issue()) and not INSTALLED.exists())
        self.soma_import.setEnabled(enabled)
        message = self.flow_limit()
        if message:
            self.run_button.setEnabled(False)
            self.run_button.setToolTip(message)
        if self.soma_active():
            loaded = self._soma is not None
            self.finger_smoothing.hide()
            self.sync_object_readiness()
            self.correction_button.setEnabled(enabled and loaded and not message)
            if self.selected_character() is None:
                self.export_action.setEnabled(enabled and self.source_export_available())
            self.mesh_button.setEnabled(enabled and self.project is not None and
                                        (session.folder(self.project)/'current.json').is_file())
            if self._soma and self.camera_changed():
                message = message or 'Camera changed. Reconstruct 3D to update. Preview and export still use the saved motion.'
            elif moving:
                message = message or 'Moving camera · 77 bones per actor. Use a continuous shot without cuts.'
            else:
                message = message or 'Static camera · 77 bones per actor. No VGGT.'
            if self.flow_hamer.isChecked():
                message += ' HaMeR uses ExMR and separately licensed MANO hand data.'
        self.flow_hint.setText(message)
        self.flow_hint.setVisible(bool(message))

    def camera_changed(self):
        saved = self._soma['info']['flow_options']
        selected = self.selected_flow_options()
        interval = selected['camera_interval']
        if saved.get('manual_lens') != self.manual_lens:
            return True
        if interval != saved.get('camera_interval', -1):
            return True
        if interval == -1:
            return False
        model = selected['camera_model']
        return (model != saved.get('camera_model', 'vggt_omega') or
                (model == 'vggt_omega' and saved.get('vggt_opt', True) != selected['vggt_opt']))

    def remember_flow_models(self):
        if self.project is None or self.model_choice.currentData() != 'flowhmr':
            return
        try:
            base = session.folder(self.project)
            base.mkdir(exist_ok=True)
            prefs = session.read(base/'settings.json') if (base/'settings.json').exists() else {}
            prefs.update(body_model=self.flow_body.currentData(), camera_model=self.flow_camera_model.currentData())
            if self.flow_body.currentData() == 'soma_x':
                prefs.update(correction=self.soma_options(), enabled=self.motion_correction.isChecked(),
                             flow_options=self.selected_flow_options())
            atomic_json(base/'settings.json', prefs)
        except ERRORS as exc:
            self.status.setText('Could not save FlowHMR choices: ' + str(exc))

    def restore_flow_controls(self, flow):
        # Avoid saving a half-restored set of controls while switching bodies.
        from PySide6.QtCore import QSignalBlocker
        if 'camera_model' in flow:
            fill(self.flow_camera_model, CAMERA, flow['camera_model'])
        if 'camera_interval' in flow:
            with QSignalBlocker(self.flow_sampling):
                self.flow_sampling.setCurrentIndex(self.flow_sampling.findData(flow['camera_interval']))
        for control, key in ((self.fast_sam, 'fast_sam'), (self.flow_hamer, 'hamer'),
                             (self.flow_batch4, 'sam_batch4'), (self.flow_gpu_crop, 'sam_gpu_crop'),
                             (self.flow_hand_stride4, 'sam_hand_stride4'), (self.flow_vggt_opt, 'vggt_opt')):
            if key in flow:
                with QSignalBlocker(control):
                    control.setChecked(flow[key])

    def restore_flow_session(self, project, options):
        self.restore_flow_models(options)
        try:
            path = session.folder(project) / 'settings.json'
            prefs = session.read(path) if path.exists() else {}
            self.restore_flow_models({**options, **prefs})
            if self.soma_active():
                self.restore_flow_controls(prefs.get('flow_options', {}))
                self.restore_correction_options(prefs.get('correction', {}))
                blocked = self.motion_correction.blockSignals(True)
                self.motion_correction.setChecked(prefs.get('enabled', True))
                self.motion_correction.blockSignals(blocked)
        except ERRORS as exc:
            self.log.append('Invalid FlowHMR preferences: ' + str(exc))

    def flow_model_changed(self, *_):
        if self.sender() is self.flow_body and self.project is not None:
            self.stop_playback()
            self.clear_preview()
            try:
                state = session.read(self.project/'project.json')
                if self.soma_active():
                    path = session.folder(self.project)/'settings.json'
                    prefs = session.read(path) if path.exists() else {}
                    self.restore_flow_controls(prefs.get('flow_options', {}))
                    self.restore_correction_options(prefs.get('correction', self.soma_options()))
                    enabled = prefs.get('enabled', self.motion_correction.isChecked())
                else:
                    self.manual_lens = state.get('manual_lens')
                    from ..flow_camera import saved_camera_options
                    from ..flow_sam import saved_options
                    from ..vggt_camera_opt import enabled as vggt_opt_enabled
                    camera = saved_camera_options(self.project, state)
                    if camera or (self.project/'hmr4d_results.pt').is_file():
                        self.restore_flow_controls(dict(
                            camera_model=camera.get('camera_model', 'vggt_omega'),
                            camera_interval=camera.get('camera_interval', 0),
                            vggt_opt=vggt_opt_enabled(camera), **saved_options(self.project, state)))
                    self.restore_correction_options(state.get('correction', {}))
                    enabled = state.get('pipeline', {}).get('result', 'corrected_initial').startswith('corrected_')
                blocked = self.motion_correction.blockSignals(True)
                self.motion_correction.setChecked(enabled)
                self.motion_correction.blockSignals(blocked)
                self.active_result = self.selected_result()
                self.refresh_results()
            except ERRORS as exc:
                self.status.setText('Cannot switch FlowHMR result: ' + str(exc))
                self.update_readiness()
                return
        self.remember_flow_models()
        self.update_readiness()

    def close_soma(self):
        if self._soma:
            self.motion_view.set_motion(None)
            self.motion_view.native_vertices = self.motion_view.target_frames = None
            self.motion_view.raw_asset = self.motion_view.target_asset = None
            self.motion_view.native_required = False
            for take in self._soma['takes'].values():
                take.close()
            self._soma = None

    def soma_options(self):
        opts = self.selected_correction_options()
        opts['finger_smoothing'] = False
        if not opts['body_contact'] or opts['mode'] != 'flat':
            opts.update(knee_pin=False, hand_floor_guard=False)
        if not opts['foot_lock']:
            opts['stay_in_place'] = False
        return opts

    def soma_pending(self):
        if not self._soma or not self.motion_correction.isChecked():
            return False
        track = self.contact_tracks['initial']
        return (track['revision'] != track['applied_revision']
                or self.soma_options() != self._soma['pair']['options'])

    def show_soma_actor(self, project, generation):
        # Project loading creates the actor row after the first preview request.
        if (not self.soma_active() or self.project != project
                or generation != self.data_loader.generation or self.people_root is not None):
            return
        from ..single_actor import snapshot_key, snapshot
        import numpy as np
        try:
            key = snapshot_key(project)
            with np.load(project/'tracking.npz', allow_pickle=False) as data:
                arrays = {k:data[k] for k in ('boxes','observed')}
            if len(arrays['boxes']) != self.info['frames']:
                raise ValueError('Tracking timing changed')
            self.video_view.set_observations(arrays)
            self.tracked_actor_ready(generation, project, key, snapshot(project, arrays))
        except ERRORS as exc:
            self.set_people_note('Tracking preview unavailable: ' + str(exc))

    def refresh_soma(self):
        self.update_face_overlay()
        if self.people_root is not None:
            self.request_people_scene()
        if self.project is None:
            return
        try:
            info = session.saved(self.project)
            if self._soma is None and (self.project/'tracking.npz').is_file():
                from PySide6.QtCore import QTimer
                project, generation = self.project, self.data_loader.generation
                QTimer.singleShot(0, self, lambda: self.show_soma_actor(project, generation))
            if info is None:
                self.close_soma()
                self.contact_tracks = {}
                self.slider.has_motion = False
                self.update_foot_contacts()
                self.preview_help.setText('SOMA-X · Reconstruct 3D to generate this result.')
                return
            if self._soma is None or self._soma['info'] != info or self._soma['project'] != self.project:
                source, root, pair = session.resolve(self.project, info)
                report = session.read(root/'correction.json')
                track = session.track(source, pair, report, info['revision'])
                takes = {}
                try:
                    for key in ('initial','corrected'):
                        takes[key], _ = open_take(root/key)
                        takes[key].summaries['initial_joints']['floor'] = float(report['floor'])
                except Exception:
                    for item in takes.values():
                        item.close()
                    raise
                self.close_soma()
                self.manual_lens = info.get('flow_options', {}).get('manual_lens')
                self._soma = dict(info=info, project=self.project, source=source, root=root,
                                  pair=pair, report=report, takes=takes)
                self.contact_tracks = {'initial': track}
            self.show_soma()
        except ERRORS as exc:
            self.close_soma()
            self.contact_tracks = {}
            self.slider.has_motion = False
            self.update_foot_contacts()
            self.preview_help.setText('SOMA-X unavailable: ' + str(exc))

    def show_soma(self):
        item = self._soma
        key = 'corrected' if self.motion_correction.isChecked() else 'initial'
        view = self.motion_view
        bind_view(view, item['takes'][key], fit=False)
        view.path = self.project / 'project.json'
        view.index = self.slider.value()
        self.slider.has_motion = True
        self.update_foot_contacts()
        track = self.contact_tracks['initial']
        self.preview_help.setText('SOMA-X · ' + key + '  ' + track['warning'])
        self.correction_note.setText('Last applied SOMA-X result. Use Apply Correction to update it.')
        self.correction_note.setVisible(self.soma_pending())
        if self.auto_floor.isChecked():
            blocked = self.floor_height.blockSignals(True)
            self.floor_height.setValue(item['report']['floor'])
            self.floor_height.blockSignals(blocked)
        view.update()

    def edit_soma(self, overrides):
        from .. import foot_contacts as timing
        item = self._soma
        if not item or self.busy:
            return
        track = self.contact_tracks['initial']
        try:
            if overrides is None:
                overrides = [None] * (4 + len(timing.BODY_KEYS)) + track['overrides'][4+len(timing.BODY_KEYS):]
            body = {k:v for k,v in zip(timing.TRACK_KEYS, overrides[4:]) if v is not None}
            if session.saved(self.project) != item['info'] or timing.contact_revision(item['source'], 'initial') != track['revision']:
                raise ValueError('SOMA-X changed on disk. Reopen the project.')
            timing.save_edit(item['source'], 'initial', overrides[:4], track['context'], body=body)
            self.contact_tracks['initial'] = session.track(item['source'], item['pair'], item['report'], item['info']['revision'])
            self.status.setText('SOMA-X timing saved. Apply Correction to update motion.')
        except ERRORS as exc:
            self.status.setText('Cannot save SOMA-X timing: ' + str(exc))
        self.show_soma()
        self.update_readiness()

    def run_soma(self, correct=False, *, placement=None):
        if self.busy or self.contact_saving:
            return
        from .assets import runtime_issue
        issue = self.flow_limit() or runtime_issue(correct_only=correct, fast=self.fast_sam.isChecked() or self.flow_hamer.isChecked())
        if issue:
            self.status.setText(issue)
            return
        if not correct and self.video_path is None:
            self.choose_video()
            return
        if correct and not self._soma:
            self.status.setText('Reconstruct SOMA-X first.')
            return
        if self._single_actor and not self._single_actor['checked']:
            self.status.setText('Check Person 1 to reconstruct SOMA-X.')
            return
        from ..models import BY_KEY, ready
        keys = ('gemx_soma_neutral', 'gemx_soma_rig') if correct else self.soma_required_models()
        required = [BY_KEY[k] for k in keys if not ready(BY_KEY[k])]
        if required:
            self.status.setText('Prepare these models first: ' + ', '.join(item.name for item in required))
            self.open_model_manager()
            return
        options = self.soma_options()
        request = dict(options=options, flow_options=self.selected_flow_options(),
                       enabled=self.motion_correction.isChecked())
        if not correct and self.manual_lens is not None:
            request['flow_options']['manual_lens'] = self.manual_lens
        if correct and self.people_root is not None:
            return self.rebuild_soma_group(options, placement)
        if correct:
            request.update(base=self._soma['info']['generation'], revision=self.contact_tracks['initial']['revision'])
            if placement is not None:
                request['placement'] = placement.tolist()
        self._soma_job = (uuid.uuid4().hex, request, correct)
        tracked = self.project is not None and (self.project/'tracking.npz').is_file()
        if self.people_root is not None and not correct:
            self.input_jobs(['flow_soma'])
            if not self.busy:
                self._soma_job = None
            return
        if tracked and not correct:
            state = session.read(self.project / 'project.json')
            tracked = (state.get('fps_mode', 'default') == self.motion_fps.currentData()
                       and state.get('interpolation', '') == self.selected_interpolation()
                       and (not self.info or (not self.slider.clip_in and self.slider.clip_out == self.info['frames'])))
        if not tracked:
            self.input_jobs(['track','flow_soma'])
            if not self.busy:
                self._soma_job = None
        else:
            self.start_jobs([('flow_soma', None)])

    def rebuild_soma_group(self, options=None, placement=None):
        from ..people_store import safe_child
        from .jobs import rebuild
        try:
            requests = {}
            for person in self.people_state['people']:
                for take in person.get('takes', ()):
                    path = safe_child(self.people_root, take['project'])
                    if not (session.folder(path)/'current.json').is_file():
                        continue
                    request = rebuild(path, options=options)
                    if placement is not None:
                        request['placement'] = placement.tolist()
                    requests[path] = request
            if not requests:
                raise ValueError('No reconstructed takes in this group.')
            if self._soma and self.project in requests:
                current = requests[self.project]
                if (current['base'] != self._soma['info']['generation']
                        or current['revision'] != self.contact_tracks['initial']['revision']):
                    raise ValueError('Active take changed. Reopen the project.')
        except ERRORS as exc:
            self.status.setText('Cannot refresh shared scene: ' + str(exc))
            return
        self._people_batch = True
        self._people_inference_jobs = []
        self._people_post_jobs = []
        self._people_return_id = self.active_person_id
        self._people_return_project = self.project
        self._soma_job = (uuid.uuid4().hex, requests, True)
        self.start_jobs([('flow_soma', ['--project', str(path)]) for path in requests])

    def prepare_soma_preview(self):
        from .jobs import rebuild
        if self.busy or self.contact_saving or not self.project:
            return
        if self.people_root is not None:
            return self.rebuild_soma_group()
        try:
            request = rebuild(self.project)
            self._soma_job = (uuid.uuid4().hex, request, True)
            self.start_jobs([('flow_soma', None)])
        except ERRORS as exc:
            self.status.setText('Cannot rebuild SOMA-X preview: ' + str(exc))

    def soma_command(self):
        from .jobs import command
        key, request, correct = self._soma_job
        if correct and self._people_batch:
            request = request[self.job_project.resolve()]
        return command(self.job_project, key, request, correct)

    def finish_soma(self):
        key, _, correct = self._soma_job
        self._soma_job = None
        if self._people_batch:
            self.finish_people_jobs()
            if not self.failed and not self.cancelled:
                self.refresh_soma()
                self.remember_flow_models()
                self.status.setText('Actor takes ready. Review the shared floor and camera before export.')
                if not correct and self.track_face.isChecked():
                    face = self.face_job()
                    if face:
                        self.start_jobs([face])
            self.update_readiness()
            return
        if not self.failed and not self.cancelled:
            try:
                if self.project != self.job_project:
                    raise ValueError('The active project changed')
                session.publish(self.project, key)
                if self.people_root is not None:
                    self.request_people_scene(force=True)
                self.remember_flow_models()
                self.refresh_soma()
                if not self._soma:
                    raise ValueError(self.preview_help.text())
                self.status.setText('Complete. Play the result or choose File > Export...')
            except ERRORS as exc:
                self.failed = True
                self.status.setText('SOMA-X result unavailable: ' + str(exc))
        if not self.failed and not self.cancelled:
            from .character import refresh_plans
            try:
                plans = refresh_plans(self.characters, self.project, self._soma['info'], self._soma['pair'])
                face = self.face_job() if not correct and self.track_face.isChecked() else None
                if face:
                    self.start_jobs([face])
                self.queue_character_refresh(*plans)
                if not face:
                    self.next_character_refresh()
            except ERRORS as exc:
                self.character_refresh_queue = []
                self.status.setText('SOMA-X ready. Retarget characters manually. ' + str(exc))
        self.update_readiness()

    def soma_export_reference(self):
        item = self._soma
        if not item or self.soma_pending() or item['project'] != self.project:
            raise ValueError('Select a prepared SOMA-X result with no pending edits.')
        from .character import reference
        kind = 'corrected_initial' if self.motion_correction.isChecked() else 'initial'
        ref = reference(item['info'], item['pair'], kind)
        return kind, ref, item['root'] / ref['variant'] / 'motion.bvh'
