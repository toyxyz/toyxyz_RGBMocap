"""Link the optional face worker to the ordinary offline processing queue."""
import json

from PySide6.QtCore import QSignalBlocker, Qt
from .face_data import FILE, face_options, manifest, root_for, saved_options

FACE_OPTION_BOXES = (('sensitive_detection', 'face_sensitive'), ('jaw_from_lips', 'face_jaw'),
                     ('steady_blinks', 'face_steady_blinks'))


class FaceWorkspace:
    def face_project(self):
        if self.project is None:
            return None
        root = self.people_root if self.people_root is not None else root_for(self.project)
        return root if (root/'input.mp4').is_file() else None

    def face_job(self):
        root = self.face_project()
        if root is None:
            return None
        arguments = ['--project',str(root)]
        if self.model_choice.currentData() == 'flowhmr':
            arguments += ['--body-model', self.flow_body.currentData()]
        if self.people_state is not None:
            selected = self.checked_people()
            if not selected:
                return None
            for person in selected:
                arguments += ['--person',str(person['id'])]
        arguments += ['--face-options',json.dumps(self.selected_face_options())]
        return 'face_track',arguments

    def selected_face_options(self):
        return {'gnm_reader': self.face_reader.currentData(),
                **{key: getattr(self, name).isChecked() for key, name in FACE_OPTION_BOXES}}

    def restore_face_options(self, options):
        options = face_options(options)
        for key, name in FACE_OPTION_BOXES:
            box = getattr(self, name)
            with QSignalBlocker(box):
                box.setChecked(options[key])
        with QSignalBlocker(self.face_reader):
            self.face_reader.setCurrentIndex(self.face_reader.findData(options['gnm_reader']))
        self.update_face_option_boxes()

    def update_face_option_boxes(self):
        # These two adjust MediaPipe.
        for box in (self.face_sensitive, self.face_jaw):
            box.setEnabled(not self.face_reader.currentData())

    def face_options_toggled(self, _checked=False):
        self.update_face_option_boxes()
        # The face job saves the options; it tracks again only if a capture option changed.
        if self.track_face.isChecked():
            self.track_face_toggled(True)

    def face_playback_archive(self, root):
        from .face_playback import FacePlayback

        if not hasattr(self, '_face_playback'):
            self._face_playback = FacePlayback(self)
            self._face_playback.changed.connect(self.face_playback_ready)
        return self._face_playback.request(root)

    def face_playback_ready(self):
        cache = self._face_playback
        if cache.closed:
            return
        if cache.error:
            self.log.append('Face playback unavailable: ' + cache.error)
        self._stream_frame = None
        self.update_face_overlay(refresh=True)

    def close_face_playback(self):
        if hasattr(self, '_face_playback'):
            self._face_playback.close()

    def neutral_face_person(self):
        item = self.people_list.currentItem()
        if item is not None and isinstance(item.data(Qt.UserRole), str):
            raise ValueError('Select a person in the People list, rather than a character.')
        person = self.current_person()
        if person is None or not isinstance(person.get('id'), int):
            raise ValueError('Select a person in the People list first.')
        return person

    def update_neutral_face_controls(self, archive):
        if not hasattr(self, 'set_neutral_face'):
            return
        ready = archive is not None and not self.busy and not self.contact_saving
        try:
            person = self.neutral_face_person()
            ident = person['id']
            ready = ready and ident in archive.index
        except (ValueError, AttributeError):
            person, ident, ready = None, None, False
        frame = archive.neutral_frames.get(ident) if archive is not None else None
        name = person.get('name', 'Person ' + str(ident)) if person else 'Face'
        self.set_neutral_face.setEnabled(bool(ready))
        self.reset_neutral_face.setEnabled(bool(ready and frame is not None))
        self.neutral_face_note.setText(name + (' · Neutral frame ' + str(frame + 1)
                                               if frame is not None else ' · Neutral: Default'))

    def set_current_neutral_face(self):
        if self.busy or self.contact_saving:
            return
        try:
            from .face_neutral import set_neutral
            root = self.face_project()
            archive = self.face_playback_archive(root)
            if archive is None:
                raise ValueError('Wait for the saved face tracking data to load, or run Track Face first.')
            person = self.neutral_face_person()
            project, frame = self.project, self.motion_view.index
            if self.people_state:
                if self.scene_data is None:
                    raise ValueError('Wait for the people scene to load.')
                current = self.scene_data.take_at(person['id'], self.motion_view.scene_time, self.project)
                if current is None:
                    raise ValueError('This person has no take at the current timeline position.')
                take, frame = current
                project = take.project
            slot, sample, source = archive.resolve(project, frame, person=person['id'])
            if sample < 0 or sample != source:
                raise ValueError('Choose a frame where this person’s face was tracked successfully, rather than a held expression.')
            self.stop_playback()
            set_neutral(archive, person['id'], int(source))
            self._stream_frame = None
            self.update_face_overlay(refresh=True)
            self.status.setText(person.get('name', 'Person') + ' neutral face set at capture frame ' + str(source + 1) + '.')
        except (OSError, ValueError, KeyError, IndexError) as error:
            self.status.setText('Cannot set neutral face: ' + str(error))

    def reset_current_neutral_face(self):
        if self.busy or self.contact_saving:
            return
        try:
            from .face_neutral import reset_neutral
            root = self.face_project()
            if root is None:
                return
            person = self.neutral_face_person()
            reset_neutral(root, person['id'])
            self._stream_frame = None
            self.update_face_overlay(refresh=True)
            self.status.setText(person.get('name', 'Person') + ' neutral face reset.')
        except (OSError, ValueError, KeyError) as error:
            self.status.setText('Cannot reset neutral face: ' + str(error))

    def update_face_overlay(self, refresh=False):
        enabled = self.track_face.isChecked()
        archive = None
        try:
            # Also let active streaming reuse this preparation when overlay is off.
            root = self.face_project()
            archive = self.face_playback_archive(root)
        except (OSError, ValueError, KeyError):
            root = None
        self.update_neutral_face_controls(archive)
        visible_archive = archive if enabled else None
        key = (root, id(visible_archive)) if enabled and root is not None else None
        if refresh or key != getattr(self, '_face_overlay_key', None):
            self._face_overlay_key = key
            self.motion_view.face_archive = visible_archive
            self.motion_view.face_surfaces.clear()
            self.motion_view.face_manifests.clear()
            self.motion_view.update()

    def restore_track_face(self, enabled):
        with QSignalBlocker(self.track_face):
            self.track_face.setChecked(enabled is True)
        self.restore_face_options(self.saved_face_options())
        self.update_face_overlay()

    def saved_face_options(self):
        # The options of the saved capture; a project without one starts from the defaults.
        root = self.face_project()
        try:
            state = manifest(root) if root is not None else {}
        except (OSError, ValueError):
            state = {}
        if root is not None and ('face_options' in state or (root/FILE).is_file()):
            return saved_options(root, state)
        defaults = self.default_groups()
        return defaults and defaults['face_options']

    def track_face_toggled(self, enabled):
        self.update_face_overlay(refresh=True)
        if enabled and not self.busy and not self.contact_saving:
            try:
                job=self.face_job()
                if job is not None and self.face_reader.currentData():
                    from .face_gnm import missing_models
                    if missing_models():
                        self.status.setText('Download the two GNM models in Model Manager, or set Face Reader to MediaPipe.')
                        self.open_model_manager()
                        return
                if job is not None:
                    self.start_jobs([job])
            except (OSError,ValueError) as error:
                self.status.setText('Face tracking unavailable: '+str(error))

    def queue_face_after_reconstruction(self):
        if self.model_choice.currentData()=='vidihand2':
            return
        if (self.jobs or self.failed or self.cancelled or not self.track_face.isChecked()
                or not self._batch_has_motion or self.current_stage not in
                ('export','flow_export','gemx_reconstruct','mamma_publish','prompthmr_publish')):
            return
        try:
            job=self.face_job()
            if job is not None:
                self.jobs.append(job)
        except (OSError,ValueError) as error:
            self.log.append('Face tracking unavailable: '+str(error))
