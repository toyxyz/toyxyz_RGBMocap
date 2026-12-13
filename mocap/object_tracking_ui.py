"""Object masks, job progress and object rows in the motion workspace."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np
from PySide6.QtCore import QProcess, QPointF, QRectF, QTimer, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen
from PySide6.QtWidgets import (QComboBox, QDialog, QFileDialog, QHBoxLayout, QLabel, QLineEdit, QListWidgetItem,
                               QMenu, QMessageBox, QProgressBar, QPushButton, QSlider, QVBoxLayout, QWidget)

from .object_tracking_worker import mask_at, mose3_assets, read_masks, runtime_root, snap_to_mask
from .foot_contacts import normalize_track
from .object_attach import attach_track, palm_points, part_frames, track_space
from .object_tracks import (MAX_FRAMES, POSE_POINT_COUNTS, commit_track, contact_candidates, interpolate_object_gaps,
                            frame_at, load_object_camera, load_track, pose_points_ready, read_objects, remove_track, track_folder,
                            write_objects)
from .paths import ROOT
from .storage import atomic_json
from .viewer import VideoView


SAM_POINT_HELP = ('Click to include, Alt-click to exclude, or right-click to remove a point. '
                  'Shift-drag marks a region. Click Track Mask to run SAM 3.1.')


class MaskView(VideoView):
    clicked = Signal(int, object)
    negative_clicked = Signal(int, object)
    sam_point_removed = Signal(int, int, bool)
    undo_point = Signal(int)
    region_changed = Signal(int, object)
    region_started = Signal()

    def __init__(self):
        super().__init__()
        self.show_observations = False
        self.data = None
        self.points = {}
        self.negative_points = {}
        self.pose_points = {}
        self.edit_pose_points = False
        self.kind = 'Sphere'
        self.regions = {}
        self.drag_region = None
        self.overlay_visible = True

    def sam_marks(self, rect):
        for negative, marks in ((False, self.points), (True, self.negative_points)):
            for index, (x,y) in enumerate(marks.get(self.index, ())):
                yield index, negative, QPointF(rect.x()+x*rect.width(), rect.y()+y*rect.height())

    def mousePressEvent(self, event):
        if self.frame is not None and self.index == self.requested_index:
            rect = self.image_rect()
            if rect.contains(event.position()) and event.button() == Qt.RightButton:
                if self.edit_pose_points:
                    self.undo_point.emit(self.index)
                else:
                    nearest, limit = None, 9 ** 2
                    for index, negative, point in self.sam_marks(rect):
                        delta = point-event.position()
                        distance = QPointF.dotProduct(delta, delta)
                        if distance <= limit:
                            nearest, limit = (index, negative), distance
                    if nearest is not None:
                        self.sam_point_removed.emit(self.index, *nearest)
                return
            if rect.contains(event.position()) and event.button() == Qt.LeftButton:
                if not self.edit_pose_points and event.modifiers() & Qt.ShiftModifier:
                    self.region_started.emit()
                    self.drag_region = QRectF(event.position(), event.position())
                    return
                point = event.position() - rect.topLeft()
                mark = [min(.999999, point.x()/rect.width()), min(.999999, point.y()/rect.height())]
                if not self.edit_pose_points and event.modifiers() & Qt.AltModifier:
                    self.negative_clicked.emit(self.index, mark)
                else:
                    self.clicked.emit(self.index, mark)
                return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self.drag_region is not None and event.buttons() & Qt.LeftButton:
            self.drag_region.setBottomRight(event.position())
            self.update()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if self.drag_region is not None and event.button() == Qt.LeftButton:
            rect = self.image_rect()
            box = self.drag_region.normalized().intersected(rect)
            self.drag_region = None
            if box.width() > 5 and box.height() > 5:
                self.region_changed.emit(self.index, [(box.left()-rect.left())/rect.width(),
                                         (box.top()-rect.top())/rect.height(),
                                         box.width()/rect.width(), box.height()/rect.height()])
            self.update()
            return
        super().mouseReleaseEvent(event)

    def paintEvent(self, event):
        super().paintEvent(event)
        if self.frame is None:
            return
        painter = QPainter(self)
        rect = self.image_rect()
        if self.overlay_visible and self.data is not None:
            packed, height, width = self.data
            if 0 <= self.index < len(packed):
                mask = mask_at(packed, height, width, self.index)
                rgba = np.full((height, width, 4), (212, 74, 255, 0), np.uint8)
                rgba[..., 3] = mask * 160
                image = QImage(rgba.data, width, height, width*4, QImage.Format_RGBA8888)
                painter.drawImage(rect, image)
        painter.setPen(QPen(QColor('#252525'), 2))
        if not self.edit_pose_points:
            for _, negative, point in self.sam_marks(rect):
                painter.setBrush(QColor('#ff4b5f' if negative else '#ffc76b'))
                painter.drawEllipse(point, 5, 5)
        region = self.regions.get(self.index)
        painter.setBrush(Qt.NoBrush)
        painter.setPen(QPen(QColor('#ffc76b'), 1.2, Qt.DashLine))
        if self.drag_region is not None:
            painter.drawRect(self.drag_region.normalized())
        elif region is not None and not self.edit_pose_points:
            x, y, width, height = region
            painter.drawRect(QRectF(rect.x()+x*rect.width(), rect.y()+y*rect.height(),
                                   width*rect.width(), height*rect.height()))
        points = [QPointF(rect.x()+x*rect.width(), rect.y()+y*rect.height())
                  for x, y in self.pose_points.get(self.index, ())]
        painter.setRenderHint(QPainter.Antialiasing)
        if self.kind == 'Rod' and len(points) >= 2:
            painter.setPen(QPen(QColor('#202020'), 4.5))
            painter.drawLine(points[0], points[1])
            painter.setPen(QPen(QColor('#7ae8f1'), 2))
            painter.drawLine(points[0], points[1])
        role_labels = {'Sphere': ('Center',), 'Rod': ('Grip', 'Tip')}.get(self.kind, ())
        for index, point in enumerate(points):
            label = role_labels[index] if index < len(role_labels) else str(index+1)
            painter.setBrush(QColor('#7ae8f1'))
            painter.setPen(QPen(QColor('#202020'), 2))
            painter.drawEllipse(point, 4, 4)
            label_pos = point + QPointF(-painter.fontMetrics().horizontalAdvance(label)-8, -6)
            if label_pos.x() < rect.left():
                label_pos.setX(point.x()+8)
            painter.setPen(QColor('#a6faff'))
            painter.drawText(label_pos, label)


class ObjectTrackingDialog(QDialog):
    def __init__(self, owner, context):
        super().__init__(owner)
        self.owner, self.context = owner, context
        self.setWindowTitle('Object Tracking')
        self.resize(820, 650)
        self.temp = TemporaryDirectory(prefix='rgbmocap-object-')
        self.folder = Path(self.temp.name)
        self.process = QProcess(self)
        self.process.readyReadStandardOutput.connect(self.progress_events)
        self.process.readyReadStandardError.connect(self.log_events)
        self.process.finished.connect(self.job_finished)
        self.process.errorOccurred.connect(self.process_error)
        self.buffer = b''
        self.stderr_buffer = b''
        self.stage = None
        self.reference = None
        self.completed = self.cancelled = self.got_complete = False
        self.last_error = ''
        self.shape = QComboBox()
        self.shape.addItems(list(POSE_POINT_COUNTS))
        self.status = QLabel(SAM_POINT_HELP)
        self.status.setWordWrap(True)
        self.video = MaskView()
        self.video.clicked.connect(self.mark)
        self.video.negative_clicked.connect(lambda frame, point: self.mark(frame, point, negative=True))
        self.video.sam_point_removed.connect(self.remove_sam_point)
        self.video.undo_point.connect(self.undo_pose_point)
        self.video.region_changed.connect(self.mark_region)
        self.video.region_started.connect(self.pause)
        self.video.frame_presented.connect(self.presented)
        self.video.decode_error.connect(self.status.setText)
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(0, context['frames']-1)
        self.slider.valueChanged.connect(self.video.seek)
        self.frame_label = QLabel('')
        self.play = QPushButton('Play')
        self.play.clicked.connect(self.toggle_play)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.play_tick)
        transport = QHBoxLayout()
        transport.addWidget(self.play)
        for name, delta in (('Previous Frame', -1), ('Next Frame', 1)):
            button = QPushButton(name)
            button.clicked.connect(lambda checked=False, step=delta: self.step(step))
            transport.addWidget(button)
        transport.addWidget(self.frame_label)
        transport.addStretch()
        self.mask_toggle = QPushButton('Show Mask')
        self.mask_toggle.setCheckable(True)
        self.mask_toggle.setChecked(True)
        self.mask_toggle.toggled.connect(self.toggle_mask)
        transport.addWidget(self.mask_toggle)
        self.point_mode = QComboBox()
        self.point_mode.addItems(['SAM Points', 'MoSE3 Points'])
        self.point_mode.currentIndexChanged.connect(self.change_point_mode)
        self.shape.currentTextChanged.connect(self.change_shape)
        transport.addWidget(self.point_mode)
        layout = QVBoxLayout(self)
        form = QHBoxLayout()
        form.addWidget(QLabel('Shape'))
        form.addWidget(self.shape)
        self.size_frame = QPushButton('Size Reference · Frame 1')
        self.size_frame.clicked.connect(self.choose_reference)
        form.addWidget(self.size_frame)
        self.hint = QLineEdit()
        self.hint.setPlaceholderText('Object description (optional)')
        self.hint.setMaxLength(128)
        self.hint.setToolTip('Describe the target if a point alone does not produce a mask. Shift-drag can add a region.')
        self.hint.textEdited.connect(self.invalidate_mask)
        form.addWidget(self.hint, 1)
        form.addStretch()
        self.clear_marks = QPushButton('Clear Points')
        self.clear_marks.clicked.connect(self.reset_points)
        form.addWidget(self.clear_marks)
        layout.addLayout(form)
        layout.addWidget(self.video, 1)
        layout.addWidget(self.slider)
        layout.addLayout(transport)
        layout.addWidget(self.status)
        self.progress = QProgressBar()
        self.progress.hide()
        layout.addWidget(self.progress)
        controls = QHBoxLayout()
        self.mask_button = QPushButton('Track Mask')
        self.mask_button.clicked.connect(lambda: self.start('mask'))
        self.track_button = QPushButton('Track 3D')
        self.track_button.clicked.connect(lambda: self.start('track'))
        self.add_button = QPushButton('Add Object')
        self.add_button.clicked.connect(self.add_object)
        self.cancel = QPushButton('Close')
        self.cancel.clicked.connect(self.reject)
        for button in (self.mask_button, self.track_button, self.add_button, self.cancel):
            controls.addWidget(button)
        layout.addLayout(controls)
        self.video.open(Path(context['video']))
        self.slider.setValue(context['cursor'])
        self.presented(0)
        self.sync()

    def sync(self):
        idle = self.stage is None
        editable = idle and not self.completed
        have_mask = self.video.data is not None
        self.mask_button.setEnabled(editable and bool(self.video.points or self.video.regions)
                                    and not self.unseeded_exclusions())
        marks = self.video.pose_points
        self.track_button.setEnabled(editable and have_mask and bool(marks)
                                     and all(pose_points_ready(self.video.kind, points) for points in marks.values()))
        self.add_button.setEnabled(idle and self.completed)
        self.point_mode.setVisible(have_mask)
        self.point_mode.setEnabled(editable)
        self.mask_toggle.setEnabled(have_mask)
        for widget in (self.shape, self.size_frame, self.clear_marks, self.hint):
            widget.setEnabled(editable)
        self.cancel.setText('Close' if idle else 'Cancel Job')

    def presented(self, index):
        self.frame_label.setText(f'{index+1} / {self.context["frames"]}')
        if self.video.data is not None:
            packed, _, _ = self.video.data
            if 0 <= index < len(packed):
                self.frame_label.setText(self.frame_label.text() + (' · Mask' if packed[index].any() else ' · Missing mask'))

    def step(self, delta):
        self.pause()
        self.slider.setValue(self.slider.value()+delta)

    def pause(self):
        self.timer.stop()
        self.play.setText('Play')

    def toggle_play(self):
        if self.timer.isActive():
            self.pause()
            return
        if self.slider.value() == self.slider.maximum():
            self.slider.setValue(0)
        self.anchor, self.started = self.slider.value(), monotonic()
        self.timer.start(15)
        self.play.setText('Pause')

    def play_tick(self):
        frame = self.anchor + int((monotonic()-self.started) * self.context['fps'])
        self.slider.setValue(frame)
        if frame >= self.slider.maximum():
            self.pause()

    def toggle_mask(self, visible):
        self.video.overlay_visible = visible
        self.video.update()

    def mark(self, frame, point, negative=False):
        if self.stage is None and not self.completed:
            self.pause()
            if self.video.edit_pose_points:
                self.mark_pose_point(frame, point)
            else:
                marks = self.video.negative_points if negative else self.video.points
                marks.setdefault(frame, []).append(point)
                self.invalidate_mask()

    def remove_sam_point(self, frame, index, negative):
        if self.stage is not None or self.completed:
            return
        self.pause()
        marks = self.video.negative_points if negative else self.video.points
        points = marks[frame]
        del points[index]
        if not points:
            del marks[frame]
        self.invalidate_mask()

    def change_shape(self, kind):
        self.video.kind = kind
        self.video.pose_points.clear()
        self.video.update()
        if self.video.edit_pose_points:
            self.pose_help()
        self.sync()

    def change_point_mode(self, index):
        self.video.edit_pose_points = index == 1
        if index == 1:
            self.mask_toggle.setChecked(True)
            self.pose_help()
        else:
            self.status.setText(SAM_POINT_HELP)
        self.video.update()

    def pose_help(self):
        instruction = {
            'Sphere': 'Mark the center of the ball. Add up to four optional points on its visible surface.',
            'Rod': 'Mark the grip, then the far tip. Add up to six optional points along the rod.',
            'Box': 'Mark 3–8 visible corners or surface features spread across the box.',
        }[self.video.kind]
        self.status.setText(instruction + ' Right-click to undo a point on this frame.')

    def mark_pose_point(self, frame, point):
        packed, height, width = self.video.data
        mask = mask_at(packed, height, width, frame)
        snapped = snap_to_mask(mask, point)
        if snapped is None:
            self.status.setText('Click inside the SAM mask or move to a frame where the object is visible.')
            return
        points = self.video.pose_points.setdefault(frame, [])
        if len(points) >= POSE_POINT_COUNTS[self.video.kind][1]:
            self.status.setText('This frame has the maximum number of points. Right-click to replace the last one.')
            return
        if snapped in points:
            self.status.setText('Choose a different position on the mask.')
            return
        points.append(snapped)
        if self.video.kind == 'Box' and len(points) >= 3 and not pose_points_ready('Box', points):
            self.status.setText('Place a point away from the line formed by the other points.')
        else:
            self.pose_help()
        self.video.update()
        self.sync()

    def undo_pose_point(self, frame):
        if self.stage is not None or self.completed:
            return
        points = self.video.pose_points.get(frame)
        if points:
            points.pop()
            if not points:
                del self.video.pose_points[frame]
        self.pose_help()
        self.video.update()
        self.sync()

    def mark_region(self, frame, region):
        if self.stage is None and not self.completed:
            self.pause()
            self.video.regions[frame] = region
            self.invalidate_mask()

    def unseeded_exclusions(self):
        return self.video.negative_points.keys() - self.video.points.keys() - self.video.regions.keys()

    def invalidate_mask(self, *_):
        self.video.data = None
        self.video.pose_points.clear()
        self.point_mode.setCurrentIndex(0)
        unseeded = self.unseeded_exclusions()
        self.status.setText(f'Add an include point or region on frame {min(unseeded)+1} to use its red points.'
                            if unseeded else SAM_POINT_HELP)
        self.video.update()
        self.presented(self.video.index)
        self.sync()

    def reset_points(self):
        if self.video.edit_pose_points and not self.completed:
            self.video.pose_points.pop(self.video.index, None)
            self.pose_help()
            self.video.update()
            self.sync()
            return
        self.video.points.clear()
        self.video.negative_points.clear()
        self.video.regions.clear()
        self.invalidate_mask()

    def choose_reference(self):
        self.pause()
        self.reference = self.video.index
        self.size_frame.setText(f'Size Reference · Frame {self.reference+1}')

    def add_object(self):
        self.completed = False
        self.reference = None
        self.size_frame.setText('Size Reference · Frame 1')
        self.hint.clear()
        self.point_mode.setCurrentIndex(0)
        self.reset_points()
        self.status.setText('Click the next object, then click Track Mask.')
        self.progress.hide()

    def start(self, stage):
        self.pause()
        try:
            exe = runtime_root() / 'runtime_exmr' / 'python.exe'
            if not exe.is_file():
                raise ValueError('The ExMR runtime is missing. Run install.cmd before object tracking.')
            if stage == 'mask':
                from .sam31_runtime import location
                location(runtime_root())
            else:
                mose3_assets()
                if not self.video.data[0][self.reference or 0].any():
                    raise ValueError('No mask at the size reference. Go to a visible frame and click Size Reference.')
                np.save(self.folder/'body.npy', self.context['body'], allow_pickle=False)
            request = {key: self.context[key] for key in ('video', 'frames', 'fps', 'width', 'height', 'K', 'camera_to_world')}
            if 'camera_displacement' in self.context:
                request['camera_displacement'] = self.context['camera_displacement']
            points = dict(self.video.points)
            for frame, (x, y, width, height) in self.video.regions.items():
                points.setdefault(frame, [[x+width/2, y+height/2]])
            request.update(points=points, negative_points=self.video.negative_points,
                           regions=self.video.regions, hint=self.hint.text().strip(),
                           kind=self.shape.currentText(), reference=self.reference, mose_points=self.video.pose_points)
            atomic_json(self.folder/'request.json', request)
        except (RuntimeError, OSError, ValueError) as error:
            self.status.setText(str(error))
            return
        self.request = request
        self.stage = stage
        self.buffer = b''
        self.stderr_buffer = b''
        self.cancelled = self.got_complete = False
        self.last_error = ''
        self.progress.setRange(0, 0)
        self.progress.show()
        self.status.setText('Starting object tracking…')
        self.sync()
        self.process.start(str(exe), ['-I', '-X', 'utf8', '-B', '-u', str(ROOT/'object_worker_boot.py'),
                                       stage, str(self.folder)])

    def progress_events(self):
        self.buffer += bytes(self.process.readAllStandardOutput())
        lines = self.buffer.split(b'\n')
        self.buffer = lines.pop()[-65536:]
        for line in lines:
            if not line.startswith(b'@@MOCAP@@'):
                if line.strip():
                    self.owner.log.append(line[-8192:].decode('utf-8', errors='replace'))
                continue
            try:
                event = json.loads(line[len(b'@@MOCAP@@'):])
            except ValueError as error:
                self.owner.log.append(f'Invalid object worker event. {error}')
                continue
            message = event.get('message')
            if message:
                self.status.setText(message)
            if event['type'] == 'progress' and event['total']:
                self.progress.setRange(0, 100)
                self.progress.setValue(min(99, int(event['current'] * 100 / event['total'])))
            elif event['type'] == 'complete':
                self.got_complete = True
            elif event['type'] == 'failed':
                self.last_error = message

    def log_events(self, final=False):
        self.stderr_buffer += bytes(self.process.readAllStandardError()).replace(b'\r', b'\n')
        lines = self.stderr_buffer.split(b'\n')
        self.stderr_buffer = lines.pop()[-65536:]
        if final:
            lines.append(self.stderr_buffer)
            self.stderr_buffer = b''
        for line in lines:
            if line.strip():
                self.owner.log.append(line[-8192:].decode('utf-8', errors='replace'))

    def process_error(self, error):
        if error == QProcess.FailedToStart:
            self.stage = None
            self.progress.hide()
            self.status.setText(self.process.errorString())
            self.sync()

    def job_finished(self, code, _exit_status):
        self.progress_events()
        self.log_events(final=True)
        stage, self.stage = self.stage, None
        if stage is None:
            return
        try:
            if self.cancelled:
                raise ValueError('Object tracking cancelled.')
            if code or not self.got_complete:
                raise ValueError(self.last_error or f'Object worker exited with code {code}.')
            if stage == 'mask':
                self.video.data = read_masks(self.folder)
                self.video.pose_points.clear()
                self.mask_toggle.setChecked(True)
                self.point_mode.setCurrentIndex(1)
                self.pose_help()
                self.video.update()
                self.presented(self.video.index)
            else:
                record = self.owner.publish_object(self.context, self.folder, self.request)
                self.completed = True
                self.status.setText(f'{record["name"]} is ready in the 3D viewport.')
            self.progress.setRange(0, 100)
            self.progress.setValue(100)
        except (OSError, ValueError, KeyError, RuntimeError) as error:
            self.progress.hide()
            self.status.setText(str(error))
        self.sync()

    def reject(self):
        if self.stage is not None:
            self.cancelled = True
            self.process.kill()
            return
        self.pause()
        self.video.shutdown()
        self.temp.cleanup()
        super().reject()

    def closeEvent(self, event):
        if self.stage is not None:
            event.ignore()
            self.reject()
        else:
            super().closeEvent(event)


class ObjectWorkspace:
    def init_objects(self):
        self._object_key = None
        self._object_rows = []
        self._object_tracks = {}
        self._object_display_tracks = {}
        self._object_editor = None
        self._object_contact_people = {}
        self._object_contact_auto = {}
        self._rod_contacts = {}
        self._object_attached = {}
        self._object_contact_state = None
        self._object_alignment_key = None
        self._object_alignment_value = None

    def object_root(self):
        if self.project is None or self.model_choice.currentData() != 'flowhmr':
            return None
        return Path(self.people_root or self.project).resolve()

    def object_people(self):
        if self.scene_data is not None and self.people_root is not None:
            ready = {take.ident for take in self.scene_data.by_project.values()}
            return [(row['id'], row['name']) for row in self.people_state['people'] if row['id'] in ready]
        view = self.motion_view
        if (self.people_root is None and view.joints is not None and view.path is not None
                and self.project == view.path.parent):
            return [(1, (self._single_actor or {}).get('name', 'Person 1'))]
        return []

    def object_alignment(self):
        if self.people_root is not None:
            return self.scene_data.alignment if self.scene_data is not None else None
        from .camera_alignment import FILENAME, read
        if self.project is None:
            return None
        path = self.project/FILENAME
        try:
            stamp = path.stat().st_mtime_ns
        except FileNotFoundError:
            stamp = None
        key = (self.project, stamp, self.preview_signature)
        if key != self._object_alignment_key:
            alignment = read(self.project)
            self._object_alignment_value = np.asarray(alignment) if alignment is not None else None
            self._object_alignment_key = key
        return self._object_alignment_value

    def object_pose_at(self, ident, seconds):
        """Resolve the selected result's source human, independently of visibility."""
        view = self.motion_view
        if self.scene_data is not None and self.people_root is not None:
            entry = self.scene_data.take_at(ident, seconds, preferred=self.project)
            if entry:
                take, frame = entry
                return take.points(frame)
        elif view.joints is not None and self.info and self.project == getattr(view.path, 'parent', None):
            index = int(np.floor((seconds-self.source_offset) * self.info['fps'] + 1e-6))
            if 0 <= index < len(view.joints):
                return np.asarray(view.joints[index])
        return None

    def object_rotations_at(self, ident, seconds):
        """Global joint rotations matching object_pose_at, or None when the result has none."""
        view = self.motion_view
        if self.scene_data is not None and self.people_root is not None:
            entry = self.scene_data.take_at(ident, seconds, preferred=self.project)
            if entry:
                take, frame = entry
                rotations = take.arrays.get('rotations')
                if rotations is not None and frame < len(rotations):
                    return np.einsum('ij,kjl->kil', take.transform[:3, :3], rotations[frame])
        elif view.rotations is not None and self.info and self.project == getattr(view.path, 'parent', None):
            index = int(np.floor((seconds-self.source_offset) * self.info['fps'] + 1e-6))
            if 0 <= index < len(view.rotations):
                return np.asarray(view.rotations[index])
        return None

    def object_camera(self):
        from .camera_tracks import load
        from .people_store import safe_child
        root = self.object_root()
        project = self.project
        if self.people_root is not None:
            project = safe_child(root, self.scene_data.reference['anchor'])
        data = load(project, self.people_root)
        if not data or data['model'] != 'flowhmr':
            raise ValueError('Object tracking requires a saved FlowHMR camera.')
        if not data['static_camera']:
            from .flow_camera import saved_camera_options
            manifest = json.loads((root/'project.json').read_text(encoding='utf-8'))
            if not saved_camera_options(root, manifest).get('vggt_opt', True):
                raise ValueError('Enable VGGT-Ω OPT and reconstruct the moving-camera clip for object tracking.')
            if data['cameras'][0]['displacement'] is None:
                raise ValueError('The saved FlowHMR camera has no displacement track.')
        return data

    def object_context(self):
        from .result_artifacts import file_stat
        root = self.object_root()
        people = self.object_people()
        if root is None or not people:
            raise ValueError('Reconstruct a person with FlowHMR first.')
        data = self.object_camera()
        manifest = json.loads((root/'project.json').read_text(encoding='utf-8'))
        camera = data['cameras'][0]
        video = root/'input.mp4'
        frames, width, height, fps, start = (manifest[key] for key in ('frames', 'width', 'height', 'fps', 'start'))
        if not video.is_file() or not 1 <= frames <= MAX_FRAMES:
            raise ValueError(f'Object tracking needs a prepared working clip of up to {MAX_FRAMES} frames.')
        moving = not data['static_camera']
        if moving:
            indices = np.rint((start+np.arange(frames)/fps-camera['start'])*camera['fps']).astype(int)
            if indices.min() < 0 or indices.max() >= len(camera['matrices']):
                raise ValueError('The saved camera path does not cover this working clip.')
            world_to_camera = camera['matrices'][indices]
            displacement = camera['displacement'][indices].copy()
            displacement -= displacement[0]
        else:
            world_to_camera = camera['matrices'][0]
        alignment = data['camera_alignment']
        base_matrix = world_to_camera if alignment is None else world_to_camera @ alignment
        body = np.full((frames, 22, 3), np.nan, np.float32)
        for frame in range(frames):
            seconds = start + frame/fps
            transform = world_to_camera[frame] if moving else world_to_camera
            for ident, _ in people:
                if (points := self.object_pose_at(ident, seconds)) is not None:
                    body[frame] = points[:22] @ transform[:3, :3].T + transform[:3, 3]
                    break
        cursor = round((self.motion_view.scene_time-start)*fps)
        context = dict(root=root, video=str(video), frames=frames, width=width, height=height, fps=fps, start=start,
                       cursor=min(frames-1, max(0, cursor)), K=camera['K'].tolist(), body=body,
                       camera_to_world=np.linalg.inv(base_matrix).tolist(), sources=data['camera_sources'],
                       media_stamp=file_stat(video))
        if moving:
            if alignment is not None:
                displacement = displacement @ np.asarray(alignment)[:3,:3]
            context.update(camera_displacement=displacement.tolist(), camera_stamp=file_stat(root/'flow_camera.npz'))
        return context

    def sync_object_readiness(self):
        if not hasattr(self, 'track_object_button'):
            return
        root = self.object_root()
        reason = ''
        if root is None or not self.object_people():
            reason = 'Reconstruct a person with FlowHMR first.'
        else:
            try:
                from .flow_camera import saved_camera_options
                manifest = json.loads((root/'project.json').read_text(encoding='utf-8'))
                options = saved_camera_options(root, manifest)
                if options.get('camera_interval', 0) != -1 and not options.get('vggt_opt', True):
                    reason = 'Moving-camera object tracking requires a reconstruction with VGGT-Ω OPT.'
            except (OSError, ValueError, TypeError):
                reason = 'The prepared clip is unavailable.'
        self.track_object_button.setEnabled(not (self.busy or self.contact_saving or reason or self._object_editor))
        self.track_object_button.setToolTip(reason or 'Track a sphere, rod or box in the reconstructed scene.')

    def open_object_tracking(self):
        try:
            self.stop_playback()
            self.end_object_edit(False)
            dialog = ObjectTrackingDialog(self, self.object_context())
            try:
                dialog.exec()
            finally:
                dialog.deleteLater()
        except (OSError, ValueError, KeyError, RuntimeError) as error:
            QMessageBox.warning(self, 'Object Tracking', str(error))

    def publish_object(self, context, folder, request):
        from .result_artifacts import file_stat
        root = self.object_root()
        if (root != context['root'] or context['media_stamp'] != file_stat(root/'input.mp4')
                or any(file_stat(Path(path)) != stamp for path, stamp in context['sources'].items())):
            raise ValueError('The scene changed while the object was tracking.')
        if len(load_track(folder)['valid']) != context['frames']:
            raise ValueError('Object track frame count does not match the working clip.')
        meta = {key: context[key] for key in ('start', 'fps', 'media_stamp')}
        if 'camera_stamp' in context:
            meta['camera_stamp'] = context['camera_stamp']
        else:
            meta['camera_to_world'] = context['camera_to_world']
        meta.update(kind=request['kind'], size_reference=request['reference'], points=request['points'],
                    mose_points=request.get('mose_points', {}),
                    negative_points=request.get('negative_points', {}),
                    regions=request.get('regions', {}), hint=request.get('hint', ''))
        record = commit_track(root, folder, meta)
        self.append_object_rows()
        for idx in range(self.people_list.count()):
            item = self.people_list.item(idx)
            if item.data(Qt.UserRole) == 'object:'+record['id']:
                self.people_list.setCurrentItem(item)
                self.people_tabs.setCurrentIndex(0)
                break
        return record

    def append_object_rows(self):
        from .result_artifacts import file_stat
        root = self.object_root()
        media = None
        camera_stamp = None
        if root is not None:
            index = root/'objects/index.json'
            stamp = index.stat().st_mtime_ns if index.is_file() else None
            if stamp is not None and (root/'input.mp4').is_file():
                media = file_stat(root/'input.mp4')
                camera_path = root/'flow_camera.npz'
                if camera_path.is_file():
                    camera_stamp = file_stat(camera_path)
        else:
            stamp = None
        key = (root, stamp, media, camera_stamp)
        reload = self._object_key != key
        if reload:
            if self._object_key is None or self._object_key[0] != root or self._object_key[2:] != key[2:]:
                self._rod_contacts.clear()
                self._object_attached.clear()
            self._object_key = key
            self._object_rows = []
            self._object_tracks = {}
            self._object_display_tracks = {}
            if root is not None:
                try:
                    for row in read_objects(root):
                        track = load_track(track_folder(root, row['id']))
                        row['_stale'] = row.get('media_stamp', media) != media
                        row['_stale'] |= row.get('camera_stamp', camera_stamp) != camera_stamp
                        self._object_tracks[row['id']] = track
                        self._object_display_tracks[row['id']] = interpolate_object_gaps(track)
                        self._object_rows.append(row)
                except (OSError, ValueError, KeyError, TypeError) as error:
                    self.status.setText(f'Cannot load object tracks. {error}')
        self.motion_view.object_workspace = self
        listing = self.people_list
        selected = listing.currentItem()
        active_key = selected.data(Qt.UserRole) if selected is not None else None
        wanted = ['object:'+row['id'] for row in self._object_rows]
        start = listing.count()-len(wanted)
        if not reload and start >= 0 and all(listing.item(start+i).data(Qt.UserRole) == name for i, name in enumerate(wanted)):
            if all(not self.is_object(listing.item(i)) for i in range(start)):
                self.update_foot_contacts()
                self.motion_view.update()
                return
        blocked = listing.blockSignals(True)
        try:
            for index in reversed(range(listing.count())):
                if self.is_object(listing.item(index)):
                    listing.takeItem(index)
            for row in self._object_rows:
                item = QListWidgetItem(row['name'])
                item.setData(Qt.UserRole, 'object:'+row['id'])
                item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
                item.setCheckState(Qt.Checked if row['visible'] else Qt.Unchecked)
                item.setToolTip('The working clip or camera changed. Track the object again.' if row['_stale'] else
                                'Object · Right-click for transform, hand contacts, FBX export or deletion.')
                listing.addItem(item)
                if item.data(Qt.UserRole) == active_key:
                    listing.setCurrentItem(item)
        finally:
            listing.blockSignals(blocked)
        self.update_foot_contacts()
        self.motion_view.update()

    @staticmethod
    def is_object(item):
        key = item.data(Qt.UserRole)
        return isinstance(key, str) and key.startswith('object:')

    def object_row(self, key):
        return next((row for row in self._object_rows if key == 'object:'+row['id']), None)

    def selected_object(self):
        item = self.people_list.currentItem()
        return self.object_row(item.data(Qt.UserRole)) if item is not None else None

    def object_body(self, row, track, person, every_frame=False):
        """World frames of the person's feet and hands (lanes L foot, R foot, L hand, R hand) per track frame."""
        frames = np.full((len(track['valid']), 4, 4, 4), np.nan)
        for index in range(len(frames)) if every_frame else np.flatnonzero(track['valid']):
            seconds = row['start'] + index/row['fps']
            points = self.object_pose_at(person, seconds)
            if points is not None:
                frames[index] = part_frames(points, self.object_rotations_at(person, seconds))
        return frames

    def object_hands(self, row, track, person):
        return self.object_body(row, track, person)[:, 2:, :3, 3]

    @staticmethod
    def contact_person_key(row):
        return 'rod_contact_person' if row['kind'] == 'Rod' else 'contact_person'

    def object_contact_partner(self, row, people):
        """The saved contact person, or the only reconstructed person."""
        ids = [person for person, _ in people]
        person = row.get(self.contact_person_key(row))
        if person in ids:
            return person
        return ids[0] if len(ids) == 1 else None

    def automatic_object_contacts(self, row, track, person):
        """Suggested (foot, hand) intervals for one person, each a pair of per-side lists."""
        key = self.object_root(), row['id'], str(person)
        feet = row.get('foot_contact_automatic', {}).get(str(person))
        if feet is None:
            if (*key, 'feet') not in self._object_contact_auto:
                points = self.object_body(row, track, person)[:, :2, :3, 3]
                self._object_contact_auto[(*key, 'feet')] = contact_candidates(row, track, points, self.object_alignment())
            feet = self._object_contact_auto[(*key, 'feet')]
        if row['kind'] == 'Rod':
            hands = self.rod_contact(row, track, person)['auto']
        elif (hands := row.get('contact_automatic', {}).get(str(person))) is None:
            if key not in self._object_contact_auto:
                self._object_contact_auto[key] = contact_candidates(row, track, self.object_hands(row, track, person),
                                                                    self.object_alignment())
            hands = self._object_contact_auto[key]
        return feet, hands

    def rod_contact(self, row, track, person):
        from .rod_contact import grip_observations, suggest_grips
        alignment = self.object_alignment()
        generation = (self.project, self.active_result, id(self.motion_view.joints), id(self.scene_data),
                      self.source_offset, alignment.tobytes() if alignment is not None else None)
        key = row['id'], person
        cached = self._rod_contacts.get(key)
        if cached is not None and cached['generation'] == generation:
            return cached
        root = self.object_root()
        cached = dict(generation=generation, auto=[[], []], observations=None)
        try:
            folder = track_folder(root, row['id'])
            if 'camera_stamp' in row:
                camera, intrinsic = load_object_camera(folder, len(track['valid']))
            else:
                camera = np.linalg.inv(row['camera_to_world'])
                intrinsic = np.asarray(self.object_camera()['cameras'][0]['K'])
            manifest = json.loads((root/'project.json').read_text(encoding='utf-8'))
            size = manifest['width'], manifest['height']
            hands = self.object_hands(row, track, person)
            if alignment is not None:
                hands = (hands-alignment[:3,3]) @ alignment[:3,:3]
            observations = grip_observations(track, folder, hands, intrinsic, camera, size)
            cached.update(observations=observations, intrinsic=intrinsic, camera=camera,
                          auto=suggest_grips(observations, row['fps'], size))
        except (OSError, ValueError, KeyError, np.linalg.LinAlgError) as error:
            self.log.append(f'Could not fit {row["name"]} to the hand. {error}')
        self._rod_contacts[key] = cached
        return cached

    def object_render_track(self, row, people):
        fitted = self.rod_fitted_track(row, people)
        return self.attached_track(row, fitted, people) if row.get('attach_to_contacts') else fitted

    def attached_track(self, row, base, people):
        """base with the object attached to the contact person's feet and hands during their contacts."""
        person = self.object_contact_partner(row, people)
        if person is None:
            return base
        track = self._object_tracks[row['id']]
        alignment = self.object_alignment()
        generation = (self.project, self.active_result, id(self.motion_view.joints), id(self.scene_data),
                      self.source_offset, alignment.tobytes() if alignment is not None else None)
        cached = self._object_attached.get((row['id'], person))
        if cached is None or cached['generation'] != generation:
            frames = track_space(self.object_body(row, track, person, every_frame=True), alignment)
            cached = self._object_attached[(row['id'], person)] = dict(generation=generation, frames=frames)
        feet, hands = self.automatic_object_contacts(row, track, person)
        intervals = [*row.get('foot_contacts', {}).get(str(person), feet), *row.get('contacts', {}).get(str(person), hands)]
        result_key = id(base), json.dumps(intervals)
        if cached.get('result_key') != result_key:
            cached['result'] = attach_track(base, cached['frames'], intervals, row['fps'])
            cached['result_key'] = result_key
            cached['base'] = base  # keeps id(base) unique while cached
        return cached['result']

    def rod_fitted_track(self, row, people):
        track = self._object_tracks[row['id']]
        display = self._object_display_tracks[row['id']]
        if row['kind'] != 'Rod' or not row.get('fit_rod_to_hand', True):
            return display
        ids = [person for person, _ in people]
        person = row.get('rod_contact_person')
        if person not in ids:
            if len(ids) != 1:
                return display
            person = ids[0]
        cached = self.rod_contact(row, track, person)
        if cached['observations'] is None:
            return display
        ranges = row.get('contacts', {}).get(str(person), cached['auto'])
        if 'fit' not in cached or cached['fit_ranges'] != ranges:
            from .rod_contact import fit_grips
            fitted = fit_grips(track, cached['observations'], ranges, cached['intrinsic'],
                              cached['camera'], row['fps'])
            cached['fit'] = interpolate_object_gaps(fitted) if fitted is not track else display
            cached['fit_ranges'] = ranges
        return cached['fit']

    def sync_object_timeline(self):
        """Bind the shared timeline to the selected object's contact partner."""
        row = self.selected_object()
        self._object_contact_state = None
        self.object_contact_controls.setVisible(row is not None)
        self.motion_view.object_contacts_selected = row is not None
        if row is None:
            self.slider.set_object_contact_bounds(None)
            return False

        people = self.object_people() if not row['_stale'] else []
        key = self.object_root(), row['id']
        choice = self._object_contact_people.get(key, row.get(self.contact_person_key(row), self.active_person_id))
        ids = [ident for ident, _ in people]
        if choice not in ids:
            choice = ids[0] if ids else None
        picker = self.object_contact_person
        if getattr(self, '_object_contact_options', None) != people:
            self._object_contact_options = people
            blocked = picker.blockSignals(True)
            picker.clear()
            for ident, name in people:
                picker.addItem(name, ident)
            if not people:
                picker.addItem('No reconstructed person')
            picker.blockSignals(blocked)
        blocked = picker.blockSignals(True)
        picker.setCurrentIndex(0 if choice is None else picker.findData(choice))
        picker.blockSignals(blocked)
        picker.setEnabled(len(people) > 1 and not self.busy and not self.contact_saving)

        track = self._object_tracks[row['id']]
        if choice is None or self.info is None:
            self.slider.set_object_contact_bounds((0, 0))
            self.slider.set_contacts(identity=key)
            return True
        count = len(track['valid'])
        fps = self.info['fps']
        offset = row['start'] - self.source_offset
        scale = fps / row['fps']
        start = max(0, round(offset * fps))
        end = min(self.slider.maximum()+1, round((offset+count/row['fps']) * fps))
        self.slider.set_object_contact_bounds((start, max(start, end)))
        if end <= start:
            self.slider.set_contacts(identity=key)
            return True

        person = str(choice)
        autos = self.automatic_object_contacts(row, track, choice)
        saved = (row.get('foot_contacts', {}).get(person, autos[0]), row.get('contacts', {}).get(person, autos[1]))

        def project_intervals(tracks):
            result = []
            for intervals in tracks:
                clipped = [(max(start, round(offset*fps + first*scale)),
                            min(end, round(offset*fps + last*scale))) for first,last in intervals]
                result.append(normalize_track([(a,b) for a,b in clipped if a<b], join_adjacent=True))
            return result

        ranges = [*project_intervals(saved[0]), *project_intervals(saved[1])]
        automatic = [*project_intervals(autos[0]), *project_intervals(autos[1])]
        overrides = [None if ranges[i]==automatic[i] else ranges[i] for i in range(4)]
        identity = (*key, person, offset, scale, start, end)
        editable = not self.busy and not self.contact_saving
        self._object_contact_state = (row['id'], person, autos, count, offset*fps, scale, start, end, ranges)
        # Preserve undo and the current selection when reloading after our own save.
        if identity == self.slider._contact_identity and self.slider.contacts[:4] == ranges:
            self.slider.contact_edit_enabled = editable
        else:
            self.slider.set_contacts(ranges,automatic,editable=editable,identity=identity,
                                     token=object(),overrides=overrides)
        return True

    def save_object_contacts(self, ranges):
        state = self._object_contact_state
        row = self.selected_object()
        if state is None or row is None or self.busy or self.contact_saving:
            return
        ident, person, autos, count, offset, scale, start, end, displayed = state
        if row['id'] != ident:
            return
        first = max(0, round((start-offset)/scale))
        last = min(count, round((end-offset)/scale))
        groups = []
        for lanes, name, auto in ((slice(0, 2), 'foot_contacts', autos[0]), (slice(2, 4), 'contacts', autos[1])):
            updated = []
            for edited, existing, previous in zip(ranges[lanes], row.get(name, {}).get(person, auto), displayed[lanes]):
                if edited == previous:
                    updated.append(existing)
                    continue
                outside = [(a,min(b,first)) for a,b in existing if a<first]
                outside.extend((max(a,last),b) for a,b in existing if b>last)
                inside = [(max(first,round((a-offset)/scale)),min(last,round((b-offset)/scale))) for a,b in edited]
                updated.append(normalize_track([(a,b) for a,b in [*outside,*inside] if a<b], count, join_adjacent=True))
            groups.append(updated)
        try:
            self.change_object(ident, foot_contacts={**row.get('foot_contacts', {}), person:groups[0]},
                               foot_contact_automatic={**row.get('foot_contact_automatic', {}), person:autos[0]},
                               contacts={**row.get('contacts', {}), person:groups[1]},
                               contact_automatic={**row.get('contact_automatic', {}), person:autos[1]})
        except (OSError, ValueError, KeyError) as error:
            self.update_foot_contacts()
            self.status.setText(f'Cannot save object contact timing. {error}')

    def select_object_contact_person(self, *_):
        row = self.selected_object()
        if row is not None:
            self.set_object_contact_person(row, self.object_contact_person.currentData())

    def set_object_contact_person(self, row, person):
        self._object_contact_people[(self.object_root(), row['id'])] = person
        name = self.contact_person_key(row)
        if (row['kind'] == 'Rod' or row.get('attach_to_contacts')) and person != row.get(name):
            try:
                self.change_object(row['id'], **{name: person})
                return
            except (OSError, ValueError, KeyError) as error:
                self.status.setText(f'Cannot save the contact person. {error}')
        self.update_foot_contacts()
        self.motion_view.update()

    def toggle_object_attach(self, row, enabled):
        changes = dict(attach_to_contacts=enabled)
        people = self.object_people()
        if enabled and row.get(self.contact_person_key(row)) is None:
            person = self._object_contact_people.get((self.object_root(), row['id']))
            if person is None and len(people) == 1:
                person = people[0][0]
            if person is not None:
                changes[self.contact_person_key(row)] = person
            else:
                self.status.setText('Choose the person under Contact in the object menu, then attach again.')
                return
        try:
            self.change_object(row['id'], **changes)
        except (OSError, ValueError, KeyError) as error:
            self.status.setText(f'Cannot change the object attachment. {error}')

    def toggle_rod_hand_fit(self, row, enabled):
        try:
            self.change_object(row['id'], fit_rod_to_hand=enabled)
        except (OSError, ValueError, KeyError) as error:
            self.status.setText(f'Cannot save the rod hand fit setting. {error}')

    def change_object(self, ident, **changes):
        root = self.object_root()
        objects = read_objects(root)
        if not any(row['id'] == ident for row in objects):
            raise ValueError('The object is no longer in this project.')
        write_objects(root, [dict(row, **changes) if row['id'] == ident else row for row in objects])
        self.append_object_rows()

    def object_checked(self, item):
        if not self.is_object(item):
            return False
        try:
            self.change_object(item.data(Qt.UserRole).split(':', 1)[1], visible=item.checkState() == Qt.Checked)
        except (OSError, ValueError, KeyError) as error:
            self.status.setText(str(error))
            row = self.object_row(item.data(Qt.UserRole))
            if row is not None:
                blocked = self.people_list.blockSignals(True)
                item.setCheckState(Qt.Checked if row['visible'] else Qt.Unchecked)
                self.people_list.blockSignals(blocked)
        return True

    def object_menu(self, key, position):
        row = self.object_row(key)
        if row is None or self.busy or self.contact_saving:
            return
        menu = QMenu(self)
        if not row['_stale']:
            menu.addAction('Edit Transform', lambda: self.begin_object_edit(row))
            menu.addAction('Export Object FBX…', lambda: self.export_object_fbx(key))
            submenu = menu.addMenu('Contact')
            people = self.object_people()
            submenu.setEnabled(bool(people))
            for ident, name in people:
                submenu.addAction(name, lambda checked=False, i=ident: self.edit_object_contact(row, i))
            if row['kind'] == 'Rod':
                fit = menu.addAction('Fit Rod to Hand')
                fit.setCheckable(True)
                fit.setChecked(row.get('fit_rod_to_hand', True))
                fit.toggled.connect(lambda enabled: self.toggle_rod_hand_fit(row, enabled))
            attach = menu.addAction('Attach to Contacts')
            attach.setCheckable(True)
            attach.setChecked(bool(row.get('attach_to_contacts')))
            attach.setToolTip('Move the object with the hand or foot during each contact interval (experimental).')
            attach.toggled.connect(lambda enabled: self.toggle_object_attach(row, enabled))
            menu.addSeparator()
        menu.addAction('Delete Object…', lambda: self.delete_object(row))
        try:
            menu.exec(position)
        finally:
            menu.deleteLater()

    def export_object_fbx(self, key):
        from uuid import uuid4
        from .blend_support import partial
        from .object_fbx import destination_stamp, payload
        from .paths import worker_command
        from .person_names import export_stem

        row = self.object_row(key)
        root = self.object_root()
        if row is None or row['_stale'] or root is None or self.busy or self.contact_saving:
            return
        default = str(Path.home()/'Documents'/(export_stem(row['name'])+'.fbx'))
        path, _ = QFileDialog.getSaveFileName(self, 'Export Object FBX', default, 'FBX files (*.fbx)')
        if not path:
            return
        try:
            target = Path(path).resolve()
            if target.suffix.lower() != '.fbx':
                target = target.with_suffix('.fbx')
                if target.exists() and QMessageBox.question(
                        self, 'Export Object FBX', 'Replace the existing file?') != QMessageBox.Yes:
                    return
            stamp = destination_stamp(target)
            if self.object_root() != root or self.busy or self.contact_saving:
                raise ValueError('The project changed. Select the object and export again.')
            self.append_object_rows()
            row = self.object_row(key)
            if row is None or row['_stale']:
                raise ValueError('The object track changed. Select the object and export again.')
            track = self.object_render_track(row, self.object_people())
            request = ROOT/'cache'/'object_exports'/('object-'+uuid4().hex+'.json')
            args = ['--output', str(request)]
            worker_command('object_fbx', *args)
            atomic_json(request, dict(target=str(target), target_stamp=stamp,
                                      object=payload(row, track, self.object_alignment())))
        except (OSError, ValueError, KeyError, RuntimeError) as error:
            message = f'Cannot export object FBX. {error}'
            self.status.setText(message)
            self.log.append(message)
            QMessageBox.warning(self, 'Export Object FBX', message)
            return
        self._fbx_export_cleanup = request, [partial(target, request)]
        self._motion_export_targets = [str(target)]
        self.start_jobs([('object_fbx', args)])

    def delete_object(self, row):
        root = self.object_root()
        if root is None or self.busy or self.contact_saving:
            return
        name, ident = row['name'], row['id']
        answer = QMessageBox.question(self, 'Delete Object', f'Delete {name} and its hand contacts?',
                                      QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if answer != QMessageBox.Yes or self.object_root() != root or self.busy or self.contact_saving:
            return
        try:
            cleanup_warning = remove_track(root, ident)
        except (OSError, ValueError, KeyError, TypeError) as error:
            self.status.setText(f'Cannot delete {name}. {error}')
            return
        if self._object_editor is not None and self._object_editor.ident == ident:
            self.end_object_edit(False)
        key = root, ident
        self._object_contact_people.pop(key, None)
        self._object_contact_auto = {k: value for k, value in self._object_contact_auto.items() if k[:2] != key}
        self._rod_contacts = {k: value for k, value in self._rod_contacts.items() if k[0] != ident}
        self._object_attached = {k: value for k, value in self._object_attached.items() if k[0] != ident}
        listing = self.people_list
        current = listing.currentItem()
        if current is not None and current.data(Qt.UserRole) == 'object:'+ident:
            people = [listing.item(i) for i in range(listing.count())
                      if isinstance(listing.item(i).data(Qt.UserRole), int)]
            fallback = next((item for item in people if item.data(Qt.UserRole) == self.active_person_id),
                            people[0] if people else None)
            blocked = listing.blockSignals(True)
            try:
                listing.setCurrentItem(fallback)
            finally:
                listing.blockSignals(blocked)
        self._object_key = None
        self.append_object_rows()
        self.update_readiness()
        self.status.setText(f'{name} deleted.' + (f' {cleanup_warning}' if cleanup_warning else ''))

    def edit_object_contact(self, row, ident):
        self.stop_playback()
        self.set_object_contact_person(row, ident)
        for i in range(self.people_list.count()):
            item = self.people_list.item(i)
            if item.data(Qt.UserRole) == 'object:'+row['id']:
                self.people_list.setCurrentItem(item)
                break
        self.update_foot_contacts()
        self.slider.setFocus(Qt.OtherFocusReason)
        self.motion_view.update()

    def active_object_contact(self, row, seconds):
        state = self._object_contact_state
        if state is None or state[0] != row['id']:
            return None, (False,)*4
        frame = int(np.floor((seconds-self.source_offset)*self.info['fps']+1e-6))
        return int(state[1]), self.slider.active_object_contacts(frame)

    palm_points = staticmethod(palm_points)

    def build_object_edit_controls(self, header):
        self.object_edit_controls = QWidget()
        line = QHBoxLayout(self.object_edit_controls)
        line.setContentsMargins(0, 0, 0, 0)
        for label, callback in (('OK', lambda: self.end_object_edit(True)),
                                ('Cancel', lambda: self.end_object_edit(False)), ('Reset', self.reset_object_edit)):
            button = QPushButton(label)
            button.clicked.connect(callback)
            line.addWidget(button)
        self.object_edit_controls.hide()
        header.addWidget(self.object_edit_controls)

    def begin_object_edit(self, row):
        from .object_view import ObjectGizmo
        self.stop_playback()
        track = self.object_render_track(row, self.object_people())
        frame = frame_at(row, track, self.motion_view.scene_time)
        if frame is None:
            self.status.setText('Go to a tracked frame before editing the object transform.')
            return
        if self.camera_tools.preview() or self.motion_view.camera_edit is not None:
            self.status.setText('Return to the 3D view and finish any camera edit first.')
            return
        self._object_editor = ObjectGizmo(self.object_root(), row, track, self.object_alignment())
        self.motion_view.object_edit = self._object_editor
        self.object_edit_controls.show()
        self.status.setText('Drag arrows to move, rings to rotate, squares to scale, or the center square for uniform scale.')
        self.sync_object_readiness()
        self.motion_view.update()

    def reset_object_edit(self):
        if self._object_editor is not None:
            from .object_tracks import identity_offset
            self._object_editor.offset = identity_offset()
            self._object_editor.drag = None
            self.motion_view.update()

    def end_object_edit(self, save):
        edit = self._object_editor
        if edit is None:
            return
        if save:
            try:
                if edit.root != self.object_root():
                    raise ValueError('The object project changed.')
                self._object_contact_auto = {key: value for key,value in self._object_contact_auto.items()
                                             if key[:2] != (edit.root, edit.ident)}
                self.change_object(edit.ident, offset=edit.offset, contact_automatic={}, foot_contact_automatic={})
            except (OSError, ValueError, KeyError) as error:
                self.status.setText(str(error))
                return
        self._object_editor = self.motion_view.object_edit = None
        self.object_edit_controls.hide()
        self.sync_object_readiness()
        self.motion_view.update()
