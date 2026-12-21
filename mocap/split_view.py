"""Two native viewers, one playback clock. Only the primary owns the motion data."""
from PySide6.QtCore import Qt, QSignalBlocker
from PySide6.QtWidgets import QComboBox, QSplitter, QToolButton, QVBoxLayout, QWidget

from .lens_ui import toolbar_icon
from .viewport import MotionView
from .theme import ui_px


class CompanionView(MotionView):
    # Share CPU inputs only. Each OpenGL context owns all its renderers.
    inputs = """
        joints rotations mesh_frames mesh_asset mesh_binding body_color path index
        first_person_hands first_person_bones first_person_head first_person_arms
        first_person_mano show_mano scene_span body_height floor grid_floor follow
        show_grid show_correction_floor correction_floor correction_floor_auto
        correction_floor_pending correction_floor_enabled show_trajectory show_foot_locks
        body_contacts show_body_contact_labels show_names show_cameras camera_records
        camera_message camera_translation_scale actor_name scene_names foot_lock_activity
        hand_lock_activity people_scene people_mode scene_message single_actor_visible
        scene_visible scene_colors scene_selected scene_time character_workspace
        render_mode show_bones target_frames target_asset raw_asset native_vertices
        show_faces face_archive face_surfaces face_manifests native_required object_workspace object_contacts_selected
    """.split()

    def __init__(self, primary):
        super().__init__()
        self.primary = primary
        self.setMinimumWidth(150)
        self.set_view('Right', fit=False)
        self.auto_fit = True
        self.sync_inputs()

    def sync_inputs(self):
        source = self.primary
        changed = self.joints is not source.joints or self.people_scene is not source.people_scene
        if changed or self.mesh_frames is not source.mesh_frames:
            self.mesh_error = self.bone_error = self.character_error = None
        for key in self.inputs:
            setattr(self, key, getattr(source, key))
        self.limb_poles = getattr(source, 'limb_poles', None)
        self.foot_lock_levels = getattr(source, 'foot_lock_levels', None)
        self.correction_floor_applicable = getattr(source, 'correction_floor_applicable', True)
        if changed:
            self.scene_center = source.scene_center.copy()
            if self.auto_fit:
                self.fit_view()

    def paint_scene(self, event):
        self.sync_inputs()
        super().paint_scene(event)


class Viewports(QSplitter):
    def __init__(self, stack, primary):
        super().__init__(Qt.Horizontal)
        self.primary = primary
        self.secondary = None
        self.setChildrenCollapsible(False)
        self.left = self.add_pane()
        self.left.addWidget(stack, 1)
        self.right = self.add_pane()
        self.right.parentWidget().hide()

    def add_pane(self):
        pane = QWidget()
        layout = QVBoxLayout(pane)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.addWidget(pane)
        return layout

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, 'overlays'):
            self.compact_labels()

    def compact_labels(self):
        compact = self.width() < ui_px(540 if self.secondary else 640)
        for checkbox, full, short in self.overlays:
            label = short if compact else full
            if checkbox.text() != label:
                checkbox.setText(label)

    def add_controls(self, header, primary_choice, overlays=()):
        self.overlays = [(box, box.text(), box.text().split()[0]) for box in overlays]
        self.header = header
        self.primary_choice = primary_choice
        self.toggle = QToolButton()
        self.toggle.setCheckable(True)
        self.toggle.setStyleSheet('QToolButton:checked { background-color: #477bb7; }')
        self.toggle.setAccessibleName('Split 3D Viewport')
        self.toggle.setToolTip('Two views · Orbit, pan and zoom independently. Click again for one view.')
        self.toggle.setIcon(toolbar_icon(self.primary, 'split'))
        self.toggle.toggled.connect(self.set_split)
        header.addWidget(self.toggle)
        self.direction = QComboBox()
        self.direction.addItems(['Perspective', 'Front', 'Back', 'Right', 'Left', 'Top', 'Bottom'])
        self.direction.setToolTip('Right viewport direction')
        self.direction.setAccessibleName('Right viewport direction')
        self.direction.currentTextChanged.connect(self.change_direction)
        self.right.addWidget(self.direction)

    def change_direction(self, name):
        if self.secondary:
            self.secondary.set_view(name)

    def show_direction(self, name):
        with QSignalBlocker(self.direction):
            self.direction.setCurrentText(name)

    def set_split(self, enabled):
        if enabled and self.secondary is None:
            view = CompanionView(self.primary)
            self.secondary = view
            self.primary.companion = view
            view.view_changed.connect(self.show_direction)
            self.show_direction(view.view_name)
            self.original_minimum = self.primary.minimumWidth()
            self.primary.setMinimumWidth(view.minimumWidth())
            self.left.insertWidget(0, self.primary_choice)
            self.primary_choice.show()
            self.right.addWidget(view, 1)
            self.right.parentWidget().show()
            self.setSizes([1000, 1000])
            view.fit_view()
        elif not enabled and self.secondary is not None:
            self.release()
        self.compact_labels()

    def release(self):
        view = self.secondary
        if view is not None:
            self.secondary = self.primary.companion = None
            self.right.parentWidget().hide()
            self.right.removeWidget(view)
            view.hide()
            view.cleanup_gl()
            view.deleteLater()
            self.primary.setMinimumWidth(self.original_minimum)
            self.header.insertWidget(self.header.indexOf(self.toggle), self.primary_choice)
            self.primary_choice.show()

    def frame_all(self, tools):
        if tools.preview():
            tools.canvas.reset_view()
        else:
            self.primary.frame_all()
        if self.secondary:
            self.secondary.frame_all()
