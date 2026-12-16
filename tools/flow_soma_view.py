"""Developer viewer for an unpublished FlowHMR SOMA-X --preview take."""
import argparse
import json
import math
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
from flow_soma_static import digest, isolate


def make_view():
    import numpy as np
    from mocap.viewport import MotionView
    from PySide6.QtCore import QPointF
    from PySide6.QtGui import QColor, QPen

    class PreviewView(MotionView):
        show_poles = False
        limb_poles = None

        def draw_names(self, painter, actors=None):
            super().draw_names(painter, actors)
            if not self.show_poles or self.limb_poles is None or self.mesh_error:
                return
            start = self.joints[self.index, [4, 5, 18, 19]]
            end = start + self.limb_poles[self.index] * .18
            xy, depth, _ = self.project(np.stack((start, end)))
            painter.save()
            for i in range(4):
                if depth[:, i].min() < .08:
                    continue
                color = QColor('#65e6bf' if i % 2 == 0 else '#f3ad62')
                first, tip = (QPointF(*p) for p in xy[:, i])
                painter.setPen(QPen(QColor('#202934'), 5))
                painter.drawLine(first, tip)
                painter.setPen(QPen(color, 2))
                painter.drawLine(first, tip)
                painter.setBrush(color)
                painter.drawEllipse(tip, 3., 3.)
            painter.restore()

        def fit_view(self):
            super().fit_view()
            if self.joints is None or self.follow:
                return
            # Include raised hands, projected depth and the entire root path.
            # Leave space for fingers and the skin beyond the semantic joints.
            points = self.joints.reshape(-1, 3)
            self.scene_center = .5 * (points.min(0) + points.max(0))
            _, basis = self.camera()
            x, y, z = ((points - self.scene_center) @ basis.T).T
            aspect = max(1, self.width()) / max(1, self.height())
            extent = np.maximum((abs(x) + .21) / aspect, abs(y) + .21)
            self.distance = max(1., float(np.max(1.12 * extent / math.tan(math.radians(20)) - z)) + .21)

    return PreviewView()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('take', type=Path)
    args = parser.parse_args()
    check, _ = isolate()
    from mocap.flow_soma.view import open_take, bind_view
    sys.path.insert(0, str(ROOT / 'runtime_gui'))
    from PySide6.QtCore import Qt, QTimer
    from PySide6.QtWidgets import QApplication, QWidget, QVBoxLayout, QHBoxLayout, QLabel, QSlider, QPushButton, QCheckBox

    from PySide6.QtWidgets import QFileDialog, QMessageBox
    from mocap.flow_soma.selection import variants, export_selected

    app = QApplication([])
    root = args.take.resolve()
    pair = variants(root)
    takes = {}
    selected = 'corrected' if pair else 'initial'
    try:
        for key in (('initial', 'corrected') if pair else ('initial',)):
            takes[key], fps = open_take(root / key if pair else root)
        if pair:
            if variants(root) != pair or digest(root / 'correction.json') != pair['report']:
                raise ValueError('Changed comparison or contact timing')
            report = json.loads((root / 'correction.json').read_text('utf8'))
            # Keep the same physical reference plane when comparing foot placement.
            for item in takes.values():
                item.summaries['initial_joints']['floor'] = float(report['floor'])
    except BaseException:
        for item in takes.values():
            item.close()
        raise
    data = takes[selected]
    window = QWidget()
    window.setWindowTitle('FlowHMR / SOMA-X   |   Experimental preview')
    layout = QVBoxLayout(window)
    view = make_view()
    layout.addWidget(view, 1)
    if pair:
        actions = QHBoxLayout()
        layout.addLayout(actions)
        correction = QCheckBox('Enable Correction')
        correction.setChecked(True)
        status = QLabel()
        status.setToolTip(report.get('warning', ''))
        actions.addWidget(correction)
        actions.addWidget(status, 1)
        fbx = QPushButton('Export FBX')
        bvh = QPushButton('Export BVH')
        actions.addWidget(fbx)
        actions.addWidget(bvh)
    row = QHBoxLayout()
    layout.addLayout(row)
    play = QPushButton('Play')
    slider = QSlider(Qt.Horizontal)
    count = len(data.arrays['initial_joints'])
    slider.setRange(0, count - 1)
    label = QLabel()
    bones = QCheckBox('Bones')
    bones.setChecked(True)
    fit = QPushButton('Frame All')
    poles = QCheckBox('Knee / elbow poles')
    poles.setVisible('limb_poles' in data.arrays)
    for widget in (play, slider, label, bones, poles, fit):
        row.addWidget(widget)
    window.resize(960, 800)
    bind_view(view, data)
    timer = QTimer(window)
    timer.setTimerType(Qt.PreciseTimer)
    epoch = 0.

    def seek(i):
        nonlocal epoch
        if slider.isSliderDown():
            epoch = time.perf_counter() - i / fps
        view.index = i
        if pair:
            text = 'Original'
            if selected == 'corrected':
                active = [s['foot'] for s in report['segments'] if s['start'] <= i < s['end']]
                text = 'Corrected    |    Foot lock   ' + (' + '.join(
                    side for k, side in enumerate(('L', 'R')) if k in active) or '—')
            status.setText(text)
        label.setText(f'{i + 1} / {count}    {fps:g} fps')
        view.update()

    def toggle():
        nonlocal epoch
        if timer.isActive():
            timer.stop()
            play.setText('Play')
        else:
            epoch = time.perf_counter() - slider.value() / fps
            timer.start(max(1, math.floor(500 / fps)))
            play.setText('Pause')

    def tick():
        if not slider.isSliderDown():
            slider.setValue(int((time.perf_counter() - epoch) * fps) % count)

    def overlay(checked):
        view.show_bones = checked
        view.update()

    def show_poles(checked):
        view.show_poles = checked
        view.update()

    def change_result(checked):
        nonlocal selected
        selected = 'corrected' if checked else 'initial'
        bind_view(view, takes[selected], fit=False)
        seek(slider.value())

    def save(suffix):
        if timer.isActive():
            toggle()
        filename, _ = QFileDialog.getSaveFileName(
            window, 'Export ' + selected, selected + '.' + suffix,
            suffix.upper() + ' (*.' + suffix + ')', options=QFileDialog.DontConfirmOverwrite)
        if filename:
            try:
                path = Path(filename)
                if not path.suffix:
                    path = path.with_suffix('.' + suffix)
                if path.suffix.lower() != '.' + suffix:
                    raise ValueError('Choose a .' + suffix + ' filename')
                export_selected(root, pair, selected, path)
            except FileExistsError:
                QMessageBox.warning(window, 'Export', 'File already exists. Choose a new filename.')
            except (OSError, KeyError, ValueError) as exc:
                QMessageBox.warning(window, 'Export', str(exc))

    if pair:
        correction.toggled.connect(change_result)
        fbx.clicked.connect(lambda: save('fbx'))
        bvh.clicked.connect(lambda: save('bvh'))

    timer.timeout.connect(tick)
    slider.valueChanged.connect(seek)
    play.clicked.connect(toggle)
    bones.toggled.connect(overlay)
    poles.toggled.connect(show_poles)
    fit.clicked.connect(view.frame_all)
    seek(0)
    check()
    window.show()
    QTimer.singleShot(0, view.frame_all)
    try:
        app.exec()
        check()
    finally:
        timer.stop()
        for item in takes.values():
            item.close()


if __name__ == '__main__':
    main()
