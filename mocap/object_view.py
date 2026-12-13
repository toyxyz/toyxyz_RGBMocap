"""Draw editable rigid primitives in the shared 3D viewport."""

from copy import deepcopy
from functools import lru_cache

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QPen, QPolygonF
from scipy.spatial.transform import Rotation

from .first_person.camera_gizmo import ANGLES, COLORS, CameraGizmo
from .footlock_editor import CONTACT_COLORS
from .object_attach import LANES, contact_points
from .object_tracks import frame_at, pose_at, surface_point
from .theme import ui_px


class ObjectGizmo(CameraGizmo):
    def __init__(self, root, row, track, alignment):
        self.root, self.row, self.track, self.alignment = root, row, track, alignment
        self.ident = row['id']
        self.offset = deepcopy(row['offset'])
        self.drag = None
        self.frame = None

    def handles(self, view):
        self.frame = frame_at(self.row, self.track, view.scene_time)
        if self.frame is None:
            return
        center, axes, _ = pose_at(self.track, self.frame, self.offset, self.alignment)
        xy, depth, focal = view.project(center)
        if depth < .09:
            return
        size = ui_px(53) * depth / focal
        diagonal = np.array([1., -1.]) / np.sqrt(2.)
        yield 'uniform', 0, xy + np.array([-1., 1.])[:, None] * ui_px(6) * diagonal, .16
        for i, axis in enumerate(axes.T):
            u, v = axes[:, (i+1)%3], axes[:, (i+2)%3]
            ring = center + size * (np.cos(ANGLES)[:, None]*u + np.sin(ANGLES)[:, None]*v)
            yield 'rotate', i, view.project(ring)[0], ANGLES[1] - ANGLES[0]
            direction = view.project(center+axis*size)[0] - xy
            length = np.linalg.norm(direction)
            if length >= ui_px(12):
                direction /= length
                scale_end = xy + ui_px(79)*direction
                yield 'scale', i, np.stack([scale_end-ui_px(5)*direction, scale_end]), .07
                radii = np.array([ui_px(99), ui_px(124)])[:, None]
                yield 'move', i, xy + radii*direction, (radii[1, 0]-radii[0, 0])*size/length

    def hit(self, view, point):
        # Edge-on rings can cross the uniform handle.
        handles = self.handles(view)
        uniform = next(handles, None)
        if uniform is not None:
            _, _, vertices, step = uniform
            if np.linalg.norm(np.array([point.x(), point.y()]) - vertices.mean(axis=0)) <= ui_px(8):
                delta = vertices[1] - vertices[0]
                length = np.linalg.norm(delta)
                return 'uniform', 0, delta / length, step / length
        hit = super().hit(view, point)
        return hit if hit is not None and hit[0] != 'uniform' else None

    def draw(self, view, painter):
        handles = list(self.handles(view))
        for kind, axis, points, _ in handles[1:]:
            color = QColor(COLORS[axis])
            painter.setPen(QPen(color, 2.4))
            if kind == 'scale':
                x, y = points[-1]
                radius = ui_px(4)
                painter.setBrush(color)
                painter.drawRect(QRectF(x-radius, y-radius, 2*radius, 2*radius))
                continue
            painter.drawPolyline(QPolygonF([QPointF(*point) for point in points]))
            if kind == 'move':
                tip = points[-1]
                direction = tip - points[0]
                direction /= np.linalg.norm(direction)
                side = np.array([-direction[1], direction[0]]) * ui_px(4)
                base = tip - direction * ui_px(10)
                painter.setBrush(color)
                painter.drawPolygon(QPolygonF([QPointF(*p) for p in (tip, base+side, base-side)]))
                painter.drawText(QPointF(*tip)+QPointF(5, -5), 'XYZ'[axis])
        if handles:
            center = QPointF(*handles[0][2].mean(axis=0))
            radius = ui_px(6)
            painter.setPen(QPen(QColor('#f4f4f4'), 1.8))
            painter.setBrush(QColor('#44484e'))
            painter.drawRect(QRectF(center.x()-radius, center.y()-radius, 2*radius, 2*radius))

    def begin(self, view, point):
        hit = self.hit(view, point)
        if hit is None:
            return False
        self.drag = (*hit, np.array([point.x(), point.y()]), deepcopy(self.offset))
        return True

    def move(self, point):
        kind, index, direction, multiplier, start, base = self.drag
        amount = (np.array([point.x(), point.y()]) - start) @ direction * multiplier
        self.offset = deepcopy(base)
        rotation = Rotation.from_quat(base['rotation'])
        axis = np.eye(3)[index]
        if kind == 'move':
            self.offset['position'] = (np.asarray(base['position']) + rotation.apply(axis*amount)).tolist()
        elif kind == 'rotate':
            self.offset['rotation'] = (rotation * Rotation.from_rotvec(axis*amount)).as_quat().tolist()
        elif kind == 'scale':
            self.offset['scale'][index] = float(np.clip(base['scale'][index] * np.exp(np.clip(amount, -8, 8)), .01, 100))
        else:
            scales = np.asarray(base['scale'])
            factor = np.clip(np.exp(np.clip(amount, -8, 8)), min(1., .01/scales.min()), max(1., 100/scales.max()))
            self.offset['scale'] = (scales * factor).tolist()


@lru_cache(maxsize=3)
def geometry(kind):
    from scipy.spatial import ConvexHull
    from .mesh_data import adjacency

    if kind == 'Box':
        vertices = np.array([[x, y, z] for x in (-.5, .5) for y in (-.5, .5) for z in (-.5, .5)])
    elif kind == 'Rod':
        angle = np.arange(20)*2*np.pi/20
        vertices = np.array([[.5*np.cos(a), y, .5*np.sin(a)] for y in (-.5, .5) for a in angle])
    else:
        angle = np.arange(20)*2*np.pi/20
        rings = np.linspace(0, np.pi, 12)[1:-1]
        vertices = np.asarray([[np.cos(a)*np.sin(r)*.5, np.cos(r)*.5, np.sin(a)*np.sin(r)*.5]
                               for r in rings for a in angle] + [[0., .5, 0.], [0., -.5, 0.]])
    hull = ConvexHull(vertices)
    faces = hull.simplices.copy()
    a, b, c = np.moveaxis(vertices[faces], 1, 0)
    flipped = np.sum(np.cross(b-a, c-a) * hull.equations[:, :3], axis=1) < 0
    faces[flipped] = faces[flipped][:, [0, 2, 1]]
    faces = faces.astype(np.uint32)
    offsets, neighbors = adjacency(faces, len(vertices))
    key = 'object:' + kind
    return vertices, dict(key=key, mode='raw', vertex_count=len(vertices), faces=faces,
                          offsets=offsets, neighbors=neighbors)


def object_draws(view):
    owner = view.object_workspace
    if owner is None or owner.object_root() != owner._object_key[0]:
        return
    alignment = owner.object_alignment()
    people = owner.object_people()
    for row in owner._object_rows:
        edit = view.object_edit if view.object_edit and view.object_edit.ident == row['id'] else None
        if row.get('_stale') or (not row['visible'] and edit is None):
            continue
        track = edit.track if edit is not None else owner.object_render_track(row, people)
        frame = frame_at(row, track, view.scene_time)
        if frame is not None:
            pose = pose_at(track, frame, edit.offset if edit else row['offset'], alignment)
            yield row, frame, pose


def draw_objects(view, painter, native, clear_depth):
    draws = list(object_draws(view))
    if not draws:
        return
    edit = view.object_edit
    if native:
        painter.beginNativePainting()
    try:
        for row, frame, (center, axis, size) in draws:
            manual_camera = view.camera_edit
            if manual_camera is not None:
                center = manual_camera.points(center)
                axis = manual_camera.transform[:3, :3] @ axis
            kind = row['kind']
            unit, asset = geometry(kind)
            vertices = (unit * size) @ axis.T + center
            selected = edit is not None and edit.ident == row['id']
            colors = {'Sphere': (.31, .69, .97), 'Rod': (.72, .65, .88), 'Box': (.44, .81, .59)}
            color = (1., .71, .35) if selected else colors[kind]
            if native:
                from .rig_gl import RigRenderer
                if kind not in view.object_renderers:
                    view.object_renderers[kind] = RigRenderer()
                renderer = view.object_renderers[kind]
                renderer.load(asset)
                # Multiple objects share immutable topology, not vertex poses.
                renderer.deform(vertices, (row['id'], frame, vertices.tobytes()))
                renderer.draw(*view._paint_camera, view.width(), view.height(), color, clear_depth=clear_depth)
                clear_depth = False
            else:
                xy, depth, _ = view.project(vertices)
                painter.setPen(Qt.NoPen)
                painter.setBrush(QColor.fromRgbF(*color))
                faces = asset['faces']
                for face in faces[np.argsort(depth[faces].mean(axis=1))[::-1]]:
                    if min(depth[face]) > .08:
                        painter.drawPolygon(QPolygonF([QPointF(*point) for point in xy[face]]))
    finally:
        if native:
            painter.endNativePainting()
    if view.object_edit is not None:
        view.object_edit.draw(view, painter)
    if not view.show_foot_locks:
        return
    owner = view.object_workspace
    for row, frame, pose in draws:
        ident, contacts = owner.active_object_contact(row, view.scene_time)
        if not any(contacts):
            continue
        points = owner.object_pose_at(ident, view.scene_time)
        if points is None:
            continue
        for lane, part in enumerate(contact_points(points)):
            if not contacts[lane]:
                continue
            point = surface_point(row['kind'], pose, part)
            if view.camera_edit is not None:
                point = view.camera_edit.points(point)
            xy, z, _ = view.project(point)
            if z > .08:
                color = QColor(CONTACT_COLORS[lane])
                painter.setPen(QPen(QColor('#332e28'), 1.5))
                painter.setBrush(color)
                p = QPointF(*xy)
                painter.drawEllipse(p, 5, 5)
                painter.setPen(color)
                painter.drawText(p + QPointF(8, -6), LANES[lane])
