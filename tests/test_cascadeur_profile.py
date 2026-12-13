"""Cascadeur FBX profile: dialog options, CLI and export-request validation (no Blender run)."""
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from PySide6.QtWidgets import QApplication

from mocap import fbx_export, paths
from mocap.source_export_dialog import SourceExportDialog

sys.modules.setdefault('bpy', types.ModuleType('bpy'))  # the hinge math runs without Blender
from mocap import fbx_cascadeur_scene as scene

APP = QApplication.instance() or QApplication([])


class CascadeurProfileTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        home = patch.object(paths, 'HOME', self.tmp)
        home.start()
        self.addCleanup(home.stop)

    def test_dialog_drops_compatibility_and_leading_pose(self):
        dialog = SourceExportDialog()
        self.addCleanup(dialog.deleteLater)
        dialog.fbx_compatibility.setChecked(True)
        dialog.tpose.setChecked(True)
        dialog.fbx_profile.setCurrentIndex(dialog.fbx_profile.findData('cascadeur'))
        options = dialog.options()
        self.assertEqual((options['fbx_profile'], options['fbx_compatibility'], options['prepend_tpose']),
                         ('cascadeur', False, False))
        self.assertFalse(dialog.fbx_compatibility.isVisibleTo(dialog))
        self.assertFalse(dialog.tpose.isVisibleTo(dialog))
        self.assertTrue(dialog.fbx_rest_pose.isVisibleTo(dialog))

    def test_export_request_refuses_conflicting_options(self):
        for option in ('fbx_compatibility', 'prepend_tpose'):
            request = self.tmp / f'{option}.json'
            request.write_text(json.dumps([dict(project=str(self.tmp), kind='initial', source='x', target=str(self.tmp / 'a.fbx'),
                                                fbx_profile='cascadeur', **{option: True})]), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'Cascadeur profile'):
                fbx_export.run(request)
            self.assertFalse(request.exists())

    def test_cli_accepts_profile(self):
        from mocap.cli import parser
        args = parser().parse_args(['export', 'p', '--fbx-profile', 'cascadeur', '--output', 'o.fbx'])
        self.assertEqual(args.fbx_profile, 'cascadeur')

    def test_cli_refuses_profile_outside_fbx(self):
        from mocap import cli_workflows
        from mocap.cli import parser
        for fmt in ('bvh', 'blend'):
            args = parser().parse_args(['export', str(self.tmp), '--format', fmt, '--fbx-profile', 'cascadeur',
                                        '--output', str(self.tmp / ('o.' + fmt))])
            with patch.object(cli_workflows, 'select_takes', return_value=(self.tmp, None, [])), \
                    patch.object(cli_workflows, 'output_paths', return_value=[]):
                with self.assertRaisesRegex(ValueError, 'FBX options'):
                    cli_workflows.export(args, lambda *a, **k: None)

    def test_cli_counts_existing_template_as_destination(self):
        from mocap import cli_workflows
        from mocap.cli import parser
        target = self.tmp / 'walk.fbx'
        target.with_suffix('.qrigcasc').write_text('{}', encoding='utf-8')
        args = parser().parse_args(['export', str(self.tmp), '--fbx-profile', 'cascadeur', '--output', str(target)])
        person = dict(id=1, name='Person 1')
        with self.assertRaisesRegex(ValueError, r'walk\.qrigcasc.*--overwrite'):
            cli_workflows.output_paths(args, [('single', self.tmp, person)])
        args.overwrite = True
        self.assertEqual(cli_workflows.output_paths(args, [('single', self.tmp, person)]), [target.resolve()])

    def test_export_request_refuses_existing_template_without_replace(self):
        target = self.tmp / 'a.fbx'
        target.with_suffix('.qrigcasc').write_text('{}', encoding='utf-8')
        request = self.tmp / 'request.json'
        request.write_text(json.dumps([dict(project=str(self.tmp), kind='initial', source='x', target=str(target),
                                            fbx_profile='cascadeur', replace_existing=False)]), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'Destination exists'):
            fbx_export.run(request)
        self.assertEqual(target.with_suffix('.qrigcasc').read_text(encoding='utf-8'), '{}')

    def test_batch_names_keep_template_free(self):
        from mocap.person_names import export_path
        (self.tmp / 'Person.qrigcasc').write_text('{}', encoding='utf-8')
        used = set()
        first = export_path(self.tmp, 'Person', used, companions=('.qrigcasc',))
        second = export_path(self.tmp, 'Person', used, companions=('.qrigcasc',))
        self.assertEqual((first.name, second.name), ('Person_2.fbx', 'Person_3.fbx'))
        self.assertEqual(export_path(self.tmp, 'Person', set()).name, 'Person.fbx')


def limb(bends, twist=0.0, rolls=None, planes=None):
    """Arm, forearm and hand frames for the given elbow bends (radians), segments along each bone's Y.
    planes turns the bend plane about the upper segment, relative to the upper bone."""
    n = len(bends)
    rolls = np.zeros(n) if rolls is None else rolls
    planes = np.zeros(n) if planes is None else planes
    pose = np.tile(np.eye(4), (n, 3, 1, 1))
    for i, (theta, r) in enumerate(zip(bends, rolls)):
        upper = scene.roll(np.array((0.0, 0.0, 1.0)), 0.3 * math.sin(i)) @ scene.roll(np.array((0.0, 1.0, 0.0)), r)
        lower = (upper @ scene.roll(np.array((0.0, 1.0, 0.0)), planes[i]) @ scene.roll(np.array((1.0, 0.0, 0.0)), theta)
                 @ scene.roll(np.array((0.0, 1.0, 0.0)), twist * math.sin(3 * i)))
        pose[i, 0, :3, :3] = upper
        pose[i, 1, :3, :3] = lower
        pose[i, 1, :3, 3] = upper[:, 1] * 0.3
        pose[i, 2, :3, :3] = lower
        pose[i, 2, :3, 3] = pose[i, 1, :3, 3] + lower[:, 1] * 0.25
    return ['Arm', 'ForeArm', 'Hand'], pose


class CascadeurHingeTest(unittest.TestCase):
    JOINT = ('Arm', 'ForeArm', 'Hand', 20.0)

    def test_opposite_bends_are_skipped_without_nan(self):
        names, pose = limb(np.where(np.arange(40) % 2, 0.7, -0.7))  # equal and opposite bend normals
        axis, report = scene.find_hinge(names, pose, self.JOINT)
        self.assertIsNone(axis)
        self.assertIn('both sides', report['skipped'])

    def test_bend_plane_axis_on_flexion_side(self):
        names, pose = limb(np.linspace(0.1, 1.6, 40))
        axis, report = scene.find_hinge(names, pose, self.JOINT)
        np.testing.assert_allclose(axis, (1.0, 0.0, 0.0), atol=1e-6)
        self.assertEqual(report['source'], 'bend plane')

    def test_wandering_plane_uses_calibrated_axis_or_is_skipped(self):
        names, pose = limb(np.linspace(0.4, 1.4, 40), rolls=np.linspace(-1.2, 1.2, 40))
        pose[:, 0, :3, :3] = np.einsum('fij,fjk->fik', pose[:, 0, :3, :3],
                                       np.stack([scene.roll(np.array((0.0, 1.0, 0.0)), -r) for r in np.linspace(-1.2, 1.2, 40)]))
        axis, report = scene.find_hinge(names, pose, self.JOINT)
        self.assertIsNone(axis)
        self.assertIn('no calibrated axis', report['skipped'])
        axis, report = scene.find_hinge(names, pose, self.JOINT, given=(2.0, 0.0, 0.0))
        np.testing.assert_allclose(axis, (1.0, 0.0, 0.0), atol=1e-6)
        self.assertEqual(report['source'], 'calibrated')
        self.assertIsNone(scene.find_hinge(names, pose, self.JOINT, given=(float('nan'), 0.0, 0.0))[0])

    def test_pure_hinge_keeps_joint_and_end_and_turns_about_one_axis(self):
        names, pose = limb(np.linspace(0.2, 1.5, 30), twist=0.3)
        joints = {'ForeArm': self.JOINT}
        axis, _ = scene.find_hinge(names, pose, self.JOINT)
        offsets = {'ForeArm': scene.hinge_offset(names, pose, self.JOINT, axis)}
        hinges = {'ForeArm': axis}
        rolls = scene.drop_turned_hinges(names, pose, joints, hinges, offsets, {'ForeArm': {}})
        out, report = scene.pure_hinge(names, pose, joints, hinges, offsets, rolls)
        self.assertTrue(np.isfinite(out).all())
        np.testing.assert_allclose(out[:, :, :3, 3], pose[:, :, :3, 3], atol=1e-9)
        np.testing.assert_allclose(out[:, 2], pose[:, 2], atol=1e-9)
        self.assertLess(report['ForeArm']['end_shift_m'], 1e-6)
        relative = np.einsum('fji,fjk->fik', out[:, 0, :3, :3], out[:, 1, :3, :3])
        turns = np.array([scene.rotation_vector(r @ relative[0].T) for r in relative[1:]])
        np.testing.assert_allclose(np.cross(turns, axis), 0.0, atol=1e-9)

    def test_frames_bent_the_other_way_keep_the_axis_and_turn_theta_negative(self):
        bends = np.linspace(0.3, 1.4, 40)
        bends[[12, 13, 27]] = (-0.35, -0.3, -0.4)  # a few frames bend past straight
        names, pose = limb(bends)
        axis, report = scene.find_hinge(names, pose, self.JOINT)
        self.assertIsNotNone(axis, report)
        joints = {'ForeArm': self.JOINT}
        offsets = {'ForeArm': scene.hinge_offset(names, pose, self.JOINT, axis)}
        hinges = {'ForeArm': axis}
        rolls = scene.drop_turned_hinges(names, pose, joints, hinges, offsets, {'ForeArm': {}})
        out, report = scene.pure_hinge(names, pose, joints, hinges, offsets, rolls)
        self.assertLess(report['ForeArm']['upper_roll_max_deg'], 1.0)  # no 180 degree roll of the upper bone
        self.assertLess(report['ForeArm']['end_shift_m'], 1e-6)
        np.testing.assert_allclose(out[:, 2], pose[:, 2], atol=1e-9)
        upper = out[:, 0, :3, :3]
        steps = [math.degrees(np.linalg.norm(scene.rotation_vector(a.T @ b))) for a, b in zip(upper, upper[1:])]
        self.assertLess(max(steps), 20.0)
        d1 = np.einsum('fij,j->fi', upper, (0.0, 1.0, 0.0))
        d2 = out[:, 2, :3, 3] - out[:, 1, :3, 3]
        world_axis = np.einsum('fij,j->fi', upper, axis)
        signs = np.sign(np.einsum('fi,fi->f', np.cross(d1, d2), world_axis))
        self.assertTrue((signs[[12, 13, 27]] < 0).all() and (np.delete(signs, [12, 13, 27]) > 0).all())

    def test_a_bend_plane_turned_half_way_round_leaves_the_joint_unchanged(self):
        # The plane turns 180 degrees about the upper arm while the elbow stays bent, then holds there.
        planes = np.clip(np.linspace(0.0, 2.5, 40), 0.0, 1.0) * math.pi
        names, pose = limb(np.full(40, 0.8), planes=planes)
        joints, axis = {'ForeArm': self.JOINT}, np.array((1.0, 0.0, 0.0))
        hinges, axes = {'ForeArm': axis}, {'ForeArm': {}}
        offsets = {'ForeArm': scene.hinge_offset(names, pose, self.JOINT, axis)}
        rolls = scene.drop_turned_hinges(names, pose, joints, hinges, offsets, axes)
        self.assertEqual((rolls, offsets), ({}, {}))
        self.assertIsNone(hinges['ForeArm'])
        self.assertIn('more than 90 degrees', axes['ForeArm']['skipped'])
        out, report = scene.pure_hinge(names, pose, joints, hinges, offsets, rolls)
        np.testing.assert_array_equal(out, pose)
        self.assertEqual(report, {})


class CharacterCascadeurFaceTest(unittest.TestCase):
    """Baked shape keys stage each take under a temporary name; the template must follow it."""

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.folder = Path(directory.name)
        self.targets = [self.folder / 'take 1.fbx', self.folder / 'take 2.fbx']
        self.templates = [t.with_suffix('.qrigcasc') for t in self.targets]
        for path in self.targets + self.templates:
            path.write_text('old')
        self.job = dict(takes=[dict(folder='a', source='a'), dict(folder='b', source='b')],
                        files=list(map(str, self.targets)), format='fbx', include_mesh=True,
                        fbx_profile='cascadeur', export_face=True, face_format='shape_keys')

    @staticmethod
    def write_take(job, out, take, target, weights):
        # The Blender export writes the FBX and its template beside the staged path.
        target.write_text(take['source'] + ' fbx')
        target.with_suffix('.qrigcasc').write_text(take['source'] + ' template')

    def test_templates_are_published_with_the_takes(self):
        from unittest.mock import patch
        from mocap.retarget import worker
        with patch.object(worker, 'face_weights', return_value='face.npz'), \
                patch.object(worker, 'export_take', side_effect=self.write_take):
            worker.export_takes(self.job, self.folder)
        self.assertEqual([p.read_text() for p in self.targets], ['a fbx', 'b fbx'])
        self.assertEqual([p.read_text() for p in self.templates], ['a template', 'b template'])
        self.assertEqual(sorted(self.folder.iterdir()), sorted(self.targets + self.templates))

    def test_a_failed_template_keeps_every_previous_file(self):
        from unittest.mock import patch
        from mocap.retarget import worker
        replace = Path.replace

        def replace_target(source, target):
            if target.name == self.templates[1].name:
                raise PermissionError('template in use')
            return replace(source, target)

        with patch.object(worker, 'face_weights', return_value='face.npz'), \
                patch.object(worker, 'export_take', side_effect=self.write_take), \
                patch.object(Path, 'replace', replace_target):
            with self.assertRaisesRegex(PermissionError, 'template in use'):
                worker.export_takes(self.job, self.folder)
        self.assertEqual([p.read_text() for p in self.targets + self.templates], ['old'] * 4)
        self.assertEqual(sorted(self.folder.iterdir()), sorted(self.targets + self.templates))


class PublishTogetherTest(unittest.TestCase):
    def test_a_failed_template_keeps_both_previous_files(self):
        from mocap import workflow_jobs
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            fbx, template = folder / 'take.fbx', folder / 'take.qrigcasc'
            fbx.write_text('old fbx'); template.write_text('old template')
            new_fbx, new_template = folder / 'new.fbx', folder / 'new.qrigcasc'
            new_fbx.write_text('new fbx'); new_template.write_text('new template')
            real = workflow_jobs.publish_output
            def failing(source, target, **kw):
                if Path(target).suffix == '.qrigcasc':
                    raise OSError('disk full')
                return real(source, target, **kw)
            with patch.object(workflow_jobs, 'publish_output', failing), self.assertRaises(OSError):
                workflow_jobs.publish_outputs([(new_fbx, fbx), (new_template, template)])
            self.assertEqual((fbx.read_text(), template.read_text()), ('old fbx', 'old template'))
            self.assertEqual(sorted(p.name for p in folder.iterdir()), ['new.qrigcasc', 'take.fbx', 'take.qrigcasc'])
            workflow_jobs.publish_outputs([(new_template, template)])
            self.assertEqual(template.read_text(), 'new template')
            self.assertEqual(sorted(p.name for p in folder.iterdir()), ['take.fbx', 'take.qrigcasc'])



def mixamo_bones(neck1=False, fingers=True):
    """Mixamo rig with a namespace: bone -> parent."""
    n = lambda name: 'mixamorig:' + name
    bones = {n('Hips'): None, n('Spine'): n('Hips'), n('Spine1'): n('Spine'), n('Spine2'): n('Spine1'),
             n('Neck'): n('Spine2'), n('Head'): n('Neck')}
    if neck1:
        bones.update({n('Neck1'): n('Neck'), n('Head'): n('Neck1')})
    for side in ('Left', 'Right'):
        bones.update({n(side + 'Shoulder'): n('Spine2'), n(side + 'Arm'): n(side + 'Shoulder'),
                      n(side + 'ForeArm'): n(side + 'Arm'), n(side + 'Hand'): n(side + 'ForeArm'),
                      n(side + 'UpLeg'): n('Hips'), n(side + 'Leg'): n(side + 'UpLeg'),
                      n(side + 'Foot'): n(side + 'Leg'), n(side + 'ToeBase'): n(side + 'Foot')})
        if fingers:
            for finger in ('Thumb', 'Index', 'Middle', 'Ring', 'Pinky'):
                parent = n(side + 'Hand')
                for k in (1, 2, 3):
                    bones[n(f'{side}Hand{finger}{k}')] = parent
                    parent = n(f'{side}Hand{finger}{k}')
    return bones


def fake_armature(parents):
    bones = {}
    for name in parents:
        bones[name] = types.SimpleNamespace(name=name, parent=None)
    for name, parent in parents.items():
        bones[name].parent = bones[parent] if parent else None
    return types.SimpleNamespace(data=types.SimpleNamespace(bones=list(bones.values())))


class CharacterCascadeurTest(unittest.TestCase):
    def test_mixamo_roles_give_limb_and_neck_hinges(self):
        from mocap.retarget.mapping import character_roles
        bones = mixamo_bones(neck1=True)
        roles = character_roles('mixamo', list(bones), {}, bones)
        joints = scene.hinge_joints(roles, bones)
        self.assertEqual(joints['LeftForeArm'], ('mixamorig:LeftArm', 'mixamorig:LeftForeArm', 'mixamorig:LeftHand', 20.0))
        self.assertEqual(joints['RightLeg'], ('mixamorig:RightUpLeg', 'mixamorig:RightLeg', 'mixamorig:RightFoot', 20.0))
        self.assertEqual(joints['Neck1'], ('mixamorig:Neck', 'mixamorig:Neck1', 'mixamorig:Head', 15.0))
        short = mixamo_bones()
        self.assertNotIn('Neck1', scene.hinge_joints(character_roles('mixamo', list(short), {}, short), short))

    def test_template_names_the_character_bones(self):
        from mocap.retarget.mapping import character_roles
        bones = mixamo_bones()
        roles = character_roles('mixamo', list(bones), {}, bones)
        path = Path(tempfile.mkdtemp()) / 't.qrigcasc'
        self.addCleanup(lambda: path.unlink(missing_ok=True))
        scene.write_template(fake_armature(bones), path, roles)
        doc = json.loads(path.read_text(encoding='utf-8'))
        entries = {e['Bone name']: e for d in doc['Document'] for sec in d['Sections'] for e in sec['Names']}
        self.assertEqual(entries['forearm_l']['Joint name'], 'mixamorig:LeftForeArm')
        self.assertEqual(entries['calf_r']['Joint path'], ['mixamorig:Hips', 'mixamorig:RightUpLeg'])
        self.assertEqual(entries['index_finger_r_3']['Joint name'], 'mixamorig:RightHandIndex3')
        bare = mixamo_bones(fingers=False)
        scene.write_template(fake_armature(bare), path, character_roles('mixamo', list(bare), {}, bare))
        titles = [d['Title'] for d in json.loads(path.read_text(encoding='utf-8'))['Document']]
        self.assertNotIn('Left hand', titles)
        with self.assertRaisesRegex(ValueError, 'LeftArm'):
            scene.write_template(fake_armature(bones), path, {k: v for k, v in roles.items() if k != 'LeftArm'})

    def test_character_dialog_offers_profile_for_fbx_only(self):
        from mocap.character_export_dialog import CharacterExportDialog
        from mocap.export_options import companion_paths
        with tempfile.TemporaryDirectory() as tmp, patch.object(paths, 'HOME', Path(tmp)):
            dialog = CharacterExportDialog('pmx')
            self.addCleanup(dialog.deleteLater)
            dialog.fbx_profile.setCurrentIndex(dialog.fbx_profile.findData('cascadeur'))
            options = dialog.options()
            self.assertEqual(options['fbx_profile'], 'cascadeur')
            self.assertIn('Quick Rigging Tool', dialog.note.text())
            self.assertEqual(companion_paths('a/U01.fbx', options), [Path('a/U01.qrigcasc')])
            dialog.format.setCurrentIndex(dialog.format.findData('vmd'))
            self.assertFalse(dialog.fbx_profile.isVisibleTo(dialog))
            self.assertNotIn('fbx_profile', dialog.options())
            self.assertEqual(companion_paths('a/U01.vmd', dialog.options()), [])

    def test_same_source_by_path_then_by_name(self):
        from mocap.character_ui import same_source
        a = dict(name='U01', kind='mixamo', file='E:/chars/U01.fbx')
        self.assertTrue(same_source(a, dict(name='U01', kind='mixamo', file=r'E:\chars\U01.fbx')))
        self.assertFalse(same_source(a, dict(name='U01', kind='mixamo', file='E:/other/U01.fbx')))
        self.assertTrue(same_source(a, dict(name='U01', kind='mixamo')))  # saved before the path was kept
        self.assertFalse(same_source(a, dict(name='U01', kind='vrm')))
        self.assertTrue(same_source(dict(name='U01', file='E:/chars/U01.fbx'), dict(name='U01', kind='mixamo')))

if __name__ == '__main__':
    unittest.main()
