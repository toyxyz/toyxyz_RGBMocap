"""Virtual cameras and focal keys never change the reconstructed camera."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
from mocap.camera_sequence import CameraSequence, PRESETS, capture, equivalent_mm
from mocap.camera_tracks import record
from mocap.shot_camera import Shot, prepare


class SequenceTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        state = dict(start=2.,fps=30.,frames=15)
        (root/'project.json').write_text(json.dumps(state),encoding='utf8')
        k = [[900,0,350],[0,960,630],[0,0,1]]
        poses = np.tile(np.eye(4),(15,1,1))
        poses[:,0,3] = np.arange(15)*.01
        cam = record('source',k,(720,1280),poses,2.,30.,'')
        self.shot = Shot(cam,None,root,state,root/'guide.json',{})
        self.view = SimpleNamespace(scene_time=2.,tracking=False,people_mode=False,
                                    width=lambda:900,height=lambda:600,joints=np.zeros((15,22,3)),
                                    camera=lambda:(np.array([2.,0,0]),np.diag([1.,-1.,1.])))

    def load(self):
        s = self.shot
        with patch('mocap.shot_camera.guide_path',return_value=s.path):
            return prepare(dict(model='gvhmr',cameras=[s.camera]),s.project,None,lambda:False)

    def add_view(self,i,side=1):
        self.shot.edit_sequence(i,'add',dict(rotation=np.diag([side,1,side]).tolist(),
            eye=[0,0,-3*side],lens=self.shot.camera['K'].tolist()))

    def test_opposite_views_ease_around_subject_and_blend_lens(self):
        s,v = self.shot,self.view
        self.add_view(0)
        self.add_view(5,-1)
        s.edit_sequence(5,'lens',(81,'Step'))
        v.scene_time = s.start+5/s.fps
        np.testing.assert_array_equal(s.pose(v)[1],[0,0,3])
        s.edit_sequence(9,'motion',(3,0))
        self.assertEqual(json.loads(s.path.read_text())['version'],5)
        loaded = self.load()
        self.assertEqual(loaded.sequence.moves,{5:(3,0)})
        for i,u in [(8,1),(6,.5),(4,0),(7,.84375),(5,.15625),(6,.5)]:
            v.scene_time = s.start+i/s.fps
            r,eye,k = loaded.pose(v)
            np.testing.assert_allclose(r@r.T,np.eye(3),atol=1.e-10)
            np.testing.assert_allclose(r@(-eye),[0,0,3],atol=1.e-10)
            self.assertAlmostEqual(eye[2],-3*np.cos(np.pi*u))
            self.assertAlmostEqual(loaded.focal_mm(i),27+54*u)
            self.assertAlmostEqual(equivalent_mm(k,s.size),loaded.focal_mm(i))
        loaded.edit_sequence(5,'motion',(0,0))
        self.assertEqual(json.loads(s.path.read_text())['version'],4)
        self.assertFalse(self.load().sequence.moves)

    def test_signed_orbit_and_transition_from_last_animated_pose(self):
        s,v = self.shot,self.view
        self.add_view(0)
        s.edit_sequence(5,'cut',1)
        s.edit_sequence(5,'motion',(1,0))
        for angle in (90,-90,360):
            s.edit_sequence(1,'motion',(0,angle))
            for i,fraction in [(0,0),(2,.5),(4,1),(5,.5 if abs(angle)==90 else 0),(6,0)]:
                v.scene_time = s.start+i/s.fps
                r,eye,_ = s.pose(v)
                theta = np.deg2rad(fraction*angle)
                np.testing.assert_allclose(eye,[-3*np.sin(theta),0,-3*np.cos(theta)],atol=1.e-10)
                np.testing.assert_allclose(r@(-eye),[0,0,3],atol=1.e-10)

    def test_clip_handles_keep_motion_on_shot_and_keys_at_absolute_frames(self):
        self.add_view(0)
        seq = self.shot.sequence.edited(0,'motion',(0,90)).edited(6,'lens',(35,'Step'))
        seq = seq.resized(0,3).resized(15,10)
        self.assertEqual(seq.cuts,{3:1,10:0})
        self.assertEqual(seq.moves,{3:(0,90)})
        self.assertEqual([seq.motion(i)[2] for i in [3,6,9,10]],[0,45,90,0])
        seq = seq.edited(5,'motion',(4,-90)).resized(3,8)
        self.assertEqual(seq.edge_range(8),(0,9))
        self.assertEqual(seq.motion(8),(8,.5,0))
        self.assertEqual(seq.motion(9),(8,1,-90))
        self.assertEqual(seq.resized(8,9).motion(9),(9,1,0))
        with self.assertRaises(ValueError):
            seq.resized(8,10)
        seq = seq.resized(8,0).resized(10,15)
        self.assertEqual(seq.cuts,{0:1})
        self.assertEqual(seq.moves,{0:(0,-90)})
        self.assertEqual(seq.lenses,{6:(35,'Step')})
        self.assertFalse(seq.edited(0,'remove_cut').moves)
        self.add_view(6)
        self.assertEqual(self.shot.sequence.edge_range(6),(1,14))

    def test_slide_keeps_duration_even_when_new_in_matches_old_out(self):
        self.add_view(0)
        self.add_view(5,-1)
        seq = self.shot.sequence.edited(0,'motion',(0,-45)).edited(5,'motion',(3,90))
        seq = seq.edited(0,'slide',5)
        self.assertEqual(seq.cuts,{5:1,10:2})
        self.assertEqual(seq.moves,{5:(0,-45),10:(3,90)})
        self.assertEqual(seq.segment(6),(5,10))
        self.assertEqual(seq.edge_range(5,slide=True),(0,9))
        with self.assertRaises(ValueError):
            seq.edited(5,'slide',10)
        self.assertEqual(seq.edited(10,'slide',6).cuts,{5:1,6:2,11:0})
        self.assertEqual(seq.edited(5,'slide',0).cuts,{0:1,5:2})

    def test_bad_motion_is_read_only(self):
        for moves in [None,[[0,1,5]],[[1,0,30]],[[0,0,361]],[[0,0,float('nan')]],
                      [[0,0,45],[0,0,90]],[[2,-1,0]],[[2,True,0]],[[2,15,0]]]:
            with self.subTest(moves=moves):
                settings = dict(version=5,sequence=dict(cuts=[[2,0]],moves=moves))
                self.shot.path.write_text(json.dumps(settings))
                self.assertTrue(self.load().guide_error)

    def test_same_interval_people_inherit_but_never_overwrite_shared_guide(self):
        from mocap.shot_camera import guide_path
        root = self.shot.project
        state = dict(start=2.,fps=30.,frames=15,pipeline=dict(model='gvhmr'),
                     source_sha256='clip',person_fingerprint='scene')
        def actor(ident):
            (root/'project.json').write_text(json.dumps(dict(state,person_id=ident)),encoding='utf8')
            return prepare(dict(model='gvhmr',cameras=[self.shot.camera]),root,None,lambda:False)
        with patch('mocap.shot_camera.HOME',root):
            shared = guide_path(state)
            shared.parent.mkdir(parents=True)
            shared.write_text('{"smooth":40}',encoding='utf8')
            first = actor(1)
            first.edit_sequence(0,'lens',(35,'Step'))
            second = actor(2)
            self.assertEqual(second.smooth,40)
            self.assertFalse(second.sequence.lenses)
            second.configure('Chest',80,0,None)
            self.assertEqual(actor(1).sequence.lenses,{0:(35,'Step')})
            self.assertEqual(actor(1).follow,'Auto')
            self.assertEqual(actor(2).follow,'Chest')
            self.assertEqual(shared.read_text(encoding='utf8'),'{"smooth":40}')

    def test_stale_editor_cannot_replace_newer_edits(self):
        other = self.load()
        self.shot.save(2,('Head',80))
        with self.assertRaises(OSError):
            other.edit_sequence(1,'cut',0)
        self.assertFalse(other.sequence.cuts)
        self.assertEqual(self.load().keys,{2:('Head',80)})

    def test_interpolation_is_local_to_each_cut(self):
        seq = CameraSequence(15)
        for i,mm,mode in [(1,12,'Step'),(5,72,'Linear'),(9,24,'Smooth'),(12,85,'Step')]:
            seq = seq.edited(i,'lens',(mm,mode))
        self.assertEqual([seq.focal(i,30) for i in [0,1,2,5,6,9,11,12,14]],
                         [30,12,27,72,64.5,24,24,85,85])
        seq = seq.edited(4,'cut',0)
        self.assertEqual([seq.focal(i,30) for i in [2,3,4,5]],[12,12,30,72])
        seq = seq.edited(4,'remove_cut').edited(5,'lens',(None,'Linear'))
        self.assertEqual(seq.focal(3,30),21)
        self.assertEqual(seq.focal(5,32),32)
        self.assertEqual(seq.edited(1,'remove_lens').focal(3,30),30)

    def test_cuts_survive_other_edits_reload_and_reverse_seeking(self):
        s,v = self.shot,self.view
        original = s.camera['matrices'].copy()
        s.edit_sequence(2,'add',capture(v,s))
        s.edit_sequence(2,'rename','Lateral')
        s.edit_sequence(4,'lens',(37.25,'Step'))
        s.edit_sequence(6,'cut',0)
        s.edit_sequence(8,'cut',1)
        s.configure('Auto',85,0,None)
        s.save(14,('Head',48))
        loaded = self.load()
        self.assertEqual(loaded.sequence.settings(),s.sequence.settings())
        self.assertEqual(loaded.keys,s.keys)
        for i,x,name in [(8,2,'Lateral'),(1,-.01,'Video'),(5,2,'Lateral'),(6,-.06,'Video')]:
            v.scene_time = s.start+i/s.fps
            self.assertEqual(loaded.sequence.name(i),name)
            self.assertAlmostEqual(loaded.pose(v)[1][0],x)
        self.assertEqual(loaded.focal_mm(4),37.25)
        self.assertEqual(loaded.focal_mm(6),27)
        self.assertEqual(loaded.focal_mm(8),loaded.focal_mm(2))
        loaded.edit_sequence(8,'delete')
        self.assertEqual(loaded.sequence.cuts,{2:0,6:0,8:0})
        np.testing.assert_array_equal(s.camera['matrices'],original)

    def test_zoom_snapshot_and_projection_match_across_output_sizes(self):
        s,v = self.shot,self.view
        v.tracking = True
        v.joints[:,15,:] = [.1,.2,3.]
        original = s.camera['K'].copy()
        s.configure('Head',85,0,None,framing='Zoom')
        _,base,_ = s.pose(v)
        s.edit_sequence(0,'lens',(54,'Step'))
        r,eye,k = s.pose(v)
        self.assertEqual(eye[2],base[2])
        np.testing.assert_allclose(k[:2,:2],original[:2,:2]*2)
        np.testing.assert_array_equal(k[:,2],original[:,2])
        s.edit_sequence(0,'add',capture(v,s))
        for got,want in zip(s.pose(v),(r,eye,k)):
            np.testing.assert_allclose(got,want)
        for size in [(180,320),(720,1280)]:
            a,b = s.project_view(v,size)
            np.testing.assert_allclose(a,eye)
            np.testing.assert_allclose(b,s.project_view(v,s.size)[1])
        np.testing.assert_array_equal(s.camera['K'],original)

    def test_all_presets_and_arbitrary_values_use_the_long_edge(self):
        for size in ((720,1280),(1280,720)):
            k = self.shot.camera['K']
            for mm in (1,*PRESETS,42.57):
                seq = CameraSequence(1).edited(0,'lens',(mm,'Step'))
                self.assertAlmostEqual(equivalent_mm(seq.apply_lens(0,k,size),size),mm)
        for mm in (0,-1,1001,float('nan'),True):
            with self.assertRaises(ValueError):
                CameraSequence(1).edited(0,'lens',(mm,'Step'))

    def test_invalid_guides_and_failed_saves_keep_the_previous_state(self):
        s = self.shot
        s.path.write_text('{"version":3,"keys":[[2,"Head",60]]}',encoding='utf8')
        loaded = self.load()
        self.assertEqual(loaded.keys,{2:('Head',60)})
        with patch('mocap.storage.atomic_json',side_effect=OSError('full')):
            with self.assertRaises(OSError):
                loaded.edit_sequence(2,'add',capture(self.view,s))
        self.assertFalse(loaded.sequence.cameras)
        for seq in [None,dict(cameras=[{}]),dict(cuts=[[0,1]]),dict(lenses=[[15,35,'Step']])]:
            text = json.dumps(dict(version=4,sequence=seq))
            s.path.write_text(text,encoding='utf8')
            loaded = self.load()
            self.assertTrue(loaded.guide_error)
            with self.assertRaises(OSError):
                loaded.edit_sequence(1,'lens',(85,'Step'))
            self.assertEqual(s.path.read_text(encoding='utf8'),text)

    def test_bad_framing_entries_cannot_silently_replace_a_guide(self):
        for bad in [dict(keys=[[1.5,'Head',85]]),dict(keys=[[1,'Head',85],[1,'Hips',55]]),
                    dict(point=[True,5,.3]),dict(anchor=[-1,.5]),dict(follow='Custom'),
                    dict(framing='Invalid'),dict(smooth=120),dict(ease=-2),dict(span=0)]:
            with self.subTest(bad=bad):
                text = json.dumps(dict(version=4,sequence={},**bad))
                self.shot.path.write_text(text,encoding='utf8')
                loaded = self.load()
                self.assertTrue(loaded.guide_error)
                with self.assertRaises(OSError):
                    loaded.save(2,('Head',80))
                self.assertEqual(self.shot.path.read_text(encoding='utf8'),text)

    def test_camera_projection_includes_skew_and_lens_keys(self):
        s,v = self.shot,self.view
        s.camera['K'][0,1] = 37
        s.camera['K'][1,0] = 11
        s.edit_sequence(0,'lens',(45,'Step'))
        r,eye,k = s.pose(v)
        p = np.array([.22,.44,3.])
        xy = k@r@(p-eye)
        _,basis = s.project_view(v,s.size)
        x,y,z = basis@(p-eye)
        f = s.size[1]*.5/np.tan(np.radians(20))
        np.testing.assert_allclose(np.array(s.size)*.5+f*np.array([x,-y])/z,xy[:2]/xy[2])

    def test_picking_rejects_letterbox_and_hidden_subject(self):
        from PySide6.QtCore import QPointF
        s,v = self.shot,self.view
        v.tracking,v.show_inset,v.single_actor_visible = True,False,True
        v.joints[:,:,2] = 3.
        v.project = lambda points:(np.tile([285,300],(22,1)),np.ones(22),1.)
        # Portrait image starts at x=281 in this viewport.
        self.assertIsNone(s.pick(v,QPointF(279,300)))
        self.assertIsNotNone(s.pick(v,QPointF(285,300)))
        v.single_actor_visible = False
        self.assertIsNone(s.pick(v,QPointF(285,300)))

    def test_switching_pan_target_preserves_displayed_position(self):
        s,v = self.shot,self.view
        v.joints[:,:,2] = 3.
        v.joints[:,15,0] = .25
        s.configure('Head',85,0,None,anchor=(.55,.42),ease=0)
        before = s.pose(v)
        new_anchor = s.pan_anchor(v,'Chest',None)
        s.configure('Chest',85,0,None,anchor=new_anchor,ease=0)
        np.testing.assert_allclose(s.pose(v)[1],before[1],atol=1.e-10)

    def test_pick_in_orbit_uses_displayed_body_when_video_repeats_a_take_frame(self):
        from PySide6.QtCore import QPointF
        s,v = self.shot,self.view
        v.index,v.scene_time = 4,s.start+2/s.fps
        v.show_inset,v.inset_hit = True,None
        v.joints[4,:,:] = [100,150,3]
        v.project = lambda p:(p[:,:2],p[:,2],1.)
        self.assertIsNotNone(s.pick(v,QPointF(100,150)))
