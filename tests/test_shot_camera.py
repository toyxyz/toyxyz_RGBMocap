"""Tracked-camera geometry and guide persistence, independent of Qt and models."""
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
from mocap.camera_tracks import read, record
from mocap.shot_camera import Shot,prepare,refine_track
from unittest.mock import patch


def projection(shot,view):
    pose = shot.pose(view)
    if pose is None:
        return None
    rotation,eye,_ = pose
    matrix = np.eye(4)
    matrix[:3,:3] = rotation
    matrix[:3,3] = -rotation@eye
    return matrix


class TestShotCamera(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        k = np.array([[830.,0,335],[0,890.,617],[0,0,1.]])
        poses = np.tile(np.eye(4),(5,1,1))
        poses[:,0,3] = np.arange(5)*.1
        camera = record('test',k,(720,1280),poses,2.,30.,'')
        self.shot = Shot(camera,None,root,dict(start=2.,fps=30.,frames=5),root/'keys.json',{})
        self.view = SimpleNamespace(scene_time=2.+2/30, width=lambda:1200,height=lambda:640,
                                    people_mode=False,joints=np.zeros((5,22,3)))

    def test_pixel_projection_with_off_center_lens(self):
        shot,v = self.shot,self.view
        eye,basis = shot.project_view(v)
        world = np.array([.1,.4,3.])
        x,y,z = basis@(world-eye)
        focal = 320/math.tan(math.radians(20))
        screen = [600+focal*x/z,320-focal*y/z]
        pixel = shot.camera['K']@(world+[.2,0,0])
        np.testing.assert_allclose(screen,pixel[:2]/pixel[2]*.5+[420,0])
        v.scene_time = 3.
        self.assertIsNone(shot.project_view(v))

    def test_inset_uses_the_same_guided_camera(self):
        shot,v = self.shot,self.view
        shot.save(2,('Head',50))
        eye, basis = shot.project_view(v)
        small_eye, small_basis = shot.project_view(v,(180,320))
        np.testing.assert_allclose(small_eye,eye)
        np.testing.assert_allclose(small_basis,basis)
        v.scene_time = 3.
        self.assertIsNone(shot.project_view(v,(180,320)))

    def test_focus_interpolation_and_delete(self):
        shot,v = self.shot,self.view
        original = projection(shot,v)
        shot.save(1,('Auto',180))
        shot.save(3,('Head',50))
        self.assertEqual(shot.weights(2),[(.5,('Auto',180)),(.5,('Head',50))])
        self.assertEqual(shot.weights(4),[(1.,('Auto',180))])
        self.assertFalse(np.allclose(projection(shot,v),original))
        shot.save(3,None)
        self.assertEqual(read(shot.path)['keys'],[[1,'Auto',180]])
        np.testing.assert_allclose(projection(shot,v),original)

    def test_jitter_and_seek_order(self):
        shot,v = self.shot,self.view
        matrices = shot.camera['matrices']
        for i,m in enumerate(matrices):
            angle = .06*(-1)**i
            c,s = math.cos(angle),math.sin(angle)
            m[:3,:3] = [[c,0,s],[0,1,0],[-s,0,c]]
            m[:3,3] = -m[:3,:3]@[angle,0,0]
        original = matrices.copy()
        def sample(i):
            v.scene_time = shot.start+i/shot.fps
            return projection(shot,v)
        shot.smooth = 0
        np.testing.assert_allclose(sample(2),matrices[2],atol=1.e-10)
        shot.smooth = 65
        mid = sample(2)
        r = mid[:3,:3]
        self.assertLess(abs(r[0,2]),.02)
        self.assertLess(abs(mid[0,3]),.02)
        self.assertAlmostEqual(np.linalg.det(r),1.)
        np.testing.assert_allclose(r.T@r,np.eye(3),atol=1.e-12)
        sample(4)
        sample(0)
        np.testing.assert_array_equal(sample(2),mid)
        np.testing.assert_array_equal(original,matrices)

    def test_displacement_spike_and_cut(self):
        shot,v = self.shot,self.view
        shot.camera['matrices'][:,0,3] = 0.
        displacement = np.zeros((5,3))
        shot.camera['displacement'] = displacement
        displacement[2,0] = 4.
        self.assertLess(abs(projection(shot,v)[0,3]),.01)
        displacement[2:,0] = 4.
        self.assertAlmostEqual(projection(shot,v)[0,3],-4.)

    def test_full_take_follow_and_saved_custom_point(self):
        from mocap.shot_stabilizer import nearest_bone
        shot,v = self.shot,self.view
        shot.save(2,('Chest',100))
        v.joints[:,15,:] = [.4,1.3,-1.]
        shot.configure('Head',85,65,None,framing='Zoom')
        for i in [0,2,4]:
            v.scene_time = shot.start+i/shot.fps
            eye,basis = shot.project_view(v)
            np.testing.assert_allclose((basis@(v.joints[i,15]-eye))[:2],0.,atol=1.e-10)
        xy = np.zeros((22,2))
        xy[15,0] = 100
        z = np.ones(22)
        z[15] = 2.
        point = nearest_bone(xy,z,np.array([50,0]))
        self.assertEqual(point,(12,15,1./3.))
        self.assertIsNone(nearest_bone(xy,z,np.array([300,0])))
        shot.configure('Custom',60,77,point)
        other = Shot(shot.camera,None,shot.project,dict(start=2.,fps=30.,frames=5),
                     shot.path,shot.keys,read(shot.path))
        self.assertEqual((other.follow,other.span,other.smooth),('Custom',60,77))
        np.testing.assert_allclose(projection(other,v),projection(shot,v))
        other.configure('Auto',60,77,other.point)
        self.assertEqual(other.weights(2),[(1.,('Chest',100))])
        self.assertEqual(read(shot.path)['keys'],[[2,'Chest',100]])

    def test_pan_moves_sideways_at_original_scale(self):
        shot,v = self.shot,self.view
        poses = shot.camera['matrices']
        for i,m in enumerate(poses):
            c,s = math.cos(i*.07),math.sin(i*.07)
            m[:3,:3] = [[c,0,s],[0,1,0],[-s,0,c]]
            v.joints[i,15] = [.06*i,.1*i,2.+.2*i]
        original = v.joints.copy()
        lens = shot.camera['K'].copy()
        shot.ease = 0
        base = projection(shot,v)
        anchor = shot.pan_anchor(v,'Head',None)
        shot.configure('Head',10,65,None,anchor=anchor,ease=0)
        np.testing.assert_allclose(projection(shot,v),base,atol=1.e-10)
        for i in [3,0,4,1]:
            v.scene_time = shot.start+i/shot.fps
            shot.follow = 'Auto'
            base = projection(shot,v)
            for name in ('Head','Custom'):
                shot.follow = name
                shot.point = (12,15,1.)
                for framing in ('Pan only','Center'):
                    shot.framing = framing
                    pan = projection(shot,v)
                    np.testing.assert_allclose(pan[:,:3],base[:,:3],atol=1.e-12)
                    np.testing.assert_allclose(pan[2],base[2],atol=1.e-12)
                    pixel = lens@(pan@np.r_[v.joints[i,15],1.])[:3]
                    target = anchor if framing=='Pan only' else (.5,.5)
                    np.testing.assert_allclose(pixel[:2]/pixel[2],np.multiply(shot.size,target))
        np.testing.assert_array_equal(original,v.joints)
        np.testing.assert_array_equal(lens,shot.camera['K'])

    def test_camera_and_follow_filters_independent(self):
        shot,v = self.shot,self.view
        v.joints[:,15,2] = 3.
        v.joints[2,15,0] = .25
        shot.configure('Head',85,0,None,anchor=(.4,.2),ease=0)
        exact = projection(shot,v)
        shot.configure('Head',600,0,None,anchor=(.4,.2),ease=0)
        np.testing.assert_array_equal(exact,projection(shot,v))
        shot.configure('Head',600,0,None,anchor=(.4,.2),ease=80)
        eased = projection(shot,v)
        self.assertGreater(abs(exact[0,3]-eased[0,3]),.1)
        np.testing.assert_array_equal(exact[2],eased[2])
        other = Shot(shot.camera,None,shot.project,dict(start=2.,fps=30.,frames=5),
                     shot.path,shot.keys,read(shot.path))
        self.assertEqual((other.anchor,other.ease,other.framing),((.4,.2),80,'Pan only'))
        np.testing.assert_allclose(eased,projection(other,v))

    def test_clean_trim_range(self):
        from mocap.mannequin_export import tracked_range
        self.assertEqual(tracked_range(self.shot,0,120,0.,30.),(60,65))
        self.assertEqual(tracked_range(self.shot,1,3,2.,30.),(1,3))
        with self.assertRaises(ValueError):
            tracked_range(self.shot,0,60,0.,30.)

    def test_fractional_clock_uses_the_same_frame_for_mesh_and_camera(self):
        from mocap.mannequin_export import tracked_range
        shot,v = self.shot,self.view
        shot.smooth = 0
        # A 60 Hz video frame repeats each 30 Hz motion sample twice.
        self.assertEqual(tracked_range(shot,0,20,2.,60.),(0,10))
        for frame in range(10):
            v.scene_time = 2.+frame/60
            self.assertEqual(shot.index(v.scene_time),frame//2)
            np.testing.assert_array_equal(projection(shot,v),shot.camera['matrices'][frame//2])
        for frame in (-.001,5):
            v.scene_time = 2.+frame/30
            self.assertIsNone(projection(shot,v))

    def test_refined_rotation_keeps_estimated_camera_centers(self):
        shot = self.shot
        poses = shot.camera['matrices'].copy()
        source = np.tile(np.eye(4),(8,1,1))
        corrected = source.copy()
        c,s = math.cos(.02),math.sin(.02)
        corrected[3,:3,:3] = [[c,0,s],[0,1,0],[-s,0,c]]
        refine_track(poses,dict(matrices=source,start=1.95,fps=20.),
                     dict(matrices=corrected),dict(start=2.))
        np.testing.assert_allclose(poses[2,:3,:3],corrected[3,:3,:3])
        np.testing.assert_allclose(-poses[2,:3,:3].T@poses[2,:3,3],[-.2,0,0],atol=1.e-10)
        np.testing.assert_array_equal(poses[1],shot.camera['matrices'][1])

    def test_corrupt_guide_preserves_camera_and_cannot_be_overwritten(self):
        shot = self.shot
        (shot.project/'project.json').write_text('{"start":2,"fps":30,"frames":5}',encoding='utf8')
        data = dict(model='gvhmr',cameras=[shot.camera])
        with patch('mocap.shot_camera.guide_path',return_value=shot.path):
            for bad in ('{','{"version":99}','{"keys":[[9,"Head",5]]}','{"point":[0,1,2]}'):
                shot.path.write_text(bad,encoding='utf8')
                loaded = prepare(data,shot.project,None,lambda:False)
                self.assertTrue(loaded.guide_error)
                self.assertIsNotNone(projection(loaded,self.view))
                with self.assertRaises(OSError):
                    loaded.save(2,('Head',50))
                self.assertEqual(shot.path.read_text(encoding='utf8'),bad)
            shot.path.write_text('{"version":1,"keys":[[1,"Head",72]]}',encoding='utf8')
            loaded = prepare(data,shot.project,None,lambda:False)
            self.assertEqual(loaded.keys,{1:('Head',72.)})
            self.assertIsNone(loaded.guide_error)


class SportCameraTests(unittest.TestCase):
    def test_material_uses_only_neutral_coordinates(self):
        from mocap.sport_material import garment_coordinates
        v = np.zeros((10475,3),np.float32)
        v[:3] = [[-1,1,0],[1,1,0],[0,2,0]]
        packed = np.r_[v.ravel(),np.ones(30)]
        original = packed.copy()
        asset = dict(vertex_count=len(v),packed=packed)
        coordinates = garment_coordinates(asset)
        np.testing.assert_array_equal(coordinates[:3],[[-.5,.5,0],[.5,.5,0],[0,1,0]])
        np.testing.assert_array_equal(original,packed)
        self.assertEqual(coordinates.dtype,np.float32)
        with self.assertRaises(ValueError):
            garment_coordinates(dict(vertex_count=3,mode='raw'))

    def test_registered_native_topology_is_checked(self):
        from mocap.sport_material import garment_coordinates,load_smplh
        v = np.zeros((6890,3),np.float32)
        v[:3] = [[-1,1,0],[1,1,0],[0,2,0]]
        with tempfile.TemporaryDirectory() as root:
            model = Path(root)/'model.npz'
            np.savez(model,v_template=v,f=[[0,1,2]])
            with patch.dict('mocap.models.BY_KEY',smplh=SimpleNamespace(path=model)):
                asset = dict(mode='raw',vertex_count=len(v),faces=np.array([0,1,2]))
                template = load_smplh()
                model.write_bytes(b'broken model')
                self.assertIsNone(load_smplh())
                self.assertEqual(garment_coordinates(asset,template).shape,(6890,3))
                asset['faces'] = np.array([0,2,1])
                with self.assertRaises(ValueError):
                    garment_coordinates(asset,template)

    def test_visible_source_and_take_frame_are_shared(self):
        from mocap.mannequin_export import selected_surface
        from mocap.viewport import MotionView
        frames = np.arange(6).reshape(2,3)
        shot = SimpleNamespace(project='selected',count=2,index=lambda t:1)
        view = SimpleNamespace(people_mode=False,shot=shot,scene_time=1.,tracking=True,
                               single_actor_visible=True,index=3,mesh_frames=frames,mesh_asset={},
                               mesh_binding=None,native_vertices=None,native_required=False,body_color=None)
        self.assertEqual(MotionView.body_index(view),1)
        sample = selected_surface(view)
        np.testing.assert_array_equal(sample.frame,frames[1])
        self.assertEqual(sample.key,(id(frames),1))
        view.tracking = False
        self.assertEqual(MotionView.body_index(view),3)
        view.single_actor_visible = False
        with self.assertRaises(ValueError):
            selected_surface(view)
        view.people_mode = True
        view.scene_colors = {}
        take = SimpleNamespace(project='selected',ident=5,native_required=True,transform=np.eye(4),
                               raw_asset=dict(raw_asset={}),arrays=dict(native=frames))
        view.scene_actors = lambda:[(SimpleNamespace(project='other'),0),(take,1)]
        sample = selected_surface(view)
        self.assertTrue(sample.native)
        self.assertIs(sample.transform,take.transform)
        np.testing.assert_array_equal(sample.frame,frames[1])
        view.scene_actors = lambda:[]
        with self.assertRaises(ValueError):
            selected_surface(view)


if __name__ == '__main__':
    unittest.main()
