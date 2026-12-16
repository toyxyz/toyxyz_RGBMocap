"""Offline checks for the optional static SOMA-X experiment."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def read_bvh(path):
    """Decode just the writer's six root and three joint channels for FK checks."""
    tree, text = path.read_text('ascii').split('MOTION\n')
    names, parent, offsets, stack, orders = [], [], [], [], []
    for line in tree.splitlines():
        fields = line.split()
        if fields[0] in ('ROOT', 'JOINT'):
            names.append(fields[1])
            parent.append(stack[-1] if stack else -1)
        elif line.strip() == '{':
            stack.append(None if len(offsets) == len(names) else len(names) - 1)
        elif line.strip() == '}':
            stack.pop()
        elif fields[0] == 'OFFSET' and stack[-1] is not None:
            offsets.append([float(v) for v in fields[1:]])
        elif fields[0] == 'CHANNELS':
            orders.append(''.join(k[0] for k in fields[-3:]))
    rows = text.splitlines()
    n = int(rows[0].split()[-1])
    dt = float(rows[1].split()[-1])
    values = np.loadtxt(rows[2:], ndmin=2)
    if values.shape != (n, 3 + len(names) * 3) or len(orders) != len(names):
        raise ValueError('Bad motion dimensions')
    xyz = np.empty((n, len(names), 3))
    world = np.empty((n, len(names), 3, 3))
    for j, k in enumerate(parent):
        local = Rotation.from_euler(orders[j], values[:, 3+j*3:6+j*3], degrees=True).as_matrix()
        if k < 0:
            xyz[:, j] = values[:, :3] + offsets[j]
            world[:, j] = local
        else:
            xyz[:, j] = xyz[:, k] + world[:, k] @ offsets[j]
            world[:, j] = world[:, k] @ local
    return names, xyz, world, dt


class FlowSomaTests(unittest.TestCase):
    def setUp(self):
        from mocap.flow_soma.assets import BASE
        if not BASE.is_dir():
            self.skipTest('SOMA-X review14 set not installed')
        from mocap.flow_soma.motion import convert
        self.convert = convert
        self.r = np.broadcast_to(np.eye(3)[:, :2].reshape(6), (5, 52, 6)).copy()
        self.s = np.zeros((1, 16))
        self.x = np.arange(15).reshape(5, 3) * 0.05

    def test_invalid_input(self):
        for values in (self.r[:, :-1], self.r * np.nan, self.r * 0, self.r[:0]):
            with self.assertRaises(ValueError):
                self.convert(values, self.s, self.x)
        with self.assertRaises(ValueError):
            self.convert(self.r, self.s, self.x, rotation=np.diag([-1, 1, 1]))

    def test_roundtrip(self):
        from mocap.flow_soma.motion import export_bvh
        self.r[:, 19] = Rotation.from_euler('X', [0, 89, 90, 91, 150], degrees=True).as_matrix()[:, :, :2].reshape(-1, 6)
        q = Rotation.from_euler('Y', 43, degrees=True).as_matrix()
        d = self.convert(self.r, self.s, self.x, rotation=q, offset=[2, 0, -1])
        np.testing.assert_allclose(d['positions'][:, 0], self.x @ q.T + [2, 0, -1])
        self.assertEqual(len(d['names']), 77)
        self.assertEqual(len(set(d['mapping'])), 52)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'native.bvh'
            export_bvh(path, d, 60)
            names, xyz, world, dt = read_bvh(path)
            with self.assertRaises(FileExistsError):
                export_bvh(path, d, 60)
        ids = [names.index(k) for k in d['names']]
        self.assertAlmostEqual(1 / dt, 60, places=5)
        np.testing.assert_allclose(xyz[:, ids], d['positions'], atol=1e-7, rtol=0)
        np.testing.assert_allclose(world[:, ids], d['rotations'], atol=1e-7, rtol=0)


if __name__ == '__main__':
    unittest.main()
