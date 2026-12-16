"""FlowHMR representation conventions and rotation math, without body assets."""
import torch
from torch.nn import functional as F


# Parent order of the existing 52 network channels.
_SMPLH_PARENTS = torch.tensor([
    -1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19,
    20, 22, 23, 20, 25, 26, 20, 28, 29, 20, 31, 32, 20, 34, 35,
    21, 37, 38, 21, 40, 41, 21, 43, 44, 21, 46, 47, 21, 49, 50,
], dtype=torch.long)


def rot6d_to_rotation_matrix(rot6d):
    columns = rot6d.unflatten(-1, (3, 2))
    first, second = columns.unbind(-1)
    x = F.normalize(first, dim=-1)
    y = F.normalize(second - x * (x * second).sum(-1, keepdim=True), dim=-1)
    z = torch.linalg.cross(x, y, dim=-1)
    return torch.stack((x, y, z), dim=-1)


def rotation_matrix_to_rot6d(matrix):
    return matrix[..., :2].reshape(*matrix.shape[:-2], 6)


def _global_rots_to_local_rots(rotations, parents):
    result = rotations.clone()
    result[..., 1:, :, :] = rotations[..., parents[1:], :, :].transpose(-2, -1) @ rotations[..., 1:, :, :]
    return result
