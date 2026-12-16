# FlowHMR methods under the upstream Apache-2.0 LICENSE.
# Source: flowhmr/pipeline/pipeline_v2m.py, local pinned RGB MoCap build.
# Extracted without the training/evaluation base class or SMPL-H decoder.
import json
from typing import Dict, List
import torch
from torch import Tensor
from flowhmr.pipeline.utils import length_to_mask, randn_tensor
from flowhmr.pipeline.ode_solvers import odeint_custom
from .representation import (rot6d_to_rotation_matrix, rotation_matrix_to_rot6d, _global_rots_to_local_rots, _SMPLH_PARENTS)

class RawSampling:
    COMPONENT_DIMS = {'smooth_root_vel_xz': 2, 'smooth_root_pos_y': 1, 'local_joints_positions': 52 * 3, 'rotation_data': 52 * 6, 'shapes': 16, 'foot_contacts': 4}

    LATENT_DIM = sum(COMPONENT_DIMS.values())

    def load_mean_std(self, mean_std_path: str) -> None:
        with open(mean_std_path, 'r') as f:
            stats = json.load(f)

        def _register_pair(name: str, key: str, shape_suffix: tuple=()):
            mean = torch.FloatTensor(stats[key]['mean'])
            std = torch.FloatTensor(stats[key]['std'])
            if shape_suffix:
                mean = mean.reshape(*shape_suffix)
                std = std.reshape(*shape_suffix)
            std = std.clamp(min=1e-05)
            self.register_buffer(f'{name}_mean', mean[None, None])
            self.register_buffer(f'{name}_std', std[None, None])
        _register_pair('smooth_root_vel', 'smooth_root_vel')
        _register_pair('smooth_root_pos', 'smooth_root_pos')
        _register_pair('local_joints_positions', 'local_joints_positions', (52, 3))
        _register_pair('global_rot_data', 'global_rot_data', (52, 6))
        _register_pair('local_rot_data', 'local_rot_data', (52, 6))
        _register_pair('rep_shapes', 'shapes')
        _register_pair('rep_foot_contacts', 'foot_contacts')

    def _decode_latent_to_motion(self, latent: Tensor, fps: float=None) -> Dict[str, Tensor]:
        fps = fps or self.fps
        B, T, D = latent.shape
        parts = torch.split(latent, self._component_split_sizes, dim=-1)
        srv_xz_norm = parts[0]
        srp_y_norm = parts[1]
        ljp_flat = parts[2]
        rot_flat = parts[3]
        shapes_norm = parts[4]
        fc_norm = parts[5]
        srv_xz = srv_xz_norm * self.smooth_root_vel_std[..., [0, 2]] + self.smooth_root_vel_mean[..., [0, 2]]
        srp_y = srp_y_norm * self.smooth_root_pos_std[..., 1:2] + self.smooth_root_pos_mean[..., 1:2]
        ljp = ljp_flat.reshape(B, T, 52, 3)
        ljp = ljp * self.local_joints_positions_std + self.local_joints_positions_mean
        rot_data = rot_flat.reshape(B, T, 52, 6)
        device = latent.device
        if self.motion_style == 'basic':
            local_rot_data = rot_data * self.local_rot_data_std + self.local_rot_data_mean
            root_rot6d = local_rot_data[:, :, 0]
            body_rot6d = local_rot_data[:, :, 1:]
        elif self.motion_style == 'global':
            global_rot_data = rot_data * self.global_rot_data_std + self.global_rot_data_mean
            global_rot_mats = rot6d_to_rotation_matrix(global_rot_data.reshape(B * T * 52, 6)).reshape(B, T, 52, 3, 3)
            local_rot_mats = _global_rots_to_local_rots(global_rot_mats, _SMPLH_PARENTS.to(device))
            root_rot6d = rotation_matrix_to_rot6d(local_rot_mats[:, :, 0])
            body_rot6d = rotation_matrix_to_rot6d(local_rot_mats[:, :, 1:])
        elif self.motion_style == 'mixed':
            rot_body = rot_data[:, :, :22]
            rot_hand = rot_data[:, :, 22:]
            rot_body = rot_body * self.global_rot_data_std[:, :, :22] + self.global_rot_data_mean[:, :, :22]
            rot_hand = rot_hand * self.local_rot_data_std[:, :, 22:] + self.local_rot_data_mean[:, :, 22:]
            global_body_mats = rot6d_to_rotation_matrix(rot_body.reshape(B * T * 22, 6)).reshape(B, T, 22, 3, 3)
            local_body_mats = _global_rots_to_local_rots(global_body_mats, _SMPLH_PARENTS[:22].to(device))
            root_rot6d = rotation_matrix_to_rot6d(local_body_mats[:, :, 0])
            body_body_rot6d = rotation_matrix_to_rot6d(local_body_mats[:, :, 1:])
            body_rot6d = torch.cat([body_body_rot6d, rot_hand], dim=2)
        shapes = shapes_norm * self.rep_shapes_std + self.rep_shapes_mean
        shapes = shapes.mean(dim=1, keepdim=True)
        foot_contacts = fc_norm * self.rep_foot_contacts_std + self.rep_foot_contacts_mean
        smooth_root_pos = torch.zeros(B, T, 3, device=device, dtype=latent.dtype)
        if T > 1:
            smooth_root_pos[:, 1:, 0] = torch.cumsum(srv_xz[:, 1:, 0] / fps, dim=1)
            smooth_root_pos[:, 1:, 2] = torch.cumsum(srv_xz[:, 1:, 1] / fps, dim=1)
        smooth_root_pos[..., 1] = srp_y.squeeze(-1)
        pelvis_local = ljp[:, :, 0, :]
        pelvis_world = pelvis_local.clone()
        pelvis_world[..., 0] += smooth_root_pos[..., 0]
        pelvis_world[..., 2] += smooth_root_pos[..., 2]
        rot6d = torch.cat([root_rot6d[:, :, None], body_rot6d], dim=2)
        return {'root_rot6d': root_rot6d, 'body_rot6d': body_rot6d, 'rot6d': rot6d, 'local_joints_positions': ljp, 'foot_contacts': foot_contacts, 'smooth_root_pos': smooth_root_pos, 'shapes': shapes, 'pelvis_world': pelvis_world}

    @torch.no_grad()
    def generate(self, feature: Dict[str, Tensor], seeds: List[int], length: int, cfg_scale: float=1.0) -> Dict[str, Tensor]:
        feat_val = next(iter(feature.values()))
        T = feat_val.shape[1]
        device = feat_val.device
        dtype = feat_val.dtype
        repeat = len(seeds)
        do_classifier_free_guidance = cfg_scale > 1
        feature = {k: v.clone() for k, v in feature.items()}
        if cfg_scale == 1:
            for key in feature:
                feature[key] = feature[key].repeat((repeat,) + (1,) * (feature[key].dim() - 1))
        else:
            for key in feature:
                feature[key] = feature[key].repeat((repeat,) + (1,) * (feature[key].dim() - 1))
                if key == 'feature':
                    feature[key] = torch.cat([torch.zeros_like(feature[key]), feature[key]], dim=0)
                else:
                    feature[key] = torch.cat([feature[key], feature[key]], dim=0)
        vtxt_input = torch.zeros((repeat, 1, self.motion_transformer.vtxt_input_dim), device=device)
        length_tensor = torch.tensor([length], device=device)
        x_mask_temporal = length_to_mask(length_tensor, T)
        x_mask_temporal = x_mask_temporal.repeat((repeat,) + (1,) * (x_mask_temporal.dim() - 1))
        if do_classifier_free_guidance:
            x_mask_temporal = torch.cat([x_mask_temporal] * 2, dim=0)
            vtxt_input = torch.cat([vtxt_input] * 2, dim=0)
        noise_shape = (1, T, self.latent_dim)
        y0_list = []
        for seed in seeds:
            generator = torch.Generator().manual_seed(seed)
            noise = randn_tensor(noise_shape, generator=generator, dtype=dtype).to(device)
            y0_list.append(noise)
        y0 = torch.cat(y0_list, dim=0)

        def fn(t: Tensor, x: Tensor) -> Tensor:
            x_input = torch.cat([x] * 2, dim=0) if do_classifier_free_guidance else x
            x_pred = self.motion_transformer(x=x_input, ctxt_input=feature, vtxt_input=vtxt_input, timesteps=t.expand(x_input.shape[0]), x_mask_temporal=x_mask_temporal, ctxt_mask_temporal=x_mask_temporal)
            if self.pred_type == 'velocity':
                pass
            elif self.pred_type == 'x1':
                t_eps = 1 / self.validation_steps
                x_pred = (x_pred - x_input) / (1.0 - t).clamp_min(t_eps)
            elif self.pred_type == 'x1raw':
                x_pred = x_pred - y0
            if do_classifier_free_guidance:
                x_pred_basic, x_pred_text = x_pred.chunk(2, dim=0)
                x_pred = x_pred_basic + cfg_scale * (x_pred_text - x_pred_basic)
            return x_pred
        t = torch.linspace(0, 1, self.validation_steps + 1, device=device, dtype=dtype)
        trajectory = odeint_custom(fn, y0, t, **self._noise_scheduler_cfg)
        sampled: Tensor = trajectory[-1]
        output = self.decode_motion(sampled, fps=self.fps)
        for key in output:
            if isinstance(output[key], Tensor) and output[key].dim() >= 2:
                output[key] = output[key][:, :length]
        return output
