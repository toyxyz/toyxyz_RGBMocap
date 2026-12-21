"""Inference-only FlowHMR. Training, body assets and metrics stay outside this worker."""
import json
from pathlib import Path

import torch
import yaml

from flowhmr.core.framework.loaders import load_object
from .sampling import RawSampling


class RawFlow(torch.nn.Module, RawSampling):
    def __init__(self, config, statistics):
        super().__init__()
        args = config['train_pipeline_args']
        self.motion_style = args['motion_style']
        # Match FlowHMR's SMPL-H decoder. Root velocity is scaled by the
        # training rate even when each input frame has a different duration.
        self.fps = float(args['fps'])
        self.latent_dim = self.LATENT_DIM
        self.pred_type = args['pred_type']
        self._noise_scheduler_cfg = args['noise_scheduler_cfg']
        self.validation_steps = 20
        self._component_split_sizes = list(self.COMPONENT_DIMS.values())
        self.load_mean_std(statistics)
        network = dict(config['network_module_args'], attention_backend='query_batched',
                       attention_query_chunk_size=256)
        self.motion_transformer = load_object(config['network_module'], network)

    def decode_motion(self, latent, fps=None):
        return self._decode_latent_to_motion(latent, fps=fps)


def build(root, model_dir, device):
    root = Path(root)
    with (model_dir/'config.yml').open(encoding='utf-8') as file:
        config = yaml.safe_load(file)
    pipeline = RawFlow(config, root/'assets/motion_stats.json')
    original = torch.load(model_dir/'flowhmr_latest.ckpt', map_location='cpu', weights_only=True, mmap=True)
    source = original.get('model_state_dict', original.get('state_dict', original))
    expected = pipeline.state_dict()
    extras = set(source) - set(expected)
    for key, value in expected.items():
        if key not in source or value.shape != source[key].shape:
            raise ValueError(f'Missing or invalid FlowHMR checkpoint field {key}')
    if extras:
        raise ValueError("Expected a network-only FlowHMR checkpoint")
    pipeline.load_state_dict({key: source[key] for key in expected}, strict=True, assign=True)
    stats = {key: list(source[key].shape) for key in sorted(extras)}
    return pipeline.eval().to(device), dict(loaded=len(expected), removed=stats)
