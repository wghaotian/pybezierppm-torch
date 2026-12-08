"""BezierPPM 3.0 vertex evaluation in Blender world coordinates (millimetres)."""

from pathlib import Path

import numpy as np
import torch
from torch import nn

from .rig import Rig


class BezierPPM(nn.Module):
    """Apply CSV parameters in parameter_names order. Output shape: (..., V, 3)."""

    @classmethod
    def from_npz(cls, path: str | Path, *, dtype=torch.float64):
        """Load a neutral rig archive produced by bezierppm_torch.export."""
        with np.load(path, allow_pickle=False) as data:
            return cls(data, dtype=dtype)

    def __init__(self, data, *, dtype=torch.float64):
        super().__init__()
        if "schema_version" not in data or int(data["schema_version"]) != 1:
            raise ValueError("Expected a version 1 neutral rig archive from bezierppm_torch.export.")
        if dtype not in (torch.float32, torch.float64):
            raise ValueError("Choose torch.float32 or torch.float64.")
        self.parameter_names = tuple(map(str, data["parameter_names"]))
        self.shape_names = tuple(map(str, data["shape_names"]))
        self.bone_names = tuple(map(str, data["bone_names"]))
        self.rig = Rig(data, dtype=dtype)
        for key in ("default_parameters", "basis", "shape_deltas", "shape_min", "shape_max",
                    "world_from_armature"):
            self.register_buffer(key, torch.as_tensor(data[key], dtype=dtype))
        self.register_buffer("triangles", torch.as_tensor(data["triangles"], dtype=torch.long))
        self.register_buffer("shape_indices", torch.tensor([
            self.parameter_names.index(f"Shape-{name}-Weight") for name in self.shape_names
        ]))

        # Mesh vertices can have overlapping groups: normalize only the groups
        # corresponding to deforming bones, just as Blender's armature modifier does.
        weights = torch.as_tensor(data["bone_weights"], dtype=dtype)
        total = weights.sum(dim=1)
        vertex, bone = torch.where((weights > 0) & (total[:, None] > 0.0001))
        self.register_buffer("influence_vertex", vertex)
        self.register_buffer("influence_bone", bone)
        self.register_buffer("influence_weight", weights[vertex, bone] / total[vertex])
        count = torch.as_tensor(data["segment_count"], dtype=torch.long)[bone]
        self.register_buffer("last_joint", torch.where(count > 1, count, 0))
        self.register_buffer("plane", torch.as_tensor(data["segment_y_affine"], dtype=dtype)[bone])

    def _single(self, parameters):
        matrices = self.rig(parameters)
        weights = torch.clamp(parameters[self.shape_indices], self.shape_min, self.shape_max)
        shaped = self.basis + torch.einsum("k,kvc->vc", weights, self.shape_deltas)
        points = shaped[self.influence_vertex]
        # Absolute shape displacement can move a vertex across segment boundaries.
        position = (points * self.plane[:, :3]).sum(-1) + self.plane[:, 3]
        position = torch.minimum(position.clamp_min(0), self.last_joint)
        left = torch.minimum(position.floor().long(), (self.last_joint - 1).clamp_min(0))
        right = torch.minimum(left + 1, self.last_joint)
        blend = (position - left)[:, None, None]
        transform = torch.lerp(matrices[self.influence_bone, left],
                               matrices[self.influence_bone, right], blend)
        moved = (transform[:, :, :3] * points[:, None, :]).sum(-1) + transform[:, :, 3]
        delta = (moved - points) * self.influence_weight[:, None]
        skinned = shaped.index_add(0, self.influence_vertex, delta)
        world = self.world_from_armature
        return skinned @ world[:3, :3].T + world[:3, 3]

    def forward(self, parameters: torch.Tensor) -> torch.Tensor:
        """Evaluate one parameter vector or a batch, preserving input batch dimensions."""
        if parameters.ndim == 0 or parameters.shape[-1] != len(self.parameter_names):
            raise ValueError(f"Expected (..., {len(self.parameter_names)}) parameters.")
        if parameters.dtype != self.basis.dtype or parameters.device != self.basis.device:
            raise ValueError("Use the dtype and device of model.default_parameters for inputs.")
        if parameters.ndim == 1:
            return self._single(parameters)
        if parameters.numel() == 0:
            return parameters[..., :1, None].expand(*parameters.shape[:-1], *self.basis.shape)
        vertices = torch.stack([self._single(p) for p in parameters.flatten(0, -2)])
        return vertices.reshape(*parameters.shape[:-1], *self.basis.shape)
