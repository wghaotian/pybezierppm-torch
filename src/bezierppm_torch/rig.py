"""Differentiable BezierPPM 3 pose channels and B-Bone deformation matrices."""

import torch
from torch import nn
from torch.nn.functional import normalize


def _affine(linear, translation):
    top = torch.cat((linear, translation[..., None]), dim=-1)
    row = top.new_tensor([0., 0., 0., 1.]).expand(*top.shape[:-2], 1, 4)
    return torch.cat((top, row), dim=-2)


def _rotation(quaternion):
    """Blender pose-channel quaternion in WXYZ order."""
    norm = quaternion.norm(dim=-1, keepdim=True)
    unit = quaternion / torch.where(norm > 0, norm, 1)
    unit = torch.where(norm > 0, unit, unit.new_tensor([0., 1., 0., 0.]))
    w, x, y, z = unit.unbind(-1)
    return torch.stack((
        1 - 2 * (y*y + z*z), 2 * (x*y - w*z), 2 * (x*z + w*y),
        2 * (x*y + w*z), 1 - 2 * (x*x + z*z), 2 * (y*z - w*x),
        2 * (x*z - w*y), 2 * (y*z + w*x), 1 - 2 * (x*x + y*y),
    ), dim=-1).reshape(*w.shape, 3, 3)


def _frame(axis):
    """Shortest rotation from +Y, with Blender's -Y singular convention."""
    x, y, z = normalize(axis, dim=-1).unbind(-1)
    radial = x.square() + z.square()
    denominator = torch.where(1 + y > 0.0061, 1 + y, radial/2 + radial.square()/8)
    denominator = denominator.clamp_min(1e-14)
    xz = -x * z / denominator
    rotation = torch.stack((
        1 - x*x/denominator, x, xz, -x, y, -z, xz, z, 1 - z*z/denominator,
    ), dim=-1)
    singular = (1 + y <= 0.0061) & (radial <= 0.00025**2)
    rotation = torch.where(
        singular[..., None], rotation.new_tensor([-1, 0, 0, 0, -1, 0, 0, 0, 1]), rotation,
    )
    return rotation.reshape(*x.shape, 3, 3)


def _twist(axis, handle):
    relative = torch.linalg.solve(_frame(axis), handle)
    # Column normalization retains shear from a nonuniformly scaled parent.
    r = normalize(relative, dim=-2)
    r = torch.where((torch.linalg.det(r) < 0)[..., None, None], -r, r)
    xx, yy, zz = r.diagonal(dim1=-2, dim2=-1).unbind(-1)
    wx = r[..., 2, 1] - r[..., 1, 2]
    wy = r[..., 0, 2] - r[..., 2, 0]
    wz = r[..., 1, 0] - r[..., 0, 1]
    # Blender's matrix-to-quaternion branches recover a common multiple of
    # (q_w, q_y). Largest-component extraction also works for sheared handles.
    dominant_x = (zz < 0) & (xx > yy)
    dominant_y = (zz < 0) & ~dominant_x
    dominant_z = (zz >= 0) & (xx < -yy)
    w = torch.where(
        dominant_x, wx, torch.where(dominant_y, wy, torch.where(dominant_z, wz, 1 + xx + yy + zz)),
    )
    y = torch.where(
        dominant_x, r[..., 1, 0] + r[..., 0, 1],
        torch.where(dominant_y, 1 - xx + yy - zz, torch.where(dominant_z, r[..., 1, 2] + r[..., 2, 1], wy)),
    )
    y = torch.where(w < 0, -y, y)
    w = w.abs()
    return 2 * torch.atan2(y, torch.where((w == 0) & (y == 0), 1, w))


def _curve(controls, t):
    """Evaluate the cubic Bezier and its tangent by de Casteljau subdivision."""
    a, b, c = torch.lerp(controls[:, :-1, None], controls[:, 1:, None], t[:, None, :, None]).unbind(1)
    t = t[..., None]
    ab, bc = torch.lerp(a, b, t), torch.lerp(b, c, t)
    return torch.lerp(ab, bc, t), bc - ab


class Rig(nn.Module):
    """Map one full parameter vector to skinning joints in armature space.

    Inputs must keep the rig nonsingular: parent and regional scales cannot
    vanish, and each Stretch To must have a nonzero offset from its target.
    Roll and spline geometry follow Blender's piecewise branches. Derivatives
    at branch boundaries can depend on the direction of approach.
    """

    def __init__(self, arrays, *, dtype=torch.float64):
        super().__init__()
        names = list(arrays["parameter_names"])
        regions = list(arrays["rig_names"])
        bones = list(arrays["bone_names"])
        channel_suffixes = [f"Location {a}" for a in "XYZ"] + [f"Rotation {a}" for a in "WXYZ"]
        for key, prefix in (("start_channels", "Start bone"), ("end_channels", "End bone")):
            indices = [[names.index(f"{prefix}-{region}-{suffix}") for suffix in channel_suffixes]
                       for region in regions]
            self.register_buffer(key, torch.tensor(indices, dtype=torch.long))
        parent_suffixes = channel_suffixes + [f"Scale {a}" for a in "XYZ"]
        self.register_buffer("parent_channels", torch.tensor([
            names.index(f"Bendy bone-Parent-{suffix}") for suffix in parent_suffixes
        ], dtype=torch.long))
        self.register_buffer("bendy_channels", torch.tensor([
            names.index(f"Bendy bone-{region}-Scale All") for region in regions
        ], dtype=torch.long))
        for key in ("world_from_armature", "rig_parent_rest", "rig_parent_rest_inverse",
                    "rig_start_rest", "rig_end_rest", "rig_bendy_rest",
                    "rig_rest_joint_inverse", "rig_stretch_rest_length",
                    "rig_bone_length", "rig_end_length"):
            self.register_buffer(key, torch.as_tensor(arrays[key], dtype=dtype))
        self.register_buffer("preserve_volume", torch.as_tensor(
            arrays["rig_stretch_preserve_volume"], dtype=torch.bool,
        ))
        self.register_buffer("armature_from_world", torch.linalg.inv(self.world_from_armature))
        output_names = [f"{region}-Bendy" for region in regions] + ["Parent-Bendy"]
        self.register_buffer("bone_order", torch.tensor([output_names.index(name) for name in bones]))
        counts = torch.tensor([arrays["segment_count"][bones.index(name)] for name in output_names[:-1]])
        joint_index = torch.arange(self.rig_rest_joint_inverse.shape[1])
        fraction = (joint_index[None, :] / counts[:, None].to(dtype)).clamp_max(1)
        self.register_buffer("fractions", fraction)
        self.register_buffer("sample_grid", torch.linspace(0, 1, 33, dtype=dtype).expand(len(regions), -1))

    def _stretch_to(self, pre, target):
        world = self.world_from_armature
        pre_world = world @ pre
        origin = pre_world[..., :3, 3]
        offset = (world @ target)[..., :3, 3] - origin
        y = normalize(offset, dim=-1)
        z = normalize(torch.linalg.cross(pre_world[..., :3, 0], y), dim=-1)
        x = normalize(torch.linalg.cross(y, z), dim=-1)
        axes = torch.stack((x, y, z), dim=-1)
        size = pre_world[..., :3, :3].norm(dim=-2)
        stretch = offset.norm(dim=-1) / (size[..., 1] * self.rig_stretch_rest_length)
        lateral = torch.where(self.preserve_volume, stretch.rsqrt(), 1)
        scale = torch.stack((lateral, stretch, lateral), dim=-1)
        return self.armature_from_world @ _affine(axes * (size * scale)[..., None, :], origin)

    def _spline(self, bendy, start, end):
        """B-Bone joints at equal arc-length fractions, with interpolated roll."""
        linear, origin = bendy[:, :3, :3], bendy[:, :3, 3]
        scale = linear.norm(dim=-2)
        nonuniform = (scale.diff(dim=-1).abs() > 1e-6).any(dim=-1)
        scale = torch.where(nonuniform[:, None], scale, 1)
        oriented = _affine(linear / scale[:, None, :], origin)
        start = torch.linalg.solve(oriented, start)
        end = torch.linalg.solve(oriented, end)

        y_axis = bendy.new_tensor([0., 1., 0.])
        tip = (self.rig_bone_length * scale[:, 1])[:, None] * y_axis
        start_handle = -start[:, :3, 3]
        end_handle = end[:, :3, 3] + self.rig_end_length[:, None] * end[:, :3, 1] - tip
        epsilon = self.rig_bone_length[:, None] * 1e-5
        start_handle = torch.where(start_handle.norm(dim=-1, keepdim=True) < epsilon, y_axis, start_handle)
        end_handle = torch.where(end_handle.norm(dim=-1, keepdim=True) < epsilon, y_axis, end_handle)
        h1 = normalize(start_handle, dim=-1)
        h2 = normalize(end_handle, dim=-1)
        roll1 = _twist(h1, start[:, :3, :3])
        roll2 = _twist(h2, end[:, :3, :3])

        dot = (h1 * h2).sum(dim=-1).clamp(-1, 1)
        factor = 1 / (1.5 * (1 + ((1 + dot) / 2).clamp_min(1e-14).sqrt()))
        factor = torch.where(dot > 1 - 1e-5, 1/3, torch.where(dot < -1 + 1e-5, 2/3, factor))
        length = (tip[:, 1] * factor)[:, None]
        controls = torch.stack((torch.zeros_like(tip), length * h1, tip - length * h2, tip), dim=1)

        samples, _ = _curve(controls, self.sample_grid)
        steps = samples.diff(dim=1).norm(dim=-1)
        distances = torch.cat((steps.new_zeros((steps.shape[0], 1)), steps.cumsum(dim=-1)), dim=-1)
        desired = self.fractions * distances[:, -1:]
        divisions = self.sample_grid.shape[-1] - 1
        right = torch.searchsorted(distances, desired.contiguous(), right=True).clamp(1, divisions)
        left = right - 1
        before, after = distances.gather(1, left), distances.gather(1, right)
        t = (left + (desired - before) / (after - before).clamp_min(1e-14)) / divisions
        points, tangents = _curve(controls, t)

        # The spline blends first and second derivatives for short end handles.
        d1 = controls.diff(dim=1)
        d2 = d1.diff(dim=1)
        ends = torch.stack((d1[:, 0], d1[:, -1]), dim=1)
        accel = torch.stack((d2[:, 0], -d2[:, -1]), dim=1)
        ratio = ends.norm(dim=-1) / accel.norm(dim=-1).clamp_min(1e-14)
        ends = ends + (0.1 - ratio).clamp_min(0)[..., None] * accel
        tangents = torch.where((self.fractions == 0)[..., None], ends[:, :1], tangents)
        tangents = torch.where((self.fractions == 1)[..., None], ends[:, 1:], tangents)
        roll = torch.lerp(roll1[:, None], roll2[:, None], self.fractions)
        cos, sin = roll.cos(), roll.sin()
        zero, one = torch.zeros_like(cos), torch.ones_like(cos)
        spin = torch.stack((cos, zero, sin, zero, one, zero, -sin, zero, cos), dim=-1)
        rotation = _frame(tangents) @ spin.reshape(*roll.shape, 3, 3)
        # Convert the spline frames from scale-normalized coordinates back
        # to the local space of the scaled pose bone.
        return _affine(
            rotation * scale[:, None, None, :] / scale[:, None, :, None],
            points / scale[:, None, :],
        )

    def forward(self, parameters):
        parent = parameters[self.parent_channels]
        start = parameters[self.start_channels]
        end = parameters[self.end_channels]
        region_scale = parameters[self.bendy_channels]
        # CSV locations are in meters. Blender's channel values are in mm.
        parent_pose = self.rig_parent_rest @ _affine(_rotation(parent[3:7]) * parent[7:], parent[:3] * 1000)
        start_pose = parent_pose @ self.rig_start_rest @ _affine(_rotation(start[:, 3:]), start[:, :3] * 1000)
        end_pose = parent_pose @ self.rig_end_rest @ _affine(_rotation(end[:, 3:]), end[:, :3] * 1000)
        pre = start_pose @ self.rig_bendy_rest
        pre = _affine(pre[:, :3, :3] * region_scale[:, None, None], pre[:, :3, 3])
        bendy_pose = self._stretch_to(pre, end_pose)
        joints = self._spline(bendy_pose, start_pose, end_pose)
        deformation = bendy_pose[:, None] @ joints @ self.rig_rest_joint_inverse
        parent_deform = (parent_pose @ self.rig_parent_rest_inverse).expand(1, joints.shape[1], 4, 4)
        return torch.cat((deformation, parent_deform), dim=0)[self.bone_order, :, :3]
