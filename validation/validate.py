"""Cross-check the full PyTorch PPM using the unmodified upstream Blender API."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import statistics
import time

import bezierppm
import bpy
import numpy as np
import torch

from bezierppm_torch import BezierPPM, read_parameters


MESH_LIMIT_MM = 0.001
SEED = 42


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def median_ms(action, repeats):
    action(0)
    durations = []
    for i in range(repeats):
        start = time.perf_counter()
        action(i + 1)
        durations.append(1000 * (time.perf_counter() - start))
    return statistics.median(durations)


def field_coordinates(name):
    if name.startswith("Shape-"):
        return ("shape", name.removeprefix("Shape-").removesuffix("-Weight"), None)
    label, region, field = name.split("-")
    kind, axis = field.split()
    return (kind, region + "-" + label.split()[0], axis)


def bone_fields(parameter_names):
    indices = {"W": 0, "X": 1, "Y": 2, "Z": 3}
    for name in parameter_names:
        kind, bone, axis = field_coordinates(name)
        if kind == "shape" or axis == "All":
            yield kind, bone, None
        else:
            yield kind, bone, indices[axis] - (kind != "Rotation")


class ResidentBlender:
    """Apply CSV fields to an already loaded upstream scene for finite differences."""

    def __init__(self, names):
        arm = bpy.data.objects["Armature"]
        blocks = bpy.data.shape_keys["Key"].key_blocks
        self.fields = [
            (kind, blocks[bone] if kind == "shape" else arm.pose.bones[bone], axis)
            for kind, bone, axis in bone_fields(names)
        ]
        self.obj = bpy.data.objects["Mesh"]

    def __call__(self, values):
        for (kind, target, axis), value in zip(self.fields, values, strict=True):
            if kind == "shape":
                target.value = float(value)
            elif kind == "Location":
                target.location[axis] = 1000 * value
            elif kind == "Rotation":
                target.rotation_quaternion[axis] = value
            elif axis is None:
                target.scale = (value, value, value)
            else:
                target.scale[axis] = value
        graph = bpy.context.evaluated_depsgraph_get()
        graph.update()
        evaluated = self.obj.evaluated_get(graph)
        mesh = evaluated.to_mesh()
        try:
            mesh.transform(self.obj.matrix_world)
            points = np.empty(3 * len(mesh.vertices), np.float32)
            mesh.vertices.foreach_get("co", points)
            return points.reshape(-1, 3).astype(np.float64)
        finally:
            evaluated.to_mesh_clear()


def evaluated_reference(bone_names, counts):
    graph = bpy.context.evaluated_depsgraph_get()
    obj = bpy.data.objects["Mesh"].evaluated_get(graph)
    mesh = obj.to_mesh()
    try:
        mesh.calc_loop_triangles()
        faces = np.array([face.vertices[:] for face in mesh.loop_triangles], dtype=np.int64)
    finally:
        obj.to_mesh_clear()
    arm = bpy.data.objects["Armature"].evaluated_get(graph)
    matrices = []
    for name, count in zip(bone_names, counts, strict=True):
        pose = arm.pose.bones[name]
        inv_bone = pose.bone.matrix_local.inverted()
        if count == 1:
            rigid = np.asarray(pose.matrix @ inv_bone)
            matrices.append(np.stack([rigid, rigid]))
        else:
            matrices.append(np.stack([
                np.asarray(pose.matrix @ pose.bbone_segment_matrix(i) @
                           pose.bbone_segment_matrix(i, rest=True).inverted() @ inv_bone)
                for i in range(count + 1)
            ]))
    return faces, matrices


def mixed_vectors(names, reference, size, rng):
    blocks = bpy.data.shape_keys["Key"].key_blocks
    cases = np.tile(reference, (size, 1))
    steps = np.empty(len(names))
    for i, name in enumerate(names):
        kind, bone, axis = field_coordinates(name)
        if kind == "shape":
            key = blocks[bone]
            span = key.slider_max - key.slider_min
            cases[:, i] = key.slider_min + span * rng.uniform(0.25, 0.75, size)
            steps[i] = span * 0.005
        elif kind == "Location":
            cases[:, i] += rng.uniform(-0.00015, 0.00015, size)
            steps[i] = 0.000002
        elif kind == "Rotation":
            cases[:, i] += rng.uniform(-0.065, 0.065, size)
            steps[i] = 0.003
        else:
            cases[:, i] *= rng.uniform(0.85, 1.15, size)
            steps[i] = 0.002
    return cases, steps


def errors(a, b):
    delta = np.linalg.norm(a - b, axis=-1)
    return {"rms_mm": float(np.sqrt(np.mean(delta**2))), "max_mm": float(np.max(delta))}


def tensor(values):
    return torch.as_tensor(values, dtype=torch.float64)


def explicit_oracle(names, values):
    return bezierppm.BezierPPM(from_dict=dict(zip(names, values, strict=True)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("asset", type=Path)
    parser.add_argument("result", type=Path)
    parser.add_argument("prediction", metavar="LABEL=CSV", nargs="+")
    args = parser.parse_args()
    torch.set_num_threads(1)
    rng = np.random.default_rng(SEED)
    model = BezierPPM.from_npz(args.asset).double().eval()
    names = tuple(model.parameter_names)
    default = model.default_parameters.detach().numpy()
    with np.load(args.asset, allow_pickle=False) as data:
        bone_names = data["bone_names"].tolist()
        counts = data["segment_count"].tolist()
    official = bezierppm.BezierPPM()
    official_points = official.get_point_cloud()
    official_defaults = official.get_parameter_dict()
    expected_names = set(official_defaults)
    if set(names) != expected_names or len(names) != 162:
        raise ValueError(f"CSV fields disagree with upstream: {set(names) ^ expected_names}")
    np.testing.assert_array_equal(default, [official_defaults[name] for name in names])
    mixed, steps = mixed_vectors(names, default, 6, rng)
    predictions = dict(item.split("=", 1) for item in args.prediction)
    if len(predictions) != len(args.prediction):
        raise ValueError("Duplicate prediction labels")
    cases = {"default": (default, official, None)}
    for label, path_str in predictions.items():
        path = Path(path_str)
        with path.open(newline="") as stream:
            csv_fields = [key for key, _ in csv.reader(stream) if not key.startswith("General-")]
        values = np.asarray(read_parameters(path, names))
        for i, name in enumerate(names):
            if name.startswith("Bendy bone-Parent-") and name not in csv_fields:
                if values[i] != official_defaults[name]:
                    raise ValueError(f"{label}: omitted {name} did not receive the default")
        cases[label] = (values, bezierppm.BezierPPM(from_csv_file=str(path)),
                        {"path": path_str, "sha256": digest(path), "fields": len(csv_fields)})
    for i, values in enumerate(mixed):
        oracle = explicit_oracle(names, values)
        cases[f"mixed_{i}"] = (values, oracle, None)

    for label, multiplier in [("quaternion_sign", -1.0), ("quaternion_magnitude", 1.15)]:
        values = mixed[0].copy()
        values[["-Rotation " in name for name in names]] *= multiplier
        cases[label] = (values, explicit_oracle(names, values), None)

    shape_indices = np.asarray([i for i, name in enumerate(names) if name.startswith("Shape-")])
    blocks = bpy.data.shape_keys["Key"].key_blocks
    shape_bounds = {
        label: np.asarray([getattr(blocks[field_coordinates(names[i])[1]], prop)
                           for i in shape_indices])
        for label, prop in [("low", "slider_min"), ("high", "slider_max")]
    }
    for label, sign in [("low", -1.0), ("high", 1.0)]:
        for mode, margin in [("boundary", 0.0), ("outside", 0.125)]:
            values = mixed[0].copy()
            values[shape_indices] = shape_bounds[label] + sign * margin
            cases[f"slider_{mode}_{label}"] = (values, explicit_oracle(names, values), None)

    rotations = [
        [names.index(name.removesuffix("W") + axis) for axis in "WXYZ"]
        for name in names if name.endswith("-Rotation W")
    ]
    scale_channels = np.asarray(["-Scale " in name for name in names])
    for i, values in enumerate(mixed[:3].copy()):
        for indices in rotations:
            axis = rng.normal(size=3)
            axis /= np.linalg.norm(axis)
            angle = np.deg2rad(rng.uniform(20, 45))
            values[indices] = np.r_[np.cos(angle / 2), axis * np.sin(angle / 2)]
        values[scale_channels] = rng.uniform(0.75, 1.25, scale_channels.sum())
        cases[f"large_rotation_{i}"] = (values, explicit_oracle(names, values), None)

    forwards = {}
    anchor_target = tensor(official_points)
    mixed_origin = model(tensor(mixed[0])).detach().numpy()
    official_mixed_origin = None
    for label, (values, oracle, source) in cases.items():
        reference = official_points if label == "default" else oracle.get_point_cloud()
        parameters = tensor(values).requires_grad_()
        vertices = model(parameters)
        gradient, = torch.autograd.grad((vertices - anchor_target).square().mean(), parameters)
        points = vertices.detach().numpy()
        if label == "mixed_0":
            official_mixed_origin = reference
        resident_error = errors(ResidentBlender(names)(values), reference)
        faces, ref_matrices = evaluated_reference(bone_names, counts)
        matrices = model.rig(tensor(values)).detach().numpy()
        # Segment translations are mm in the armature coordinate system.
        diff = np.concatenate([
            matrices[i, :count + 1, :3, :] - expected[:, :3, :]
            for i, (count, expected) in enumerate(zip(counts, ref_matrices, strict=True))
        ])
        forwards[label] = {
            "source": source, "mesh": errors(points, reference), "resident": resident_error,
            "finite_backward": bool(torch.isfinite(gradient).all()),
            "triangles_exact": bool(np.array_equal(model.triangles.cpu().numpy(), faces)),
            "vertex_count": len(reference), "triangle_count": len(faces),
            "segment_linear_abs_max": float(np.abs(diff[:, :3, :3]).max()),
            "segment_translation_max_mm": float(np.linalg.norm(diff[:, :3, 3], axis=1).max()),
        }
        if label.startswith("slider_outside_"):
            forwards[label]["outside_shape_gradients_absolute_max"] = float(
                gradient[shape_indices].abs().max()
            )
        if label.startswith("quaternion_"):
            forwards[label]["torch_invariance"] = errors(points, mixed_origin)
            forwards[label]["blender_invariance"] = errors(reference, official_mixed_origin)
        print(label, forwards[label], flush=True)

    # Central differences along every CSV axis, tested at an entirely interior pose.
    # The linear probe is the derivative of squared corresponding-vertex loss at center.
    resident = ResidentBlender(names)
    target = resident(mixed[0])
    center = mixed[-1]
    reference = resident(center)
    p = tensor(center).requires_grad_()
    vertex = model(p)
    residual = tensor(reference - target)
    probe = (2 * residual * vertex).sum(dim=-1).mean()
    gradient, = torch.autograd.grad(probe, p)
    by_field = {}
    failures = []
    strict_projection_failures = []
    probe_rms = float(np.sqrt(np.mean(np.sum((2 * (reference - target))**2, axis=-1))))
    for i, name in enumerate(names):
        direction = torch.zeros_like(p)
        direction[i] = 1
        _, tangent = torch.func.jvp(model, (p.detach(),), (direction,))
        tangent = tangent.detach().numpy()
        projection = float((2 * (reference - target) * tangent).sum(axis=-1).mean())
        record = {"torch": float(gradient[i]), "jvp_projection": projection, "central": [],
                  "derivative_rms": [], "relative_jvp_rms_error": [], "projection_error": []}
        factor = 0.001 if "-Location " in name else 1.0
        for shrink in [1.0, 0.5]:
            h = shrink * steps[i]
            offset = np.zeros_like(center)
            offset[i] = h
            diff = (resident(center + offset) - resident(center - offset)) / (2 * h)
            derivative_rms = float(np.sqrt(np.mean(np.sum(diff**2, axis=-1))))
            delta_rms = float(np.sqrt(np.mean(np.sum((tangent - diff)**2, axis=-1))))
            numeric_projection = float((2 * (reference - target) * diff).sum(axis=-1).mean())
            record["central"].append(numeric_projection)
            record["derivative_rms"].append(derivative_rms)
            record["relative_jvp_rms_error"].append(delta_rms / max(derivative_rms, 1e-12))
            record["projection_error"].append(abs(numeric_projection - record["torch"]) * factor)
            # Scaling by the Cauchy-Schwarz bound accommodates near-cancellation in
            # the signed loss derivative while keeping the full mesh derivative test.
            bound = probe_rms * derivative_rms * factor
            if (delta_rms * factor > 0.002 + 0.025 * derivative_rms * factor
                    or record["projection_error"][-1] > 0.002 + 0.012 * bound
                    or abs(projection - record["torch"]) * factor > 1e-9):
                failures.append(name)
        if any(error > 0.002 + 0.012 * abs(numeric * factor)
               for error, numeric in zip(record["projection_error"], record["central"], strict=True)):
            strict_projection_failures.append(name)
        record["step"] = steps[i]
        by_field[name] = record
    failures = sorted(set(failures))

    # Keep the fixed-step results above and check whether larger Blender steps
    # reduce the uncertainty of the least well-resolved directions.
    largest_relative_error = max(
        names, key=lambda name: max(by_field[name]["relative_jvp_rms_error"])
    )
    wider_steps = {}
    for name in dict.fromkeys([*strict_projection_failures, largest_relative_error]):
        i = names.index(name)
        direction = torch.zeros_like(p)
        direction[i] = 1
        _, tangent = torch.func.jvp(model, (p.detach(),), (direction,))
        tangent = tangent.detach().numpy()
        factor = 0.001 if "-Location " in name else 1.0
        wider_steps[name] = []
        for multiplier in [2, 4, 8]:
            h = multiplier * steps[i]
            offset = np.zeros_like(center)
            offset[i] = h
            diff = (resident(center + offset) - resident(center - offset)) / (2 * h)
            projection = float((2 * (reference - target) * diff).sum(axis=-1).mean())
            derivative_rms = float(np.sqrt(np.mean(np.sum(diff**2, axis=-1))))
            delta_rms = float(np.sqrt(np.mean(np.sum((tangent - diff)**2, axis=-1))))
            wider_steps[name].append({
                "step": h, "central": projection,
                "projection_error": abs(projection - by_field[name]["torch"]) * factor,
                "relative_jvp_rms_error": delta_rms / max(derivative_rms, 1e-12),
            })

    inputs = [tensor(mixed[0]), tensor(mixed[1])]
    train_inputs = [item.clone().requires_grad_() for item in inputs]

    def forward(i):
        with torch.no_grad():
            return model(inputs[i % 2])

    def forward_backward(i):
        item = train_inputs[i % 2]
        return torch.autograd.grad((model(item) - tensor(target)).square().mean(), item)

    timings = {
        "official_blender_forward": median_ms(
            lambda i: cases[f"mixed_{i % 2}"][1].get_point_cloud(), 7
        ),
        "torch_forward": median_ms(forward, 30),
        "torch_forward_backward": median_ms(forward_backward, 30),
    }
    resident = ResidentBlender(names)
    timings["resident_blender_forward"] = median_ms(lambda i: resident(mixed[i % 2]), 30)

    resource = Path(bezierppm.__file__).parent / "resources"
    report = {
        "source_revision": "d1ef6457787dc876c0d85be9a43d3cbbb15c35c8",
        "source_license": "EUPL-1.2",
        "seed": SEED, "device": "cpu", "torch_threads": torch.get_num_threads(),
        "torch": torch.__version__, "blender": bpy.app.version_string, "numpy": np.__version__,
        "asset_sha256": digest(args.asset), "blend_sha256": digest(resource / "PPM.blend"),
        "default_csv_sha256": digest(resource / "PPM.csv"),
        "forward": forwards, "mixed_csv_values": [dict(zip(names, x.tolist())) for x in mixed],
        "gradient": {"fields": by_field, "failed_fields": failures,
                     "relative_to_signed_projection_diagnostic_failures": strict_projection_failures,
                     "wider_step_diagnostic": wider_steps,
                     "maximum_abs_error_after_location_unit_conversion": max(
                         max(record["projection_error"]) for record in by_field.values())},
        "median_ms": timings,
    }
    args.result.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("Failed gradient fields:", failures, "median ms:", timings, flush=True)
    if failures or any(
        item["mesh"]["max_mm"] >= MESH_LIMIT_MM
        or item["resident"]["max_mm"] >= MESH_LIMIT_MM
        or item["segment_linear_abs_max"] >= 0.0001
        or item["segment_translation_max_mm"] >= MESH_LIMIT_MM
        or item.get("outside_shape_gradients_absolute_max", 0) != 0
        or not item["finite_backward"]
        or not item["triangles_exact"]
        or item.get("torch_invariance", {}).get("max_mm", 0) >= MESH_LIMIT_MM
        or item.get("blender_invariance", {}).get("max_mm", 0) >= MESH_LIMIT_MM
        for item in forwards.values()
    ):
        raise RuntimeError("Blender cross-check exceeded tolerance")


if __name__ == "__main__":
    main()
