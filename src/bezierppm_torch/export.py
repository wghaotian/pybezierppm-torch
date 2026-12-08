"""Export the neutral upstream BézierPPM rig. Requires bpy and PyBezierPPM."""

import argparse
import hashlib
from pathlib import Path

import numpy as np

from .parameters import _read_controls

SCHEMA_VERSION = 1
UPSTREAM_COMMIT = "d1ef6457787dc876c0d85be9a43d3cbbb15c35c8"


def _coordinates(key):
    values = np.empty(3 * len(key.data), dtype=np.float32)
    key.data.foreach_get("co", values)
    return values.reshape(-1, 3).astype(np.float64)


def _rest_relative(pose):
    if pose.parent is None:
        return np.asarray(pose.bone.matrix_local, dtype=np.float64)
    return np.asarray(pose.parent.bone.matrix_local.inverted() @ pose.bone.matrix_local,
                      dtype=np.float64)


def _check_rig(arm, root, starts, ends, bendies):
    if root.parent or root.constraints or set(arm.pose.bones.keys()) != {
        bone.name for bone in (root, *starts, *ends, *bendies)
    }:
        raise ValueError("Unsupported armature bone set or constraints")
    for bone in (root, *starts, *ends, *bendies):
        if (bone.rotation_mode != "QUATERNION" or bone.bone.inherit_scale != "FULL"
                or bone.bone.use_connect or not bone.bone.use_local_location
                or bone.bone.bbone_mapping_mode != "STRAIGHT"
                or not bone.bone.use_deform):
            raise ValueError(f"Unsupported transform settings on {bone.name}")
        if (tuple(bone.location) != (0, 0, 0) or tuple(bone.scale) != (1, 1, 1)
                or tuple(bone.rotation_quaternion) != (1, 0, 0, 0)):
            raise ValueError(f"Expected a neutral pose on {bone.name}")
    expected_segments = (8, 20, 8, 8, 8, 8, 8, 8, 12)
    if (root.bone.bbone_segments != 1
            or tuple(p.bone.bbone_segments for p in bendies) != expected_segments):
        raise ValueError("Unsupported B-Bone segment counts")
    for start, end, bendy in zip(starts, ends, bendies):
        if (start.parent != root or end.parent != root or bendy.parent != start
                or start.constraints or end.constraints or len(bendy.constraints) != 1):
            raise ValueError(f"Unsupported bone hierarchy near {bendy.name}")
        constraint = bendy.constraints[0]
        if (constraint.type != "STRETCH_TO" or constraint.target != arm
                or constraint.subtarget != end.name or constraint.keep_axis != "PLANE_X"
                or constraint.volume not in {"VOLUME_XZX", "NO_VOLUME"} or constraint.influence != 1
                or constraint.owner_space != "WORLD" or constraint.target_space != "WORLD"
                or constraint.head_tail != 0 or constraint.use_bbone_shape or constraint.mute
                or constraint.use_bulge_min or constraint.use_bulge_max
                or (constraint.volume == "VOLUME_XZX" and constraint.bulge != 1)):
            raise ValueError(f"Unsupported Stretch To configuration on {bendy.name}")
        bone = bendy.bone
        if (bone.bbone_handle_type_start != "ABSOLUTE" or bone.bbone_handle_type_end != "ABSOLUTE"
                or bendy.bbone_custom_handle_start != start or bendy.bbone_custom_handle_end != end
                or bone.bbone_handle_use_ease_start or bone.bbone_handle_use_ease_end
                or any(bone.bbone_handle_use_scale_start) or any(bone.bbone_handle_use_scale_end)
                or bone.use_endroll_as_inroll):
            raise ValueError(f"Unsupported B-Bone handle configuration on {bendy.name}")
        _check_spline_defaults(bone, ease=1)
        _check_spline_defaults(bendy, ease=0)


def _check_spline_defaults(bone, ease):
    zero_fields = ("curveinx", "curveinz", "curveoutx", "curveoutz", "rollin", "rollout")
    if (any(getattr(bone, f"bbone_{field}") for field in zero_fields)
            or bone.bbone_easein != ease or bone.bbone_easeout != ease
            or tuple(bone.bbone_scalein) != (1, 1, 1)
            or tuple(bone.bbone_scaleout) != (1, 1, 1)):
        raise ValueError(f"Unsupported B-Bone spline defaults on {bone.name}")


def _rig_arrays(root, starts, ends, bendies, evaluated):
    max_segments = max(b.bone.bbone_segments for b in bendies)
    joints = np.tile(np.eye(4), (len(bendies), max_segments + 1, 1, 1))
    for i, bendy in enumerate(bendies):
        pose = evaluated.pose.bones[bendy.name]
        rest_inverse = pose.bone.matrix_local.inverted()
        for k in range(pose.bone.bbone_segments + 1):
            joints[i, k] = pose.bbone_segment_matrix(k, rest=True).inverted() @ rest_inverse
    return {
        "rig_parent_rest": _rest_relative(root),
        "rig_parent_rest_inverse": np.asarray(root.bone.matrix_local.inverted(), dtype=np.float64),
        "rig_start_rest": np.stack([_rest_relative(p) for p in starts]),
        "rig_end_rest": np.stack([_rest_relative(p) for p in ends]),
        "rig_bendy_rest": np.stack([_rest_relative(p) for p in bendies]),
        "rig_start_rest_inverse": np.stack([np.asarray(p.bone.matrix_local.inverted(), dtype=np.float64) for p in starts]),
        "rig_end_rest_inverse": np.stack([np.asarray(p.bone.matrix_local.inverted(), dtype=np.float64) for p in ends]),
        "rig_rest_joint_inverse": joints,
        "rig_stretch_rest_length": np.asarray([p.constraints[0].rest_length for p in bendies]),
        "rig_stretch_preserve_volume": np.asarray([p.constraints[0].volume == "VOLUME_XZX" for p in bendies]),
        "rig_bone_length": np.asarray([p.bone.length for p in bendies]),
        "rig_end_length": np.asarray([p.bone.length for p in ends]),
    }


def export_arrays():
    """Return neutral geometry, control defaults, and armature rest data."""
    import bpy
    import bezierppm

    resources = Path(bezierppm.__file__).resolve().parent / "resources"
    blend = resources / "PPM.blend"
    csv_path = resources / "PPM.csv"
    controls = _read_controls(csv_path)
    if len(controls) != 162:
        raise ValueError(f"Expected the 162 upstream controls, found {len(controls)}")
    rig_names = [name.removeprefix("Bendy bone-").removesuffix("-Scale All")
                 for name in controls if name.endswith("-Scale All")]
    bpy.ops.wm.open_mainfile(filepath=str(blend), use_scripts=False)
    if bpy.context.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")
    mesh = bpy.data.objects["Mesh"]
    if len(mesh.modifiers) != 1 or mesh.modifiers[0].type != "ARMATURE":
        raise ValueError("Expected the upstream mesh with one armature modifier")
    modifier = mesh.modifiers[0]
    if (not modifier.use_vertex_groups or modifier.use_bone_envelopes
            or modifier.use_deform_preserve_volume or modifier.vertex_group):
        raise ValueError("Unsupported armature deformation settings")
    arm = modifier.object
    evaluated = arm.evaluated_get(bpy.context.evaluated_depsgraph_get())
    root = arm.pose.bones["Parent-Bendy"]
    starts = [arm.pose.bones[f"{name}-Start"] for name in rig_names]
    ends = [arm.pose.bones[f"{name}-End"] for name in rig_names]
    bendies = [arm.pose.bones[f"{name}-Bendy"] for name in rig_names]
    _check_rig(arm, root, starts, ends, bendies)

    # Column-vector transforms, with each vertex stored as a row. Blender world
    # coordinates are millimetres. Head registration and mirroring are external.
    arm_from_mesh = np.asarray(arm.matrix_world.inverted() @ mesh.matrix_world, dtype=np.float64)
    keys = mesh.data.shape_keys
    reference = keys.reference_key
    shape_keys = [key for key in keys.key_blocks if key != reference]
    if not keys.use_relative or any(key.relative_key != reference or key.vertex_group or key.mute
                                    for key in shape_keys):
        raise ValueError("Expected unmasked, unmuted shape keys relative to Basis")
    if {f"Shape-{key.name}-Weight" for key in shape_keys} != {name for name in controls if name.startswith("Shape-")}:
        raise ValueError("Shape keys and CSV controls do not match")
    basis = _coordinates(reference)
    deltas = np.stack([_coordinates(key) - basis for key in shape_keys])
    bones = [root, *bendies, *starts, *ends]
    group_indices = {mesh.vertex_groups[bone.name].index: i for i, bone in enumerate(bones)}
    weights = np.zeros((len(basis), len(bones)))
    for vertex in mesh.data.vertices:
        for group in vertex.groups:
            if group.group in group_indices:
                weights[vertex.index, group_indices[group.group]] = group.weight
    weighted = (weights > 0).any(axis=0)
    bones = [bone for bone, keep in zip(bones, weighted) if keep]
    if bones != [root, *bendies]:
        raise ValueError("Expected weights on Parent and regional Bendy bones only")
    counts = np.asarray([bone.bone.bbone_segments for bone in bones], dtype=np.int64)
    segment_y = np.zeros((len(bones), 4))
    for i, (bone, count) in enumerate(zip(bones, counts)):
        if count > 1:
            segment_y[i] = np.asarray(bone.bone.matrix_local.inverted())[1] * (count / bone.bone.length)
    mesh.data.calc_loop_triangles()
    return dict(
        schema_version=SCHEMA_VERSION,
        parameter_names=np.asarray(list(controls)),
        default_parameters=np.asarray(list(controls.values())),
        basis=basis @ arm_from_mesh[:3, :3].T + arm_from_mesh[:3, 3],
        shape_deltas=deltas @ arm_from_mesh[:3, :3].T,
        shape_names=np.asarray([key.name for key in shape_keys]),
        shape_min=np.asarray([key.slider_min for key in shape_keys]),
        shape_max=np.asarray([key.slider_max for key in shape_keys]),
        bone_names=np.asarray([bone.name for bone in bones]),
        bone_weights=weights[:, weighted],
        segment_count=counts,
        segment_y_affine=segment_y,
        world_from_armature=np.asarray(arm.matrix_world, dtype=np.float64),
        triangles=np.asarray([face.vertices[:] for face in mesh.data.loop_triangles], dtype=np.int64),
        rig_names=np.asarray(rig_names),
        **_rig_arrays(root, starts, ends, bendies, evaluated),
        blend_sha256=hashlib.sha256(blend.read_bytes()).hexdigest(),
        default_csv_sha256=hashlib.sha256(csv_path.read_bytes()).hexdigest(),
        blender_version=bpy.app.version_string,
        model_source="https://github.com/Any2HRTF/PPM",
        model_reference_commit=UPSTREAM_COMMIT,
        model_license="EUPL-1.2",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New neutral rig .npz archive")
    args = parser.parse_args()
    arrays = export_arrays()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as stream:
        try:
            np.savez_compressed(stream, **arrays)
        except BaseException:
            args.output.unlink()
            raise
    print(f"{args.output}: {len(arrays['basis'])} vertices, {len(arrays['parameter_names'])} controls")


if __name__ == "__main__":
    main()
