# Blender reference validation

The reference is the upstream PyBezierPPM 3.0 API using the installed `PPM.blend`. The test evaluates the exact default, the P0001 left and right prediction CSVs, six locally perturbed configurations, two equivalent quaternion representations, four slider-limit cases and three wider-pose configurations. Each comparison uses all 8,022 corresponding vertices and 15,789 triangles of the canonical mesh. The right prediction uses the same canonical coordinate system. The comparison uses direct vertex correspondences in the canonical frame.

The P0001 CSVs each contain 152 controls. The ten omitted Parent fields use the upstream identity transform. The synthetic cases explicitly set all 162 fields, including independently varied Parent XYZ scales, rotations and locations. At seed 42, location offsets are bounded by ±0.15 mm, quaternion component offsets by ±0.065, scale multipliers by 0.85–1.15 and shape weights by the central 50% of each slider range. The quaternion tests negate all rotation quaternions and multiply all by 1.15 in separate cases. The four slider-limit cases place every shape key at its lower or upper limit, or 0.125 beyond that limit. The wider-pose cases use independently randomized rotation axes, angles from 20–45 degrees and scales from 0.75–1.25. No other subject prediction CSV was found in the shared project.

## Geometry

All comparisons used corresponding vertex indices in Blender world coordinates and exact evaluated triangle indices. Segment transforms were compared at each deforming B-Bone joint in armature coordinates. The tolerance was 0.001 mm for maximum vertex displacement and segment translation, and 0.0001 for any linear matrix coefficient.

| Pose | Vertex RMS (mm) | Largest vertex error (mm) |
|---|---:|---:|
| Upstream default | 0.00000965 | 0.00002892 |
| P0001 left | 0.00000826 | 0.00002270 |
| P0001 right | 0.00000872 | 0.00002723 |
| Six local perturbations, largest values | 0.00001004 | 0.00003432 |
| Two quaternion variants, largest values | 0.00001004 | 0.00002438 |
| Four slider-limit cases, largest values | 0.00001007 | 0.00002459 |
| Three wider poses, largest values | 0.00000857 | 0.00002523 |

Maximum segment translation and linear coefficient differences were 0.00003748 mm and 0.0000048322 across all cases. Both implementations preserved the mesh under quaternion sign reversal. Multiplication by 1.15 changed the Torch mesh by at most 2.8 × 10⁻¹⁴ mm and Blender's by at most 0.00001822 mm. Both out-of-bounds cases had exactly zero gradient for every clamped shape control.

## Gradients

Every tested mesh had finite backward gradients. At the final seeded local perturbation, the test compared each of 162 full-mesh Torch directional derivatives with independent Blender central differences at two steps. The steps were 0.002 and 0.001 mm for location, 0.003 and 0.0015 for quaternion components, 0.002 and 0.001 for scale and 0.5% and 0.25% of the slider span for shape controls. The resident Blender path matched the official API vertex positions exactly on all forward cases.

The test also projected the mesh derivatives onto the residual of a corresponding-vertex loss using the first synthetic mesh as the target. Torch forward-mode and backward-mode projections had to agree. The original signed scalar tolerance, with absolute tolerance 0.002 plus 1.2% of the numerical projection magnitude, failed three fields at the smaller step. For Start bone–Helix low–Location Y, the two Blender derivative RMS magnitudes were both about 0.602 mm/mm. The signed loss projections were −0.02889 and −0.02317 mm²/mm, compared with Torch's −0.02760 mm²/mm. The loss projection can be small when vertex contributions cancel. The validation retains these three failures as a diagnostic and also checks the full per-vertex derivative for both stencils, with a projection tolerance scaled by the product of the residual and derivative RMS norms.

All 162 full-mesh derivatives passed both steps. The maximum relative RMS error was 4.23% at the larger step and 9.20% at the smaller step, both for the weak End bone–Tragus–Rotation W direction. Its absolute derivative RMS errors were 0.0000805 and 0.000172 mm per unit quaternion component. All other fields had relative RMS error at most 2.38% across the two steps. The initial signed scalar failures were Start bone–Helix low–Location Y, Start bone–Helix low–Rotation Y and Start bone–Helix middle–Rotation Y.

A wider-step diagnostic repeated the four least resolved directions at 2×, 4× and 8× the larger original step. At 4×, every original signed projection failure passed its original tolerance. The convergence was nonmonotone for some projections, while the largest errors occurred at the smallest step in these directions. This is consistent with noise from finite-precision Blender coordinates.

| Direction | Projection error at ½× | At 2× | At 4× | At 8× |
|---|---:|---:|---:|---:|
| Start bone–Helix low–Location Y, per mm | 0.004425 | 0.001674 | 0.000391 | 0.000537 |
| Start bone–Helix low–Rotation Y | 0.008024 | 0.000953 | 0.000072 | 0.000164 |
| Start bone–Helix middle–Rotation Y | 0.008223 | 0.001250 | 0.000316 | 0.000085 |
| End bone–Tragus–Rotation W | 0.000070 | 0.000003 | 0.000007 | 0.000001 |

The End bone–Tragus–Rotation W mesh derivative's relative RMS error decreased from 9.20% at ½× and 4.23% at 1× to 2.08%, 0.96% and 0.45% at 2×, 4× and 8×.

## CPU timing

Median wall time after warm-up, one float64 parameter vector, one Torch CPU thread and Blender's default thread setting. Both Blender paths alternated two poses to force reevaluation. The official call reloads the scene. The resident call updates pose and shape controls then reads all evaluated vertices.

| Path | Repetitions | Median |
|---|---:|---:|
| Official PyBezierPPM forward | 7 | 75.50 ms |
| Resident Blender forward | 30 | 3.34 ms |
| Eager Torch forward | 30 | 18.04 ms |
| Eager Torch forward and backward | 30 | 56.67 ms |

An earlier run on the same setup measured 17.36 ms for forward and 54.85 ms for forward plus backward.

The experiment covers implementation fidelity for the sampled poses in canonical model space. Scan registration, acoustic fidelity, other rig configurations and GPU performance are outside this experiment.

## Reproduce

From the repository root on Ubuntu with the existing shared container runtime and the neutral archive in the run directory:

```bash
project=/mnt/virtualSystemShare/GPU-workspace/pinna-research
run=outputs/BezierPPM-torch-v1
inputs=outputs/P0001-anatomical-nine-v1/Intermediates
mkdir -p "$project/$run/src/bezierppm_torch" "$project/$run/validation"
cp tools/bezierppm-torch/src/bezierppm_torch/*.py "$project/$run/src/bezierppm_torch/"
cp tools/bezierppm-torch/validation/validate.py "$project/$run/validation/"
cd "$project"
gpu-run timeout 240 env CUDA_VISIBLE_DEVICES= PYTHONPATH="$run/src" \
  toolchain/env/bin/python "$run/validation/validate.py" \
  "$run/neutral.npz" "$run/validation/results-reproduction.json" \
  "P0001_left=$inputs/Left/Prediction_Parameters_Left.csv" \
  "P0001_right=$inputs/Right/Prediction_Parameters_Right.csv"
```

The runtime used Blender 4.3.0, PyTorch 2.5.1+cu121 and NumPy 1.26.4. The preflight verified the 9p share, UID/GID 1000/1000 and idle P100 (0%, 0 MiB, 53 °C and 28.82 W). The validation and timing used CPU with CUDA hidden. Blender emitted a warning that the rig file was saved by a newer binary (403.34). The reference source checkout is `d1ef6457787dc876c0d85be9a43d3cbbb15c35c8` under EUPL-1.2. [Upstream source](https://github.com/Any2HRTF/PPM/tree/d1ef6457787dc876c0d85be9a43d3cbbb15c35c8)

The local perturbation vectors, per-case geometry errors, timings and per-field derivatives are recorded in `outputs/BezierPPM-torch-v1/validation/results-final.json` in the shared project.

| Input | SHA256 |
|---|---|
| Installed `PPM.blend` | `288e5862a2e060b2422d4d8dbf6587a36cdff50490f6dd39f64cdb773267abb3` |
| Installed `PPM.csv` | `acc1504a4fcce988d3aa49a64306c73bfed8a9e3703204fe7e28f34887028c97` |
| Neutral archive | `514d840192e1a137d363b824370406baa717f62eca6736ac5ab5b036698d864a` |
| P0001 left prediction CSV | `4082d7ba0027e52934892de265ff8785d92f80133ab93a886a70c60a99f95702` |
| P0001 right prediction CSV | `9e05d6e62ae7427fe0df6dfbd0aa52aa15ce86db3ef23f4d0535178c4de65542` |

## Installed-package review

The final wheel was built offline with setuptools, installed into an isolated project directory and exercised by `public_api.py`. Its Python source files were compared byte-for-byte with the committed package and its metadata includes the upstream licence. A process using only the installed Torch package reconstructed P0001 left without importing bpy or PyBezierPPM. It also checked positional CSV reordering, exact OBJ topology, OBJ vertices, a two-item batch with independent gradients and an empty batch. The world to armature to world round trip had maximum error 1.13 × 10⁻¹⁴ mm. CPU float32 and float64 differed by at most 0.00001532 mm for this pose. CPU full-graph compilation with `aot_eager` passed forward and gradient checks against eager Torch.

A Tesla P100 float64 forward and backward matched CPU Torch with absolute/relative thresholds of 10⁻⁷ for vertices and 10⁻⁶ for gradients. Peak PyTorch allocation was 41,394,688 bytes; the GPU reported 0 MiB, 53 °C and 32.46 W after the check. This was an accuracy smoke test. The wheel is available in the shared run under `release/wheels/bezierppm_torch-0.1.0-py3-none-any.whl`, SHA256 `e779fcbf216a639979bd26dccfce83b7f4f71e6d376c9fcd32c5be8785122321`.
