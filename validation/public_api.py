"""Smoke-test an installed, Blender-free wheel. CUDA is optional."""
import argparse
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import torch

from bezierppm_torch import BezierPPM, read_parameters, write_parameters


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("asset", type=Path)
    parser.add_argument("prediction", type=Path)
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--compile", action="store_true", help="Check full-graph CPU AOTAutograd capture")
    args = parser.parse_args()
    torch.set_num_threads(1)
    model = BezierPPM.from_npz(args.asset)
    assert "bpy" not in sys.modules and "bezierppm" not in sys.modules
    names = model.parameter_names
    raw = read_parameters(args.prediction, names)
    p = torch.tensor(raw, dtype=torch.float64, requires_grad=True)
    v = model(p)
    default = model(model.default_parameters)
    derivative, = torch.autograd.grad((v - default).square().mean(), p)
    assert torch.isfinite(derivative).all()
    batch = torch.stack((p.detach(), model.default_parameters)).reshape(1, 2, -1).requires_grad_()
    batched_v = model(batch)
    torch.testing.assert_close(batched_v[0, 0], v)
    torch.testing.assert_close(batched_v[0, 1], default)
    grad, = torch.autograd.grad((batched_v[0, 0] - default).square().mean(), batch)
    torch.testing.assert_close(grad[0, 0], derivative)
    assert grad[0, 1].count_nonzero() == 0
    assert model(batch[:, :0]).shape == (1, 0, *v.shape)
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        shuffled = folder / "roundtrip.csv"
        write_parameters(shuffled, names[::-1], raw[::-1])
        np.testing.assert_array_equal(read_parameters(shuffled, names), raw)
        output = folder / "result.obj"
        subprocess.run(["bezierppm-mesh", str(args.asset), str(args.prediction), str(output)],
                       check=True, timeout=90)
        lines = output.read_text().splitlines()
        points = np.asarray([line.split()[1:] for line in lines if line.startswith("v ")], float)
        faces = np.asarray([line.split()[1:] for line in lines if line.startswith("f ")], int)
        np.testing.assert_allclose(points, v.detach().numpy(), atol=1e-7, rtol=0)
        np.testing.assert_array_equal(faces - 1, model.triangles.numpy())
    # Verify both directions with the full world transform, including translation.
    w = model.world_from_armature.detach()
    arm = torch.linalg.solve(w[:3, :3], (v.detach() - w[:3, 3]).T).T
    round_trip = (arm @ w[:3, :3].T + w[:3, 3] - v.detach()).norm(dim=-1).max().item()
    assert round_trip < 1e-10
    print("world/armature round trip mm", round_trip)
    if args.compile:
        compiled = torch.compile(model, backend="aot_eager", fullgraph=True)
        vc = compiled(p)
        gc, = torch.autograd.grad((vc - default.detach()).square().mean(), p)
        torch.testing.assert_close(vc, v, atol=1e-8, rtol=1e-8)
        torch.testing.assert_close(gc, derivative, atol=1e-7, rtol=1e-7)
        print("CPU fullgraph aot_eager forward and backward passed")
    narrow = BezierPPM.from_npz(args.asset, dtype=torch.float32)
    narrow_p = p.detach().float().requires_grad_()
    narrow_v = narrow(narrow_p)
    narrow_g, = torch.autograd.grad((narrow_v - default.detach().float()).square().mean(), narrow_p)
    assert torch.isfinite(narrow_g).all()
    float32_error = (narrow_v.double() - v.detach()).norm(dim=-1).max().item()
    assert float32_error < 0.001
    print("float32 max deviation from float64 (mm)", float32_error)
    print("wheel API, CSV, batched autograd and OBJ passed", tuple(v.shape), len(names), flush=True)
    if args.cuda:
        gpu = model.to("cuda")
        gpu_p = p.detach().cuda().requires_grad_()
        gpu_v = gpu(gpu_p)
        gpu_g, = torch.autograd.grad((gpu_v - default.detach().cuda()).square().mean(), gpu_p)
        torch.testing.assert_close(gpu_v.cpu(), v.detach(), atol=1e-7, rtol=1e-7)
        torch.testing.assert_close(gpu_g.cpu(), derivative, atol=1e-6, rtol=1e-6)
        print("CUDA float64 forward/backward passed", torch.cuda.get_device_name(),
              "peak allocated bytes", torch.cuda.max_memory_allocated())


if __name__ == "__main__":
    main()
