"""Reconstruct one CSV and save its triangular mesh as an OBJ in millimetres."""
import argparse
from pathlib import Path

import numpy as np
import torch

from . import BezierPPM, read_parameters


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("asset", type=Path)
    parser.add_argument("parameters", type=Path)
    parser.add_argument("output", type=Path, help="New Wavefront OBJ file")
    args = parser.parse_args()
    model = BezierPPM.from_npz(args.asset)
    parameters = torch.as_tensor(read_parameters(args.parameters, model.parameter_names),
                                 dtype=model.default_parameters.dtype)
    with torch.no_grad():
        vertices = model(parameters).numpy()
    with args.output.open("x", encoding="ascii") as stream:
        stream.write("# BezierPPM canonical Blender world coordinates, millimetres\n")
        np.savetxt(stream, vertices, fmt="v %.10g %.10g %.10g")
        np.savetxt(stream, model.triangles.numpy() + 1, fmt="f %d %d %d")
