"""Ordered numeric controls for the upstream BézierPPM CSV format."""

import csv
from pathlib import Path

import numpy as np

_PARAMETER_PREFIXES = ("Shape-", "Start bone-", "End bone-", "Bendy bone-")
_PARENT_PREFIX = "Bendy bone-Parent-"
_PARENT_DEFAULTS = {
    f"{_PARENT_PREFIX}{channel}": value
    for channel, value in zip(
        ("Location X", "Location Y", "Location Z", "Rotation W", "Rotation X",
         "Rotation Y", "Rotation Z", "Scale X", "Scale Y", "Scale Z"),
        (0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0),
    )
}


def _read_controls(path):
    controls = {}
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        for line, row in enumerate(csv.reader(stream), 1):
            if not row:
                continue
            if len(row) != 2:
                raise ValueError(f"{path}:{line}: expected a name and a value")
            name, value = (item.strip() for item in row)
            if name.startswith("General-"):
                continue
            if not name.startswith(_PARAMETER_PREFIXES):
                raise ValueError(f"{path}:{line}: unrecognized control {name!r}")
            if name in controls:
                raise ValueError(f"{path}:{line}: duplicate control {name!r}")
            number = float(value)
            if not np.isfinite(number):
                raise ValueError(f"{path}:{line}: nonfinite value for {name!r}")
            controls[name] = number
    return controls


def read_parameters(path, names=None):
    """Return float64 controls in the supplied archive order, or in file order.

    For ordered reads the omitted Parent channels in older Mesh2PPM predictions
    use the upstream identity transform. All other expected controls are required.
    """
    controls = _read_controls(path)
    if names is None:
        return np.asarray(tuple(controls.values()), dtype=np.float64)
    names = tuple(names)
    if len(set(names)) != len(names):
        raise ValueError("Parameter names must be unique")
    unknown = set(controls).difference(names)
    missing = set(names).difference(controls, _PARENT_DEFAULTS)
    if unknown or missing:
        raise ValueError(f"{path}: unexpected controls {sorted(unknown)}, missing controls {sorted(missing)}")
    return np.asarray([controls.get(name, _PARENT_DEFAULTS.get(name)) for name in names],
                      dtype=np.float64)


def write_parameters(path, names, values):
    """Create an upstream-readable two-column CSV in the supplied control order."""
    names = tuple(names)
    values = np.asarray(values, dtype=np.float64)
    if (values.shape != (len(names),) or not np.isfinite(values).all()
            or len(set(names)) != len(names)
            or any(not name.startswith(_PARAMETER_PREFIXES) for name in names)):
        raise ValueError("Expected unique control names and one finite value per control")
    with Path(path).open("x", newline="", encoding="utf-8") as stream:
        csv.writer(stream).writerows(zip(names, values))
