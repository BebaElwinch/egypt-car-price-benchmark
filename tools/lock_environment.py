"""Capture the Python dependencies of this project for the current platform."""

import sys, platform, importlib.metadata as meta
from pathlib import Path
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

root = Path(__file__).resolve().parents[1]
pins = {}


def add(requirement):
    req = Requirement(requirement)
    if req.marker and not req.marker.evaluate({"extra": ""}):
        return
    pkg = canonicalize_name(req.name)
    installed = meta.version(req.name)
    if req.specifier and installed not in req.specifier:
        raise RuntimeError(f"{req} is incompatible with {installed}")
    if pkg in pins:
        return
    pins[pkg] = installed
    for child in meta.requires(req.name) or []:
        add(child)


for line in (root / "requirements.txt").read_text().splitlines():
    if line and not line.startswith(("#", "-")):
        add(line)
header = f"# CPython {platform.python_version()} / {platform.system()} {platform.machine()}\n--extra-index-url https://download.pytorch.org/whl/cpu\n"
(root / "requirements.lock").write_text(
    header + "".join(f"{k}=={v}\n" for k, v in sorted(pins.items()))
)
print(f"Captured {len(pins)} package versions.")
