"""Install the Starlette wheel compatible with the checked-out FastAPI source."""

import subprocess
import sys
import tomllib
from pathlib import Path

from packaging.requirements import Requirement
from packaging.version import Version


project = tomllib.loads(Path("/workspace/pyproject.toml").read_text())
requirement = next(
    Requirement(value) for value in project["project"]["dependencies"]
    if Requirement(value).name.lower() == "starlette"
)
wheels = [
    (Version(path.name.split("-")[1]), path)
    for path in Path("/wheels").glob("starlette-*.whl")
    if Version(path.name.split("-")[1]) in requirement.specifier
]
if not wheels:
    sys.exit(f"No compatible Starlette wheel for {requirement}")
chosen = max(wheels)[1]
print(f"Pinning {chosen.name} for {requirement}", flush=True)
subprocess.run(
    [sys.executable, "-m", "pip", "install", "--no-index", "--no-deps", "--force-reinstall", str(chosen)],
    check=True,
)
