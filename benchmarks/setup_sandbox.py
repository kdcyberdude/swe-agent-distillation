"""Complete the public wheel cache and build the local evaluation image."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import urllib.request
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
EXTRA_WHEELS = {
    "typing-inspection": "0.4.2", "h11": "0.16.0", "blinker": "1.9.0",
    "dirty-equals": "0.11", "inline-snapshot": "0.35.4", "attrs": "26.1.0",
    "asttokens": "3.0.2", "executing": "2.2.1", "greenlet": "3.5.6",
    "python-multipart": "0.0.32", "pytest-httpbin": "2.1.0", "httpbin": "0.10.4",
    "brotlicffi": "1.2.0.2", "decorator": "5.3.1", "six": "1.17.0",
    "pytest-mock": "3.15.1", "cffi": "2.1.1", "pycparser": "3.0",
    "Pygments": "2.13.0", "trustme": "1.2.1", "cryptography": "50.0.1",
    "ujson": "5.13.0", "orjson": "3.12.0",
}


def compatible(filename: str) -> bool:
    return filename.endswith(("-py3-none-any.whl", "-py2.py3-none-any.whl")) or (
        "x86_64.whl" in filename and "manylinux" in filename
        and ("-cp313-cp313-" in filename or "-cp39-abi3-" in filename
             or "-cp311-abi3-" in filename)
    )


def main() -> None:
    wheels = ROOT / "data/wheels"
    docker_wheels = ROOT / "data/docker/wheels"
    docker_wheels.mkdir(parents=True, exist_ok=True)
    versions = list(EXTRA_WHEELS.items()) + [
        ("Pygments", "2.18.0"), ("Pygments", "2.19.2"), ("urllib3", "1.26.20"),
    ]
    for package, version in versions:
        url = f"https://pypi.org/pypi/{package}/{version}/json"
        with urllib.request.urlopen(url, timeout=60) as response:
            metadata = json.load(response)
        candidates = [item for item in metadata["urls"] if compatible(item["filename"])]
        if not candidates:
            raise RuntimeError(f"No Python 3.13 Linux wheel for {package}=={version}")
        item = candidates[0]
        destination = wheels / item["filename"]
        if not destination.exists():
            with urllib.request.urlopen(item["url"], timeout=180) as response:
                destination.write_bytes(response.read())
        digest = hashlib.sha256(destination.read_bytes()).hexdigest()
        if digest != item["digests"]["sha256"]:
            raise RuntimeError(f"Hash mismatch for {destination}")
        shutil.copy2(destination, docker_wheels / destination.name)
        print(destination.name, flush=True)
    subprocess.run([
        "docker", "build", "--network", "host", "-t", "gemma-swe-sandbox:public",
        "-f", str(ROOT / "data/docker/Dockerfile.public"), str(ROOT / "data/docker"),
    ], check=True)


if __name__ == "__main__":
    main()
