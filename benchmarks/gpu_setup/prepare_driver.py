"""Stage matching NVIDIA packages and pinned module source; never install them."""
from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import tarfile
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "benchmarks/results/gpu_setup/driver615"
REPO = "https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/"
VERSION = "615.71.09-2ubuntu1"
PIN = "c8bff5400e2fc8bda4cb9a141fb596aad607a35f"


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            sha.update(chunk)
    return sha.hexdigest()


def download(url, path, expected=None):
    if not path.exists():
        temporary = path.with_suffix(path.suffix + ".partial")
        with urllib.request.urlopen(url, timeout=60) as source, temporary.open("wb") as target:
            while chunk := source.read(1024 * 1024):
                target.write(chunk)
        temporary.rename(path)
    actual = digest(path)
    if expected and actual != expected:
        raise ValueError(f"SHA256 mismatch: {path}")
    return actual


def paragraphs(text):
    records = []
    for block in text.split("\n\n"):
        record = dict(line.split(": ", 1) for line in block.splitlines()
                      if line and not line[0].isspace() and ": " in line)
        if "Package" in record:
            records.append(record)
    return records


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    metadata = OUT / "Packages.gz"
    download(REPO + "Packages.gz", metadata)
    packages = paragraphs(gzip.decompress(metadata.read_bytes()).decode())
    selected = {p["Package"]: p for p in packages
                if p.get("Version") == VERSION and p.get("Architecture") in ("amd64", "all")}
    installed = subprocess.check_output([
        "dpkg-query", "-W", "-f=${db:Status-Abbrev} ${Package} ${Version}\n",
        "nvidia-*", "libnvidia-*"], text=True)
    names = [line.split()[1] for line in installed.splitlines()
             if line.startswith("ii ") and line.split()[2] == "595.58.03-1ubuntu1"]
    names.extend(("xserver-xorg-video-nvidia", "libxnvctrl0"))
    missing = [name for name in names if name not in selected]
    if missing:
        raise ValueError(f"Installed driver packages absent from exact 615 release: {missing}")
    result = {"driver_version": VERSION, "fork_commit": PIN,
              "packages_metadata_sha256": digest(metadata),
              "repository": REPO, "stock615_packages": [], "rollback595_packages": [],
              "installed_before": installed, "installations_performed": 0}
    stock = OUT / "stock-packages"
    rollback = OUT / "rollback-packages"
    stock.mkdir(exist_ok=True)
    rollback.mkdir(exist_ok=True)
    for name in names:
        item = selected[name]
        filename = item["Filename"].removeprefix("./")
        path = stock / filename
        sha = download(REPO + filename, path, item["SHA256"])
        result["stock615_packages"].append({"name": name, "path": str(path), "sha256": sha,
                                            "depends": item.get("Depends")})
        prior = Path("/var/cuda-repo-ubuntu2404-13-2-local") / f"{name}_595.58.03-1ubuntu1_amd64.deb"
        if not prior.is_file():
            raise FileNotFoundError(f"Required rollback package: {prior}")
        link = rollback / prior.name
        if not link.exists():
            link.symlink_to(prior)
        result["rollback595_packages"].append({"name": name, "path": str(link), "sha256": digest(prior)})
        print(f"verified {name}", flush=True)
    for name, url in {
        "patched": f"https://codeload.github.com/aikitoria/open-gpu-kernel-modules/tar.gz/{PIN}",
        "stock": "https://codeload.github.com/NVIDIA/open-gpu-kernel-modules/tar.gz/refs/tags/615.71.09",
    }.items():
        archive = OUT / f"{name}-source.tar.gz"
        result[f"{name}_archive_sha256"] = download(url, archive)
        source = OUT / f"{name}-source"
        if not source.exists():
            with tarfile.open(archive) as bundle:
                top = bundle.getmembers()[0].name.split("/")[0]
                bundle.extractall(OUT, filter="data")
            (OUT / top).rename(source)
        result[f"{name}_source"] = str(source)
    (OUT / "preparation.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"prepared": str(OUT), "packages": len(names), "installations": 0}), flush=True)


if __name__ == "__main__":
    main()
