"""Verify the loaded driver, effective libcuda and GPU IOMMU domains read-only."""
import argparse
import ctypes
import hashlib
import json
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[2]


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=("stock595", "stock615", "patched615"), required=True)
    parser.add_argument("--passthrough", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    version = "595.58.03" if args.arm == "stock595" else "615.71.09"
    driver = Path("/proc/driver/nvidia/version").read_text()
    if version not in driver:
        raise ValueError("Loaded driver differs from the requested arm")
    kernel = subprocess.check_output(["uname", "-r"], text=True).strip()
    if kernel != "6.8.0-51-generic":
        raise ValueError("Kernel differs from the calibrated comparison")
    loaded_library = ctypes.CDLL("libcuda.so.1")  # Load the library without cuInit or GPU allocation.
    paths = {Path(line.split()[-1]).resolve() for line in Path("/proc/self/maps").read_text().splitlines()
             if re.search(r"/libcuda\.so\.[0-9.]+$", line)}
    if len(paths) != 1:
        raise ValueError("Cannot identify one effective libcuda mapping")
    library = paths.pop()
    if library.name != "libcuda.so." + version:
        raise ValueError("Effective libcuda differs from the loaded driver")
    library_sha = digest(library)
    srcversions = {p.parent.name: p.read_text().strip()
                   for p in Path("/sys/module").glob("nvidia*/srcversion")}
    if args.arm != "stock595":
        readiness = json.loads((ROOT / "benchmarks/results/gpu_setup/driver615/readiness.json").read_text())
        kind = "patched" if args.arm == "patched615" else "stock"
        if library_sha != readiness["libcuda_preflight"][kind + "_sha256"]:
            raise ValueError("Effective libcuda hash differs from the verified arm")
        for row in readiness["offline_built_modules"][kind]:
            name = Path(row["path"]).stem.replace("-", "_")
            if name in srcversions and srcversions[name] != row["srcversion"]:
                raise ValueError("Loaded module differs from the requested arm: " + name)
        core = next(row for row in readiness["offline_built_modules"][kind] if Path(row["path"]).name == "nvidia.ko")
        if srcversions.get("nvidia") != core["srcversion"]:
            raise ValueError("Requested core module is not loaded")
    rows = subprocess.check_output(["nvidia-smi", "--query-gpu=uuid,pci.bus_id,driver_version", "--format=csv,noheader"], text=True, timeout=15)
    gpus = []
    for line in rows.splitlines():
        uuid, bus, gpu_version = [field.strip() for field in line.split(",")]
        if gpu_version != version:
            raise ValueError("GPU-reported driver version differs")
        domain, number, slot = bus.lower().split(":")
        device = Path("/sys/bus/pci/devices") / f"{int(domain,16):04x}:{number}:{slot}"
        group = (device / "iommu_group").resolve()
        mode = (group / "type").read_text().strip()
        if (args.passthrough or args.arm == "patched615") and mode != "identity":
            raise ValueError("GPU DMA domain is translated: " + bus)
        gpus.append({"uuid": uuid, "pci_bus": bus, "iommu_group": group.name, "dma_domain": mode})
    from run import UUIDS
    expected = set(UUIDS) | {"GPU-de4ab831-1ea8-9d1b-1077-336952bb134c"}
    if {gpu["uuid"] for gpu in gpus} != expected:
        raise ValueError("GPU inventory differs from the calibrated seven-card setup")
    result = {"status": "arm_verified", "arm": args.arm, "kernel": kernel,
              "loaded_driver": driver, "loaded_module_srcversions": srcversions,
              "effective_libcuda": str(library), "effective_libcuda_sha256": library_sha,
              "boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
              "boot_arguments": Path("/proc/cmdline").read_text().strip(),
              "gpus": gpus, "cuda_initialized": False, "gpu_allocations": 0}
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(f"Verified {args.arm}: effective library, loaded driver and {len(gpus)} GPU DMA domains")


if __name__ == "__main__":
    main()
