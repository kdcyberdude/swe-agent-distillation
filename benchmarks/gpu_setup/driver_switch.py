"""User-invoked driver maintenance for the pinned 615 comparison; never reboot.

`check` verifies staged files without root or system mutation. Maintenance
requires completed baselines, IOMMU passthrough, and no CUDA application owners.
"""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import tempfile
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "benchmarks/results/gpu_setup"
STAGE = RESULTS / "driver615"
KERNEL = "6.8.0-51-generic"
BACKUP = STAGE / "installed-stock615-backup"
ORIGINAL = STAGE / "installed-original595-backup"


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def verified_stage():
    data = json.loads((STAGE / "readiness.json").read_text())
    require(data["fork_commit"] == "c8bff5400e2fc8bda4cb9a141fb596aad607a35f", "Pinned fork commit changed")
    require(data["driver_version"] == "615.71.09-2ubuntu1", "Pinned package version changed")
    for row in data["stock615_packages"] + data["rollback595_packages"]:
        require(sha(row["path"]) == row["sha256"], "Staged package changed: " + row["name"])
    for rows in data["offline_built_modules"].values():
        for row in rows:
            require(sha(row["path"]) == row["sha256"] and row["version"] == "615.71.09"
                    and row["vermagic"].startswith(KERNEL + " "), "Staged module changed")
    library = STAGE / "libcuda-p2p-test.so"
    require(sha(library) == data["libcuda_preflight"]["patched_sha256"], "Staged patched libcuda changed")
    return data


def baseline(label, full=False):
    folder = RESULTS / label
    require((folder / ("result.json" if full else "summary.json")).is_file(), "Complete baseline first: " + label)
    if full:
        data = json.loads((folder / "result.json").read_text())
        require(data["calls"] == 140 and data["actions"] == 48238
                and data["all_six_preclip_gradients_exact_against_original_reference"], "Full CURRENT baseline is incomplete")
    else:
        data = json.loads((folder / "summary.json").read_text())
        require(not data["failures"], "Hardware baseline has failures")


def idle_passthrough():
    owners = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid,gpu_uuid", "--format=csv,noheader"], text=True, timeout=15)
    require(not owners.strip(), "Close all CUDA applications, including ComfyUI, before driver maintenance")
    buses = subprocess.check_output(["nvidia-smi", "--query-gpu=pci.bus_id", "--format=csv,noheader"], text=True, timeout=15)
    for bus in buses.splitlines():
        domain, number, slot = bus.strip().lower().split(":")
        path = Path("/sys/bus/pci/devices") / f"{int(domain,16):04x}:{number}:{slot}" / "iommu_group/type"
        require(path.is_file() and path.read_text().strip() == "identity", "GPU IOMMU domain is not verified identity: " + bus)


def run_logged(argv, name):
    with (STAGE / name).open("w") as log:
        subprocess.run(argv, stdout=log, stderr=subprocess.STDOUT, check=True)


def packages(data, key, downgrade=False):
    argv = ["apt-get"]
    if downgrade:
        argv.append("--allow-downgrades")
    files = [row["path"] for row in data[key]]
    plan = subprocess.check_output([*argv, "--simulate", "install", *files], text=True)
    (STAGE / (key + "-maintenance-plan.txt")).write_text(plan)
    names = set(row["name"] for row in data[key])
    require(not any(line.startswith("Remv ") for line in plan.splitlines()), "APT proposed package removals; inspect the saved plan")
    require(all(line.split()[1] in names for line in plan.splitlines() if line.startswith("Inst ")),
            "APT proposed unstaged package changes; inspect the saved plan")
    locations = subprocess.check_output([*argv, "--print-uris", "-y", "install", *files], text=True)
    (STAGE / (key + "-archive-locations.txt")).write_text(locations)
    staged = {Path(path).resolve() for path in files}
    for line in locations.splitlines():
        if line.startswith("'"):
            uri = urlsplit(shlex.split(line)[0])
            require(uri.scheme == "file" and not uri.netloc
                    and Path(unquote(uri.path)).resolve() in staged,
                    "APT proposed an archive outside the verified local stage")
    run_logged([*argv, "-y", "install", *files], key + "-installation.log")
    run_logged(["update-initramfs", "-u", "-k", KERNEL], key + "-initramfs.log")


def publish(source, target, compressed=False):
    target = Path(target)
    require(target.is_file() and not target.is_symlink(), "Expected a regular installed file: " + str(target))
    original = target.stat()
    fd, temporary = tempfile.mkstemp(prefix=target.name + ".gpu-benchmark-", dir=target.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            if compressed:
                subprocess.run(["/usr/bin/zstd", "-q", "-c", str(source)], stdout=stream, check=True)
            else:
                with Path(source).open("rb") as reader:
                    shutil.copyfileobj(reader, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.chmod(temporary, original.st_mode & 0o777)
        os.chown(temporary, original.st_uid, original.st_gid)
        os.replace(temporary, target)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def save_files(paths, directory):
    if directory.exists():
        record = json.loads((directory / "files.json").read_text())
        require({Path(row["installed"]) for row in record} == set(paths), "Backup file selection differs")
        for row in record:
            require(sha(row["backup"]) == row["sha256"] and sha(row["installed"]) == row["sha256"],
                    "Existing backup or installed files changed; inspect before retrying")
        return
    directory.mkdir(mode=0o755, exist_ok=False)
    record = []
    for installed in paths:
        saved = directory / installed.name
        shutil.copy2(installed, saved)
        record.append({"installed": str(installed), "backup": str(saved), "sha256": sha(saved)})
    (directory / "files.json").write_text(json.dumps(record, indent=2) + "\n")


def restore_files(directory=BACKUP):
    record = json.loads((directory / "files.json").read_text())
    for row in record:
        require(sha(row["backup"]) == row["sha256"], "Installed stock backup changed")
    for row in record:
        publish(row["backup"], row["installed"])
    run_logged(["depmod", "-a", KERNEL], "restore615-depmod.log")
    run_logged(["update-initramfs", "-u", "-k", KERNEL], "restore615-initramfs.log")


def patch(data):
    require("615.71.09" in Path("/proc/driver/nvidia/version").read_text(), "Boot the matching stock615 driver first")
    library = Path("/usr/lib/x86_64-linux-gnu/libcuda.so.1").resolve()
    require(library.name == "libcuda.so.615.71.09" and sha(library) == data["libcuda_preflight"]["stock_sha256"],
            "Installed libcuda does not match the verified stock615 library")
    require("disabled" in subprocess.check_output(["mokutil", "--sb-state"], text=True).lower(),
            "The offline modules are unsigned; signing is required with Secure Boot enabled")
    require("[none]" in Path("/sys/kernel/security/lockdown").read_text(), "Kernel lockdown changed; review module signing")
    targets = []
    directory = (Path("/lib/modules") / KERNEL / "updates/dkms").resolve()
    for row in data["offline_built_modules"]["patched"]:
        module = Path(row["path"]).stem
        installed = Path(subprocess.check_output(["modinfo", "-n", module], text=True).strip()).resolve()
        require(installed.parent == directory and installed.name in (module + ".ko", module + ".ko.zst"),
                "Unexpected installed module path: " + str(installed))
        require(subprocess.check_output(["modinfo", "-F", "version", str(installed)], text=True).strip() == "615.71.09",
                "Installed module version differs")
        targets.append((Path(row["path"]), installed, installed.suffix == ".zst"))
    require(Path("/usr/bin/zstd").is_file(), "System zstd is required")
    save_files([target for _, target, _ in targets] + [library], BACKUP)
    try:
        for source, target, compressed in targets:
            publish(source, target, compressed)
        publish(STAGE / "libcuda-p2p-test.so", library)
        run_logged(["depmod", "-a", KERNEL], "patch615-depmod.log")
        for row in data["offline_built_modules"]["patched"]:
            actual = subprocess.check_output(["modinfo", "-F", "srcversion", Path(row["path"]).stem], text=True).strip()
            require(actual == row["srcversion"], "Installed module selection differs from the pinned fork")
        run_logged(["update-initramfs", "-u", "-k", KERNEL], "patch615-initramfs.log")
    except BaseException:
        restore_files()
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("check", "stock615", "patch615", "restore615", "rollback595"))
    args = parser.parse_args()
    if args.phase == "check":
        verified_stage()
        print("Verified 18 stock615 packages, 18 rollback595 packages, both offline module builds and mixed-generation libcuda")
        return
    require(os.geteuid() == 0, "Run maintenance with sudo")
    with (RESULTS / "benchmark.lock").open("a") as guard:
        fcntl.flock(guard.fileno(), fcntl.LOCK_EX)
        require(subprocess.check_output(["uname", "-r"], text=True).strip() == KERNEL, "Kernel changed; rebuild before maintenance")
        # Recovery prepares files for the next boot and must work even when
        # the experimental driver cannot answer NVML or provide DMA domains.
        if args.phase in ("stock615", "patch615"):
            data = verified_stage()
            idle_passthrough()
        if args.phase == "stock615":
            baseline("stock595_ceiling")
            baseline("stock595_current_v3", full=True)
            baseline("stock595_pt")
            baseline("stock595_pt_current_v4", full=True)
            require((RESULTS / "counters-stock595/pci-acs.txt").is_file(), "Complete original stock595 hardware counters first")
            require("595.58.03" in Path("/proc/driver/nvidia/version").read_text(), "Expected the original stock595 driver")
            original_paths = []
            for row in data["offline_built_modules"]["stock"]:
                name = Path(row["path"]).stem
                installed = Path(subprocess.check_output(["modinfo", "-n", name], text=True).strip()).resolve()
                require(subprocess.check_output(["modinfo", "-F", "version", str(installed)], text=True).strip() == "595.58.03",
                        "Original module version differs")
                original_paths.append(installed)
            library = Path("/usr/lib/x86_64-linux-gnu/libcuda.so.1").resolve()
            require(library.name == "libcuda.so.595.58.03", "Expected the original595 libcuda")
            save_files(original_paths + [library], ORIGINAL)
            packages(data, "stock615_packages")
        elif args.phase == "patch615":
            baseline("stock615_pt")
            baseline("stock615_pt_current", full=True)
            patch(data)
        elif args.phase == "restore615":
            restore_files()
        else:
            data = json.loads((STAGE / "readiness.json").read_text())
            for row in data["rollback595_packages"]:
                require(sha(row["path"]) == row["sha256"], "Rollback package changed")
            installed_version = subprocess.check_output(["dpkg-query", "-W", "-f=${Version}", "nvidia-dkms-open"], text=True)
            if BACKUP.exists() and installed_version.startswith("615.71.09"):
                restore_files()
            packages(data, "rollback595_packages", downgrade=True)
            if ORIGINAL.exists():
                restore_files(ORIGINAL)
    print(f"{args.phase} prepared. Manually reboot before restarting CUDA applications; no modules were unloaded here.")


if __name__ == "__main__":
    main()
