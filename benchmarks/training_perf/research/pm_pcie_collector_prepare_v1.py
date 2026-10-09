"""Create-only PCIe metric seam over frozen V5; CPU compile/config proof only."""
import difflib
import hashlib
import json
from pathlib import Path
import subprocess
import time

HERE = Path(__file__).parent.resolve()
BASE = HERE / 'pm_byte_collector_v5.cpp'
SOURCE = HERE / 'pm_pcie_collector_v1.cpp'
BUILD = HERE / 'pm_pcie_collector_v1_build'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    original = BASE.read_text()
    assert sha(BASE) == '750526be1254f0c807ad1d0f2e46f5ba294fc841bfbacffe3ec0ca01916d32be'
    source = original.replace('std::vector<const char*>{"dram__bytes_read.sum", "dram__bytes_write.sum", "dram__bytes.sum"}', 'std::vector<const char*>{"dram__bytes_read.sum", "dram__bytes_write.sum", "dram__bytes.sum", "pcie__read_bytes.sum", "pcie__write_bytes.sum"}').replace('std::vector<const char*>{"dram__bytes_op_read.sum", "dram__bytes_op_write.sum", "dram__bytes.sum"}', 'std::vector<const char*>{"dram__bytes_op_read.sum", "dram__bytes_op_write.sum", "dram__bytes.sum", "pcie__read_bytes.sum", "pcie__write_bytes.sum"}')
    needle = 'add_final_sample(sums, index, p.start, p.end, values, discarded_guard_samples);'
    assert needle in source
    replacement = '''for (double value : values) require(std::isfinite(value) && value >= 0, "Invalid raw DRAM/PCIe byte counter");
        require(values.size() == 1 || values.size() == 5, "Unexpected raw DRAM/PCIe metric count");
        std::vector<double> dram(values.begin(), values.begin() + (values.size() == 1 ? 1 : 3));
        add_final_sample(sums, index, p.start, p.end, dram, discarded_guard_samples);'''
    source = source.replace(needle, replacement)
    with SOURCE.open('x') as stream:
        stream.write(source)
    patch = HERE / 'pm-pcie-v1-over-frozen-dram-v5.patch'
    with patch.open('x') as stream:
        stream.writelines(difflib.unified_diff(original.splitlines(True), source.splitlines(True), fromfile=BASE.name, tofile=SOURCE.name))
    BUILD.mkdir(exist_ok=False)
    previous = json.loads((HERE / 'pm_byte_collector_v5_build/build-command.json').read_text())
    command = [str(SOURCE) if arg == str(BASE) else str(BUILD / 'pm_pcie_collector_v1') if arg == str(HERE / 'pm_byte_collector_v5_build/pm_byte_collector_v5') else arg.replace(str(HERE / 'pm_byte_collector_v5_build'), str(BUILD)) for arg in previous['command']]
    # Preserve the old libcupti SONAME and NVPerf host resolution in a new directory.
    (BUILD / 'libcupti.so.13').symlink_to('/home/kd/.local/opt/nvidia/nsight-compute/2026.3.1/host/target-linux-x64/libcupti.so.13.4')
    (BUILD / 'libnvperf_host.so').symlink_to('/home/kd/.local/opt/nvidia/nsight-compute/2026.3.1/target/linux-desktop-glibc_2_11_3-x64/libnvperf_host.so')
    began = time.monotonic()
    compiled = subprocess.run(command, capture_output=True, text=True, timeout=25)
    (BUILD / 'build.log').write_text(compiled.stdout + compiled.stderr)
    record = {'command': command, 'exit_code': compiled.returncode, 'wall_seconds': time.monotonic() - began, 'base_sha256': sha(BASE), 'source_sha256': sha(SOURCE), 'patch_sha256': sha(patch), 'GPU_API_calls_in_preparation': 0}
    if compiled.returncode:
        raise RuntimeError(compiled.stderr)
    record['binary_sha256'] = sha(BUILD / 'pm_pcie_collector_v1')
    record['queries'] = []
    for mode in ('--self-test', '--offline ad102', '--offline gb202'):
        command = [str(BUILD / 'pm_pcie_collector_v1'), *mode.split()]
        stem = mode.strip('-').replace(' ', '-')
        began = time.monotonic()
        completed = subprocess.run(command, capture_output=True, text=True, timeout=20)
        path = BUILD / (stem + '.jsonl'); path.write_text(completed.stdout)
        (BUILD / (stem + '.stderr')).write_text(completed.stderr)
        record['queries'].append({'command': command, 'exit_code': completed.returncode, 'wall_seconds': time.monotonic() - began, 'raw_path': str(path), 'raw_sha256': sha(path)})
    with (BUILD / 'CPU-build-config-provenance.json').open('x') as stream:
        json.dump(record, stream, indent=2); stream.write('\n')
    print(json.dumps({'source_sha256': record['source_sha256'], 'binary_sha256': record['binary_sha256'], 'queries': record['queries']}))


if __name__ == '__main__':
    main()
