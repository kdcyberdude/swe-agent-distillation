#!/usr/bin/env bash
# Isolated hardware profiling; no driver or boot changes.
set -euo pipefail
task_root=/home/kd/Desktop/proj/gemma_swe
# Driver595 needs sudo; newer drivers can grant the caller profiler-device access.
label=${1:?Supply a fresh result label}
[[ $label =~ ^[a-zA-Z0-9_-]+$ ]] || exit 2
profiler=/usr/local/cuda-13/bin/ncu
user_profiler=/home/kd/.local/opt/nvidia/nsight-compute/2026.3.1/ncu
if (( EUID != 0 )) && [[ -x "$user_profiler" ]]; then
    profiler="$user_profiler"
fi
exec 9>"$task_root/benchmarks/results/gpu_setup/benchmark.lock"
echo "Waiting for any active training replay to release the GPUs..."
flock -x 9
counter_targets=(GPU-c919cc4d-df44-8633-7870-f4f1ac6b21e4 GPU-ef79a5da-b848-4f9d-0757-fef2c475b445)
owners=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader)
for uuid in "${counter_targets[@]}"; do
    if [[ $owners == *"$uuid"* ]]; then
        echo "An isolated probe GPU has another CUDA owner: $uuid" >&2
        exit 1
    fi
done
output="$task_root/benchmarks/results/gpu_setup/counters-$label"
mkdir "$output"
/usr/bin/id -u > "$output/collector-uid.txt"
"$profiler" --version > "$output/profiler-version.txt"
realpath -- "$profiler" > "$output/profiler-path.txt"
sha256sum "$task_root/benchmarks/gpu_setup/counter_kernels.py" > "$output/kernel-source.sha256"
for uuid in "${counter_targets[@]}"; do
    CUDA_VISIBLE_DEVICES="$uuid" CUDA_DEVICE_ORDER=PCI_BUS_ID \
    PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    "$profiler" --target-processes all --clock-control none \
        --cache-control none --section SpeedOfLight --section ComputeWorkloadAnalysis \
        --section MemoryWorkloadAnalysis --nvtx --nvtx-include 'benchmark/' \
        --export "$output/$uuid" --csv --page raw --log-file "$output/$uuid.csv" \
        "$task_root/benchmarks/.venv/bin/python" "$task_root/benchmarks/gpu_setup/counter_kernels.py"
done
lspci -D -vv > "$output/pci-acs.txt"
echo "Hardware counters and PCIe ACS details saved in $output"
