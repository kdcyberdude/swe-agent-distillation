#!/usr/bin/env bash
# User-invoked boot preparation and its exact rollback; never reboot automatically.
set -euo pipefail
task_root=/home/kd/Desktop/proj/gemma_swe
output="$task_root/benchmarks/results/gpu_setup/driver615"
dropin=/etc/default/grub.d/99-gpu-p2p-benchmark.cfg
[[ $EUID -eq 0 ]] || { echo "Run this script with sudo."; exit 1; }
[[ $(uname -r) == 6.8.0-51-generic ]] || { echo "Kernel changed; rebuild and review first."; exit 1; }
exec 9>"$task_root/benchmarks/results/gpu_setup/benchmark.lock"
flock -x 9
case ${1:-} in
    prepare)
        [[ ! -e $dropin ]] || { echo "Drop-in already exists; inspect it before proceeding."; exit 1; }
        [[ -s "$task_root/benchmarks/results/gpu_setup/stock595_ceiling/summary.json" ]] || exit 1
        [[ -s "$task_root/benchmarks/results/gpu_setup/stock595_real_model_v3/result.json" ]] || {
            echo "Wait for a successful real-model baseline before changing boot settings."; exit 1;
        }
        "$task_root/benchmarks/.venv/bin/python" - "$task_root/benchmarks/results/gpu_setup/stock595_real_model_v3/run.json" <<'PY'
import json, sys
receipt = json.load(open(sys.argv[1]))["receipt"]
assert receipt["exit_code"] == 0 and not receipt["timed_out"], "Successful terminal baseline required"
PY
        [[ -s "$task_root/benchmarks/results/gpu_setup/stock595_current_v3/result.json" ]] || {
            echo "Wait for the full CURRENT training-group baseline before changing boot settings."; exit 1;
        }
        "$task_root/benchmarks/.venv/bin/python" - "$task_root/benchmarks/results/gpu_setup/stock595_current_v3/result.json" <<'PY'
import json, sys
result = json.load(open(sys.argv[1]))
assert result["closure"]["status"] == "actual_CURRENT_update_naturally_closed"
assert result["all_six_preclip_gradients_exact_against_original_reference"]
assert (result["calls"], result["actions"], len(result["per_rank"])) == (140, 48238, 6)
PY
        [[ -s "$task_root/benchmarks/results/gpu_setup/counters-stock595/pci-acs.txt" ]] || {
            echo "Complete the stock595 hardware-counter command first."; exit 1;
        }
        mkdir "$output/boot-backup"
        cp -a /etc/default/grub "$output/boot-backup/grub"
        cp -a /boot/grub/grub.cfg "$output/boot-backup/grub.cfg"
        dmidecode --type memory > "$output/boot-backup/memory-devices.txt"
        mkdir -p /etc/default/grub.d
        printf '%s\n' '# GPU P2P benchmark passthrough; remove this drop-in to restore original flags.' \
            'GRUB_CMDLINE_LINUX_DEFAULT="$GRUB_CMDLINE_LINUX_DEFAULT amd_iommu=on iommu=pt"' > "$dropin"
        if ! update-grub > "$output/boot-backup/update-grub.log" 2>&1; then
            rm "$dropin"
            echo "GRUB generation failed; the new drop-in was removed. Inspect update-grub.log."
            exit 1
        fi
        echo "Boot configuration prepared. Save all GPU and desktop work before manually rebooting."
        echo "After reboot, verify GPU IOMMU domains are identity and repeat the stock595 baseline."
        ;;
    restore)
        [[ -e $dropin ]] || { echo "Benchmark drop-in is absent."; exit 1; }
        rg -q '^# GPU P2P benchmark passthrough;' "$dropin" || {
            echo "Drop-in differs; inspect it before deleting."; exit 1;
        }
        rm "$dropin"
        update-grub > "$output/boot-backup/restore-grub.log" 2>&1
        echo "Original boot flags restored for the next manual reboot."
        ;;
    *) echo "Usage: sudo bash boot_passthrough.sh prepare|restore"; exit 2 ;;
esac
