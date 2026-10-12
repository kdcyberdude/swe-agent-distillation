#!/usr/bin/env bash
# GPU setup: grant only kd the NVIDIA profiler-device capability.
set -euo pipefail
/sbin/modprobe nvidia
capability=/proc/driver/nvidia/capabilities/profiler-device
if [[ ! -f $capability ]]; then
    echo 'This driver lacks per-user profiling capabilities; retrying at the next boot.'
    exit 0
fi
/usr/bin/nvidia-modprobe -f "$capability"
minor=$(awk '$1 == "DeviceFileMinor:" {print $2}' "$capability")
[[ $minor =~ ^[0-9]+$ ]]
device=/dev/nvidia-caps/nvidia-cap$minor
[[ -c $device ]]
/usr/bin/setfacl -m u:kd:r "$device"
printf 'DeviceFileModify: 0\n' > "$capability"
echo "Profiling capability granted to kd: $device"
