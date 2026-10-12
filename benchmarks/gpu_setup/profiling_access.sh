#!/usr/bin/env bash
# Install a root-owned, per-user NVIDIA profiling grant for future boots.
set -euo pipefail
[[ $EUID -eq 0 ]] || { echo 'Run this one-time installation with sudo.' >&2; exit 1; }
directory=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
helper=/usr/local/sbin/gpu-setup-profiling-access
unit=/etc/systemd/system/gpu-setup-profiling-access.service
for target in "$helper" "$unit"; do
    if [[ -e $target || -L $target ]]; then
        echo "Existing installation left untouched: $target" >&2
        exit 1
    fi
done
[[ -x /usr/bin/setfacl && -x /usr/bin/nvidia-modprobe ]]
id kd > /dev/null
bash -n "$directory/grant_profiling_access.sh"
install -o root -g root -m 0755 "$directory/grant_profiling_access.sh" "$helper"
cat > "$unit" <<'UNIT'
# GPU setup: profiling capability for kd only.
[Unit]
Description=Grant kd NVIDIA GPU profiling capability
After=systemd-modules-load.service nvidia-persistenced.service
[Service]
Type=oneshot
ExecStart=/usr/local/sbin/gpu-setup-profiling-access
RemainAfterExit=yes
[Install]
WantedBy=multi-user.target
UNIT
chown root:root "$unit"
chmod 0644 "$unit"
systemctl daemon-reload
systemctl enable --now gpu-setup-profiling-access.service
echo 'Per-user grant installed. It becomes available with driver 610 or newer.'
