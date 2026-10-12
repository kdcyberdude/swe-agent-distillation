#!/usr/bin/env bash
# Allow kd five exact Nsight commands for the stock595 v4 capture.
set -euo pipefail
[[ $EUID -eq 0 ]] || { echo 'Run this one-time setup with sudo.' >&2; exit 1; }
profiler=/usr/local/cuda-13/bin/nsys
policy=/etc/sudoers.d/gpu-setup-stock595-counters
capture=/var/lib/gpu-setup-counters/stock595_pt_current_v4
[[ ! -e $policy && ! -L $policy && ! -e $capture && ! -L $capture ]]
id kd > /dev/null
grep -q '595.58.03' /proc/driver/nvidia/version
# The executable and its resolved parents must be protected from kd writes.
protected=$(readlink -f "$profiler")
while [[ $protected != / ]]; do
    [[ $(stat -c %u "$protected") == 0 ]]
    permissions=$(stat -c %a "$protected")
    (( (8#$permissions & 0022) == 0 ))
    protected=$(dirname "$protected")
done
digest=$(sha256sum "$profiler")
digest=${digest%% *}
temporary=$(mktemp /etc/sudoers.d/.gpu-setup-stock595.XXXXXX)
trap 'rm -f -- "$temporary"' EXIT
cat > "$temporary" <<POLICY
# Temporary, exact commands for the stock595_pt_current_v4 benchmark only.
kd ALL=(root) NOPASSWD: NOSETENV: sha256:$digest $profiler profile --gpu-metrics-devices=help
kd ALL=(root) NOPASSWD: NOSETENV: sha256:$digest $profiler start --session-new=GpuSetupRESUMNATIVEK6UPDATEGPUSETUPSTOCK595PTCURRENTV4G5090 --sample=none --cpuctxsw=none --gpu-metrics-devices=4\,5\,0 --gpu-metrics-set=gb20x --gpu-metrics-frequency=100 --export=sqlite --output=$capture/5090
kd ALL=(root) NOPASSWD: NOSETENV: sha256:$digest $profiler start --session-new=GpuSetupRESUMNATIVEK6UPDATEGPUSETUPSTOCK595PTCURRENTV4G4090 --sample=none --cpuctxsw=none --gpu-metrics-devices=6\,2\,3 --gpu-metrics-set=ad10x --gpu-metrics-frequency=100 --export=sqlite --output=$capture/4090
kd ALL=(root) NOPASSWD: NOSETENV: sha256:$digest $profiler stop --session=GpuSetupRESUMNATIVEK6UPDATEGPUSETUPSTOCK595PTCURRENTV4G5090
kd ALL=(root) NOPASSWD: NOSETENV: sha256:$digest $profiler stop --session=GpuSetupRESUMNATIVEK6UPDATEGPUSETUPSTOCK595PTCURRENTV4G4090
POLICY
/usr/sbin/visudo -cf "$temporary"
base=$(dirname "$capture")
if [[ -e $base || -L $base ]]; then
    [[ -d $base && ! -L $base && $(stat -c %u "$base") == 0 ]]
    permissions=$(stat -c %a "$base")
    (( (8#$permissions & 0022) == 0 ))
else
    install -d -o root -g root -m 0755 "$base"
fi
install -d -o root -g root -m 0755 "$capture"
install -o root -g root -m 0440 "$temporary" "$policy"
echo 'Limited stock595 capture access installed. Codex can now collect without your password.'
echo "Reports stay in the root-owned directory $capture."
echo "After the capture, remove this temporary grant with: sudo rm -- $policy"
