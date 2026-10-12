#!/usr/bin/env bash
# Remove the unsupported start option from the existing exact-command grant.
set -euo pipefail
[[ $EUID -eq 0 && $# -eq 0 ]]
policy=/etc/sudoers.d/gpu-setup-stock595-counters
backup=/var/lib/gpu-setup-counters/stock595_pt_current_v4/sudoers-before-repair.txt
[[ -f $policy && ! -L $policy && $(stat -c %u "$policy") == 0 ]]
[[ $(grep -c ' start .* --trace=none ' "$policy") == 2 ]]
[[ ! -e $backup && ! -L $backup ]]
temporary=$(mktemp /etc/sudoers.d/.gpu-setup-stock595-repair.XXXXXX)
trap 'rm -f -- "$temporary"' EXIT
sed 's/ --trace=none//g' "$policy" > "$temporary"
/usr/sbin/visudo -cf "$temporary"
cp --preserve=mode,ownership,timestamps -- "$policy" "$backup"
chown root:root "$temporary"
chmod 0440 "$temporary"
mv -- "$temporary" "$policy"
echo 'Exact profiler grant repaired; no permission scope was added.'
