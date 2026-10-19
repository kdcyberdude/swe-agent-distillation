"""One-shot read-only incident collection after the October 18 recovery boot."""
from pathlib import Path
import datetime
import json
import subprocess
import time

out = Path(__file__).resolve().parent
image = 'sha256:bfbd20c53bba1d3430fb1a1d554a254813d1b26d446b1ce53be1f8c175609399'
base = ['docker', 'run', '--rm', '--pull', 'never', '--network', 'none',
        '--read-only', '--cpus', '1', '--cpuset-cpus', '30', '--memory', '128m',
        '--memory-swap', '128m', '--pids-limit', '32', '--cap-drop', 'ALL',
        '--security-opt', 'no-new-privileges']
loader = ['--mount', 'type=bind,src=/lib/x86_64-linux-gnu,dst=/host-libs,readonly',
          '--entrypoint', '/host-libs/ld-linux-x86-64.so.2']
commands = {
    'boot_history': ['journalctl', '--list-boots', '--no-pager'],
    'kernel_storage_history': ['journalctl', '_TRANSPORT=kernel', '--since', '2026-10-01',
        '--grep', 'nvme|PCIe Bus Error|AER:|Hardware Error|EDAC|MCE|AMD-Vi:.*(fault|timeout)',
        '--no-pager', '-o', 'json', '-n', '2000'],
    'sensors': ['sensors', '-j'],
    'block_inventory': ['lsblk', '-e7', '-o', 'NAME,MODEL,SERIAL,REV,SIZE,MOUNTPOINTS'],
}
for dev in ['nvme0', 'nvme1']:
    device = ['--cap-add', 'SYS_ADMIN', '--device', f'/dev/{dev}:/dev/{dev}:r']
    commands[dev + '_smart'] = base + device + [
        '--mount', 'type=bind,src=/usr/sbin/smartctl,dst=/usr/sbin/smartctl,readonly',
        '--entrypoint', '/usr/sbin/smartctl', image, '-x', '-j', '/dev/' + dev]
    nvme = base + device + ['--mount', 'type=bind,src=/usr/sbin/nvme,dst=/host-tools/nvme,readonly'] + loader + [image, '--library-path', '/host-libs', '/host-tools/nvme']
    commands[dev + '_identity'] = nvme + ['id-ctrl', '/dev/' + dev, '-o', 'json']
    commands[dev + '_errorlog'] = nvme + ['error-log', '/dev/' + dev, '-e', '16', '-o', 'json']
    commands[dev + '_apst'] = nvme + ['get-feature', '/dev/' + dev, '-f', '12', '-H']
ipmi = base + ['--device', '/dev/ipmi0:/dev/ipmi0:rw', '--mount',
    'type=bind,src=/usr/bin/ipmitool,dst=/host-tools/ipmitool,readonly'] + loader + [
    image, '--library-path', '/host-libs', '/host-tools/ipmitool', '-I', 'open']
commands.update({
    'bmc_clock': ipmi + ['sel', 'time', 'get'],
    'bmc_sensors': ipmi + ['sensor', 'list'],
    'bmc_3v3_sensor': ipmi + ['sensor', 'get', '+3.3V'],
    'bmc_firmware': ipmi + ['mc', 'info'],
    'bmc_sel': ipmi + ['sel', 'elist'],
})
receipts = {}
for name, command in commands.items():
    start = time.time()
    try:
        result = subprocess.run(command, capture_output=True, timeout=35)
        stdout, stderr = result.stdout, result.stderr
        receipt = {'exit_code': result.returncode}
    except subprocess.TimeoutExpired as exc:
        stdout, stderr = exc.stdout or b'', exc.stderr or b''
        receipt = {'timeout': True}
    (out / (name + '.stdout')).write_bytes(stdout)
    (out / (name + '.stderr')).write_bytes(stderr)
    receipts[name] = dict(receipt, command=command, start_unix=start, end_unix=time.time())
    print(name, receipt, flush=True)
(out / 'collection.json').write_text(json.dumps({
    'UTC': datetime.datetime.now(datetime.timezone.utc).isoformat(),
    'boot_id': Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
    'scope': 'Read-only health, error, configuration and BMC logs. No load, reset, feature write or firmware update.',
    'commands': receipts,
}, indent=2) + '\n')
