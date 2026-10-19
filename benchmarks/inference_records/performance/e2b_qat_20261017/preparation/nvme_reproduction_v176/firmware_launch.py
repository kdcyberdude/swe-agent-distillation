"""Fail closed unless Samsung's updater sees exactly the authorized physical SSD."""
import os
from pathlib import Path

EXPECTED = 'S7DPNJ0X136435N'
assert Path('/sys/class/nvme/nvme0/serial').read_text().strip() == EXPECTED
assert {p.name for p in Path('/dev').glob('nvme*')} == {'nvme0', 'nvme0n1'}
assert not Path('/dev/nvme1').exists() and not Path('/dev/nvme1n1').exists()
print('Authorized updater target: Samsung 990 PRO 4TB, serial ' + EXPECTED, flush=True)
print('Root SSD device nodes are absent. Running vendor binary directly; no reboot wrapper.', flush=True)
os.chdir('/root/fumagician')
os.execv('./fumagician', ['./fumagician'])
