"""Default-off original six-batch successor; exact private Adam1 installer inverse."""
import ast
import linecache
from pathlib import Path

BASE = Path(__file__).with_name("sft31-current-attention-centered-BF16-training-resume-20261010-installer-v1.py")
BATCH_SHA = ("7b41825e25280365bc0e011f4558ce0fd17dfd2bfcefb95f90c6132e45f928c3", "38c3660e5c425f36664aff76307ed36ac7d990648037bd1a2ca7b125334316d0", "8f87807fa42f37ff03854ad1965edab2abdfbef9f0ebf5d1b8d81fe7b3eda203", "8c2bdbda3ff5ae892e2e59b02602e5b418ae4a179f46d02db4df56dd4bb25fa6", "d42b2a32d6ffd6c543c88b229aec6c8e0003831a97987615bb5409e168713310", "3241361395b50c0e829eba1acdfb6a05491a93de27d8e7f70df59fc9b626b9e0")
BATCH_TARGETS = (417,432,377,374,409,356)


def change(source, seams):
    changed = source
    for before,after in seams:
        if changed.count(before) != 1 or after in changed: raise ValueError("One exact original6 seam")
        changed=changed.replace(before,after,1)
    inverse=changed
    for before,after in reversed(seams):
        if inverse.count(after) != 1: raise ValueError("One exact original6 inverse")
        inverse=inverse.replace(after,before,1)
    if inverse != source: raise ValueError("Whole original6 source inverse")
    ast.parse(changed)
    return changed

STEP_BEFORE = '    def set_step(self, repetition, batch_index, batch_sha, initial_sha, targets):\n        require(self.step == 0 and self.active is None and repetition == 1 and batch_index == 0\n                and targets == 417 and len(batch_sha) == len(initial_sha) == 64,\n                "Original genuine Adam1/batch0 after warmup/reset")\n        require(self.calls[0] == {"forward":{"local":100,"global":20},\n                                  "backward":{"local":50,"global":10}}, "Full original warmup and outer replay")\n        self.step, self.batch = 1, (batch_sha,initial_sha,targets)\n'
STEP_AFTER = '    def set_step(self, repetition, batch_index, batch_sha, initial_sha, targets):\n        require(self.active is None and repetition == self.step + 1 and 1 <= repetition <= 6\n                and batch_index == repetition - 1 and targets == BATCH_TARGETS[batch_index]\n                and batch_sha == BATCH_SHA[batch_index] and len(initial_sha) == 64,\n                "Exact original six batches, monotonic genuine Adam markers")\n        require(self.calls[self.step] == {"forward":{"local":100,"global":20},\n                                          "backward":{"local":50,"global":10}},\n                "Full prior warmup or productive forward/replay/backward before next Adam marker")\n        require(self.step == 0 or self.initial_sha == initial_sha, "Rank-specific common initial220 unchanged")\n        self.step, self.batch, self.initial_sha = repetition, (batch_sha,initial_sha,targets), initial_sha\n'
SEAMS = (
    ('for step in (0,1)', 'for step in range(7)'),
    ('        self.batch = None', '        self.batch = None\n        self.initial_sha = None'),
    (STEP_BEFORE, STEP_AFTER),
    ('self.step == 1 and self.calls == {0:expected,1:expected} and self.restored == 360',
     'self.step == 6 and self.calls == {step:expected for step in range(7)} and self.restored == 1260'),
    ('dict(forward_mm=20160,backward_mm=44160,FP32_output_mm=64320,\n                    BF16_input_mm=64320,analytic_one_key_rows=3840,KV_group_adds=8640,outer_KV_adds=6720)',
     'dict(forward_mm=70560,backward_mm=154560,FP32_output_mm=225120,\n                    BF16_input_mm=225120,analytic_one_key_rows=13440,KV_group_adds=30240,outer_KV_adds=23520)'),
    ('New manual warm+Adam1:240FW/120VJP/360regions, not old nested SDPA counts',
     'New manual warm+Adam6:840FW/420VJP/1260regions, no inherited SDPA counts'),
    ('Original50local/10global warm/replay/update1 manual ledger',
     'Original50local/10global warm/replay/sixupdate manual ledger'),
)
EFFECTIVE_SOURCE = change(BASE.read_text(), SEAMS)
_filename = str(Path(__file__).resolve()) + ":private_original6"
linecache.cache[_filename] = (len(EFFECTIVE_SOURCE), None, EFFECTIVE_SOURCE.splitlines(keepends=True), _filename)
_namespace = {"__file__":str(BASE), "__name__":__name__ + ".private", "BATCH_SHA":BATCH_SHA, "BATCH_TARGETS":BATCH_TARGETS}
exec(compile(EFFECTIVE_SOURCE,_filename,"exec"),_namespace)
Owner, build, install, flags, restore_flags = (_namespace[name] for name in ("Owner","build","install","flags","restore_flags"))
