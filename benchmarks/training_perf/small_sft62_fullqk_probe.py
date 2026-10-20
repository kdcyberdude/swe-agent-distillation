"""Reuse the actual-input primal oracle on SM89 with one declared native layout."""
from pathlib import Path

import small_sft62_frost_forward_probe as original
from small_sft62_sustained_worker import replace_exact


def source():
    text = Path(original.__file__).read_text()
    return replace_exact(text, [
        ("p.add_argument('--capture-job', type=Path, required=True)",
         "p.add_argument('--capture-job', type=Path, required=True)\n    p.add_argument('--case', choices=('q32-k32-d512','q32-k64-d256'), required=True)"),
        ('from small_sft62_frost_forward import forward', '''from small_sft62_fullqk_forward import forward as full_forward
    def forward(t, q, k, v):
        y, lse, launch = full_forward(t, q, k, v, case=a.case)
        resources = dict(registers=launch.n_regs, spills=launch.n_spills, shared_bytes=launch.metadata.shared)
        report['kernel_resources'] = resources
        if resources['spills'] or resources['shared_bytes'] > 101376:
            save()
            raise ValueError('Reject spilling or oversized native layout before timing')
        return y, lse'''),
        ('torch.cuda.set_device(0)', 'torch.cuda.set_device(2)'),
        ('torch.cuda.get_device_properties(0)', 'torch.cuda.get_device_properties(2)'),
        ('UUIDS[0].lower()', 'UUIDS[2].lower()'),
        ('torch.cuda.get_device_capability(0) != (12, 0)', 'torch.cuda.get_device_capability(2) != (8, 9)'),
        ("raise ValueError('Actual physical0 SM120 required')", "raise ValueError('Actual physical2 SM89 required')"),
        ('12*2**30/prop.total_memory, 0)', '12*2**30/prop.total_memory, 2)'),
        ("fixture_sha256=meta['sha256'], device=0,", "fixture_sha256=meta['sha256'], device=2, native_layout=a.case,"),
        ("torch.cuda.memory_stats(0)", "torch.cuda.memory_stats(2)"),
        ("No TF32 or BF16 reduced-precision accumulation.',", "No TF32 or BF16 reduced-precision accumulation; original native kernel equations, only M/N/R contraction layout changes.',"),
    ]).replace('vendor', 'candidate')


if __name__ == '__main__':
    exec(compile(source(), __file__+':probe', 'exec'), globals())
