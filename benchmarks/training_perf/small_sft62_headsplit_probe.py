"""The original actual-input SM89 FP64/full-T screen for one admitted G2 kernel."""
import small_sft62_fullqk_probe as original
from small_sft62_sustained_worker import replace_exact


def source():
    return replace_exact(original.source(), [
        ('from small_sft62_fullqk_forward import forward as full_forward',
         'from small_sft62_headsplit_forward import forward as implementation\n'
         '    def full_forward(t,q,k,v,case):return implementation(t,q,k,v)'),
        ("choices=('q32-k32-d512','q32-k64-d256')", "choices=('G2-M64-N64',)"),
        ("    sys.path.insert(0, str(HERE/'research'))",
         "    if not read(a.CPU_job/'worker/result.json')['eligible_for_GPU']:\n"
         "        raise ValueError('Original successful no-spill offline resource gate required')\n"
         "    sys.path.insert(0, str(HERE/'research'))"),
        ("        report['kernel_resources'] = resources",
         "        report['kernel_resources'] = resources\n"
         "        report['actual_cubin_sha256'] = hashlib.sha256(launch.asm['cubin']).hexdigest()\n"
         "        if report['actual_cubin_sha256'] != read(a.CPU_job/'worker/result.json')['cubin_sha256']:\n"
         "            save()\n"
         "            raise ValueError('Exact admitted offline CUBIN bytes required before evaluation')"),
        ('only M/N/R contraction layout changes', 'two D256 warp groups, Q128register/128shared, eight joint PV fragments; full D512 work retained')])


if __name__ == '__main__':
    exec(compile(source(), __file__+':probe', 'exec'), globals())
