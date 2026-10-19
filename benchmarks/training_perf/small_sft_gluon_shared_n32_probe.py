"""Retained32K primal bracket after both N32 compiler/resource gates pass."""
import hashlib
import inspect
import json
from pathlib import Path
import sys

import small_sft_forward_resources_probe as parent
from small_sft_query_resident_fit_probe import rewrite


if __name__=='__main__':
    source = rewrite(inspect.getsource(parent.main))
    edits = [
        ('import small_sft_query_resident_fit as candidate',
         'import small_sft_gluon_shared_n32 as implementation\n'
         '    import small_sft_gluon_shared_query as interface\n'
         '    from types import SimpleNamespace\n'
         "    candidate = SimpleNamespace(CONFIGS={'shared_n32':(64,32,8,512,False)}, native=interface.native,\n"
         '        source=implementation.source,\n'
         '        forward=lambda torch,q,k,v,case: implementation.forward(torch,q,k,v))'),
        ('native_max_absolute_error=float(error.abs().max()),',
         'native_max_absolute_error=float(error.abs().max()),\n'
         '                       native_max_error_over_reference_peak=float(error.abs().max()/reference.float().abs().max()),'),
        ("                row['kernel_resources'] = dict(registers=launch.n_regs, spills=launch.n_spills, shared_bytes=launch.metadata.shared)",
         "                row['kernel_resources'] = dict(registers=launch.n_regs, spills=launch.n_spills, shared_bytes=launch.metadata.shared)\n"
         "                row['cubin_sha256'] = hashlib.sha256(launch.asm['cubin']).hexdigest()\n"
         "                (args.output/'candidate.ptx').write_text(launch.asm['ptx'])"),
    ]
    for before,after in edits:
        assert source.count(before)==1,before
        source = source.replace(before,after,1)
    scope = {**vars(parent),'__doc__':__doc__}
    exec(compile(source,__file__+':probe','exec'),scope)
    scope['main']()
    import torch
    output = Path(sys.argv[sys.argv.index('--output')+1])
    report = json.loads((output/'result.json').read_text())
    assert set(report['cases'])=={'control_before','shared_n32','control_after'}
    for case in report['cases'].values():
        assert not case.get('failed') and case['finite']
        assert case['native_relative_L2']<=.01 and case['native_max_error_over_reference_peak']<=.10
        assert len(case['seconds'])==len(case['wall_seconds'])==7
    resources = report['cases']['shared_n32']['kernel_resources']
    assert resources==dict(registers=254,spills=0,shared_bytes=73728)
    allocator = torch.cuda.memory_stats()
    assert allocator['num_alloc_retries']==allocator['num_ooms']==0
    assert max(allocator[k] for k in ('allocated_bytes.all.peak','reserved_bytes.all.peak'))<=12*2**30
    arch = ''.join(map(str,report['capability']))
    artifacts = output.parent.parent
    offline = artifacts/'gluon-shared-N32-CPU-v2/offline'/('sm'+arch)
    proof = json.loads((offline/'result.json').read_text())
    assert proof['eligible_for_GPU'] and proof['original_MMA_work_preserved']
    report.update(passed=True,allocator=allocator,
        offline_cubin_sha256=hashlib.sha256((offline/'forward.cubin').read_bytes()).hexdigest(),
        scope='Full32K primal native-difference and seven event/wall samples bracketed by native controls. Actual JIT resources match admitted254regs/0spills/72KiB, original12GiB/noOOMretry gates. Exact matrix-work/source and CUBIN hashes retained; no FP32/gradient/model/quality/MFU qualification.')
    (output/'result.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
