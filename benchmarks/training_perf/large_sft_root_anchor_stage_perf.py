"""Unhashed stage screen, conditional on the closed root/gradient debug proof.

Same cache, allocator, native operation and gradient controls. Packet event
spans include cache copies/waits/replay; these proxies do not establish MFU.
"""
import hashlib
import json
from pathlib import Path

try:
    from . import large_sft_root_anchor_stage_probe_v3 as parent
    from .large_sft_connection_stage_probe import packet_profile
except ImportError:
    import large_sft_root_anchor_stage_probe_v3 as parent
    from large_sft_connection_stage_probe import packet_profile


def validate_settings(plan):
    assert plan['physical_gpu']==3 and plan['selected_layer_indices']==list(range(20,29))
    assert plan['worker_seconds']==600 and plan['host_bound_GiB']==64 and plan['updates']==0
    assert plan['root_anchor_stride']==3 and plan['root_hash_debug'] is False and plan['connections']==8
    reference=plan['root_anchor_debug_admission'];path=Path(reference['path'])
    assert hashlib.sha256(path.read_bytes()).hexdigest()==reference['sha256']
    proof=json.loads(path.read_text())
    assert proof['admitted_for_unhashed_stage_screen'] and proof['actual_forward_root_hashes_exact']==3456
    assert proof['per_document_BF16_gradient_tensors_exact']==408 and not proof['full_model_memory_admitted']
    return plan


def profiles(samples):
    expected={(r,d,p,s) for r in (0,1) for d in range(6) for p in ('forward','backward') for s in range(0,32212,1024)}
    assert len(samples)==768 and {(r['repetition'],r['document'],r['phase'],r['start']) for r in samples}==expected
    rows=[]
    for row in samples:
        first,last=row['events'];assert first.query() and last.query()
        rows.append({**{k:v for k,v in row.items() if k!='events'},'CUDA_stream_span_seconds':first.elapsed_time(last)/1000})
    return dict(samples=rows,methods_restored=True,debug_root_hashes_executed=False,actual_SFT_FLOPs_credited=0)


def source():
    original=parent.source()
    changes=[
        ('        with anchors.binding(debug=True) as binding:worker.run(plan,args.output)',
         '        with _packet_profile(torch,worker.parent.parent.mixed.Stage,worker.parent.memory) as samples:\n'
         '            with anchors.binding(debug=False) as binding:worker.run(plan,args.output)'),
        ("sum(r['root_byte_hash_checks'] for r in binding['contexts'])==3456","sum(r['root_byte_hash_checks'] for r in binding['contexts'])==0"),
        ("    report=worker.base.read(args.output/'result.json');assert report['complete'] and report['passed']",
         "    report=worker.base.read(args.output/'result.json');assert report['complete'] and report['passed']\n"
         "    report['root_anchor_packet_profile']=_profiles(samples)"),
        ("schema='large_sft_root_anchor_stage_debug_v2'","schema='large_sft_root_anchor_stage_perf_v1'"),
        ('debug_hashes_preclude_performance_claim=True','debug_hashes_preclude_performance_claim=False'),
    ]
    changed=original
    for before,after in changes:
        assert changed.count(before)==1,before
        changed=changed.replace(before,after,1)
    inverse=changed
    for before,after in reversed(changes):inverse=inverse.replace(after,before,1)
    assert inverse==original
    return changed


scope={**parent.main.__globals__,'__file__':__file__,'__doc__':__doc__,
    'validate_settings':validate_settings,'_packet_profile':packet_profile,'_profiles':profiles}
exec(compile(source(),__file__+':same_stage_without_root_hash_copies','exec'),scope)
main=scope['main']


if __name__=='__main__':main()
