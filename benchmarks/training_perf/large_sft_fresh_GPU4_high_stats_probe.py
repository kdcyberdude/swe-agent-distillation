"""Actual high-plane word proof and composed forward/backward cost screen."""
import inspect
from types import SimpleNamespace
try:
    from . import large_sft_fresh_GPU4_pending_KV_probe as parent
    from . import large_sft_fresh_GPU4_high_stats_frame as candidate
except ImportError:
    import large_sft_fresh_GPU4_pending_KV_probe as parent
    import large_sft_fresh_GPU4_high_stats_frame as candidate
DIAGNOSTIC_JOB=parent.DIAGNOSTIC_JOB
metadata=parent.metadata;capture=parent.capture
TIMING_SEAMS=(
    ('    for start in range(0,total,1024):','    torch.cuda.synchronize();forward_began=time.monotonic()\n    for start in range(0,total,1024):'),
    ('    frame.begin_backward();torch.cuda.synchronize()',
     '    torch.cuda.synchronize();forward_seconds=time.monotonic()-forward_began\n    frame.begin_backward();torch.cuda.synchronize()'),
    ('return dict(backward_seconds=seconds,extra_peak_allocated_bytes=extra)',
     'return dict(forward_seconds=forward_seconds,backward_seconds=seconds,extra_peak_allocated_bytes=extra)'))
SEAMS=(
    ("    assert plan['minimum_backward_speedup']==1.10 and plan['minimum_GPU4_projected_saving_seconds']==1.25",
     "    assert plan['minimum_GPU4_total_service_saving_seconds']==1.25 and plan['cost_scope']=='forward_plus_backward'"),
    ('                    actual,proof=execute(torch,candidate.provider,q,k,v,incoming)',
     '                    high,high_proof=execute(torch,candidate.high_provider,q,k,v,incoming)\n'
     '                    high_words=compare(torch,reference,high)\n'
     "                    assert all(row['changed_BF16_words']==0 for row in high_words.values()),'High-only exporter changed represented gradients'\n"
     '                    del high\n'
     '                    actual,proof=execute(torch,candidate.provider,q,k,v,incoming)'),
    ('                        native_comparison=comparison,all_forward_and_FP32_statistics_words_exact=True)',
     '                        native_comparison=comparison,high_only_word_checks=high_words,high_only_lifetime=high_proof,\n'
     '                        all_forward_and_FP32_statistics_words_exact=True)'),
    ("                        n=timing['native']['backward_seconds'];c=timing['candidate']['backward_seconds']",
     "                        n=timing['native']['backward_seconds'];c=timing['candidate']['backward_seconds']\n"
     "                        nf=timing['native']['forward_seconds'];cf=timing['candidate']['forward_seconds']"),
    ('                            projected_12_global_docs_saving_seconds=(n-c)*12)',
     '                            projected_12_global_docs_saving_seconds=(n-c)*12,forward_speedup=nf/cf,\n'
     '                            projected_12_global_docs_total_service_saving_seconds=(nf+n-cf-c)*12)'),
    ("prospective_cost_gate_passed=all(row['speedup']>=1.10 for row in report['performance']) and\n"
     "                min(row['projected_12_global_docs_saving_seconds'] for row in report['performance'] if row['physical_gpu']==4)>=1.25",
     "prospective_cost_gate_passed=all(row['native']['forward_seconds']>=row['candidate']['forward_seconds'] and\n"
     "                row['native']['backward_seconds']>=row['candidate']['backward_seconds'] for row in report['performance']) and\n"
     "                min(row['projected_12_global_docs_total_service_saving_seconds'] for row in report['performance'])>=1.25"),
    ('No transport, actual model contention, model memory or training-quality claim.',
     'High-only exporter full forward/gradient/statistics words also match current. Cost scope is paired forward plus backward, with each phase nonregressing. No transport, actual model contention, model memory or training-quality claim.'))


def change(original,seams):
    changed=original
    for before,after in seams:assert changed.count(before)==1,before;changed=changed.replace(before,after,1)
    restored=changed
    for before,after in reversed(seams):restored=restored.replace(after,before,1)
    assert restored==original
    return changed


timing_scope=dict(vars(parent.parent));exec(compile(change(inspect.getsource(parent.parent.backward),TIMING_SEAMS),__file__+':timed_both_phases','exec'),timing_scope)
backward=timing_scope['backward']
scope={**parent.scope,'candidate':SimpleNamespace(parent=candidate.parent,provider=candidate.provider,high_provider=candidate.high_provider),'backward':backward}
exec(compile(change(parent.source(),SEAMS),__file__+':same_fixed_FP64_and_explicit_combined_cost','exec'),scope)
main=scope['main']
if __name__=='__main__':main()
