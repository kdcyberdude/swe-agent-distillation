"""Prepare a guarded q3 composition only after independent operation closure."""
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
CODE = ROOT / 'benchmarks/training_perf'


def write(path, value):
    text = json.dumps(value,indent=2)+'\n'
    if path.exists():
        assert path.read_text()==text,path
    else:
        with path.open('x') as stream:
            stream.write(text)


if __name__ == '__main__':
    helper_path = HERE.parent / 'MTP2_M32_current_v502_cache/prepare.py'
    spec = importlib.util.spec_from_file_location('exact_derivation', helper_path)
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    read, sha = helper.read, helper.sha
    retained = read(HERE / 'complete_operation_retention.json')
    assert retained['passed']
    closed = read(HERE / 'closed_operations_v502_cache.json')
    parent = read(HERE.parent / 'query3_M32_v502_cache/closed_operations_v502_cache.json')
    mixed = read(HERE.parent / 'query3_M32_mixed_v502_cache/complete_operation_retention.json')
    assert mixed['passed']
    selected = {}
    for arch in ('sm120', 'sm89'):
        row = next(r for r in closed['per_architecture'] if r['architecture'] == arch)
        prior = next(r for r in parent['per_architecture'] if r['architecture'] == arch)
        assert row['operation_numerical_passed'] and prior['operation_numerical_passed']
        assert row['numerical_CPU']['fresh_FP64_tail_agrees']
        assert row['numerical_CPU']['complete_numerical_gate_passed']
        assert row['count128_requires_both_original_and_current_gate']
        # Reuse the declared out-of-range controls. Count128 must pass both cohorts.
        selected[arch] = sorted(set(row['shortlisted_context_counts']) |
            {count for count in prior['shortlisted_context_counts'] if count < 95})
        assert selected[arch]
    selection = dict(qualified_context_counts=selected, threshold_native_over_candidate=1.10,
        both_warm_and_evicted_required=True, count128_requires_both_cohorts=True,
        source_sha256={str(p):sha(p) for p in (HERE/'complete_operation_retention.json',
            HERE/'closed_operations_v502_cache.json',
            HERE.parent/'query3_M32_v502_cache/closed_operations_v502_cache.json',
            HERE.parent/'query3_M32_mixed_v502_cache/complete_operation_retention.json')},
        operation_qualified=True, model_witness_passed=False, serving_trial_admitted=False,
        task_quality_qualified=False)
    write(HERE/'shortlist_v502_cache.json',selection)
    counts = {(12, 0):tuple(selected['sm120']), (8, 9):tuple(selected['sm89'])}
    prefix = '\nQUALIFIED_QUERY3_COUNTS = ' + repr(counts) + '\n'
    derivations = [helper.derive(CODE/'inference_adk_qat_query5_policy.py',
        CODE/'inference_adk_qat_query3_policy.py', [
            ('def wrap(native, prefill, query5):', prefix+'\ndef wrap(native, prefill, query5, query3):'),
            ('            if maximum >= 64 or eligible_q5:',
             '            eligible_q3 = (forward.query3_enabled and maximum == 3 and\n'
             "                any(len(kwargs['seqused_k']) in counts for counts in QUALIFIED_QUERY3_COUNTS.values()))\n"
             '            if maximum >= 64 or eligible_q5 or eligible_q3:'),
            ('                    if device_capability(q) == (12, 0):',
             '                    capability = device_capability(q)\n'
             "                    contexts = len(kwargs['seqused_k'])\n"
             '                    if eligible_q3 and contexts in QUALIFIED_QUERY3_COUNTS.get(capability, ()):\n'
             '                        forward.query3_selected_calls += 1\n'
             '                        forward.query3_shape_calls[contexts] = forward.query3_shape_calls.get(contexts, 0) + 1\n'
             '                        return query3(**kwargs)\n'
             '                    if eligible_q5 and capability == (12, 0):'),
            ('    return forward\n',
             '    forward.query3_enabled = True\n'
             '    forward.query3_selected_calls = 0\n'
             '    forward.query3_shape_calls = {}\n'
             '    return forward\n'),
        ])]
    extra_import = '\nimport inference_adk_qat_query3_tile as query3\n'
    extra_guard = (f"QUERY3_HELPER_SHA = {sha(CODE/'inference_adk_qat_query3_tile.py')!r}\n"
        f"QUERY3_SELECTION_SHA = {sha(HERE/'shortlist_v502_cache.json')!r}\n"
        "if hashlib.sha256(Path(query3.__file__).read_bytes()).hexdigest() != QUERY3_HELPER_SHA:\n"
        "    raise ValueError('Require the independently closed three-query helper')\n\n")
    extra_header = """
print(json.dumps(dict(type='native_query3_reuse_policy', pid=os.getpid(), default_enabled=True,
    qualified_context_counts={str(cap):list(counts) for cap,counts in policy.QUALIFIED_QUERY3_COUNTS.items()},
    max_query_length=3, global_head_size=512, query_heads=8, KV_heads=1, block_size=16,
    query_tile=32, num_warps=4, helper_sha256=QUERY3_HELPER_SHA,
    selection_sha256=QUERY3_SELECTION_SHA,
    policy_source_sha256=hashlib.sha256(Path(policy.__file__).read_bytes()).hexdigest(),
    source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())), flush=True)

"""
    extra_methods = """

    def query3_attention_policy(self):
        import torch
        prop = torch.cuda.get_device_properties(self.device)
        counts = policy.QUALIFIED_QUERY3_COUNTS.get((prop.major, prop.minor), ())
        return dict(installed=prefill.triton_attn.unified_attention is _FORWARD and prefill._FORWARD is _FORWARD,
            enabled=_FORWARD.query3_enabled, prefill_enabled=_FORWARD.enabled,
            effective_enabled=_FORWARD.enabled and _FORWARD.query3_enabled and bool(counts),
            selected_calls=_FORWARD.query3_selected_calls,
            selected_context_counts=dict(_FORWARD.query3_shape_calls),
            qualified_context_counts=list(counts), helper_sha256=QUERY3_HELPER_SHA,
            selection_sha256=QUERY3_SELECTION_SHA,
            policy_source_sha256=hashlib.sha256(Path(policy.__file__).read_bytes()).hexdigest(),
            worker_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            actual_UUID=str(prop.uuid), capability=[prop.major, prop.minor])

    def set_query3_attention_policy(self, enabled):
        if type(enabled) is not bool:
            raise ValueError('Require an explicit Boolean witness mode')
        _FORWARD.query3_enabled = enabled
        _FORWARD.query3_selected_calls = 0
        _FORWARD.query3_shape_calls.clear()
        _FORWARD.selected_calls = 0
        return self.query3_attention_policy()
"""
    original_worker = CODE/'inference_adk_qat_mtp_query5_worker.py'
    new_worker = CODE/'inference_adk_qat_mtp_query3_worker.py'
    derivations.append(helper.derive(original_worker,new_worker,[
        ('import inference_adk_qat_query5_policy as policy',
         'import inference_adk_qat_query3_policy as policy'+extra_import),
        ('_FORWARD = policy.wrap(',extra_guard+'_FORWARD = policy.wrap('),
        ('query5.build(prefill._NATIVE))','query5.build(prefill._NATIVE), query3.build(prefill._NATIVE))'),
        ('class MtpQuery5WorkerExtension',extra_header+'class MtpQuery3WorkerExtension'),
        ('        _FORWARD.query5_shape_calls.clear()',
         '        _FORWARD.query5_shape_calls.clear()\n'
         '        _FORWARD.query3_selected_calls = 0\n'
         '        _FORWARD.query3_shape_calls.clear()'),
        ('        return self.query5_attention_policy()\n',
         '        return self.query5_attention_policy()\n'+extra_methods),
    ]))
    derivations.append(helper.derive(CODE/'test_inference_adk_qat_query5_policy.py',
        CODE/'test_inference_adk_qat_query3_policy.py',[
            ('import inference_adk_qat_query5_policy as policy',
             'import inference_adk_qat_query3_policy as policy'),
            ("function('native'), function('prefill'), function('query5'))",
             "function('native'), function('prefill'), function('query5'), function('query3'))"),
            ('def test_guard_matches_independently_audited_shortlist():',
             'def test_original_q5_guard_matches_independently_audited_shortlist():'),
        ]))
    dispatch = CODE/'test_inference_adk_qat_query3_dispatch.py'
    if dispatch.exists():
        assert dispatch.read_text()==(HERE/'dispatch_tests.py').read_text()
    else:
        with dispatch.open('x') as stream:
            stream.write((HERE/'dispatch_tests.py').read_text())
    cpu = CODE/'inference_adk_qat_mtp_query3_cpu.py'
    extra_cpu = """        q3off = extension.set_query3_attention_policy(False)
        q3on = extension.set_query3_attention_policy(True)
        assert q3off['installed'] and q3on['installed']
        assert not q3off['enabled'] and q3on['enabled']
        assert not q3on['effective_enabled'] and not q3on['selected_calls']
        assert q3on['qualified_context_counts']==[]
"""
    derivations.append(helper.derive(CODE/'inference_adk_qat_mtp_query5_cpu.py',cpu,[
        ('inference_adk_qat_mtp_query5_cpu.py','inference_adk_qat_mtp_query3_cpu.py'),
        ('inference_adk_qat_mtp_query5_worker','inference_adk_qat_mtp_query3_worker'),
        ('MtpQuery5WorkerExtension','MtpQuery3WorkerExtension'),
        ('inference_adk_qat_query5_policy.py','inference_adk_qat_query3_policy.py'),
        ("'inference_adk_qat_query5_tile.py')",
         "'inference_adk_qat_query5_tile.py','inference_adk_qat_query3_tile.py')"),
        ('MTP4_M32_query5_joint_CPU_v350','MTP2_M32_query3_joint_CPU_v502_cache'),
        ('MTP-M32-query5-CPU-v350','MTP2-M32-query3-CPU-v502-cache'),
        ('num_speculative_tokens=4','num_speculative_tokens=2'),
        ("runtime['drafts']==4","runtime['drafts']==2"),
        ("        assert extension.prefill_attention_policy()['enabled']",
         extra_cpu+"        assert extension.prefill_attention_policy()['enabled']"),
        ('fixture_runtime=runtime,query5_fixture_policy=qon,',
         'fixture_runtime=runtime,query5_fixture_policy=qon,query3_fixture_policy=q3on,'),
    ]))
    report = dict(passed=True,derivations=derivations,
        original_q5_prefill_local_and_native_paths_preserved=True,
        unchanged_kernel_and_MTP_observers=True, qualified_context_counts=selected,
        numerical_and_timing_shortlist_pinned=True, model_or_serving_admitted=False,
        scope='Only a guarded q3 host branch and diagnostic counters are added. '
              'Original arithmetic, all existing q5/prefill/local predicates, MTP hooks and controls remain. '
              'CPU regression/import and native model output/stop/work witnesses are still mandatory.')
    write(HERE/'policy_derivation.json',report)
    print(json.dumps(dict(prepared=True,qualified_context_counts=selected,model_admitted=False)))
