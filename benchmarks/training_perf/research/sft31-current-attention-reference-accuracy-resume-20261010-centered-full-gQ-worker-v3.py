"""Held second-tile repeat localization; frozen V2 arithmetic, no automatic dispatch."""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import signal
import threading
import time
import types

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]
PREFIX = 'sft31-current-attention-reference-accuracy-resume-20261010-centered-full-gQ-'
ENTRY = Path(__file__).resolve(); PREP = HERE/(PREFIX+'preparation-v3.json')
AP = HERE/(PREFIX+'admitted-plan-v3.json')
JOB = 'sft31_current_attention_centered_full_gQ_resume_20261010_v3'
TILES = [{'row_id':[0,21,1298], 'heads':[20,24], 'queries':[1024,1924], 'KV_head':2, 'KV_stop':1924}]
COMPONENTS = ('native_Y','native_gQ','native_gK','native_gV','centered_FP32','centered_BF16')


def require(ok, message):
    if not ok: raise ValueError(message)


def repeat_metrics(torch, base, first, current):
    require(set(first) == set(current) == set(COMPONENTS), 'Exactly six retained same-operation components')
    metrics = {}; first_hash = first_numeric = None
    for name in COMPONENTS:
        previous, value = first[name], current[name]
        metric = base.errors(torch, value, previous, paired=True)
        require(metric['finite'] is True, 'Finite original floating repeat policy')
        prior_digest = base.represented_digest(previous, torch); digest = base.represented_digest(value, torch)
        metric.update(first_sha256=prior_digest, current_sha256=digest, exact_digest_repeat=digest == prior_digest)
        if digest != prior_digest and first_hash is None: first_hash = name
        if not metric['passed'] and first_numeric is None: first_numeric = name
        outliers = []
        if metric['first32_coordinate_outliers']:
            rms = float(previous.float().square().mean().sqrt().item())
            for index in metric['first32_coordinate_outliers']:
                reference = float(previous.float()[tuple(index)].item()); observed = float(value.float()[tuple(index)].item())
                outliers.append(dict(index=index, first=reference, current=observed, abs_difference=abs(observed-reference),
                                     unchanged_coordinate_limit=1e-6*(rms+abs(reference))))
        metric['significant_coordinate_outliers'] = outliers
        metric['scope'] = 'Unchanged errors(torch,current,first,paired=True):1e-6 relative L2 and RMS-plus-absolute coordinate policy, exact-zero check. Digest differences are diagnostics, never an independent error gate.'
        metrics[name] = metric
    return dict(metrics=metrics, floating_repeat_screen_pass=all(x['passed'] for x in metrics.values()),
        first_hash_differing_component=first_hash, first_significant_floating_failure_component=first_numeric,
        component_order=list(COMPONENTS), ordering_scope='First in the declared reporting order, not a temporal or causal internal stage.',
        internal_causal_stage='UNKNOWN')


def fork(body, replacements):
    original = body
    for old,new in replacements:
        require(body.count(old) == 1, 'Exact private V2 seam: '+old[:80])
        body = body.replace(old,new)
    inverse = body
    for old,new in reversed(replacements):
        require(inverse.count(new) == 1, 'Unambiguous private V2 inverse')
        inverse = inverse.replace(new,old)
    require(inverse == original, 'Whole private V2 function inverse')
    return body


def infrastructure(whole_start=None):
    preparation = json.loads(PREP.read_text()); ref = preparation['V2_worker']; data = Path(ref['path']).read_bytes()
    require(len(data) == ref['bytes'] <= 4*2**20 and hashlib.sha256(data).hexdigest() == ref['sha256'], 'Pinned stdlib frozen V2 infrastructure')
    V2 = types.ModuleType('frozen_V2_repeat_localization'); V2.__file__ = ref['path']
    exec(compile(data,ref['path'],'exec'),V2.__dict__)
    nodes = {n.name:ast.get_source_segment(data.decode(),n) for n in ast.parse(data).body if isinstance(n,ast.FunctionDef)}
    scope = dict(V2.__dict__,ENTRY=ENTRY,PREP=PREP,AP=AP,JOB=JOB,_whole_start=whole_start,repeat_metrics=repeat_metrics)
    scope['_operation_counts'] = dict(native_started=0,native_returned=0,centered_started=0,centered_returned=0)
    exec(compile(nodes['inherited_admission'],str(ENTRY)+':private_inherited_admission','exec'),scope)
    prior_inherited = scope['inherited_admission']
    def inherited_admission(D, source):
        function = prior_inherited(D,source)
        require(function.__globals__ is not D.__dict__, 'Private D binding only')
        function.__globals__['TILES'] = TILES
        return function
    scope['inherited_admission'] = inherited_admission
    admitted = fork(nodes['admission'], [('plan[\'cost\'][\'full_centered_gQ_calls_max\'] == 4', 'plan[\'cost\'][\'full_centered_gQ_calls_max\'] == 2')])
    exec(compile(admitted,str(ENTRY)+':private_second_tile_admission','exec'),scope)
    prior_admission = scope['admission']
    def admission(path,output,*,prepared_job=None):
        result = prior_admission(path,output,prepared_job=prepared_job)
        plan,D,_,_,_,_,budget = result
        closure = json.loads(D.small(plan['prior_V2_closure'],budget))
        prior = json.loads(D.small(plan['prior_V2_result'],budget)); receipt = json.loads(D.small(plan['prior_V2_receipt'],budget))
        require(closure['runtime_metadata_closure_passed'] is True and closure['actual_C0'] is False
                and closure['status'] == 'ACTUAL_C1_REPEAT_GATE_FAILURE_SOURCE_RUNTIME_METADATA_CLOSED_ALL_QUALIFICATION_HELD'
                and all(closure['checked'].values()) and not any(closure['qualification'].values())
                and closure['evidence']['result'] == plan['prior_V2_result'] and closure['evidence']['receipt'] == plan['prior_V2_receipt']
                and closure['evidence']['worker'] == plan['V2_worker'] and receipt['exit_code'] == 1
                and prior['primary_error'] == 'ValueError: Exact native and full centered two-repeat identity'
                and prior['flags_restored'] is prior['owned_allocator_cleanup_pass'] is True
                and not prior['secondary_cleanup_errors'] and not any(prior['qualification'].values()), 'Retained actual V2 C1 source/runtime closure, not a new C0 qualification')
        first = prior['cases'][:2]
        require(len(prior['cases']) == 3 and [c['repeat'] for c in first] == [0,1]
                and all(c['row_id'] == [0,1,989] for c in first)
                and first[0]['original_native_same_call_sha256'] == first[1]['original_native_same_call_sha256']
                and all(first[0]['centered_outputs'][n]['full_tile_sha256'] == first[1]['centered_outputs'][n]['full_tile_sha256'] for n in ('FP32','BF16'))
                and plan['tiles'] == TILES and plan['cost']['retained_repeat_tensor_bytes_max'] == 52625408,
                'First-tile two repeats reused explicitly; only second original tile/four calls admitted')
        return result
    scope['admission'] = admission
    tile = fork(nodes['run_tile'], [
        ('    with torch.enable_grad():', "    _operation_counts['native_started'] += 1\n    require(_operation_counts['native_started'] <= 2, 'Native call cap2')\n    with torch.enable_grad():"),
        ('        gradients = torch.autograd.grad(public, (q, k, v), incoming)', "        gradients = torch.autograd.grad(public, (q, k, v), incoming)\n        _operation_counts['native_returned'] += 1"),
        ('        centered, footprint, sums = candidate.centered_gQ(q, k, v, incoming, start, 1.0)',
         "        _operation_counts['centered_started'] += 1\n        require(_operation_counts['centered_started'] <= 2, 'Centered call cap2')\n        centered, footprint, sums = candidate.centered_gQ(q, k, v, incoming, start, 1.0)\n        _operation_counts['centered_returned'] += 1"),
        ('return dict(row_id=tile[\'row_id\']', 'result = dict(row_id=tile[\'row_id\']'),
        ("hybrid_scope='Native gK/gV plus manual-P gQ are diagnostic only; a shared forward derivative has not been established.')",
         "hybrid_scope='Native gK/gV plus manual-P gQ are diagnostic only; a shared forward derivative has not been established.')\n        tensors = dict(zip(('native_Y','native_gQ','native_gK','native_gV','centered_FP32','centered_BF16'),\n            (public.detach(), gradients[0].detach(), gradients[1].detach(), gradients[2].detach(), centered.detach(), emitted.detach())))\n        return result, tensors")])
    exec(compile(tile,str(ENTRY)+':private_retained_tile','exec'),scope)
    begin = "        for index, tile in enumerate(plan['tiles']):"
    end = "        report.update(status='CENTERED_FULL_gQ_DIAGNOSTIC_COMPLETE_ALL_QUALIFICATION_HELD'"
    body = nodes['run']; old_loop = body[body.index(begin):body.index(end)]
    new_loop = """        first = tensors = None
        for index, tile in enumerate(plan['tiles'], start=1):
            target = next(x for x in higher['rows'] if x['row_id'] == tile['row_id'])
            old = [x for x in retained['cases'] if x['row_id'] == tile['row_id']]
            require(len(old) == 2 and old[0]['FP32_incoming_sha256'] == old[1]['FP32_incoming_sha256'], 'Original exact incoming repeats')
            for repeat in range(2):
                result, tensors = run_tile(torch, native, candidate, base, base_source, D, selected, full, full_reference, whole_rms,
                    tile, buffers[f'{index}.gQ'], target, old[repeat])
                result['repeat'] = repeat
                report['cases'].append(result)
                if first is not None:
                    report['repeat_localization'] = repeat_metrics(torch,base,first,tensors)
                else:
                    first = tensors
            first = tensors = None
        report['first_tile_reused_evidence'] = dict(closure=plan['prior_V2_closure'], result=plan['prior_V2_result'],
            receipt=plan['prior_V2_receipt'], actual_prior_C1=True, new_GPU_calls=0, whole_two_tile_qualification=False)
"""
    run = fork(body, [(old_loop,new_loop),
        ("report = dict(status='FAILED_CENTERED_FULL_gQ_SCREEN', qualification=QUALIFICATION, cases=[], secondary_cleanup_errors=[])",
         "report = dict(status='FAILED_CENTERED_FULL_gQ_SCREEN', qualification=QUALIFICATION, cases=[], secondary_cleanup_errors=[])\n    report['actual_operation_counts'] = _operation_counts\n    report['count_scope'] = 'Started before each operation; returned after native three-input VJP or centered wrapper returns. Kernel execution before an internal wrapper failure may be unknown. Counts retained on caught failures; hard watchdog exits may leave report absent.'"),
        ('began = time.monotonic(); done = threading.Event();', 'began = _whole_start; done = threading.Event();'),
        ("status='CENTERED_FULL_gQ_DIAGNOSTIC_COMPLETE_ALL_QUALIFICATION_HELD', full_native_calls=4, full_centered_gQ_calls=4,",
         "status='SECOND_TILE_REPEAT_LOCALIZATION_COMPLETE_ALL_QUALIFICATION_HELD', full_native_calls=2, full_centered_gQ_calls=2,"),
        ("scope='Two original four-head tiles, each native then new manual-P centered gQ, twice. No timing comparison, full outer backward, learner update or qualification.'",
         "scope='Second original four-head tile only, native and unchanged centered gQ twice; both results retained before component-wise floating repeat diagnostics. First-tile V2 C1 evidence reused, not rerun or promoted. No training/performance qualification.'"),
        ('full = buffers = reference_buffers = full_reference = whole_rms = cpu = None',
         'full = buffers = reference_buffers = full_reference = whole_rms = cpu = first = tensors = None')])
    exec(compile(run,str(ENTRY)+':private_second_tile_run','exec'),scope)
    scope['_private_run_source'] = run
    scope['_private_tile_source'] = tile
    return scope


def admission(path,output,*,prepared_job=None):
    return infrastructure()['admission'](path,output,prepared_job=prepared_job)


def run(path,output):
    began = time.monotonic(); done = threading.Event()
    # Whole V3 wall cap also covers source factory work before the inherited body.
    threading.Thread(target=lambda:(done.wait(60) or os._exit(124)),daemon=True).start()
    try: infrastructure(began)['run'](path,output)
    finally: done.set(); signal.alarm(0)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--run',action='store_true'); parser.add_argument('--plan',type=Path); parser.add_argument('--output',type=Path); args = parser.parse_args()
    if not args.run: print('{"default_off":true,"framework_GPU_calls":0,"payload_bytes_read":0}')
    else: run(args.plan,args.output)
