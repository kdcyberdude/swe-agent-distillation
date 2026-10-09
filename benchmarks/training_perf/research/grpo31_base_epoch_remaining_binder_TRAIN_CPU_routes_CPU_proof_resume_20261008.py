"""Unique append-only earned CPU routes using original strict admission guards."""
import ast
import copy
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import sys
import time

import grpo31_base_epoch_remaining_binder_TRAIN_CPU_routes_prepare_resume_20261008 as helper
import grpo31_base_epoch_remaining_binder_TRAIN_readout_v3_resume_20261008 as reader


def main():
    began = time.monotonic(); os.sched_setaffinity(0, {46}); resource.setrlimit(resource.RLIMIT_AS, (2 * 2**30, 2 * 2**30))
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('CPU route proof110s'))); signal.alarm(110)
    checks = []
    def check(name, value):
        if not value: raise AssertionError(name)
        checks.append({'name': name, 'PASS': True})
    def reject(name, call):
        try: call()
        except (ValueError, KeyError, TypeError): check(name, True)
        else: raise AssertionError(name)
    proof1 = helper.HERE / 'grpo31-base-remaining-independent-TRAIN-reader-resume-20261008-CPU-proof-v1.json'
    prepared = helper.values(proof1); prefix = reader.supervisor.names(0); table = {}; hashes = {}
    def link(name):
        path = str(helper.HERE / ('SYNTHETIC_EARNED_ROUTE_' + name + '_NO_ACTUAL.json'))
        hashes[path] = hashlib.sha256(path.encode()).hexdigest(); table[path] = {'SYNTHETIC_ONLY': True}
        return {'path': path, 'sha256': hashes[path]}
    links = {'root_source_admission': link('review'), 'GPU_manifest': link('GPU_mf'), 'GPU_admitted_plan': link('GPU_plan')}
    observer = link('observer'); chunk = link('chunk')
    globals_ = reader.admission.__globals__; saved = {key: globals_[key] for key in ('read', 'sha', 'pinned')}
    paths = []
    try:
        globals_.update(read=lambda path: table[str(path)], sha=lambda path: hashes[str(path)],
            pinned=lambda pin: table[pin['path']] if hashes[pin['path']] == pin['sha256'] else (_ for _ in ()).throw(ValueError('Pin mismatch')))
        for mode, cpu in prepared.items():
            prep = helper.HERE / (prefix + '-readout-' + mode + '-preparation-v3.json'); table[str(prep)] = cpu
            hashes[str(prep)] = hashlib.sha256(json.dumps(cpu, sort_keys=True).encode()).hexdigest()
            ranges = [(None, None)] if mode == 'audit' else [(index, start) for index in range(6)
                for start in (range(0, 60, 8) if mode == 'chunk' else [None])]
            for index, start in ranges:
                additions = dict(links)
                if mode != 'audit': additions.update(observer_audit=observer, attempt_index=index)
                if mode == 'chunk': additions.update(call_start=start, call_count=min(8, 60 - start))
                if mode == 'join': additions['CURRENT_chunks'] = [chunk]
                sources = dict(cpu['source_sha256'], **{str(prep): hashes[str(prep)]})
                sources.update({value['path']: value['sha256'] for value in additions.values() if isinstance(value, dict)})
                if mode == 'join': sources[chunk['path']] = chunk['sha256']
                hashes.update(sources)
                spec = dict(cpu, default_off=False, dispatch_admitted=True, source_sha256=sources, **additions)
                path = reader.actual_path(spec, mode, 0); paths.append(str(path))
                reader.admission(spec, path, mode, 0)
                check('actual strict unique earned route ' + mode + '/' + str(index) + '/' + str(start), True)
                wrong = path.with_name(path.name.replace('-v4.json', '-v3.json'))
                reject('strict CPU rejects superseded route ' + mode + '/' + str(index) + '/' + str(start), lambda: reader.admission(spec, wrong, mode, 0))
        check('all55 original K6 audit/chunk/join plans retain unique append-only paths', len(paths) == 55 and len(set(paths)) == 55)
        reject('CPU attempt bool cannot alias earned index1', lambda: reader.actual_path({'attempt_index': True}, 'join', 0))
        reject('CPU chunk unaligned range rejected before witness reads', lambda: reader.actual_path({'attempt_index': 0, 'call_start': 1, 'call_count': 8}, 'chunk', 0))
        reject('CPU chunk count cannot exceed8', lambda: reader.actual_path({'attempt_index': 0, 'call_start': 0, 'call_count': 9}, 'chunk', 0))
        reject('CPU unknown original attempt6 rejected', lambda: reader.actual_path({'attempt_index': 6}, 'join', 0))
    finally: globals_.update(saved)
    old = next(node for node in ast.parse(Path(reader.prior.prior.__file__).read_text()).body if isinstance(node, ast.FunctionDef) and node.name == 'admission')
    fresh = copy.deepcopy(reader._function)
    for node in ast.walk(fresh):
        if isinstance(node, ast.Constant) and node.value == '-preparation-v3.json': node.value = '-preparation-v1.json'
        if isinstance(node, ast.Assign) and ast.unparse(node).startswith('expected = actual_path('):
            node.value = ast.parse("HERE / (prefix + '-readout-' + mode + '-admitted-plan-v2.json')", mode='eval').body
    check('entire original admission AST inverse exact outside two declared path seams', ast.dump(fresh, include_attributes=False) == ast.dump(old, include_attributes=False))
    check('archive audit CURRENT chunks join and actual CPU main unchanged', reader.audit is reader.prior.audit
        and reader.export_chunk is reader.prior.export_chunk and reader.join_chunks is reader.prior.join_chunks
        and reader.prepared is reader.prior.prepared)
    check('no framework or actual TRAIN outcome reads', not any(name in sys.modules for name in reader.FORBIDDEN))
    witness = json.loads(proof1.read_text()); result = {'schema': 'grpo31_TRAIN_earned_unique_CPU_plan_routes_source_proof_v1', 'status': 'PASS',
        'proof_source': helper.helper.link(__file__), 'reused_strict31_metadata_proof': helper.helper.link(proof1),
        'current_V2_sampler_RNG_source_pins': witness['current_V2_sampler_RNG_source_pins'],
        'checks': checks, 'check_count': len(checks), 'all_unique_possible_K6_CPU_plan_routes': paths,
        'GPU_HTTP_framework_real_source_outcome_service_calls': 0, 'actual_TRAIN_outcomes_read': False,
        'scope': 'Original strict CPU admission with full actual-shaped synthetic links accepts55 independently retained K6 audit/chunk/join routes; rejects old paths and invalid original attempt/range types. All math/body/source/archive guards unchanged. No actual outcome qualification.',
        'resources': {'affinity': sorted(os.sched_getaffinity(0)), 'wall_seconds': time.monotonic() - began,
            'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024}}
    output = helper.HERE / 'grpo31-base-remaining-independent-TRAIN-CPU-routes-resume-20261008-CPU-proof-v1.json'
    helper.helper.write(output, result)
    print(json.dumps({'path': str(output), 'sha256': helper.helper.sha(output), 'check_count': len(checks), 'resources': result['resources']}, indent=2))


if __name__ == '__main__': main()
