"""Bounded CPU-only interface proof for the selected-cache raw profile facade."""
import ast
import copy
import hashlib
import inspect
import json
import os
from pathlib import Path
import resource
import signal
import subprocess
import sys
import tempfile
import time
from types import ModuleType, SimpleNamespace

import e2b_sft_av_cache_profile_resume_20261008 as worker
import e2b_sft_av_cache_profile_readout_resume_20261008 as reader


def main():
    os.sched_setaffinity(0, {45})
    resource.setrlimit(resource.RLIMIT_AS, (2 * 2**30, 2 * 2**30))
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('110s CPU proof bound')))
    signal.setitimer(signal.ITIMER_REAL, 110)
    began = time.monotonic()
    checks = []
    def passed(label, value):
        assert value, label
        checks.append(label)
    def rejects(label, operation):
        try:
            operation()
        except ValueError:
            checks.append(label)
            return
        raise AssertionError('Accepted changed contract: ' + label)

    source = inspect.getsource(worker.profile.main)
    changed = worker.prepared()
    before = '        wrapper.main();completed=True\n'
    after = '        with AVCache(plan, args, rank):\n            wrapper.main()\n        completed=True\n'
    passed('single cache context insertion is byte invertible', source.count(before) == 1 and source.replace(before, after, 1).replace(after, before, 1) == source)
    passed('exact raw profiler worker globals use new facade and paths',
        changed.__globals__['__file__'] == str(Path(worker.__file__).resolve())
        and changed.__globals__['PREP'] == worker.PREP
        and changed.__globals__['ADMITTED'] == worker.ADMITTED
        and changed.__globals__['AVCache'] is worker.AVCache)
    sft = (worker.profile.ROOT / 'benchmarks/training_perf/sft.py').read_text()
    passed('original instrumentation still exactly restores original SFT source',
        worker.profile.inverse_source(worker.profile.fork_source(sft)) == sft)
    sac = worker.profile.ROOT / 'benchmarks/training_perf/selective_checkpointing.py'
    passed('original AV selector fork and full AST inverse unchanged',
        worker.cache.inverse_source(worker.cache.fork_source(sac.read_text())) == sac.read_text())
    passed('original AV arithmetic source SHA remains fixed', worker.profile.sha(worker.cache.__file__) == worker.CACHE_SHA)

    original_admit = reader.prior.admit
    original_launch = inspect.getsource(reader.prior.launch_contract)
    prepared = reader.prepared()
    passed('original admission globals point to new GPU/CPU binding and job',
        original_admit.__globals__['PREP'] == worker.PREP
        and original_admit.__globals__['ADMITTED'] == worker.ADMITTED
        and original_admit.__globals__['CPU_PREP'].name == 'e2b-sft-av-cache-profile-readout-resume-20261008-preparation-v1.json'
        and original_admit.__globals__['CPU_ADMITTED'].name == 'e2b-sft-av-cache-profile-readout-resume-20261008-admitted-plan-v2.json'
        and original_admit.__globals__['JOB'].name == 'e2b_sft_av_cache_profile_resume_20261008_v2'
        and original_admit.__globals__['launch_contract'] is prepared.launch_contract)
    passed('reader main calls new admission without stale original helper',
        prepared.main.__globals__['admit'] is prepared.admit
        and prepared.lease_contract.__globals__['JOB'] == prepared.JOB
        and prepared.launch_contract.__globals__['ADMITTED'] == worker.ADMITTED
        and prepared.launch_contract.__globals__['JOB'] == prepared.JOB)
    passed('only launch entry seam changed and inverse declaration is exact',
        reader.derivation.DERIVATIONS['launch_contract']['inverse_source_exact'] is True
        and reader.derivation.DERIVATIONS['launch_contract']['source_sha256'] == hashlib.sha256(original_launch.encode()).hexdigest())
    witness_check = prepared.admit.__closure__
    witness_check = next(cell.cell_contents for cell in witness_check if callable(cell.cell_contents) and getattr(cell.cell_contents, '__name__', '') == 'cache_witnesses')
    passed('derived cache helper captures new entry and unchanged original cache',
        witness_check.__globals__['ENTRY_SHA'] == worker.profile.sha(worker.__file__)
        and witness_check.__globals__['cache'] is worker.cache)
    passed('four explicit cache helper seams are source invertible',
        len(reader.derivation.DERIVATIONS['cache_witnesses']['changes']) == 4
        and reader.derivation.DERIVATIONS['cache_witnesses']['inverse_source_exact'] is True)

    gpu_prep = reader.prior.read(worker.HERE / 'e2b-sft-critical-path-profile-resume-20261008-preparation-v2.json')
    cache_source_sha = worker.profile.sha(sac)
    gpu = {**gpu_prep, 'cache_source': str(sac), 'source_sha256': {**gpu_prep['source_sha256'], str(sac): cache_source_sha}}
    config = reader.prior.read(worker.profile.ROOT / 'models/gemma-4-E2B-it/config.json')
    reports = []
    for rank in range(6):
        active = rank in (0, 1, 5)
        projections = {str(i): ['gate_proj', 'up_proj', 'down_proj'] if active or i < 15 or i % 2 == 0 else ['down_proj'] for i in range(35)}
        metadata = dict(mode='mlp_window_capacity', layer_indices=list(range(35)), projections=projections,
                        device_capacity_bytes=(32 if active else 24) * 2**30,
                        counts=dict(saved_calls=0, reused_calls=0, saved_output_bytes=0, avoided_matrix_flops=0))
        av = dict(counts=dict(saved_calls=0, reused_calls=0, saved_output_bytes=0, avoided_matrix_flops=0), records=[],
                  scope='Only original BF16 attention AV bmm outputs; original MLP selectors/counts unchanged', output_dtype='torch.bfloat16', cast_or_clone_added=False)
        rows = []
        for tokens in (8192, 8192):
            widths = [(6144 if i < 15 else 12288) if name != 'down_proj' else 1536 for i, names in enumerate(projections.values()) for name in names]
            observed = dict(saved_calls=len(widths), reused_calls=len(widths), saved_output_bytes=2 * tokens * sum(widths),
                            avoided_matrix_flops=sum(2 * tokens * 1536 * (6144 if i < 15 else 12288) for i, names in enumerate(projections.values()) for _ in names))
            for key, value in observed.items(): metadata['counts'][key] += value
            rows.append(dict(input_tokens=tokens, checkpoint_cache_observation=observed, peak_allocated_bytes=2**30,
                             peak_reserved_bytes=2**30 + 512))
            if active:
                for kind in config['text_config']['layer_types']:
                    width = 256 if kind == 'sliding_attention' else 512
                    av['records'].append(dict(ordinal=len(av['records']), tokens=tokens, width=width,
                        probability_shape=[8, tokens, tokens], probability_stride=[tokens*tokens, tokens, 1],
                        value_shape=[8, tokens, width], value_stride=[0, width, 1], output_shape=[8, tokens, width],
                        output_stride=[tokens*width, width, 1], dtype='torch.bfloat16', output_bytes=8*tokens*width*2, is_recompute=False))
                av['counts']['saved_calls'] += 35; av['counts']['reused_calls'] += 35
                av['counts']['saved_output_bytes'] += 8*tokens*(28*256+7*512)*2
                av['counts']['avoided_matrix_flops'] += 2*8*tokens*tokens*(28*256+7*512)
        if active: metadata['attention_av_cache'] = av
        reports.append(dict(rank=rank, checkpoint_cache=metadata, rows=rows))

    synthetic_module = ModuleType('selective_checkpointing')
    existing_module = sys.modules.get('selective_checkpointing')
    original_cache_configure = worker.cache.configure
    native_calls, candidate_calls = [], []
    try:
        sys.modules['selective_checkpointing'] = synthetic_module
        with tempfile.TemporaryDirectory(prefix='av-profile-CPU-only-fixture-') as directory:
            output = Path(directory)
            plan_file = output / 'synthetic-plan.json'; plan_file.write_text('{}\n')
            args = SimpleNamespace(plan=plan_file, output=output)
            for rank, report in enumerate(reports):
                def native(text, mode, rank=rank, metadata=report['checkpoint_cache']):
                    native_calls.append((rank, text, mode)); return ('synthetic-context', metadata)
                def candidate(text, mode, path, digest, rank=rank, metadata=report['checkpoint_cache']):
                    candidate_calls.append((rank, text, mode, path, digest)); return ('synthetic-context', metadata)
                synthetic_module.configure = native
                worker.cache.configure = candidate
                context = worker.AVCache(gpu, args, rank)
                with context:
                    result = synthetic_module.configure('synthetic-text', 'mlp_window_capacity')
                    passed(f'rank{rank} actual context forwards unchanged factory result and metadata identity',
                           result == ('synthetic-context', report['checkpoint_cache']) and context.metadata is report['checkpoint_cache'])
                value = json.loads((output / f'av-cache-profile-context-rank{rank}.json').read_text())
                passed(f'rank{rank} actual context serializes complete70-record metadata and restores method',
                       value['configure_calls'] == 1 and value['completed'] is True and synthetic_module.configure is native
                       and value['cache_configuration'] == report['checkpoint_cache'] and value['original_configure_restored'] is True)
            passed('only ranks0/1/5 call AV factory with original source pin',
                   [c[0] for c in candidate_calls] == [0, 1, 5] and [c[0] for c in native_calls] == [2, 3, 4]
                   and all(c[3:] == (str(sac), cache_source_sha) for c in candidate_calls))
            original_job, original_read, original_sha = prepared.JOB, prepared.read, prepared.sha
            prepared.JOB = output
            prepared.read = lambda path: original_read(output / Path(path).name) if 'av-cache-profile-context-' in str(path) else original_read(path)
            prepared.sha = lambda path: original_sha(plan_file) if Path(path) == worker.ADMITTED else original_sha(path)
            item = dict(path=output, job=dict(source_sha256={str(sac): cache_source_sha}), result=dict(per_rank=reports))
            (output / 'sources').mkdir(); (output / 'sources' / cache_source_sha).write_bytes(sac.read_bytes())
            runtimes = [dict(capability=[12,0] if rank in (0,1,5) else [8,9], UUID=uuid.removeprefix('GPU-'),
                NCCL_closed=True, peak_reserved_GPU_bytes=2**30, wall_seconds=100) for rank, uuid in enumerate(gpu['uuids'])]
            try:
                values = reader.selected_cache_contexts(gpu, item, runtimes)
                accepted = witness_check(item, 'av', gpu, original_sha(plan_file), values, config)
                passed('all6 actual new context reader and original cache contract accept original geometry', len(accepted) == 6 and len(reports[0]['checkpoint_cache']['attention_av_cache']['records']) == 70)
                passed('allocator projection preserves actual higher warmup/row peak instead of reset runtime', all(v['peak_reserved_GPU_bytes'] == 2**30+512 for v in values))
                for rank in range(6):
                    altered = copy.deepcopy(runtimes); altered[rank]['UUID'] = gpu['uuids'][rank]
                    passed(f'rank{rank} runtime UUID representation normalization preserves assigned GPU',
                        reader.selected_cache_contexts(gpu, item, altered)[rank]['UUID'] == values[rank]['UUID'])
                for field, replacement in [('completed',False), ('rank',5), ('candidate_active',False), ('configure_calls',2),
                    ('original_configure_restored',False), ('original_attention_arithmetic_changed',True), ('cache_fork_sha256','0'*64),
                    ('cache_source_sha256','0'*64), ('plan_sha256','0'*64), ('entry_sha256','0'*64), ('SFT_source_instrumentation','changed')]:
                    target = output / 'av-cache-profile-context-rank0.json'; saved = target.read_bytes()
                    value = json.loads(saved); value[field] = replacement; target.write_text(json.dumps(value))
                    rejects('new reader rejects changed context ' + field, lambda: reader.selected_cache_contexts(gpu, item, runtimes))
                    target.write_bytes(saved)
                for label, mutation in [('AV record removed', lambda x: x['result']['per_rank'][0]['checkpoint_cache']['attention_av_cache']['records'].pop()),
                    ('original MLP counts altered', lambda x: x['result']['per_rank'][0]['checkpoint_cache']['counts'].__setitem__('saved_calls',1)),
                    ('SM89 AV route injected', lambda x: x['result']['per_rank'][2]['checkpoint_cache'].__setitem__('attention_av_cache',{}))]:
                    altered = copy.deepcopy(item); mutation(altered)
                    rejects('new reader rejects result/fullmetadata ' + label, lambda: reader.selected_cache_contexts(gpu, altered, runtimes))
                altered = copy.deepcopy(values); altered[0]['attention_av_cache']['records'].pop()
                rejects('unchanged original cache contract rejects69 AV records', lambda: witness_check(item, 'av', gpu, original_sha(plan_file), altered, config))
            finally:
                prepared.JOB, prepared.read, prepared.sha = original_job, original_read, original_sha
            synthetic_module.configure = native
            worker.cache.configure = lambda *_: ('synthetic-context', {**reports[0]['checkpoint_cache'], 'attention_av_cache': {**reports[0]['checkpoint_cache']['attention_av_cache'], 'records': []}})
            args.output = output / 'bad-count'
            def bad_count():
                with worker.AVCache(gpu, args, 0): synthetic_module.configure(None, 'mlp_window_capacity')
            rejects('worker context independently rejects wrong completed AV count', bad_count)
            passed('failed count check still restores original factory', synthetic_module.configure is native)
            args.output = output / 'failure'
            worker.cache.configure = candidate
            try:
                with worker.AVCache(gpu, args, 0):
                    synthetic_module.configure(None, 'mlp_window_capacity')
                    raise RuntimeError('synthetic wrapper failure')
            except RuntimeError: pass
            failed = json.loads((args.output/'av-cache-profile-context-rank0.json').read_text())
            passed('actual wrapper exception restores factory and records incomplete context',
                   synthetic_module.configure is native and failed['completed'] is False and failed['original_configure_restored'] is True)
    finally:
        worker.cache.configure = original_cache_configure
        if existing_module is None: sys.modules.pop('selective_checkpointing', None)
        else: sys.modules['selective_checkpointing'] = existing_module

    for module in (worker, reader):
        command = [sys.executable, module.__file__, '--plan', '/does-not-exist', '--output', '/does-not-exist']
        if module is reader: command += ['--rank','1']
        observed = json.loads(subprocess.run(command, check=True, capture_output=True, text=True, timeout=5).stdout)
        passed('real CLI remains default off with no payload access: ' + module.__name__, observed == dict(status='DEFAULT_OFF',framework_imports=0,GPU_calls=0,payload_reads=0))
    passed('no numerical/model/GPU framework entered CPU proof', not any(n.startswith(('torch','triton','transformers','numpy','safetensors')) for n in sys.modules))
    paths = [Path(worker.__file__), Path(reader.__file__), Path(__file__), Path(worker.profile.__file__), Path(reader.prior.__file__),
             Path(worker.cache.__file__), Path(reader.cache_reader.__file__), Path(reader.derivation.__file__), sac]
    result = dict(schema='e2b_selected_AV_cache_profile_CPU_proof_v1', status='PASS', checks=checks, check_count=len(checks),
        CPU_resources=dict(affinity=sorted(os.sched_getaffinity(0)),seconds=time.monotonic()-began,
            peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,framework_imports=0,GPU_calls=0),
        source_sha256={str(p.resolve()):worker.profile.sha(p) for p in paths},
        actual_new_GPU_results_read=False, actual_trace_payloads_read=False, synthetic_fixture_used=True,
        scope='Actual context and reader functions, source inverses, derived globals, synthetic all6 metadata admission and negative cases. Framework factories only stubbed. No synthetic GPU result or performance/quality claim.')
    output = worker.HERE/'e2b-sft-av-cache-profile-resume-20261008-CPU-proof-v1.json'
    with output.open('x') as stream: json.dump(result,stream,indent=2,allow_nan=False);stream.write('\n')
    print(json.dumps(dict(status='PASS',checks=len(checks),CPU_resources=result['CPU_resources'],sha256=worker.profile.sha(output))))


if __name__ == '__main__': main()
