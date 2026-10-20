"""Inspect pinned native KV reservation formulas without importing a model or Torch."""
import argparse
import ast
import json
import os
from pathlib import Path
import subprocess
import sys
from types import MethodType, SimpleNamespace as NS

from inference_adk_setup_profile import IMAGE, sha, write


def inside(output):
    assert not os.environ['CUDA_VISIBLE_DEVICES']
    locations = dict(config='config/vllm.py', interface='v1/kv_cache_interface.py',
        utils='v1/core/kv_cache_utils.py')
    root = Path('/usr/local/lib/python3.12/dist-packages/vllm')
    trees, sources = {}, {}
    for name, relative in locations.items():
        path = root / relative
        payload = path.read_text()
        (output / (name + '.py')).write_text(payload)
        trees[name] = ast.parse(payload)
        sources[str(path)] = sha(path)
    assert sources[str(root / locations['utils'])] == '2666c9f113584e52e7521058efd2c0d9598544559dc942d3a3da87001a3fedf2'
    namespace = dict(cdiv=lambda a,b: -(-a//b))
    methods = {}
    def native(source, owner, name):
        tree = trees[source]
        scope = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == owner) if owner else tree
        node = next(n for n in scope.body if isinstance(n, ast.FunctionDef) and n.name == name)
        methods[source + ':' + (owner or '') + ':' + name] = ast.get_source_segment((output / (source + '.py')).read_text(), node)
        node.decorator_list = []
        exec(compile('from __future__ import annotations\n' + ast.unparse(node), '<pinned-native>', 'exec'), namespace)
        return namespace[name]
    concurrent = native('config','VllmConfig','max_concurrent_batches')
    in_flight = native('config','VllmConfig','max_in_flight_tokens')
    admission = native('interface','SlidingWindowSpec','max_admission_blocks_per_request')
    memory = native('interface','SlidingWindowSpec','max_memory_usage_bytes')
    concurrency = native('utils',None,'get_max_concurrency_for_kv_cache_config')
    capacity = native('utils',None,'get_kv_cache_capacity')
    rows = []
    for asynchronous in [False, True]:
        for budget in [8192,16384,24576,32768]:
            cfg = NS(parallel_config=NS(pipeline_parallel_size=1,decode_context_parallel_size=1),
                scheduler_config=NS(async_scheduling=asynchronous,max_num_batched_tokens=budget),
                use_v2_model_runner=True,model_config=NS(max_model_len=32768))
            cfg.max_concurrent_batches = concurrent(cfg)
            cfg.max_in_flight_tokens = in_flight(cfg)
            assert cfg.max_concurrent_batches == (2 if asynchronous else 1)
            assert cfg.max_in_flight_tokens == budget * (2 if asynchronous else 1)
            for extra in [0,4]:
                swa = NS(sliding_window=512,extra_retained_tokens=extra,block_size=16,page_size_bytes=2)
                swa.max_admission_blocks_per_request = MethodType(admission,swa)
                swa.max_memory_usage_bytes = MethodType(memory,swa)
                blocks = admission(swa,cfg.max_in_flight_tokens,32768)
                expected = ((min(511+extra+budget*(2 if asynchronous else 1),32768)+15)//16)+1
                assert blocks == expected and memory(swa,cfg) == blocks*2
                full = NS(page_size_bytes=8,max_memory_usage_bytes=lambda cfg:2048*8)
                cache = NS(num_blocks=40980,kv_cache_groups=[NS(kv_cache_spec=full,host_resident=False),
                    NS(kv_cache_spec=swa,host_resident=False)])
                actual = concurrency(cfg,cache)
                assert actual == 40980/(2048+blocks)
                assert capacity(cfg,cache) == (int(actual*32768),actual)
                rows.append(dict(async_scheduling=asynchronous,budget=budget,
                    max_concurrent_batches=cfg.max_concurrent_batches,max_in_flight_tokens=cfg.max_in_flight_tokens,
                    extra_retained_tokens_sensitivity=extra,sliding_blocks_per_max_length_request=blocks,
                    fixture_pool_blocks=40980,fixture_full_blocks_per_request=2048,
                    fixture_max_concurrency=actual))
    for extra in [0,4]:
        selected=[r['sliding_blocks_per_max_length_request'] for r in rows
            if r['async_scheduling'] and r['budget']>=16384 and r['extra_retained_tokens_sensitivity']==extra]
        assert selected == [2049,2049,2049]
    cfg.parallel_config.decode_context_parallel_size=2
    try: memory(swa,cfg)
    except AssertionError: pass
    else: raise AssertionError('Native DCP guard did not reject unsupported layout')
    assert 'torch' not in sys.modules
    write(output/'native_methods.json',methods)
    write(output/'gate.json',dict(passed=True,image=IMAGE,sources_sha256=sources,rows=rows,
        native_methods_executed=len(methods),torch_imported=False,model_loaded=False,
        async_PP1_sliding_reservation_plateaus_at_budget16384=True,DCP_guard_preserved=True,
        scope='Exact installed source methods, executed on scalar fixtures only. Actual recipe PP1/'
            'async/V2/context32768/window512/block16 is represented; extra-retained0and4 are sensitivity '
            'fixtures, not an actual runtime-spec capture. Fixed synthetic pool/group fixture checks '
            'capacity interpretation and conservation, not actual cache capacity. With async2batches '
            'the native sliding worst-case reservation saturates at32768tokens by budget16384. '
            'This does not establish available GPU memory, admission headroom, larger-budget compatibility, '
            'performance, output equivalence, quality or sustained MFU. No native guard is changed.'))


def host(plan, output):
    assert all(sha(path)==digest for path,digest in plan['source_sha256'].items())
    output.mkdir(parents=True)
    work=Path(plan['work']);assert work.is_relative_to('/alex/gemma_swe_artifacts');work.mkdir();work.chmod(0o777)
    command=['docker','run','--rm','--pull=never','--runtime=runc','--network=none','--read-only',
        '--cap-drop=ALL','--user=0:0','--cpus=1','--memory=512m','--memory-swap=512m','--pids-limit=64',
        '--cpuset-cpus='+','.join(map(str,sorted(os.sched_getaffinity(0)))),
        '-e','CUDA_VISIBLE_DEVICES=','-e','NVIDIA_VISIBLE_DEVICES=void','-e','PYTHONDONTWRITEBYTECODE=1',
        '--mount',f'type=bind,src={Path(__file__).parent},dst=/code,readonly',
        '--mount',f'type=bind,src={work},dst=/out','--entrypoint=/usr/bin/python3',IMAGE,
        '-B','/code/inference_adk_kv_capacity_source.py','--inside','--output','/out']
    write(output/'launch.json',dict(command=command))
    with (output/'source_check.log').open('x') as stream:
        result=subprocess.run(command,stdout=stream,stderr=subprocess.STDOUT,timeout=40)
    write(output/'completion.json',dict(passed=result.returncode==0,exit_code=result.returncode,work=str(work)))
    result.check_returncode()
    write(output/'gate.json',json.loads((work/'gate.json').read_text()))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inside',action='store_true');parser.add_argument('--plan',type=Path)
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    inside(args.output) if args.inside else host(json.loads(args.plan.read_text()),args.output)
