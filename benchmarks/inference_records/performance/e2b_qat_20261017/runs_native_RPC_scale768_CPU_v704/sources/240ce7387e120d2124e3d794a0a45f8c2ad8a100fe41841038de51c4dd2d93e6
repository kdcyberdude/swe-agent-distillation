"""Measure768actual blocked native waiters, preserving the original CPU fixture body."""
import argparse
import ast
from copy import deepcopy
import inspect
import json
import os
from pathlib import Path
import resource

import inference_adk_qat_rpc_client_probe as original


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();args.output.mkdir(parents=True)
    proof=json.loads((original.ROOT/'benchmarks/inference_records/performance/e2b_qat_20261017/preparation/native_RPC_client_v684/closed_CPU_v700.json').read_text())
    assert proof['passed'] and len(proof['CPU_report']['transport_cases'])==22
    binary=Path(proof['CPU_report']['binary']);assert original.sha(binary)==proof['CPU_report']['binary_sha256']
    source=inspect.getsource(original.footprint);tree=ast.parse(source);before=deepcopy(tree)
    ranges=[node for node in ast.walk(tree) if isinstance(node,ast.Call) and isinstance(node.func,ast.Name)
            and node.func.id=='range' and len(node.args)==1 and isinstance(node.args[0],ast.Constant) and node.args[0].value==3]
    assert len(ranges)==1;ranges[0].args[0]=ast.Constant(768);derived=deepcopy(tree)
    ranges[0].args[0]=ast.Constant(3);assert ast.dump(tree,include_attributes=False)==ast.dump(before,include_attributes=False)
    namespace=dict(vars(original));exec(compile(ast.fix_missing_locations(derived),'<exact-native768-waiter-fixture>','exec'),namespace)
    soft,hard=resource.getrlimit(resource.RLIMIT_NOFILE)
    assert hard>=4096
    if soft<4096:resource.setrlimit(resource.RLIMIT_NOFILE,(4096,hard))
    descriptor_before=len(list(Path('/proc/self/fd').iterdir()))
    work=Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/native_rpc_client_scale_v704')
    measured=namespace['footprint']([str(binary)],work)
    descriptor_after=len(list(Path('/proc/self/fd').iterdir()))
    assert descriptor_before==descriptor_after and len(measured['rows'])==768
    for row in measured['rows']:
        try:os.kill(row['pid'],0)
        except ProcessLookupError:pass
        else:raise AssertionError('Every owned native waiter must be reaped')
    totals={key:sum(row[key] for row in measured['rows'])/2**30 for key in ('Rss','Pss','Private_Dirty','Private_Clean')}
    assert totals['Pss']<1 and totals['Private_Dirty']+totals['Private_Clean']<1
    result=dict(passed=True,actual_blocked_clients=768,measured_totals_GiB=totals,per_client=measured['rows'],
        descriptor_before=descriptor_before,descriptor_after=descriptor_after,all_owned_waiters_reaped=True,
        soft_NOFILE_before=soft,soft_NOFILE_after=resource.getrlimit(resource.RLIMIT_NOFILE)[0],
        binary_sha256=original.sha(binary),native_source_sha256=proof['CPU_report']['native_source_sha256'],
        original_fixture_source_sha256=original.sha(Path(original.__file__)),exact_original_fixture_AST_inverse=True,
        GPU_initialized=False,model_or_actor_execution=False,performance_qualified=False,quality_qualified=False,
        scope='One actual768-client idle/socket-wait snapshot, summed PSS/private/RSS, not a three-client extrapolation. '
            'Original CPU fixture changes only range3to768; all framed requests, bounds, reply/error cleanup and reaping remain. '
            'This excludes the real ADK host controller, actors, tool workloads and container allocations; it does not measure '
            'loaded peak RAM, inference speed, MFU, power/bandwidth or quality.')
    with (args.output/'completion.json').open('x') as stream:stream.write(json.dumps(result,indent=2)+'\n')
    print(json.dumps({key:result[key] for key in ('passed','actual_blocked_clients','measured_totals_GiB','all_owned_waiters_reaped')}))
