import ast
from types import SimpleNamespace

from benchmarks.training_perf import large_sft_KV_peer_pipeline as module


def test_real_worker_services_peer_before_normal_receive_and_preserves_source():
    source=module.source();inverse=source
    for before,after in reversed(module.SEAMS):inverse=inverse.replace(after,before,1)
    assert inverse==module.parent.source()
    nodes=[node for node in ast.walk(ast.parse(source)) if isinstance(node,ast.If) and ast.unparse(node.test)=="kind == 'recvB'"]
    assert len(nodes)==1
    calls=[]
    namespace=dict(execution=SimpleNamespace(before_backward_receive=lambda *args:calls.append(('service',*args))),
        start=31744,end=32101,rank=0,stage_index=1,
        torch=SimpleNamespace(bfloat16='BF16',empty=lambda *args,**kwargs:object()),
        dist=SimpleNamespace(recv=lambda value,src:calls.append(('receive',src))),schedule=module._scope['schedule'])
    exec(compile(ast.fix_missing_locations(ast.Module(body=nodes[0].body,type_ignores=[])),'<actual-peer-receive-seam>','exec'),namespace)
    assert calls==[('service',31744,32101),('receive',3)]
    assert module._worker.__globals__['layers'].Stage is module.stages.Stage
    assert module._common.__globals__['_audit_scope'] is module._audit
    original=module.parent.parent.parent.parent.audit_source()
    assert module.audit_source().replace('statistics.planes(TOKENS[document])*(3 if rank==4 else 4)','statistics.planes(TOKENS[document])*4',1)==original
