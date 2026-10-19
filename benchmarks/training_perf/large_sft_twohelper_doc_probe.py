"""Screen whole-document KV transfer, reusing the passed helper arithmetic gate."""
import json
from pathlib import Path
from types import FunctionType

try:
    from . import large_sft_twohelper_probe as parent
    from . import large_sft_attention_helper_doc_wire as wire
except ImportError:
    import large_sft_twohelper_probe as parent
    import large_sft_attention_helper_doc_wire as wire


def validate_plan(plan):
    parent.validate_plan(plan)
    reference=plan['numerical_reuse'];path=Path(reference['path'])
    import hashlib
    with path.open('rb') as file:assert hashlib.file_digest(file,'sha256').hexdigest()==reference['sha256']
    proof=json.loads(path.read_text())
    assert proof['passed'] and proof['native_cached_reference_words_exact_on_both_helpers']
    assert proof['whole_gradient_word_check_scopes']==576 and proof['transport_word_echo_scopes']==32
    assert not proof['prospective_performance_shortlist_passed']
    assert plan['preload_policy']=='whole_document_before_any_KV_retirement'
    for name,digest in plan['unchanged_numerical_sources'].items():
        assert plan['source_sha256'][name]==digest
    return plan


def reused_word_gate(torch,device,plan):
    return [dict(total=total,pattern=pattern,reused_from=plan['numerical_reuse'],fresh_arithmetic_checks=0)
        for total,pattern in plan['cases']]


def owner_source():
    before="    for doc,index in ((0,41),(0,47),(1,41),(1,47)):\n        for start in range(0,total,1024):\n            end=min(start+1024,total)"
    after="    for doc,index in ((0,41),(0,47),(1,41),(1,47)):\n        for start,end in ((0,total),):"
    before2="                    for start in range(0,total,1024):\n                        end=min(start+1024,total);requests=[]"
    after2="                    for start,end in ((0,total),):\n                        requests=[]"
    marker='    rows=[];epoch=0\n'
    addition='''    whole_checks=0
    for total in (32140,32212):
        q,k,v,incoming=inputs(torch,total,device,'normal',1)
        requests=[client.submit(wire.ECHO_PRELOAD,epoch=0,doc=0,index=41,total=total,start=0,end=total,values=(k,v)) for client in clients.values()]
        for request in requests:
            with request.consume() as outputs:
                for actual,expected in zip(outputs,(k,v)):
                    assert torch.equal(actual.view(torch.int16),expected.view(torch.int16));whole_checks+=1
            del outputs,actual,expected
        del q,k,v,incoming,requests
'''+marker
    return wire.method(parent.owner_gate,[(before,after),(before2,after2),(marker,addition),
        ('return dict(echo_whole_tensor_word_checks=echo_checks,performance=rows,',
         'return dict(echo_whole_tensor_word_checks=echo_checks,whole_KV_tensor_word_checks=whole_checks,performance=rows,')],
        wire=wire).__code__


owner_gate=FunctionType(owner_source(),{**parent.owner_gate.__globals__,'wire':wire},'owner_gate')
rank_main=FunctionType(parent.rank_main.__code__,{**parent.rank_main.__globals__,'__name__':__name__,
    'wire':wire,'word_gate':reused_word_gate,'owner_gate':owner_gate},'rank_main')
_main=FunctionType(parent.main.__code__,{**parent.main.__globals__,'__name__':__name__,
    'validate_plan':validate_plan,'rank_main':rank_main},'main')


def main():
    _main()
    import sys
    output=Path(sys.argv[sys.argv.index('--output')+1]);path=output/'result.json'
    report=json.loads(path.read_text());assert report['rank_reports'][4]['whole_KV_tensor_word_checks']==8
    report.update(schema='large_sft_twohelper_whole_KV_probe_v1',scope=__doc__,helper_arithmetic_proof_reused=True,
        fresh_arithmetic_word_checks=0,whole_KV_tensor_word_checks=8)
    path.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':main()
