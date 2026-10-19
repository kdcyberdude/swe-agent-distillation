"""Fresh SM89 helper word/transport/cost gate, with owner4 retaining three heads."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import time
from types import FunctionType

try:
    from . import large_sft_twohelper_probe as native
    from . import large_sft_twohelper_doc_probe as doc
    from . import large_sft_global_setup_cache as setup
    from . import large_sft_attention_helper_gpu3_wire as wire
except ImportError:
    import large_sft_twohelper_probe as native
    import large_sft_twohelper_doc_probe as doc
    import large_sft_global_setup_cache as setup
    import large_sft_attention_helper_gpu3_wire as wire


validate_plan=wire.method(native.validate_plan,[
    ("plan['helpers']==[1,5]","plan['helpers']==[3]"),
    ("plan['prospective_saving_seconds_per_update']==3.0","plan['prospective_saving_seconds_per_update']==2.3")])


def owner_code():
    # The only native computation-loop change is three independent cached
    # owner heads instead of two. Preserve every other bytecode/constant.
    code=doc.owner_gate.__code__;assert code.co_consts.count((2,3))==1
    return code.replace(co_consts=tuple((1,2,3) if value==(2,3) else value for value in code.co_consts))


owner_gate=FunctionType(owner_code(),{**doc.owner_gate.__globals__,'wire':wire},'owner_gate')
_rank=FunctionType(native.rank_main.__code__,{**native.rank_main.__globals__,'__name__':__name__,
    'wire':wire,'owner_gate':owner_gate},'_rank')


def rank_main(rank,plan,output,init_method):
    with setup.binding() as proof:_rank(rank,plan,output,init_method)
    path=output/f'rank{rank}.json';report=json.loads(path.read_text());report['existing_model_setup_cache']=proof
    path.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();plan=validate_plan(json.loads(args.plan.read_text()))
    for path,digest in plan['source_sha256'].items():
        with Path(path).open('rb') as file:assert hashlib.file_digest(file,'sha256').hexdigest()==digest,path
    assert os.environ['CUDA_VISIBLE_DEVICES'].split(',')==plan['GPU_UUIDs']
    import torch.multiprocessing as mp
    args.output.mkdir(parents=True,exist_ok=False);began=time.monotonic()
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('300s GPU3 helper canary')));signal.alarm(300)
    report=dict(complete=False,passed=False,source_sha256=plan['source_sha256'],actual_SFT_FLOPs_credited=0,
        MFU_qualified=False,training_quality_qualified=False,model_integration_admitted=False,scope=__doc__)
    try:
        mp.spawn(rank_main,args=(plan,args.output,'file://'+str((args.output/'rendezvous').resolve())),nprocs=6,join=True)
        ranks=[json.loads((args.output/f'rank{i}.json').read_text()) for i in range(6)]
        assert all(row['complete'] and row['original_world_NCCL_AVG_after_helper_drain'] and row['existing_model_setup_cache']['closed'] for row in ranks)
        helper=ranks[3];owner=ranks[4]
        assert len(helper['local_native_word_gate'])==4
        checks=sum(row['whole_gradient_word_checks'] for row in helper['local_native_word_gate']);assert checks==288
        server=helper['server'];assert server['maximum_raw_frames']==4 and len(server['frames'])==8
        assert server['preload_packets']==8 and server['backward_packets']==256 and server['echoes']==6
        assert server['private_stream_drained_before_world_collective'] and server['progress_worker_closed']
        assert owner['echo_whole_tensor_word_checks']==16 and owner['whole_KV_tensor_word_checks']==4
        savings=[row['saving_per_global_doc_seconds']*12 for row in owner['performance']]
        report.update(complete=True,passed=True,rank_reports=ranks,fresh_native_gradient_word_check_scopes=checks,
            packet_word_echo_scopes=16,whole_KV_word_echo_scopes=4,conservative_12_global_docs_saving_seconds=savings,
            prospective_performance_shortlist_passed=min(savings)>=2.3,
            performance_scope='Isolatedgeometryonly: helpercarriesnonativeGPU3stagework. Threeownerheadsprovidealongeroverlapwindow; actualstage/CPU-Gloo/uncached26traffic/capsandqualityrequiremodel. No usefulMFUcredit; sameSM89wordidentityisnotatraining-qualityclaim.')
    except BaseException as error:report['error']=dict(type=type(error).__name__,message=str(error));raise
    finally:
        signal.alarm(0);report['seconds']=time.monotonic()-began
        (args.output/'result.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':main()
