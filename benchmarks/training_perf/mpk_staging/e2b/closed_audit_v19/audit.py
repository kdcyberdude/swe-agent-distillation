"""V9 unchanged model/trace gates plus exact durable native observer provenance."""
import argparse,hashlib,importlib.util,json
from pathlib import Path
BASE=Path(__file__).resolve().parents[1]/'closed_audit_v9/audit.py'
BASE_SHA='eb129dd148b79a7284875f1e41e69c0eecace371a6d9c225e256168fa20cb6af'
FIELDS={'module','kind','dispatch','completed_native_invocations','actual_epoch','actual_position'}
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def load(path):return json.loads(Path(path).read_text())
def need(ok,message):
    if not ok:raise ValueError(message)
def expected():
    result={}
    for layer in (0,15):
        prefix=f'language_model.model.layers.{layer}'
        result[prefix+'.pre_feedforward_layernorm']=('norm',{'RMSNorm.forward_native','RMSNorm.forward_cuda'})
        result[prefix+'.mlp.gate_up_proj']=('linear',{'ColumnParallelLinear.forward'})
        result[prefix+'.mlp.act_fn']=('gelu_mul',{'GeluAndMul.forward_native','GeluAndMul.forward_cuda'})
    for layer in (0,4):result[f'language_model.model.layers.{layer}.self_attn.rotary_emb']=('rope',{'RotaryEmbedding.forward_native','RotaryEmbedding.forward_cuda'})
    return result

def validate_observer(rows,prompt_length):
    target=expected();need(type(rows)is dict and set(rows)==set(target),'exact8 native observer module keys required')
    need(type(prompt_length)is int and 1<=prompt_length<=32768-335,'actual native335 prompt length invalid')
    position=prompt_length+333;epochs=set()
    for key,(kind,dispatches) in target.items():
        row=rows[key];need(type(row)is dict and set(row)==FIELDS,'observer exact durable fields required: '+key)
        need(row['module']==key and row['kind']==kind and type(row['dispatch'])is str and row['dispatch'] in dispatches,'observer kind/module/native dispatch differs: '+key)
        count=row['completed_native_invocations'];epoch=row['actual_epoch'];actual=row['actual_position']
        need(type(count)is int and count==335,'observer invocation count must be exact integer335')
        need(type(epoch)is int and epoch>0,'observer positive integer epoch required')
        need(type(actual)is int and actual==position,'observer actual position must equal actualprompt+333')
        epochs.add(epoch)
    need(len(epochs)==1,'native observer epochs inconsistent across8 records')
    return {'records':8,'native_invocations':335,'actual_epoch':next(iter(epochs)),'actual_position':position,'prompt_tokens':prompt_length,'module_kind_dispatch_exact':True,'scope':'durable actual native observer metadata; numerical/model/trace gates remain separate'}

def observer_artifacts(root,spec,result):
    controls=root/'native_controls.jsonl';provenance=root/'native_observer_provenance.json'
    for path in (controls,provenance):result['evidence_sha256'][str(path)]=sha(path)
    records=[json.loads(line) for line in controls.read_text().splitlines()]
    targets=[r for r in records if r.get('call')==4 and r.get('dataset')=='gsm8k' and r.get('index')==85]
    need(len(records)==9 and len(targets)==1,'original9 control prefix and unique case85 required')
    actual=targets[0];prompt=actual['actual_prompt_token_ids']
    need(type(prompt)is list and prompt and all(type(t)is int and 0<=t<262144 for t in prompt),'actual prompt85 tokens invalid')
    need(type(actual['token_ids'])is list and len(actual['token_ids'])==335,'actual native335 coverage missing')
    public=Path(spec['input_path']);need(sha(public)==spec['source_sha256'][str(public)],'original public input pin changed');result['evidence_sha256'][str(public)]=sha(public)
    requests=[r for r in load(public)['requests'] if r.get('index')==85 and r.get('dataset')=='gsm8k']
    need(len(requests)==1 and requests[0]['prompt_token_ids']==prompt,'actual prompt85 differs from pinned public input')
    return validate_observer(load(provenance),len(prompt))

def base_module():
    need(sha(BASE)==BASE_SHA,'sealed V9 audit source changed')
    spec=importlib.util.spec_from_file_location('sealed_v9_observer_base',BASE);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module

def closed_audit(input_dir,spec_path,spec_sha,receipt_path):
    # V9 verifies terminal receipt/specSHA/label before any worker file reads,
    # retaining failed-parent partial checks rather than treating failure as pass.
    receipt=load(receipt_path)
    need(type(receipt.get('finished_utc'))is str and bool(receipt['finished_utc']),'job is not closed; worker artifacts were not read')
    need(sha(spec_path)==spec_sha,'closed candidate spec changed');spec=load(spec_path)
    need(receipt.get('label')==spec['queue_label'],'receipt is for another GPU job')
    need(Path(input_dir).resolve()==(Path(spec['output_dir'])/'generation').resolve(),'worker directory differs from queue-pinned candidate output')
    result=base_module().closed_audit(input_dir,spec_path,spec_sha,receipt_path)
    result['evidence_sha256'][str(BASE)]=BASE_SHA
    try:result['checks']['observer_provenance']={'passed':True,'detail':observer_artifacts(Path(input_dir),load(spec_path),result)}
    except Exception as error:result['checks']['observer_provenance']={'passed':False,'error_type':type(error).__name__,'error':str(error)}
    result['short_model_milestone_passed']=all(row['passed'] for row in result['checks'].values())
    result['limitations'].append('Observer provenance validates8 durable native module/dispatch/epoch/count/position records; no full corpus or complete persistent autoregressive claim.')
    return result
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--input-dir',type=Path,required=True);p.add_argument('--spec',type=Path,required=True);p.add_argument('--spec-sha256',required=True);p.add_argument('--queue-receipt',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    try:result=closed_audit(a.input_dir,a.spec,a.spec_sha256,a.queue_receipt)
    except Exception as error:result={'short_model_milestone_passed':False,'error_type':type(error).__name__,'error':str(error),'GPU_execution':False}
    need(not a.output.exists(),'never overwrite closed audit');a.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k not in ('checks','evidence_sha256')},indent=2));raise SystemExit(0 if result.get('short_model_milestone_passed') else 1)
