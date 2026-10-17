"""Strict closed ONEPASS predecessor binding; CPU-only, no worker reads while live."""
import hashlib,json
from pathlib import Path

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def need(condition,message):
    if not condition:raise ValueError(message)
def evidence_digest(evidence,path):
    canonical=Path(path).resolve()
    matches=[digest for name,digest in evidence.items() if Path(name).resolve()==canonical]
    need(len(matches)==1,'missing/ambiguous canonical closed audit evidence: '+str(canonical))
    return matches[0]

def require_parent(spec):
    receipt_path=Path(spec['onepass_queue_receipt'])
    receipt=json.loads(receipt_path.read_text())
    need(bool(receipt.get('finished_utc')),'original ONEPASS worker is not terminal')
    need(type(receipt.get('exit_code')) is int and receipt['exit_code']==0 and receipt.get('timed_out') is False,'original ONEPASS parent failed/timed out or lacks integer success')
    need(receipt.get('label')==spec['onepass_queue_label'],'wrong original ONEPASS parent label')
    command=receipt.get('command')
    need(command==spec['onepass_command'] and isinstance(command,list),'original ONEPASS parent command changed')
    for option,expected in [('--spec',spec['onepass_spec_path']),('--spec-sha256',spec['onepass_spec_sha256'])]:
        need(command.count(option)==1,'missing/duplicate parent command option: '+option)
        index=command.index(option)
        need(index+1<len(command) and command[index+1]==expected,'parent command spec/hash mismatch')
    parent_path=Path(spec['onepass_spec_path'])
    need(sha(parent_path)==spec['onepass_spec_sha256'],'original ONEPASS spec bytes changed')
    parent=json.loads(parent_path.read_text())
    need(parent.get('schema')=='e2b-onepass-admission/v1' and parent.get('GPU_uuid')==spec['GPU_uuid'],'original ONEPASS candidate schema/device differs')
    need(parent['queue_label']==receipt['label'],'parent candidate/spec label differs')
    need(Path(parent['bundle']).resolve()==Path(spec['onepass_candidate_dir']).resolve(),'parent candidate directory differs')
    need(parent['source_sha256']==spec['onepass_source_sha256'],'parent source manifest differs')
    for name,digest in parent['source_sha256'].items():
        need(sha(name)==digest,'original ONEPASS source bytes changed: '+name)
    audit_path=Path(spec['onepass_closed_audit'])
    need(sha(audit_path)==spec['onepass_closed_audit_sha256'],'closed ONEPASS audit changed')
    audit=json.loads(audit_path.read_text())
    need(audit.get('receipt')==receipt,'closed audit refers to another receipt')
    evidence=audit.get('evidence_sha256',{})
    need(evidence_digest(evidence,receipt_path)==sha(receipt_path),'closed audit receipt raw-byte SHA differs')
    need(evidence_digest(evidence,parent_path)==spec['onepass_spec_sha256'],'closed audit candidate spec differs')
    for key in ('factory_spec_path','numerical_factory_spec_path'):
        path=parent[key]
        need(path in parent['source_sha256'],'parent factory lacks source pin')
        need(evidence_digest(evidence,path)==parent['source_sha256'][path],'closed audit factory/source differs')
        factory=json.loads(Path(path).read_text())
        need(factory.get('queue_label')==receipt['label'] and factory.get('GPU_uuid')==spec['GPU_uuid'] and factory.get('role')=='e2b-fullgraph' and factory.get('context_length')==32768 and factory.get('compaction_tokens')==24576,'closed factory identity/32K policy differs')
        need(bool(factory.get('source_sha256')) and all(parent['source_sha256'].get(name)==digest for name,digest in factory['source_sha256'].items()),'factory source manifest does not belong to parent candidate')
    required=('terminal_success','fresh_native335','per_operation_numerical','full35_layer_graph','numerical_chain_trace','full35_layer_first_step_trace','natural_generation')
    need(audit.get('short_model_milestone_passed') is True and all(audit.get('checks',{}).get(key,{}).get('passed') is True for key in required),'original ONEPASS native335/numerical/fullstep trace prerequisite failed')
    return audit

def require_closed_onepass(spec):
    audit=require_parent(spec)
    resources=json.loads(Path(spec['resident_resource_audit']).read_text())
    if not resources.get('completed'):raise ValueError('complete resident resource audit required')
    rows=[r for r in resources['results'] if r['arch']==120]
    if len(rows)!=1 or rows[0]['configuration']!='W96/S4/remote0/CUTLASSTrue/B1/32K/resident/profileFalse' or not rows[0]['CPU_resource_bounds_passed'] or rows[0]['functions']['worker']['total_shared_bytes']>rows[0]['per_block_shared_limit_bytes'] or not rows[0]['all_reported_function_spill_bytes_zero']:
        raise ValueError('actual provisional resident resources failed')
    for path,digest in rows[0]['source_sha256'].items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest()!=digest:raise ValueError('resident resource source changed')
    nsys=json.loads(Path(spec['nsys_preflight_receipt']).read_text())
    if not nsys.get('passed') or nsys.get('image_id')!=spec['image_id'] or nsys.get('binary')!=spec['nsys_binary'] or not nsys.get('cudaProfilerApi_capture_supported') or not nsys.get('sqlite_export_supported') or not nsys.get('profile_argv_validated'):
        raise ValueError('actual image Nsight CPU preflight required')
    if hashlib.sha256(Path(spec['nsys_binary']).read_bytes()).hexdigest()!=nsys.get('binary_sha256'):raise ValueError('actual image Nsight binary changed')
    for path,digest in nsys['tool_files_sha256'].items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest()!=digest:raise ValueError('Nsight injection/CUPTI tool bytes changed')
    return audit
