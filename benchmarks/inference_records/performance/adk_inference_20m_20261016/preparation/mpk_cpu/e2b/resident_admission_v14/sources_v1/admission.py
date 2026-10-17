"""CPU-only fail-closed predecessor gate; no worker reads before terminal receipt."""
import hashlib,json
from pathlib import Path

def require_closed_onepass(spec):
    receipt_path=Path(spec['onepass_queue_receipt'])
    receipt=json.loads(receipt_path.read_text())
    if not receipt.get('finished_utc'):raise ValueError('original ONEPASS worker is not terminal')
    audit_path=Path(spec['onepass_closed_audit'])
    if hashlib.sha256(audit_path.read_bytes()).hexdigest()!=spec['onepass_closed_audit_sha256']:raise ValueError('closed ONEPASS audit changed')
    audit=json.loads(audit_path.read_text())
    required=('fresh_native335','per_operation_numerical','full35_layer_graph','numerical_chain_trace','full35_layer_first_step_trace','natural_generation')
    if not audit.get('short_model_milestone_passed') or any(not audit.get('checks',{}).get(k,{}).get('passed') for k in required):
        raise ValueError('original ONEPASS native335/numerical/fullstep trace prerequisite failed')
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
