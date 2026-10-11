"""Default-off native M2 argv only: one original max_num_seqs literal."""
import ast
import hashlib
from pathlib import Path
import re

ROOT=Path('/home/kd/Desktop/proj/gemma_swe')
SOURCE=ROOT/'grpo_workstation_lab/orchestration/single5090_native_policy_actor_parent_v1.py'
SOURCE_SHA='38e2bbad84bfd26d48f53169ac58b6c3e32f3f2247b2d8b51eb04b1f1fcabf80'
MODEL=ROOT/'models/gemma-4-31b-it-qat-w4a16-ct'
RESIDENT=ROOT/'grpo_workstation_lab/adapters/vllm30_v2_resident_hook_v5.py'
RESIDENT_SHA='f598b761290543a55625e6b0cd176fc44ad9d1d73c1a15bb6b63265ed1e9d888'

def require(ok,message):
    if not ok:raise ValueError(message)

def transform(raw):
    require(len(raw)==17475 and hashlib.sha256(raw).hexdigest()==SOURCE_SHA,'Exact original native actor source')
    original=raw.decode();before="'--max-num-seqs', '1', '--max-num-batched-tokens', '1024'";after="'--max-num-seqs', '2', '--max-num-batched-tokens', '1024'"
    require(original.count(before)==1,'One original native concurrency literal')
    changed=original.replace(before,after)
    require(changed.replace(after,before)==original,'Whole original parent source inverse')
    return original,changed

def actor_argv(identity,port):
    require(type(identity)is str and re.fullmatch(r'RESUMHEADPP1[A-Z0-9]{1,48}',identity),'Original actor identity grammar')
    require(type(port)is int and 1024<=port<=65535,'Original port bound')
    require(SOURCE.resolve()==SOURCE and SOURCE.stat().st_size==17475,'Canonical original source metadata')
    _,changed=transform(SOURCE.read_bytes())
    tree=ast.parse(changed);nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='actor_argv']
    require(len(nodes)==1,'Exact original native argv factory')
    namespace=dict(ROOT=ROOT,MODEL=MODEL,IDENT=identity,PORT=port)
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(SOURCE)+':native_M2_one_literal','exec'),namespace)
    return namespace['actor_argv']({'policy_version':'base'})

def resident_source(raw):
    """Private source only; root must bind the staged import to this successor."""
    require(len(raw)==9967 and hashlib.sha256(raw).hexdigest()==RESIDENT_SHA,'Exact original native resident hook')
    original=raw.decode()
    seams=(
        ('    request_digest = hashlib.sha256(native_request_id.encode()).hexdigest()\n    resident_raw =',
         '    receipts = getattr(runner, "_grpo_request_receipts_M2", {})\n    if native_request_id in receipts:\n        raise ValueError("duplicate native request registration")\n    request_digest = hashlib.sha256(native_request_id.encode()).hexdigest()\n    resident_raw ='),
        ('    runner._grpo_request_id_v5 = native_request_id\n    runner._grpo_request_receipt_v5 = str(path)',
         '    receipts[native_request_id] = str(path)\n    runner._grpo_request_receipts_M2 = receipts'),
        ('    request_path = getattr(runner, "_grpo_request_receipt_v5", None)',
         '    receipts = getattr(runner, "_grpo_request_receipts_M2", {})\n    request_path = receipts.get(native_request_id)'),
        ('            getattr(runner, "_grpo_request_id_v5", None) != native_request_id or',
         '            native_request_id not in receipts or'),
        ('        os.fsync(stream.fileno())\n    return row\n',
         '        os.fsync(stream.fileno())\n    del receipts[native_request_id]\n    return row\n'),
    )
    changed=original
    for before,after in seams:
        require(changed.count(before)==1,'One exact native request-map seam');changed=changed.replace(before,after)
    inverse=changed
    for before,after in reversed(seams):inverse=inverse.replace(after,before)
    require(inverse==original,'Whole resident source inverse except indexed receipts/success retirement')
    return original,changed

if __name__=='__main__':print('DEFAULT_OFF: native M2 argv; separate fresh root capacity/actor authority required')
