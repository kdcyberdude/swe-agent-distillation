"""Separate V26 closed audit wrapper; sealed V20/V22 remain untouched."""
import argparse,hashlib,importlib.util,json,sys
from pathlib import Path
SPEC_SHA='6f096acb92ff075b854265df6e2231e8e3affc870f2ced665c821b7dee2a0a19'
BASE=Path(__file__).resolve().parent.parent/'native_capture_closed_audit_v20'
PIN={'audit.py':'3ba4f7d729775faceaf1bd3dadb88bf9b7c53ebfb10fa1c1f9450621b28a11e1','torch_zip.py':'fe17db7dcdef44cf4164b819830e755aa2a2ed11f69ddeca7bf138a8ff10f083'}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def check(spec_path,digest,receipt_path):
 receipt=json.loads(Path(receipt_path).read_text())
 if not receipt.get('finished_utc') or type(receipt.get('exit_code'))is not int or receipt['exit_code']!=0 or receipt.get('timed_out') is not False:raise ValueError('Successful terminal V26 parent required before worker reads')
 if digest!=SPEC_SHA or sha(spec_path)!=SPEC_SHA:raise ValueError('Exact V26 transport candidate required')
 for name,digest in PIN.items():
  if sha(BASE/name)!=digest:raise ValueError('Sealed independent V20 auditor changed')
 sys.path.insert(0,str(BASE));info=importlib.util.spec_from_file_location('independent_native_closed_v20',BASE/'audit.py');module=importlib.util.module_from_spec(info);info.loader.exec_module(module)
 result=module.audit(spec_path,SPEC_SHA,receipt_path)
 spec=json.loads(Path(spec_path).read_text());path=Path(spec['run_root'])/'generation/transport_proof.json';proof=json.loads(path.read_text())
 if not proof.get('samefile_out_and_artifact_runroot') or not proof.get('samefile_ipc_and_artifact_ipc') or proof['TMPDIR']!='/out/generation/ipc' or proof['VLLM_RPC_BASE_PATH']!='/out/generation/ipc' or proof['pathname_bytes']!=56 or proof['max_pathname_bytes']!=107 or proof['source_sha256']!=spec['transport']['network_utils_sha256']:raise ValueError('Actual artifact alias/native pathname budget proof absent')
 from transport import budget
 if budget(proof['generated_endpoint'])!=56:raise ValueError('Actual transport endpoint differs')
 result['transport_alias_verified']=True;result['evidence_sha256'][str(path)]=sha(path);result['auditor_source_sha256']={str(Path(__file__).resolve()):sha(__file__),**{str(BASE/name):digest for name,digest in PIN.items()}}
 return result
if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--spec',required=True);parser.add_argument('--spec-sha256',required=True);parser.add_argument('--receipt',required=True);parser.add_argument('--output',required=True);args=parser.parse_args()
 try:result=check(args.spec,args.spec_sha256,args.receipt)
 except Exception as error:result={'passed':False,'qualified':False,'error_type':type(error).__name__,'error':str(error)}
 output=Path(args.output)
 if output.exists():raise ValueError('Never replace audit evidence')
 output.parent.mkdir(parents=True,exist_ok=True);output.write_text(json.dumps(result,indent=2)+'\n');raise SystemExit(0 if result['passed'] else 1)
