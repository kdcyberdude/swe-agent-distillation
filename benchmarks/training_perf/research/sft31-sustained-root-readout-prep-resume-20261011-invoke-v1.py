"""Default-off root permit preparation; never launches GPUs or checks live leases."""
import argparse,hashlib,json,os,shlex,sys
from datetime import datetime,timezone
from pathlib import Path
H=Path(__file__).resolve().parent;ROOT=H.parents[2]
PREFIX='sft31-sustained-root-readout-prep-resume-20261011-'
TEMPLATE=H/(PREFIX+'permit-template-v1.json')
TEMPLATE_SHA='68295d0c8a35474f7ec4c1be8df85534c1324aedb723f5d431ab549c6ffbf705'
AUTH=H/(PREFIX+'root-authorization-v1.json');COST_RECEIPT=H/(PREFIX+'root-cost-v1.json')
def require(ok,message):
 if not ok:raise ValueError(message)
def pin(path):
 path=Path(path);require(path.is_absolute() and path.resolve()==path and not path.is_symlink() and path.is_file(),'Canonical regular metadata/source path')
 require(path.stat().st_size<=2<<20,'2MiB source/metadata pre-read cap');raw=path.read_bytes()
 require(len(raw)<=2<<20,'2MiB actual bytes');return dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest()),raw
def read(reference):
 actual,raw=pin(Path(reference['path']));require(actual==reference,'Exact retained source/metadata pin');value=json.loads(raw);require(type(value) is dict,'Object metadata');return value
def authorize(packet,auth,c0):
 permit=packet['root_permit_template'];required=set(permit)
 require(packet['default_off'] is True and packet['dispatch_allowed'] is False and packet['root_permit_issued'] is False,'Preparation remains held')
 require(auth['schema']=='root_sustained_actualN_readout_authorization_v1' and auth['job_label']==permit['job_label']
  and auth['root_authorized_after_C0'] is True and auth['leases_released'] is True,'Root authorization after successful C0/release')
 expected=packet['root_authorization_template'];require(auth['C0_receipt']['path']==expected['C0_receipt']['path'] and auth['GPU_UUIDs']==expected['GPU_UUIDs']
  and auth['lease_release_scope']==expected['lease_release_scope'],'Exact job/all6 UUIDs and root release scope')
 require(c0['exit_code']==0 and c0['reason']=='completed' and c0.get('timed_out') is not True and not c0.get('resource_violation'),'Successful C0 without timeout/resource violation')
 require(type(auth['lease_release_witness']) is dict and set(auth['lease_release_witness'])=={'path','bytes','sha256'},'Pinned root lease/owner witness')
 result={**permit,'root_authorized_after_C0':True,'leases_released':True}
 require(set(result)==required and len(required)==15,'Exact15 reader fields');return result
def command(packet):
 reader=packet['root_permit_template']['reader']['path'];permit=packet['permit_destination']
 shell='ulimit -v 4194304; exec '+shlex.quote(str(ROOT/'benchmarks/.venv/bin/python'))+' '+shlex.quote(reader)+' --run --root-runtime-review '+shlex.quote(permit)
 return ['taskset','-c','46','env','CUDA_VISIBLE_DEVICES=','OMP_NUM_THREADS=1','MKL_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1','NUMEXPR_NUM_THREADS=1','PYTHONDONTWRITEBYTECODE=1','timeout','60s','bash','-c',shell]
def write_new(path,value):
 require(not path.exists(),'Retain prior permit/cost/output/failure');raw=(json.dumps(value,sort_keys=True,indent=2)+'\n').encode()
 require(len(raw)<=1<<20,'Bounded root permit/cost');descriptor=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o444)
 with os.fdopen(descriptor,'wb') as stream:stream.write(raw)
def main():
 parser=argparse.ArgumentParser();parser.add_argument('--issue',action='store_true');parser.add_argument('--authorization',type=Path);parser.add_argument('--execute',action='store_true');args=parser.parse_args()
 if not args.issue:
  require(not args.execute,'Execution requires root permit issuance');print('{"default_off":true,"root_permit_issued":false,"GPU_calls":0}');return
 require(not sys.flags.optimize and os.sched_getaffinity(0)=={47} and os.environ.get('CUDA_VISIBLE_DEVICES')==''
  and all(os.environ.get(k)=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS')),'Root CPU47/math1/empty CVD')
 require(args.authorization==AUTH,'Literal canonical root authorization');template_pin,raw=pin(TEMPLATE);require(template_pin['sha256']==TEMPLATE_SHA,'Frozen invocation preparation')
 packet=json.loads(raw);auth_pin,raw=pin(AUTH);auth=json.loads(raw);c0=read(auth['C0_receipt']);permit=authorize(packet,auth,c0)
 read(auth['lease_release_witness'])  # Integrity only: root supplies the semantic all6 lease/live-owner decision.
 for key in ('reader_PREP','reader_independent_review','reader_preparation','reader_source_proof','root_source_review'):
  reference=packet[key];actual,_=pin(Path(reference['path']));require(actual==reference,'Reviewed packet/current root source '+key)
 for key in ('reader','lease_provider','state_descriptor_provider','root_admission_helper'):
  actual,_=pin(Path(permit[key]['path']));require(actual==permit[key],'Exact reader/provider '+key)
 for key in ('GPU_AP','GPU_MF','GPU_source_admission','integration_prerequisite'):read(permit[key])
 reader_prefix='sft31-placement-replay-sustained-reader-resume-20261011-'
 for suffix in ('source-closure-v1.json','runtime-closure-v1.json','finite-gate-v1.json','finite-closure-v1.json','failure-v1.json'):
  require(not (H/(reader_prefix+suffix)).exists(),'No repeated phase after retained output/failure')
 cost=dict(schema='root_sustained_actualN_readout_cost_v1',utc=datetime.now(timezone.utc).isoformat(),decision='Close source/archive/runtime then exactly one terminal/Adam finite pass; tiny gate precedes bulky export.',
  cost=permit['cost'],reader=permit['reader'],independent_review=packet['reader_independent_review'],root_authorization=auth_pin,C0_receipt=auth['C0_receipt'],lease_release_witness=auth['lease_release_witness'],
  phases=['source/archive','runtime/common interval and all6 counts','one351104240B finite pass','tiny gate then bounded reports'],qualification='ALL_HELD',GPU_calls=0)
 write_new(COST_RECEIPT,cost);write_new(Path(packet['permit_destination']),{**permit,'root_authorization':auth_pin,'C0_receipt':auth['C0_receipt'],'lease_release_witness':auth['lease_release_witness'],'root_cost_receipt':pin(COST_RECEIPT)[0]})
 cmd=command(packet)
 if args.execute:os.chdir(ROOT);os.execvpe(cmd[0],cmd,os.environ)
 print(json.dumps(dict(root_permit_issued=True,root_permit=pin(Path(packet['permit_destination']))[0],root_cost=pin(COST_RECEIPT)[0],future_command=shlex.join(cmd),GPU_calls=0)))
if __name__=='__main__':main()
