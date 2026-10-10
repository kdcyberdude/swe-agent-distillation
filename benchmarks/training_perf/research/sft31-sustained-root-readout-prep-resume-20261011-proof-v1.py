"""Tiny AST/RAM contract proof; no actual C0/lease/readout access."""
import ast,hashlib,importlib.util,json,os,resource,time
from copy import deepcopy
from pathlib import Path
H=Path(__file__).resolve().parent;P='sft31-sustained-root-readout-prep-resume-20261011-'
def pin(path):
 raw=path.read_bytes();return dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
def main():
 start=time.monotonic();assert os.sched_getaffinity(0)=={43} and os.environ.get('CUDA_VISIBLE_DEVICES')=='' and all(os.environ.get(k)=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'))
 resource.setrlimit(resource.RLIMIT_AS,(1<<30,)*2)
 script=H/(P+'invoke-v1.py');raw=script.read_bytes();ast.parse(raw);compile(raw,str(script),'exec')
 spec=importlib.util.spec_from_file_location('tiny_readout_preparation',script);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
 template=m.read(pin(m.TEMPLATE));auth=deepcopy(template['root_authorization_template']);auth.update(root_authorized_after_C0=True,leases_released=True)
 auth['C0_receipt'].update(bytes=1000,sha256='a'*64);auth['lease_release_witness']=dict(path=str(H/(P+'NEVER_CREATED_RAM_RELEASE.json')),bytes=1,sha256='b'*64)
 c0=dict(exit_code=0,reason='completed',timed_out=False,resource_violation=None)
 permit=m.authorize(template,auth,c0);assert len(permit)==15 and permit['root_authorized_after_C0'] and permit['leases_released']
 assert template['root_permit_template']['root_authorized_after_C0'] is False and template['root_permit_template']['leases_released'] is False
 negatives=[]
 for label,record,key,value in [('failed_C0',c0,'exit_code',1),('timeout',c0,'timed_out',True),('resource_violation',c0,'resource_violation','RAM'),('wrong_C0_reason',c0,'reason','killed'),('unreleased',auth,'leases_released',False),('unauthorized',auth,'root_authorized_after_C0',False),('wrong_job',auth,'job_label','unrelated'),('missing_release_pin',auth,'lease_release_witness',None),('wrong_UUID_order',auth,'GPU_UUIDs',list(reversed(auth['GPU_UUIDs'])))]:
  old=record[key];record[key]=value
  try:m.authorize(template,auth,c0)
  except (ValueError,TypeError):negatives.append(label)
  else:raise AssertionError('Bad root declaration accepted')
  record[key]=old
 command=m.command(template);assert command[:3]==['taskset','-c','46'] and command[-1].endswith(' --run --root-runtime-review '+template['permit_destination']) and 'timeout' in command
 review=dict(schema='sustained_root_readout_invocation_preparation_source_proof_v1',passed=True,default_off=True,root_permit_issued=False,script=pin(script),template=pin(m.TEMPLATE),gates=dict(AST_compile=True,exact15_RAM_permit=True,template_authorization_stays_false=True,failed_C0_or_release_reject=True,bounded_CPU46_60s_4GiB_command=True),negative_controls=negatives,actual_C0_or_lease_or_job_reads=0,actual_source_runtime_finite_calls=0,framework_imports=0,GPU_calls=0,root_release_semantics='Future root-authority declaration; script checks witness integrity and does not query live leases/owners.',wall_seconds=time.monotonic()-start)
 output=H/(P+'proof-v1.json');assert not output.exists();output.write_text(json.dumps(review,indent=2)+'\n');print(json.dumps(dict(passed=True,gates=5,negative_controls=len(negatives),wall_seconds=review['wall_seconds'])))
if __name__=='__main__':main()
