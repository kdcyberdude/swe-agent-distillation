"""Default-off root review/proposal assembler. Never issues admission or launches."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import re

ROOT=Path(__file__).resolve().parents[3]
H=Path(__file__).resolve().parent
P='grpo31-vllm-megakernel-resume-20261011-scheduler-'
PRIOR='grpo31-native-M2-cache-root-review-resume-20261011-'
CONTROL_REFS={
 'startup':dict(path=str(H/(PRIOR+'root-startup-authority-v1.json')),bytes=3453,sha256='c7747956b2b1c8392f4cb2d6cc8aea4fb181e49b9c0738fedf1a3f1b902e732f'),
 'runtime':dict(path=str(H/(PRIOR+'root-runtime-authority-v1.json')),bytes=1553,sha256='7c60a57ab95cceb383c5665a7ff5fd401c36287824f7a45f30a216a55cc136e0'),
 'parent':dict(path=str(H/(PRIOR+'root-parent-permit-v1.json')),bytes=3048,sha256='c7db26e271600336217b3c03bafe9bc9568e1d64a1da9329424fc2386a4d42a5'),
 'closed_manifest':dict(path=str(ROOT/'grpo_workstation_lab/experiments/RESUMHEADPP1M2CACHE11A/manifest.json'),bytes=79254,sha256='5dac03deebf71db0c205fa98d1eb9b367c4553c1e14fa37860bb4db8f39404de'),
 'interpreter':dict(path=str(H/'e2b-grpo-root-currentboot-interpreter-resume-20261011-result-v1.json'),bytes=612,sha256='acecd1860e212a987bc5349ef1059201c20998ef7aee853a1adfd40482ee39d3'),
}

def require(ok,message):
    if not ok:raise ValueError(message)

def read(path):
    path=Path(path)
    require(path.is_absolute() and path==path.resolve() and not path.is_symlink()
            and 0<path.stat().st_size<=2**21,'Canonical bounded JSON/source')
    raw=path.read_bytes()
    require(len(raw)<=2**21,'Bounded read')
    return raw,dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())

def checked(ref):
    raw,actual=read(ref['path']);require(actual==ref,'Exact supplied metadata reference')
    return json.loads(raw)

def stat4(path):
    s=Path(path).stat();return [s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns]

def proposed_ref(inputs,name):
    path=Path(inputs['target_paths'][name])
    require(path.is_absolute() and path==path.resolve() and not path.is_symlink(),'Explicit canonical root output path')
    supplied=inputs.get('existing_root_refs',{}).get(name)
    if supplied is not None:
        require(supplied['path']==str(path),'Existing root reference matches proposed destination')
        checked(supplied)
        return copy.deepcopy(supplied)
    require(not path.exists(),'Fresh root destination or explicit existing_root_refs required')
    return dict(path=str(path),bytes=None,sha256=None)

def propose(inputs):
    require(inputs['schema']=='grpo31_profile_root_proposal_inputs_v1','Explicit root proposal inputs')
    inputs=copy.deepcopy(inputs)
    ident=inputs['manifest_id'];port=inputs['port'];cpus=inputs['child_CPU_affinity'];pcpu=inputs['parent_CPU_affinity']
    require(isinstance(ident,str) and re.fullmatch('RESUMHEADPP1[A-Z0-9]{1,48}',ident),'Fresh original service ID')
    require(type(port)is int and 1024<=port<=65535 and isinstance(cpus,list) and len(cpus)==len(set(cpus))==2
      and all(type(c)is int and 0<=c<48 for c in cpus) and type(pcpu)is int and 0<=pcpu<48 and pcpu not in cpus,'Explicit port and three disjoint CPUs')
    artifact=ROOT/'grpo_workstation_lab/experiments'/ident
    if 'target_paths' not in inputs:
        prefix=inputs['root_authority_output_prefix']
        require(isinstance(prefix,str) and Path(prefix).is_absolute() and Path(prefix)==Path(prefix).resolve(),'Explicit canonical root authority output prefix')
        inputs['target_paths']={n:prefix+n+'.json' for n in ('review','lifecycle','availability','startup','runtime','parent')}
        inputs['target_paths']['manifest']=str(artifact/'manifest.json')
    require(inputs['target_paths']['manifest']==str(artifact/'manifest.json'),'Exact original artifact namespace')
    require(inputs['isolated_queue_GPU_indices']==list(range(6)),'Explicit all6 legacy global-EX reservation proposal')
    refs={name:proposed_ref(inputs,name) for name in ('review','lifecycle','availability','startup','runtime','manifest','parent')}
    controls={name:checked(ref) for name,ref in CONTROL_REFS.items()}
    raw,prep_ref=read(H/(P+'preparation-v1.json'));prep=json.loads(raw)
    raw,parent_ref=read(H/(P+'parent-preparation-v1.json'));parent_prep=json.loads(raw)
    raw,dispatch_ref=read(H/(P+'dispatch-preparation-v1.json'));dispatch=json.loads(raw)
    require(all(d['source_proof_passed'] is True and d['dispatch_ready'] is False for d in (prep,parent_prep,dispatch)),'All exact successor source proofs remain held')
    require(prep['future_root_resource_envelope']==parent_prep['future_root_resource_limits'],'One exact actor/parent envelope')
    proof=checked(prep['source_proof']);require(proof['status']=='PASS','Actual successor source/mock proof')
    for relative,digest in proof['reviewed_new_source_sha256'].items():
        _,actual=read(ROOT/relative);require(actual['sha256']==digest,'New executable source still matches proof')
    source={};manifest_sources={}
    current_prep=checked(controls['startup']['root_current_boot_authority_preparation'])
    for mapping in (prep['source_sha256'],parent_prep['source_sha256'],dispatch['source_sha256'],current_prep['source_sha256']):
        for name,digest in mapping.items():
            require(name not in manifest_sources or manifest_sources[name]==digest,'No conflicting required manifest source')
            manifest_sources[name]=digest
    for mapping in (controls['closed_manifest']['source_sha256'],manifest_sources):
        for name,digest in mapping.items():
            require(name not in source or source[name]==digest,'No conflicting inherited/source authority')
            source[name]=digest
    for ref in (prep_ref,parent_ref,dispatch_ref):
        name=str(Path(ref['path']).relative_to(ROOT));source[name]=manifest_sources[name]=ref['sha256']
    boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    native=checked(parent_prep['native_library_hash']);interpreter=controls['interpreter']
    model=checked(controls['startup']['root_model_identity_ref'])
    require(native['boot_id']==interpreter['boot_id']==model['boot_id']==boot,'Same retained authority boot')
    require(stat4(native['path'])==native['stat'],'Current native DSO stat; no payload read')
    require(str(Path(interpreter['path']).resolve())==interpreter['realpath'] and stat4(interpreter['realpath'])==interpreter['stat'],'Current interpreter stat; no executable payload read')
    require(stat4(model['model_path'])==[model['current_file_identity'][k] for k in ('device','inode','size','mtime_ns')],'Current checkpoint stat; no model payload/header read')
    env=copy.deepcopy(prep['future_root_resource_envelope'])
    review=dict(schema='grpo31_scheduler_root_review_PROPOSAL_v1',source_review_passed=False,
      blockers=['Root must review changed sources, exact inverses, lifecycle and current availability before admission'],
      reviewed_source_sha256=source,successor_source_proof=prep['source_proof'],
      changed_source_sha256=proof['reviewed_new_source_sha256'],
      unchanged_source_references_reused=True,actual_GPU_execution_reviewed=False,
      queue_scope='Reserve GPUs0-5 for inherited global EX; load only GPU0; preserve GPU6 exclusion')
    lifecycle=dict(root_authorized_once=False,source_review_passed=False,root_lifecycle_admitted=False,
      dispatch_authorized=False,independent_parent_review=refs['review'],queue_composition_review=refs['review'],
      parent_preparation=parent_ref,resource_limits=env,queue_reservation='All6 queue GPU EX descriptors and legacy global lab EX through exact owned cleanup')
    evidence=inputs.get('live_owner_and_queue_evidence_ref')
    if evidence is not None:checked(evidence)
    availability=dict(root_authorized_once=False,GPU_indices=[0],GPU_UUIDs=env['GPU_UUIDs'],ports=[port],
      child_CPU_affinity=cpus,exclusive_GPU0_queue_reservation_held_until_terminal=False,
      isolated_queue_GPU_indices=list(range(6)),live_owner_and_queue_evidence_ref=evidence,
      readiness='PENDING_ROOT_CURRENT_OWNER_LEASE_PORT_CPU_RAM_CHECKS')
    startup=copy.deepcopy(controls['startup'])
    startup.update(actor_manifest_path=refs['manifest']['path'],port=port,private_preparation=prep_ref,
      independent_source_review_ref=refs['review'],root_lease_and_lifecycle_ref=refs['lifecycle'],
      root_runtime_limits=env,root_authorized_once=False,root_lifecycle_admitted=False)
    runtime=copy.deepcopy(controls['runtime'])
    runtime.update(actor_manifest_path=refs['manifest']['path'],private_preparation=prep_ref,
      startup_admission=refs['startup'],root_authorized_once=False,source_review_passed=False)
    parent=copy.deepcopy(controls['parent'])
    parent.update(child_CPU_affinity=cpus,parent_CPU_affinity=pcpu,port=port,parent_preparation=parent_ref,
      startup_admission=refs['startup'],sealed_manifest=refs['manifest'],independent_parent_review=refs['review'],
      queue_lock_composition_review=refs['review'],lease_and_availability_authority=refs['availability'],
      resource_limits=env,isolated_queue_GPU_indices=list(range(6)),root_authorized_once=False,
      source_review_passed=False,exclusive_GPU0_queue_reservation_held_until_terminal=False,queue_lab_EX_handoff_admitted=False)
    require(parent['native_library_hash']==parent_prep['native_library_hash'] and parent['root_current_boot_authority_review']==parent_prep['root_current_boot_authority_review'],'Original parent authority refs preserved')
    helper=dispatch['helper'];controller=dispatch['wrapper']
    manifest_build=dict(proposal_only=True,requires_root_issued_startup_and_runtime_refs=True,
      helper=helper,expected_path=refs['manifest']['path'],
      argv=['/usr/bin/python3',helper['path'],'--assemble','--startup-admission',refs['startup']['path'],
        '--runtime-admission',refs['runtime']['path'],'--manifest-id',ident,'--port',str(port),'--output',refs['manifest']['path']],
      original_source_header_and_model_validation='Executed by unchanged original helper/gates only after root supplies genuine admitted refs',
      forbidden_shortcut='Do not create a manifest by renaming a previous actor manifest')
    # Rebinding a later stage accepts only concrete, already root-issued inputs.
    # These checks never turn a proposal's flags on or replace original gates.
    for name,ref in inputs.get('existing_root_refs',{}).items():
        require(name in refs,'Known original schema reference')
        row=checked(ref)
        if name=='review':
            require(row.get('source_review_passed') is True and not row.get('blockers')
              and all(row.get('reviewed_source_sha256',{}).get(k)==v for k,v in source.items()),'Actual complete successor root review')
        elif name=='lifecycle':
            require(row.get('root_authorized_once') is True and row.get('root_lifecycle_admitted') is True
              and row.get('resource_limits')==env and row.get('parent_preparation')==parent_ref,'Actual root lifecycle/resource binding')
        elif name=='availability':
            require(row.get('root_authorized_once') is True and row.get('GPU_indices')==[0]
              and row.get('GPU_UUIDs')==env['GPU_UUIDs'] and row.get('ports')==[port]
              and row.get('child_CPU_affinity')==cpus and row.get('isolated_queue_GPU_indices')==list(range(6))
              and row.get('exclusive_GPU0_queue_reservation_held_until_terminal') is True,'Actual current root queue/owner/port scope')
        elif name=='startup':
            require(row.get('schema')==startup['schema'] and row.get('root_authorized_once') is True
              and row.get('root_lifecycle_admitted') is True and all(row.get(k)==startup[k] for k in
              ('actor_manifest_path','port','private_preparation','native_M2','root_runtime_limits','root_native_library','original_diagnostic_packet')),'Actual new startup authority')
        elif name=='runtime':
            require(row.get('schema')==runtime['schema'] and row.get('root_authorized_once') is True
              and row.get('source_review_passed') is True and all(row.get(k)==runtime[k] for k in
              ('actor_manifest_path','private_preparation','startup_admission','operands','indices','seeds','request_wall_seconds','native_KV_pool_bytes','native_max_model_len','original_completion_cap')),'Actual original first-two runtime authority')
        elif name=='manifest':
            expected_argv=copy.deepcopy(controls['closed_manifest']['actor_argv'])
            expected_argv[expected_argv.index('--port')+1]=str(port)
            require(row.get('id')==ident and row.get('unit')=='grpo-lab-'+ident.lower()+'.service'
              and row.get('actor_argv')==expected_argv and row.get('resource_request',{}).get('timeout_seconds')==140
              and row.get('private_actor_startup',{}).get('admission')==refs['startup']
              and row.get('original_native_M2',{}).get('admission')==refs['runtime']
              and all(row.get('source_sha256',{}).get(k)==v for k,v in manifest_sources.items()),'Original builder produced exact new manifest/source closure')
        elif name=='parent':
            require(row.get('schema')==parent['schema'] and row.get('root_authorized_once') is True
              and row.get('source_review_passed') is True and row.get('resource_limits')==env
              and row.get('parent_preparation')==parent_ref and row.get('sealed_manifest')==refs['manifest']
              and row.get('isolated_queue_GPU_indices')==list(range(6)),'Actual new root parent permit')
    return dict(schema='grpo31_profile_root_assembly_PROPOSALS_v1',proposal_only=True,admission_issued=False,enqueue_performed=False,
      proposals=dict(review=review,lifecycle=lifecycle,availability=availability,startup=startup,runtime=runtime,parent=parent),
      target_refs=refs,manifest_build=manifest_build,
      queue_command_proposal=['/usr/bin/python3',controller['path'],'--execute','--permit',refs['parent']['path'],'--permit-sha','ROOT_FINAL_PARENT_SHA'],
      queue_resources=dict(gpu_indices=list(range(6)),loaded_gpu_indices=[0],RAM_GiB=50,CPU_count=3,timeout_seconds=240,added_GPU0_VRAM_cap_MiB=30000),
      source_union_count=len(source),required_manifest_source_sha256=manifest_sources,
      retained_review_only_sources=sorted(set(source)-set(manifest_sources)),
      current_stat_checks=dict(boot_id=boot,native=True,interpreter=True,model=True,payload_bytes_read=0),
      pending_root_refs=[k for k,v in refs.items() if v['sha256'] is None],
      ordering=['Review proposed source union and explicit differences','Root independently issues review/lifecycle/availability/startup documents',
        'Re-run proposal helper with explicit existing_root_refs to bind actual approved startup hash into runtime proposal',
        'Root issues runtime document, then invokes the exact manifest_build command',
        'Re-run with actual startup/runtime/manifest/review/lease refs to bind final parent proposal',
        'Root issues parent permit and queue admission after current all6 isolation is available'])

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--prepare',action='store_true');parser.add_argument('--inputs',type=Path);parser.add_argument('--output',type=Path);args=parser.parse_args()
    if not args.prepare:
        require(args.inputs is None and args.output is None,'No inputs unless explicit proposal generation')
        print('DEFAULT_OFF_PROPOSALS_ONLY_NO_ADMISSION_NO_GPU');return
    require(args.inputs and args.output,'Explicit root inputs and create-only proposal output')
    raw,_=read(args.inputs);bundle=propose(json.loads(raw))
    out=args.output;require(out.is_absolute() and out==out.resolve() and not out.exists() and not out.is_symlink(),'Fresh canonical proposal output')
    raw=(json.dumps(bundle,indent=2)+'\n').encode();require(len(raw)<=2**21,'Proposal bundle2MiB')
    fd=os.open(out,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600)
    with os.fdopen(fd,'wb') as stream:stream.write(raw);stream.flush();os.fsync(stream.fileno())
    print(json.dumps(dict(path=str(out),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest(),admission_issued=False,enqueue_performed=False)))

if __name__=='__main__':main()
