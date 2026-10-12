"""Default-off CPU metadata/source bridge for a private readonly copied103 runtime."""
import argparse, hashlib, importlib.metadata, json, os, resource, stat, tempfile, time
from datetime import datetime, timezone
from pathlib import Path
H=Path(__file__).resolve().parent
SNAPSHOT=Path('/alex/gemma-swe-training-perf/rl32k-20261012/runtime103-copy-v1')
COPY_PROOF=SNAPSHOT/'copied-runtime-proof.json'
COPY_SHA='f74b1e87545e6f5afdfab7b810ac49e3c07638bfec982a0574b073eef24ef1ce'
GATE=H/'baseline32k-unsloth103-runtime-gates-v1.json'
GATE_SHA='104fa7d817aad9d704350e45b05980e2c521fa7b72e074c15ad8340c308d7a59'
KEEPER=H/'rl32k_baseline_audit_20261012/runtime_copy_keeper_v1.json'
KEEPER_SHA='be4f48b358bb854b53056a506ff69088a2be558fa0aa74eb5711daefca536168'
BOOT='a5adb866-dc27-4b75-85d1-e51646ddc9ec'
IMAGE='sha256:e28aab52093414d43498c6b86d0d327752447b431e78ac9b53acba2f7712661c'
UUIDS=['GPU-c919cc4d-df44-8633-7870-f4f1ac6b21e4','GPU-5e863c21-e0f3-44d3-5f6e-806a9e1efb67','GPU-ef79a5da-b848-4f9d-0757-fef2c475b445','GPU-7e8e4db9-0d09-83aa-6c18-5107564e3dc7','GPU-7cd4029c-4d25-a4fb-f511-553261bcb77c','GPU-1738707b-dfa6-96df-839a-a291d4272011']
ACTUAL=H/'baseline32k-unsloth103-readonly-copy-runtime-actual-v1.json'
PREP=H/'baseline32k-unsloth103-readonly-copy-runtime-PREP-v1.json'


def pinned(path,digest=None,limit=16*2**20):
    raw=Path(path).read_bytes();assert len(raw)<=limit
    value=dict(path=str(Path(path)),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
    if digest is not None:assert value['sha256']==digest,str(path)
    return raw,value


def signature(path):
    s=Path(path).lstat()
    return [s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns,s.st_mode,s.st_uid,s.st_gid]


def relative_path(value):
    p=Path(value);assert not p.is_absolute() and '..' not in p.parts and p.parts[0] in ('venv','receipts')
    return p


def stat_map(base,files,deadline):
    result={'.':signature(base)}
    for row in files:
        if time.monotonic()>deadline:raise TimeoutError('30s CPU bridge deadline')
        rel=relative_path(row['path']);path=base/rel;s=signature(path)
        if 'symlink' in row:assert stat.S_ISLNK(s[5]) and os.readlink(path)==row['symlink']
        else:assert stat.S_ISREG(s[5]) and s[2]==row['bytes'],str(rel)
        result[str(rel)]=s
        for parent in rel.parents:
            if str(parent)!='.' and str(parent) not in result:result[str(parent)]=signature(base/parent)
    result['venv/lib64']=signature(base/'venv/lib64')
    assert stat.S_ISLNK(result['venv/lib64'][5]) and os.readlink(base/'venv/lib64')=='lib'
    return result


def assert_stat_stable(before,after):
    assert before==after,'Copied runtime file or directory changed during metadata bridge'


def consumer_recipe(name,output,uuids,cpus,worker='/input/reference.py'):
    assert name.startswith('gemma-swe-copy103-private-')
    output=Path(output);assert str(output).startswith('/alex/gemma-swe-training-perf/01a11951-7ed1-7292-80f5-9aca3ef43197/')
    assert str(output)!=str(SNAPSHOT) and SNAPSHOT not in output.parents
    assert 1<=len(uuids)<=6 and len(set(uuids))==len(uuids) and all(x in UUIDS for x in uuids)
    assert 'GPU-de4ab831-1ea8-9d1b-1077-336952bb134c' not in uuids
    assert len(set(cpus))==4 and all(isinstance(x,int) and 0<=x<=25 for x in cpus)
    assert worker=='/input/reference.py'
    environment={'HF_HUB_OFFLINE':'1','HF_DATASETS_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','PYTHONDONTWRITEBYTECODE':'1','WORLD_SIZE':'1','CUDA_DEVICE_ORDER':'PCI_BUS_ID','HF_HOME':'/output/cache/hf','XDG_CACHE_HOME':'/output/cache','TRITON_CACHE_DIR':'/output/cache/triton','TORCHINDUCTOR_CACHE_DIR':'/output/cache/inductor','UNSLOTH_COMPILE_LOCATION':'/output/cache/unsloth','TORCH_HOME':'/output/cache/torch','TMPDIR':'/tmp','NVIDIA_VISIBLE_DEVICES':','.join(uuids),'CUDA_VISIBLE_DEVICES':','.join(uuids),'NVIDIA_DRIVER_CAPABILITIES':'compute,utility','BASELINE32K_EXPECTED_CPU_IDS':','.join(map(str,cpus)),'OMP_NUM_THREADS':'4','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1','TOKENIZERS_PARALLELISM':'false'}
    argv=['docker','create','--name',name,'--label','gemma-swe.copy-runtime-owner='+name,'--pull','never','--runtime','runc','--gpus','"device='+','.join(uuids)+'"','--network','none','--read-only','--memory','48g','--memory-swap','48g','--cpuset-cpus',','.join(map(str,cpus)),'--cpus','4','--pids-limit','512','--cap-drop','ALL','--security-opt','no-new-privileges','--log-driver','none','--group-add',str(os.getgid()),'--tmpfs','/tmp:size=1073741824,nosuid,nodev','--mount','type=bind,src='+str(SNAPSHOT)+',dst=/env,readonly','--mount','type=bind,src='+str(output)+',dst=/output','--workdir','/output']
    for key,value in environment.items():argv+=['--env',key+'='+value]
    return dict(default_off=True,argv_prefix_before_root_owned_input_mounts_and_command=argv,argv_suffix=[IMAGE,'/usr/bin/timeout','--signal=TERM','--kill-after=20s','900s','/env/venv/bin/python','-B',worker],environment=environment,root_must_append='Original source-pinned worker/control/model/official inputs+newcopy-runtimegate and new root flag; unchanged runtime math. CPUaffinity/UUID/allocation/AP/OFD guards verified by new parent.',scope='NEW private consumer process and caches; persistent snapshot RO, not foreign keeper or foreign running consumer. No Docker execution by packet.')


def bridge():
    assert os.environ.get('BASELINE32K_COPY_RUNTIME_ROOT_ALLOWED')=='1'
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.sched_getaffinity(0) in ({40},{43})
    assert Path('/proc/sys/kernel/random/boot_id').read_text().strip()==BOOT and not ACTUAL.exists()
    resource.setrlimit(resource.RLIMIT_AS,(512*2**20,512*2**20));resource.setrlimit(resource.RLIMIT_CPU,(30,30))
    began=time.monotonic();deadline=began+30
    input_paths=[COPY_PROOF,GATE,KEEPER,Path(__file__)]
    input_before={str(path):signature(path) for path in input_paths}
    result=dict(schema='baseline32k_unsloth103_readonly_copy_runtime_gate_v1',created_UTC=datetime.now(timezone.utc).isoformat(),passed_CPU_metadata_source_bridge=False,boot_id=BOOT,CPU_ids=sorted(os.sched_getaffinity(0)),snapshot_path=str(SNAPSHOT),scope='Copied installed runtime provenance/current103metadata/21sourcehashes+listedfiles stat bridge only; not a new install or full payload rehash.')
    try:
        raw,copyref=pinned(COPY_PROOF,COPY_SHA);copy=json.loads(raw);raw,gateref=pinned(GATE,GATE_SHA);gate=json.loads(raw);raw,keeperref=pinned(KEEPER,KEEPER_SHA);keeper=json.loads(raw)
        assert copy['verified'] and copy['copied'] and copy['origin_gate_sha256']==GATE_SHA and copy['original_gate_content']==gate
        assert keeper['copy_proof']['sha256']==COPY_SHA and keeper['boot_id']==BOOT and keeper['host_environment_directory']==str(SNAPSHOT)
        assert copy['copied_installed_sources_sha256']==gate['installed_source_sha256']
        files=copy['files'];assert len(files)==copy['file_count']==43217
        before=stat_map(SNAPSHOT,files,deadline);by_path={row['path']:row for row in files}
        site=SNAPSHOT/'venv/lib/python3.12/site-packages'
        versions={};metadata_refs=[]
        for distribution in importlib.metadata.distributions(path=[str(site)]):
            if time.monotonic()>deadline:raise TimeoutError('30s metadata deadline')
            name=distribution.metadata['Name'].lower().replace('_','-');assert name not in versions
            versions[name]=distribution.version
            path=Path(distribution._path)/'METADATA';rel=str(path.relative_to(SNAPSHOT));record=by_path[rel]
            _,value=pinned(path,record['sha256']);assert value['bytes']==record['bytes'];metadata_refs.append(value)
        assert len(versions)==103 and versions==copy['distributions']==gate['installed_package_versions']
        sources={}
        for relative,digest in gate['installed_source_sha256'].items():
            if time.monotonic()>deadline:raise TimeoutError('30s source deadline')
            path=site/relative;_,value=pinned(path,digest);record=by_path[str(path.relative_to(SNAPSHOT))]
            assert value['bytes']==record['bytes'] and value['sha256']==record['sha256'];sources[relative]=value
        assert len(sources)==21 and sources['trl/import_utils.py']['sha256']=='e5dfebbb7869372db172befd5847d756ca373ec0546ac4aa6fbee43713b63fd3'
        after=stat_map(SNAPSHOT,files,deadline);assert_stat_stable(before,after)
        input_after={str(path):signature(path) for path in input_paths};assert_stat_stable(input_before,input_after)
        result.update(passed_CPU_metadata_source_bridge=True,selection_count=103,full_hash_lock_sha256=gate['full_hash_lock_sha256'],installed_package_versions=versions,installed_source_sha256={k:v['sha256'] for k,v in sources.items()},current_source_refs=sources,current_METADATA_refs=metadata_refs,pre_stat_map=before,post_stat_map=after,input_pre_stat_map=input_before,input_post_stat_map=input_after,stat_map_fields=['device','inode','bytes','mtime_ns','ctime_ns','mode','uid','gid'],copy_proof=copyref,origin_gate=gateref,copied_keeper_receipt=keeperref,origin_keeper_id=copy['origin_keeper_id'],copy_keeper_id_historical=keeper['new_keeper_id'],full_current_43217_payload_rehash=False,full_current_payload_immutability=None,stat_stable_during_bridge=True,query_scope='Inheritedcopy receipts stayoriginal; no framework/DSO/model imports or payload hash scans. Metadata/sourcefile contents hashed; other listed file identity/size/times only.',current_GPU_or_model_or_genuine_update_qualification=None)
    except (AssertionError,TimeoutError,OSError,ValueError,KeyError) as error:result['error']=repr(error)
    result.update(seconds=time.monotonic()-began,finished_UTC=datetime.now(timezone.utc).isoformat(),source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),Docker_calls=0,network_bytes=0,GPU_calls=0)
    encoded=json.dumps(result,indent=2)+'\n';assert len(encoded.encode())<=64*2**20
    with ACTUAL.open('x') as output:output.write(encoded);output.flush();os.fsync(output.fileno())
    print(json.dumps(dict(passed=result['passed_CPU_metadata_source_bridge'],seconds=result['seconds'],actual=str(ACTUAL))))
    return 0 if result['passed_CPU_metadata_source_bridge'] else 1


def prepare():
    assert os.sched_getaffinity(0)=={43} and not PREP.exists()
    _,copyref=pinned(COPY_PROOF,COPY_SHA);_,gateref=pinned(GATE,GATE_SHA);_,keeperref=pinned(KEEPER,KEEPER_SHA)
    example=consumer_recipe('gemma-swe-copy103-private-large-profile-v1','/alex/gemma-swe-training-perf/01a11951-7ed1-7292-80f5-9aca3ef43197/copy-runtime-private-profile-v1',['GPU-c919cc4d-df44-8633-7870-f4f1ac6b21e4','GPU-5e863c21-e0f3-44d3-5f6e-806a9e1efb67','GPU-1738707b-dfa6-96df-839a-a291d4272011'],[0,1,2,3])
    assert 'type=bind,src='+str(SNAPSHOT)+',dst=/env,readonly' in example['argv_prefix_before_root_owned_input_mounts_and_command'] and example['environment']['TORCHINDUCTOR_CACHE_DIR'].startswith('/output/')
    for key,bad in [('name','foreign-owned'),('output',str(SNAPSHOT)),('uuids',['GPU-de4ab831-1ea8-9d1b-1077-336952bb134c']),('cpus',[0,1,2])]:
        args=dict(name='gemma-swe-copy103-private-test',output='/alex/gemma-swe-training-perf/01a11951-7ed1-7292-80f5-9aca3ef43197/private-test',uuids=[UUIDS[0]],cpus=[0,1,2,3]);args[key]=bad
        try:consumer_recipe(**args)
        except AssertionError:pass
        else:raise AssertionError('Negative private consumer guard: '+key)
    with tempfile.TemporaryDirectory(prefix='copy-runtime-stat-proof-') as tmp:
        x=Path(tmp)/'metadata';x.write_text('before');before={str(x):signature(x)};assert_stat_stable(before,{str(x):signature(x)})
        x.write_text('changed bytes')
        try:assert_stat_stable(before,{str(x):signature(x)})
        except AssertionError:pass
        else:raise AssertionError('Touchedsnapshotnegative')
    report=dict(schema='baseline32k_unsloth103_readonly_copy_runtime_PREP_v1',created_UTC=datetime.now(timezone.utc).isoformat(),status='CPU_SOURCE_READY_CURRENT_BRIDGE_AND_PRIVATE_CONSUMER_HELD',default_off=True,root_only=True,source=pinned(__file__)[1],inputs=[copyref,gateref,keeperref],CPUproof=dict(passed=True,consumer_readonly_env=True,private_outputcache=True,wrongname_output_GPU6_CPUcount_rejected=True,stable_and_touchedstat_fixture=True,actual_current_bridge_executed=False,Docker_calls=0,GPU_calls=0,framework_imports=0),root_CPU_bridge_argv=['taskset','-c','40','env','CUDA_VISIBLE_DEVICES=','BASELINE32K_COPY_RUNTIME_ROOT_ALLOWED=1','/usr/bin/timeout','--signal=TERM','--kill-after=2s','30s','/usr/bin/python3','-B',str(Path(__file__)),'--run'],bounds=dict(CPU_ids_allowed=[40,43],CPU_threads=1,RAM_bytes=512*2**20,wall_seconds=30,actual_metadata_output_bytes=64*2**20,network_bytes=0,GPU_devices=0,model_downloads=0,package_downloads=0),actual_bridge_output=str(ACTUAL),private_consumer_recipe=example,private_consumer_bounds=dict(consumer_seconds=900,parent_seconds=980,queue_seconds=1000,CPU_threads=4,host_RAM_bytes=48*2**30,per_file_RLIMIT_bytes=1100*2**20,root_monitored_aggregate_output_bytes=2*2**30,limits_scope='Output includesnewprivatecompiler/HF/Tritoncaches. Per-filelimit isnotaggregatequota; rootmonitors2GiB andreadyprofilecapturebudget.'),qualification=dict(new_install=False,full_current_payload_immutability=None,current_bridge=None,CUDA_or_training_or_quality_or_MFU=None),exact_next_actions=['Rootreviews/freezes CPUbridge; runonce onCPU40 with noGPUs/frameworkimport/network; actualfailure retained, nofallback relabel.', 'On actualbridgePASS, create append-only copy-runtimegate/source/AP/parent identity. Requireactual current source hashes and copied-runtime provenance; onlydependency ingress/mount/cache paths change. Preserve originalworker math/source assertions withnew gatebasis explicitlycopiednotinstalled.', 'Parentcomparesalllistedfile+parent-directory stat map andrehashes21listedsourcefiles immediatelybeforeimport; iftouchedhold. Metadata/source rehash isnotfull43217payloadimmutability.', 'CreateNEWprivateconsumer with/envsnapshotreadonly;/outputprivatecaches,/tmpprivate; useoriginal RO model/official/control/workermounts andnewruntimegate. DO NOT borrowforeignconsumer/leases/caches orwrite snapshot.', 'Fresh rootOFD/queue/owner/CPUallocation/AP/source/model/DSO gates unchanged; GPU0–5foreignleases remainunavailable untilnaturalcontrolledclosure.', 'Rootkeepsfresh emptykeeper2six-hour bound/oldkeeper1naturalexpiry untouched. Persistentcopy dependency canbeRO-mounted directly; noforeignkeeperrestart/extension required.'],origin_provenance='Exact103copy5.663GB/copyproof lists43217payload records; originalgate/install/TRLcompat IDs preserved. Newbridge earns currentmetadata+21sources/stat only.',remaining_unknowns=['Fullcurrentpayloadcontentimmutability forunhashedDSOs/otherfiles','Currentcopiedkeeperliveownership beyondretainedreceipt (notrequiredifdirectpersistentROsnapshot consumer)','ConsumeractualCUDA/SM/placement/math/update/context/quality','All6underloadcounter readiness/usefulMFU/wire'],audit=dict(CPU43=True,no_shared_source_edits=True,no_foreign_snapshot_writes=True,Docker_calls=0,GPU_calls=0,network_bytes=0))
    with PREP.open('x') as output:json.dump(report,output,indent=2);output.write('\n')
    print(json.dumps(dict(status=report['status'],source=report['source'],PREP=pinned(PREP)[1])))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);m=p.add_mutually_exclusive_group();m.add_argument('--run',action='store_true');m.add_argument('--prepare',action='store_true');args=p.parse_args()
    if args.run:raise SystemExit(bridge())
    if args.prepare:prepare()
    else:print('{"default_off":true,"Docker_calls":0,"GPU_calls":0,"new_install":false}')
