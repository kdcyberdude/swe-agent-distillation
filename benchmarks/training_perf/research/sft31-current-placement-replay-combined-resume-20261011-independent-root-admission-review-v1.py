"""Independent source-only Arm A helper review; canonical writes remain in RAM."""
import ast,contextlib,hashlib,importlib.util,io,json,os,resource,sys,time,types
from copy import deepcopy
from datetime import datetime,timezone
from pathlib import Path

ROOT=Path('/home/kd/Desktop/proj/gemma_swe');H=ROOT/'benchmarks/training_perf/research'
P='sft31-current-placement-replay-combined-resume-20261011-'
HELPER=H/(P+'admission-helper-preparation-v1.py')
PROOF=H/(P+'admission-helper-preparation-proof-v1.py')
PROOF_JSON=PROOF.with_suffix('.json')
GUIDE=H/(P+'admission-helper-preparation-guide-v1.md')
READER_PREP=H/(P+'reader-preparation-v1.json')
READER_GUIDE=H/(P+'reader-guide-v1.md')
OUT=H/(P+'independent-root-admission-review-v1.json');MD=OUT.with_suffix('.md')
KEYS=('current_MLP_prerequisites','combined_actual_prerequisites','placement_prerequisites','gate_up_cache_prerequisites')

def main():
    started=time.monotonic()
    assert os.sched_getaffinity(0)=={45} and os.environ['CUDA_VISIBLE_DEVICES']==''
    assert all(os.environ.get(k)=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'))
    resource.setrlimit(resource.RLIMIT_AS,(512<<20,)*2);resource.setrlimit(resource.RLIMIT_CPU,(89,89))
    sys.dont_write_bytecode=True;sys.pycache_prefix='/tmp/Arm_A_independent_helper_no_bytecode_'+str(os.getpid())
    reads={};cache={};served=[0];original_open=Path.open
    def audit(event,args):
        if event=='import':assert str(args[0]).split('.')[0] not in ('torch','triton','numpy','transformers','safetensors','pynvml')
        if event!='open' or not isinstance(args[0],(str,bytes,os.PathLike)):return
        path=Path(os.fsdecode(args[0])).resolve();mode,flags=args[1:3]
        writing=(isinstance(mode,str) and any(c in mode for c in 'wax+')) or bool(flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND))
        if writing:assert path in (OUT,MD),'No reserved/canonical admission writes';return
        if not path.is_relative_to(ROOT) or not path.exists():return
        assert path.suffix in ('.py','.json','.md') and path.stat().st_size<=16<<20
        assert '/results/' not in str(path) and '/source_archive/' not in str(path) and '.trace.json' not in path.name
        assert not any(s in path.name for s in ('learner-runtime','learner-finite','state-finite','runtime-reader-result','reader-result','finite-readout'))
        reads[str(path)]=reads.get(str(path),0)+path.stat().st_size;assert sum(reads.values())<=32<<20
    sys.addaudithook(audit)
    def cached_open(path,mode='r',buffering=-1,encoding=None,errors=None,newline=None):
        resolved=path.resolve()
        if mode not in ('r','rb') or not resolved.is_relative_to(H) or resolved.suffix not in ('.py','.json','.md'):
            return original_open(path,mode,buffering,encoding,errors,newline)
        stat=resolved.stat();identity=(stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns,stat.st_ctime_ns)
        if str(resolved) not in cache:
            with original_open(resolved,'rb') as stream:value=stream.read()
            cache[str(resolved)]=(identity,value)
        else:
            previous,value=cache[str(resolved)];assert previous==identity,'Frozen source changed';served[0]+=len(value)
        return io.BytesIO(value) if mode=='rb' else io.StringIO(value.decode('utf-8' if encoding in (None,'locale') else encoding,errors or 'strict'))
    Path.open=cached_open
    try:
        scope=dict(__name__='independent_helper_fixture_definition',__file__=str(PROOF))
        exec(compile(PROOF.read_text(),str(PROOF),'exec'),scope)
        # Reuse exact frozen RAM adapters only; skip the author's audit/output/tests.
        source=scope['_source'];tree=ast.parse(source)
        body=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='main').body
        first=next(i for i,n in enumerate(body) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='w' for t in n.targets))
        end=next(i for i,n in enumerate(body) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='positive' for t in n.targets))
        fixture=dict(scope['_namespace'])
        setup=ast.FunctionDef(name='_independent_setup',args=ast.arguments(posonlyargs=[],args=[],kwonlyargs=[],kw_defaults=[],defaults=[]),body=body[first:end]+[ast.Return(value=ast.Call(func=ast.Name(id='locals',ctx=ast.Load()),args=[],keywords=[]))],decorator_list=[])
        exec(compile(ast.fix_missing_locations(ast.Module(body=[setup],type_ignores=[])),str(PROOF)+':exact_RAM_adapters_only','exec'),fixture)
        fixture.update(fixture['_independent_setup']())
        w,helper,prep=fixture['w'],fixture['helper'],fixture['prep']
        assert helper._inverse==helper._original
        assert hashlib.sha256(helper._original.encode()).hexdigest()=='a3e0c281adcc1d21637cc3945ed920881a183df3e423de12c7e2691698be6ddb'
        packet=fixture['actual_packet'];assert packet['source_review_passed'] and not packet['blockers']
        assert len(prep['source_sha256'])==657 and packet['reviewed_source_sha256']==prep['source_sha256']
        assert packet['packet']['prepare-integration-v1.json']==fixture['ref'](w.PREPS['integration'])
        author=json.loads(PROOF_JSON.read_bytes());reader_contract=json.loads(READER_PREP.read_bytes())
        assert author['passed'] and not reader_contract['reader_implemented'] and reader_contract['default_off']
        assert reader_contract['PREP']==packet['packet']['prepare-integration-v1.json']
        assert reader_contract['independent_packet_review']==helper.PACKET_PIN
        # The future artifact's published map is exactly the map supplied to helper.main.
        reviewed=fixture['published']
        provenance=[fixture['ref'](path) for path in (HELPER,PROOF,PROOF_JSON,GUIDE,READER_PREP,READER_GUIDE,Path(__file__).resolve())]
        reviewed.update({r['path']:r['sha256'] for r in provenance})
        for path,(identity,value) in cache.items():
            if Path(path).suffix=='.py':
                digest=hashlib.sha256(value).hexdigest()
                assert path in reviewed and reviewed[path]==digest,'Imported source closure missing from published map: '+path
        # Each mandatory provider is checked against fresh retained source bytes.
        assert len(fixture['mandatory'])==10
        for path in fixture['mandatory']:
            assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==reviewed[path]
        run=fixture['run'];positive=run();assert positive['error'] is None,positive
        rows=positive['records'];review=rows[str(H/(P+'root-source-review-v1.json'))]
        ap=rows[str(w.APS['integration'])];mf=rows[str(H/(P+'queue-manifest-integration-v1.json'))]
        receipt=rows[str(H/(P+'root-actual-admission-v1.json'))]
        assert review['reviewed_source_sha256']==reviewed==ap['root_source_admission']['reviewed_source_sha256']
        for key in KEYS:assert review[key]==ap['root_source_admission'][key]==ap[key]==prep[key]
        assert ap['source_sha256']=={**prep['source_sha256'],str(w.PREPS['integration']):hashlib.sha256(fixture['prep_raw']).hexdigest(),ap['root_source_admission']['path']:ap['root_source_admission']['sha256']}
        assert len(ap['source_sha256'])==659 and len(mf['source_sha256'])==660
        assert mf['source_sha256']=={**ap['source_sha256'],str(w.APS['integration']):hashlib.sha256(fixture['encoded'](ap)).hexdigest()}
        assert receipt['source_files']==659 and receipt['framework_imports']==receipt['GPU_calls']==0 and receipt['qualification']=='ALL_HELD'
        for key in ('root_binding','original_corpus','GPU_UUIDs','expected_cache_counts'):assert ap[key]==prep[key]
        assert ap['expected_cache_counts']==w.cache_counts(6)
        assert ap['hardware_aware_placement']['root_admitted'] and ap['gate_up_base_cache']['root_admitted']
        assert not any(key in ap for key in ('combined_profile','backward_prefetch_prerequisites'))
        assert all(ap[key] is False for key in ('numerical_qualified','training_quality_qualified','broader_quality_qualified','performance_qualified'))
        assert positive['counters']['manifest_calls']==1 and positive['counters']['ancestor_admission_calls']>=2 and positive['counters']['prerequisite_calls']>=2,positive['counters']
        assert all(w.__dict__[k] is fixture['original'][k] for k in ('read','write','sha','load'))
        negatives=[]
        def reject(name,**kwargs):
            result=run(**kwargs);assert result['error'] and result['counters']['manifest_calls']==0,name
            if 'input_omit' in kwargs or 'prerequisite_omit' in kwargs or 'review_failure' in kwargs:assert not result['counters']['writes'],name
            negatives.append(dict(name=name,error=result['error'],RAM_writes=result['counters']['writes'],MF_written=False))
        for key in KEYS:reject('missing_published_'+key,prerequisite_omit=key)
        for path in fixture['mandatory']:reject('missing_input_provider:'+Path(path).name,input_omit=path)
        reject('missing_emitted_installer',emitted_omit=str(w.INSTALLER))
        for name,mutation in (
            ('extra_AP_registry_key',lambda p:p['source_sha256'].update({str(HELPER):fixture['helper_pin']['sha256']})),
            ('selected_orders',lambda p:p['hardware_aware_placement'].update(orders=[])),
            ('original_corpus',lambda p:p['original_corpus']['batches'][0]['per_rank'][0].update(input_tokens=1)),
            ('GPU_UUID_order',lambda p:p['GPU_UUIDs'].reverse()),
            ('metric_boundary',lambda p:p['sustained_runtime'].update(metric_boundary='changed')),
            ('cache_counts',lambda p:p['expected_cache_counts'].update(hits=1679)),
            ('placement_prerequisite',lambda p:p['placement_prerequisites']['placement_closed_runtime'].update(sha256='0'*64)),
            ('cache_prerequisite',lambda p:p['gate_up_cache_prerequisites'].clear()),
            ('cache_optin',lambda p:p['gate_up_base_cache'].update(root_admitted=False))):reject(name,mutation=mutation)
        for stage in ('packet','helper'):reject('failed_'+stage+'_review',review_failure=stage)
        # Physical default-off entry executes only definitions and prints a held result.
        previous=sys.argv;buffer=io.StringIO()
        try:
            sys.argv=[str(HELPER)]
            with contextlib.redirect_stdout(buffer):exec(compile(HELPER.read_text(),str(HELPER),'exec'),dict(__name__='__main__',__file__=str(HELPER)))
        finally:sys.argv=previous
        assert json.loads(buffer.getvalue())==dict(default_off=True,actual_admission=False,GPU_calls=0)
        assert not any(name in sys.modules for name in ('torch','triton','numpy','transformers','safetensors','pynvml'))
        result=dict(schema='independent_placement_replay_Arm_A_root_admission_helper_source_review_v1',passed=True,source_review_passed=True,blockers=[],
            gates=dict(exact_successful_MC_helper_whole_source_inverse=True,actual_frozen_packet_and_PREP657_identity=True,published_complete_provider_map_matches_executed_fixture=True,all_four_prerequisites_exact_in_independent_review_root_review_and_rootref=True,exact_helper_main_full_worker_admission_and_original_queue_validate=True,mandatory_ten_and_emitted_provider_omissions_reject=True,exact_AP659_and_MF660_registries=True,protected_objective_UUID_placement_cache_counts_and_metric_scope_preserved=True,default_off_physical_entry_no_admission=True,callbacks_restored_and_reserved_writes_blocked=True,no_actual_admission_framework_GPU_or_artifact_reads=True,reader_contract_held_originalsix_onefinite_and_new_cohort=True),
            reviewed_source_sha256=deepcopy(reviewed),**{key:deepcopy(prep[key]) for key in KEYS},
            packet=helper.PACKET_PIN,PREP=packet['packet']['prepare-integration-v1.json'],provenance=provenance,mandatory_ten=fixture['critical'],
            negative_controls=negatives,positive=dict(counters=positive['counters'],AP_source_count=659,MF_source_count=660,published_review_map_count=len(reviewed),all_four_prerequisites_propagated=True),
            fixture_scope='Exact frozen helper.main, current worker.admission with inherited protected comparisons and prerequisite guards, and original queue.validate execute. Canonical reads/writes/stat storage, future independent record, CPU47 affinity/timers and historical source-plan/admission prerequisites are declared strict RAM/metadata collaborators. Published map exactly equals the one supplied to helper.main; mandatory ten and observed imported source bytes are independently hashed. Historical registry digests are metadata contracts, not fresh rehashes of all657 files. Root actual rehash/admission remains required. The separate reader contract is held and has no implemented reader.',
            canonical_admission_writes=0,actual_admission_executed=False,actual_job_archive_trace_state_tensor_bytes=0,framework_imports=0,GPU_calls=0,
            eligibility='SOURCE_HELPER_ELIGIBLE_FOR_SEPARATE_ROOT_CPU_ADMISSION_ONLY',all_qualification_held=True,
            remaining_holds=['Root separately bounded actual source rehash/admission and canonical AP/MF','Implemented independently reviewed Arm A runtime/source/one-pass finite reader','Released exclusive leases and bounded original-six fit screen','Numerical,matched unprofiled timing and energy,training quality and sustained qualification'],
            resources=dict(CPU=45,math_threads=1,CUDA_VISIBLE_DEVICES='',RAM_cap_bytes=512<<20,wall_cap_seconds=90,source_metadata_cap=32<<20,source_metadata_bytes=sum(reads.values()),source_cache_bytes_served=served[0],wall_seconds=time.monotonic()-started,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),utc=datetime.now(timezone.utc).isoformat())
        assert not OUT.exists() and not MD.exists()
        OUT.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
        MD.write_text('Arm A admission helper independent source review PASS.\n\nThe actual frozen packet/PREP657 provider map and allfour prerequisite maps are bound before RAM helper execution. The published review contains exactly the complete map supplied to helper.main. Full current worker admission and original queue validation pass; source omissions, changed protected workload/UUID/order/cache counts, missing prerequisite maps and extra AP registry keys reject. AP659 and MF660 source sets remain exact. The physical CLI is default-off.\n\nNo canonical admission files, jobs, runtime/archive/state/trace/tensor payloads, framework or GPU calls were used. Historical source digests and predecessor admission bodies are declared metadata collaborators; root must separately rehash/admit actual sources. The Arm A reader remains a held contract. Fit, numerical, comparable unprofiled timing/energy, sustained and quality qualification remain held.\n')
        for path in (Path(__file__).resolve(),OUT,MD):path.chmod(0o444)
        print(json.dumps(dict(passed=True,gates=len(result['gates']),negatives=len(negatives),pins=[fixture['ref'](p) for p in (Path(__file__).resolve(),OUT,MD)],resources=result['resources'])))
    finally:Path.open=original_open

if __name__=='__main__':main()
