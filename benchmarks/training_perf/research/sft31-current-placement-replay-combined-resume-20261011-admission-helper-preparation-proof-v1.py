"""Focused Arm A successor of the successful MC helper RAM proof; no actual admission."""
import ast,hashlib,io,os,sys
from pathlib import Path
from types import FunctionType
HERE=Path(__file__).resolve().parent
BASE=HERE/'sft31-current-placement-matching-control-resume-20261011-admission-helper-preparation-proof-v1.py'
raw=BASE.read_bytes()
BASE_SHA='83a4df40e25e27625fb6fdc722abe2f675d0a652bd9958a6449a65395c4f7c19'
if hashlib.sha256(raw).hexdigest()!=BASE_SHA:raise ValueError('Exact successful MC helper proof')
_original=raw.decode()
OLD='sft31-current-placement-matching-control-resume-20261011-'
NEW='sft31-current-placement-replay-combined-resume-20261011-'
CHANGES=((OLD,NEW),('os.sched_getaffinity(0)=={43}','os.sched_getaffinity(0)=={44}'),
    ('(59,59)','(115,115)'),("len(prep['source_sha256'])==609","len(prep['source_sha256'])==657"),
    ('independent-source-review-v1.json','combined-independent-source-review-v1.json'),
    ('def run(input_omit=None,emitted_omit=None,mutation=None,review_failure=None):',
     'def run(input_omit=None,emitted_omit=None,mutation=None,review_failure=None,prerequisite_omit=None):'),
    ("assert len(prep['source_sha256'])==657 and prep['default_off'] and not prep['dispatch_allowed']",
     "assert len(prep['source_sha256'])==657 and prep['default_off'] and not prep['dispatch_allowed']\n packet_raw=(H/(P+'combined-independent-source-review-v1.json')).read_bytes();actual_packet=json.loads(packet_raw)\n packet_pin=dict(path=str(H/(P+'combined-independent-source-review-v1.json')),bytes=len(packet_raw),sha256=hashlib.sha256(packet_raw).hexdigest())\n assert packet_pin['sha256']=='192080cbbefe800afd2b7daecce82251103808813ac33e680bdb8b4478b284d7'\n assert actual_packet['source_review_passed'] and actual_packet['reviewed_source_sha256']==prep['source_sha256']"),
    ("published={**prep['source_sha256'],**{r['path']:r['sha256'] for r in (helper_pin,proof_pin,guide_pin)}}",
     "helper_ancestors=[ref(H/'sft31-current-placement-matching-control-resume-20261011-admission-helper-preparation-v1.py'),ref(H/'sft31-current-placement-matching-control-resume-20261011-admission-helper-preparation-proof-v1.py')]\n published={**prep['source_sha256'],**{r['path']:r['sha256'] for r in (helper_pin,proof_pin,guide_pin,packet_pin,*helper_ancestors)}}"),
    ("packet=dict(source_review_passed=True,blockers=[],gates=dict(synthetic_review=True),reviewed_source_sha256=deepcopy(prep['source_sha256']))",
     'packet=deepcopy(actual_packet)'),
    ("memory[str(packet_path)],memory[str(independent_path)]=encoded(packet),encoded(independent)",
     "memory[str(packet_path)],memory[str(independent_path)]=(encoded(packet) if review_failure=='packet' else packet_raw),encoded(independent)"),
    ("independent=dict(source_review_passed=True,blockers=[],gates=dict(synthetic_helper_review=True),reviewed_source_sha256=deepcopy(published))",
     "independent=dict(source_review_passed=True,blockers=[],gates=dict(synthetic_helper_review=True),reviewed_source_sha256=deepcopy(published),**{k:deepcopy(prep[k]) for k in ('current_MLP_prerequisites','combined_actual_prerequisites','placement_prerequisites','gate_up_cache_prerequisites')})\n  if prerequisite_omit:independent.pop(prerequisite_omit)"),
    ("('matching_assignment',lambda p:p['root_binding']['matching_control'].update(assignment='placement'))",
     "('selected_orders',lambda p:p['hardware_aware_placement'].update(orders=[]))"),
    (" assert not any(k in admitted for k in ('hardware_aware_placement','gate_up_base_cache','combined_profile','backward_prefetch_prerequisites'))",
     " assert set(w.NEW_FIELDS)<=set(admitted) and admitted['hardware_aware_placement']['numerical_cohort']==w._placement.COHORT\n assert admitted['hardware_aware_placement']['root_admitted'] and admitted['gate_up_base_cache']['root_admitted']\n assert admitted['placement_prerequisites']==review['placement_prerequisites']==prep['placement_prerequisites']\n assert admitted['gate_up_cache_prerequisites']==review['gate_up_cache_prerequisites']==prep['gate_up_cache_prerequisites']\n assert admitted['expected_cache_counts']==w.cache_counts(6)\n assert not any(k in admitted for k in ('combined_profile','backward_prefetch_prerequisites'))"),
    ('matching_control_protected_fields_preserved=True,no_placement_cache_backward_profile_optin=True',
     'placement_and_cache_protected_fields_preserved=True,no_backward_profile_optin=True'),
    ('prepared_matching_control_admission_helper_RAM_source_proof_v1','prepared_placement_replay_Arm_A_helper_RAM_source_proof_v1'),
    ("positive=run();assert positive['error'] is None,positive",
     "positive=run();assert positive['error'] is None,positive\n assert helper._inverse==helper._original\n previous=sys.argv\n try:\n  sys.argv=[str(HELPER)]\n  with contextlib.redirect_stdout(io.StringIO()):exec(compile(HELPER.read_text(),str(HELPER),'exec'),dict(__name__='__main__',__file__=str(HELPER)))\n finally:sys.argv=previous"),
    ("review=positive['records'][str(H/(P+'root-source-review-v1.json'))]",
     "for key in ('current_MLP_prerequisites','combined_actual_prerequisites','placement_prerequisites','gate_up_cache_prerequisites'):\n  r=run(prerequisite_omit=key);assert r['error'] and not r['counters']['writes'];negatives.append(dict(name='missing_independent_'+key,error=r['error'],MF_written=False))\n review=positive['records'][str(H/(P+'root-source-review-v1.json'))]"),
    ('CPU=43','CPU=44'),('wall_cap_seconds=60','wall_cap_seconds=120'),
    ('Future independent review records, affinity/timers,',
     'Exact frozen packet bytes and future helper-independent review, affinity/timers,'),
    ('source_metadata_bytes=sum(reads.values())','source_metadata_bytes=sum(reads.values())+_wrapper_provider_bytes,source_cache_bytes_served=_cache_served[0]'),
    ('declared=set(prep[\'source_sha256\'])|{str(HELPER),str(Path(__file__).resolve())}','declared=set(published)'),
    (" for stage in ('packet','helper'):\n  r=run(review_failure=stage)",
     " for name,mutation in [('cache_optin',lambda p:p['gate_up_base_cache'].update(root_admitted=False)),('placement_optin',lambda p:p['hardware_aware_placement'].update(source_review_passed=False)),('placement_prerequisite',lambda p:p['placement_prerequisites']['placement_closed_runtime'].update(sha256='0'*64)),('cache_prerequisite',lambda p:p['gate_up_cache_prerequisites'].clear()),('cache_counts',lambda p:p['expected_cache_counts'].update(hits=1679))]:\n  r=run(mutation=mutation);assert r['error'] and r['counters']['manifest_calls']==0;negatives.append(dict(name=name,error=r['error'],MF_written=False))\n for stage in ('packet','helper'):\n  r=run(review_failure=stage)"))
_source=_original
for before,after in CHANGES:
    if _source.count(before)!=1:raise ValueError('One exact helper proof seam '+before[:80])
    _source=_source.replace(before,after,1)
_inverse=_source
for before,after in reversed(CHANGES):_inverse=_inverse.replace(after,before,1)
if _inverse!=_original:raise ValueError('Whole successful RAM proof inverse')
_cache_served=[0]
_namespace=dict(__name__='private_Arm_A_helper_RAM_proof',__file__=__file__,_wrapper_provider_bytes=len(raw),_cache_served=_cache_served)
exec(compile(_source,__file__+':whole_successful_helper_proof_inverse','exec'),_namespace)
if __name__=='__main__':
    # Cache only source metadata opened by the real provider guards; no digest forgery.
    original_open=Path.open;cache={}
    def cached_open(path,mode='r',buffering=-1,encoding=None,errors=None,newline=None):
        resolved=path.resolve()
        if mode not in ('r','rb') or not resolved.is_relative_to(HERE) or resolved.suffix not in ('.py','.json','.md'):
            return original_open(path,mode,buffering,encoding,errors,newline)
        stat=resolved.stat();identity=(stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns,stat.st_ctime_ns)
        if str(resolved) not in cache:
            with original_open(resolved,'rb') as stream:value=stream.read()
            cache[str(resolved)]=(identity,value)
        else:
            previous,value=cache[str(resolved)];assert previous==identity,'Frozen proof source changed'
            _cache_served[0]+=len(value)
        return io.BytesIO(value) if mode=='rb' else io.StringIO(value.decode('utf-8' if encoding in (None,'locale') else encoding,errors or 'strict'))
    Path.open=cached_open
    try:_namespace['main']()
    finally:Path.open=original_open
