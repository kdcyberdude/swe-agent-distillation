"""Default-off V1 physical-identity repair; exact pre-source failure recovery only."""
import ast,hashlib,json
from pathlib import Path
_physical=Path(__file__).resolve()
_here=_physical.parent
_prefix='sft31-placement-replay-sustained-reader-resume-20261011-'
_prior=_here/(_prefix+'reader-v1.py')
_raw=_prior.read_bytes()
if hashlib.sha256(_raw).hexdigest()!='1800487a18a2fc375c84c4b5a958217faa2754b06ef1cf6e7b790141ea13562f':
    raise ValueError('Frozen sustained reader V1')
_original=_raw.decode()
_changes=tuple((name+'-v1.json',name+'-v2.json') for name in
    ('root-review','source-closure','runtime-closure','finite-gate','finite-closure','failure'))+(
    ('placement_replay_sustained_actualN_reader_failure_v1','placement_replay_sustained_actualN_reader_failure_v2'),)
_source=_original
for _before,_after in _changes:
    if _before not in _source or _after in _source:raise ValueError('Exact new output identity '+_before)
    _source=_source.replace(_before,_after)
_inverse=_source
for _before,_after in reversed(_changes):_inverse=_inverse.replace(_after,_before)
if _inverse!=_original:raise ValueError('Whole V1 inverse; only new output/failure identities')
_entry="if __name__=='__main__':main()"
if _source.count(_entry)!=1 or not _source.rstrip().endswith(_entry):raise ValueError('Exact physical V1 main placement')
exec(compile(_source.rsplit(_entry,1)[0],str(_physical)+':private_frozen_V1_identity_successor','exec'),globals())
_v1_load=load
ENTRY_RECOVERY={
    'failed_reader':dict(path=str(_prior),bytes=23515,sha256='1800487a18a2fc375c84c4b5a958217faa2754b06ef1cf6e7b790141ea13562f'),
    'failure':dict(path=str(_here/(_prefix+'failure-v1.json')),bytes=453,sha256='779d8cfc81c3dcc013b8a469c09fbfad5d36f384269ea7bdcfba659675b43fd9'),
    'root_permit':dict(path=str(_here/(_prefix+'root-review-v1.json')),bytes=11005,sha256='966470a734d8f54e90adcb364e20373f0505c7fa27458284a60e327ec185128f')}
REQUIRED_KEYS=REQUIRED_KEYS|{'pre_source_entry_recovery'}
def _retained(reference):
    path=Path(reference['path'])
    require(path.is_absolute() and path.resolve()==path and not path.is_symlink() and path.is_file()
        and path.stat().st_size==reference['bytes'] and 0<reference['bytes']<=32<<10,'Exact bounded retained entry metadata before read')
    raw=path.read_bytes()
    require(len(raw)==reference['bytes'] and hashlib.sha256(raw).hexdigest()==reference['sha256'],'Exact retained entry metadata bytes')
    value=json.loads(raw);require(type(value) is dict,'Retained entry metadata object');return value
def load():
    reader,provider=_v1_load()
    # The real composed main checks its own __file__, independently of code.co_filename.
    reader.__file__=provider.__file__=str(_physical)
    reader._provider_bytes+=len(_raw)
    previous=reader._entry_contract
    def entry(path):
        previous(path)
        raw=path.read_bytes()
        require(dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())==reader._entry_review_pin,'Stable current root permit')
        review=json.loads(raw)
        require(review['pre_source_entry_recovery']==ENTRY_RECOVERY,'Explicit exact pre-source identity failure only')
        failure=_retained(ENTRY_RECOVERY['failure']);prior=_retained(ENTRY_RECOVERY['root_permit'])
        require(failure['schema']=='placement_replay_sustained_actualN_reader_failure_v1'
            and failure['passed'] is False and failure['exception_type']=='ValueError'
            and failure['exception']=='Exact root current-reader/source/runtime/finite cost admission'
            and failure['retained_finite_gate'] is None and failure['GPU_calls']==0
            and failure['qualification_promoted'] is False,'Only exact retained pre-source identity rejection')
        require(prior['reader']==ENTRY_RECOVERY['failed_reader'] and prior['cost']==COST and prior['job_label']==JOB_LABEL
            and all(prior[key]==review[key] for key in ('GPU_AP','GPU_MF','GPU_source_admission','lease_provider',
                'state_descriptor_provider','root_admission_helper','placement_prerequisites','gate_up_cache_prerequisites','integration_prerequisite')),
            'Original job/providers/cost and root source prerequisite identities unchanged')
        require(not any((_here/(_prefix+name+'-v1.json')).exists() for name in
            ('source-closure','runtime-closure','finite-gate','finite-closure')),'No prior source/runtime/finite output permits entry recovery')
        reader._provider_bytes+=len(raw)+ENTRY_RECOVERY['failure']['bytes']+ENTRY_RECOVERY['root_permit']['bytes']
    reader._entry_contract=entry
    return reader,provider
if __name__=='__main__':main()
