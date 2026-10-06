"""Source-bound acting API projection; preserve full raw trajectory and message indices."""
import argparse
import copy
from contextlib import redirect_stdout
import hashlib
import json
import marshal
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parents[2];LAB=ROOT/'grpo_workstation_lab'
VENDOR=ROOT/'benchmarks/vendor/mini-swe-agent/src'
CAPTURE=LAB/'adapters/real5_capture_runner_v2.py'
MODEL=VENDOR/'minisweagent/models/litellm_model.py'
RECEIPTS='summary_projection_receipts_v1.jsonl'


def need(value,message):
    if not value:raise ValueError(message)


def sha(data):return hashlib.sha256(data).hexdigest()


def indexed(messages,begin=0):
    return json.dumps([{'source_message_index':begin+i,'message':message}
        for i,message in enumerate(messages)],ensure_ascii=False)


def source_pins():
    paths=(Path(__file__),CAPTURE,MODEL,
        VENDOR/'minisweagent/models/utils/anthropic_utils.py',
        VENDOR/'minisweagent/models/utils/cache_control.py',
        ROOT/'benchmarks/resum_context.py')
    return {str(path.relative_to(ROOT)):sha(path.read_bytes()) for path in paths}


def prepare_identity(prepare):
    from types import FunctionType,CodeType
    import real5_capture_runner_v2 as capture
    function=getattr(prepare,'__func__',None)
    need(function is not None and Path(function.__code__.co_filename).resolve()==CAPTURE and
        function.__code__.co_name=='prepared','Exact installed hosted message preparation required')
    expected=[code for code in capture.install_message_preparation.__code__.co_consts
        if isinstance(code,CodeType) and code.co_name=='prepared']
    need(len(expected)==1 and function.__code__==expected[0],'Exact frozen preparation wrapper bytecode required')
    closure=dict(zip(function.__code__.co_freevars,[cell.cell_contents for cell in function.__closure__ or ()]))
    original=closure.get('original')
    need(isinstance(original,FunctionType) and Path(original.__code__.co_filename).resolve()==MODEL and
        original.__name__=='_prepare_messages_for_api','Exact original model API projection required')
    need(function.__globals__.get('normalize_hosted_messages') is capture.normalize_hosted_messages and
        getattr(prepare.__self__.config,'set_cache_control','unsupported') is None,
        'Exact neutral hosted normalization/cache configuration required')
    return {'method':'actual_ContextManager.prepare_messages_bound_to_installed_LitellmModel_hosted_wrapper',
        'wrapper_qualname':function.__qualname__,'original_qualname':original.__qualname__,
        'set_cache_control':None,'source_sha256':source_pins(),
        'wrapper_code_sha256':sha(marshal.dumps(function.__code__)),
        'original_code_sha256':sha(marshal.dumps(original.__code__)),
        'hosted_normalizer_code_sha256':sha(marshal.dumps(capture.normalize_hosted_messages.__code__))}


def project(prepare,messages):
    identity=prepare_identity(prepare);before=indexed(messages)
    projected=prepare(copy.deepcopy(messages))
    need(len(projected)==len(messages),'API projection dropped messages')
    for raw,visible in zip(messages,projected):
        need(isinstance(visible,dict) and visible.get('role')==raw.get('role') and
            prepare(copy.deepcopy([raw]))==[visible],'API projection reordered or context-transformed a message')
    need(indexed(messages)==before,'Raw trajectory mutated by API projection')
    return projected,identity


def projected_incremental(original,self,full,entries,*,source_begin,source_end):
    need(entries==full[source_begin:source_end] and len(entries)==source_end-source_begin,
        'Original source span must be complete and contiguous')
    visible,identity=project(self.prepare_messages,full)
    source_visible,source_identity=project(self.prepare_messages,entries)
    need(source_visible==visible[source_begin:source_end] and source_identity==identity,
        'Exact source-list API projection differs from indexed full-trajectory projection')
    raw_source=indexed(entries,source_begin);projected_source=indexed(visible[source_begin:source_end],source_begin)
    record={'kind':'actual_acting_API_source_projection_v1','source_begin':source_begin,'source_end':source_end,
        'full_prefix_message_count':len(full),'raw_full_indexed_trajectory_sha256':sha(indexed(full).encode()),
        'raw_original_indexed_source_sha256':sha(raw_source.encode()),'raw_original_source_chars':len(raw_source),
        'projected_source_sha256':sha(projected_source.encode()),'projected_source_chars':len(projected_source),
        'projection_identity':identity,'all_message_indices_preserved':True,'raw_trajectory_mutated':False,
        'per_message_mapping':[{'source_message_index':i,
            'raw_message_sha256':sha(json.dumps(full[i],ensure_ascii=False).encode()),
            'projected_message_sha256':sha(json.dumps(visible[i],ensure_ascii=False).encode())}
            for i in range(len(full))]}
    self._log(RECEIPTS,record)
    return original(self,visible,source_visible,source_begin=source_begin,source_end=source_end)


def installed_prepare():
    sys.path[:0]=[str(VENDOR),str(LAB/'adapters')]
    with redirect_stdout(sys.stderr):
        import real5_capture_runner_v2 as capture
        from minisweagent.models.litellm_model import LitellmModel
        capture.install_message_preparation()
    model=object.__new__(LitellmModel);model.config=SimpleNamespace(set_cache_control=None)
    return model._prepare_messages_for_api


def _validate_native(run,raw):
    need(raw.get('config',{}).get('model',{}).get('set_cache_control','unsupported') is None,
        'Actual episode neutral API cache configuration required')
    visible,identity=project(installed_prepare(),raw['messages'])
    receipt_path=run/RECEIPTS
    receipts=[] if not receipt_path.exists() else [json.loads(line) for line in receipt_path.read_text().splitlines() if line.strip()]
    requests=[json.loads(line) for line in (run/'context_requests.jsonl').read_text().splitlines() if line.strip()]
    need(all(x['messages'][:2]==visible[:2] for x in requests if x.get('request_kind')=='agent'),
        'Projected original system/task differs from actual acting API messages')
    observed=[]
    for receipt in receipts:
        a,b,n=receipt['source_begin'],receipt['source_end'],receipt['full_prefix_message_count']
        need(0<=a<b<=n<=len(raw['messages']) and receipt['projection_identity']==identity,
            'Projection range/source identity differs')
        raw_source=indexed(raw['messages'][a:b],a);projected_source=indexed(visible[a:b],a)
        need(receipt['raw_full_indexed_trajectory_sha256']==sha(indexed(raw['messages'][:n]).encode()) and
            receipt['raw_original_indexed_source_sha256']==sha(raw_source.encode()) and
            receipt['raw_original_source_chars']==len(raw_source) and
            receipt['projected_source_sha256']==sha(projected_source.encode()) and
            receipt['projected_source_chars']==len(projected_source) and
            receipt['all_message_indices_preserved'] is True and receipt['raw_trajectory_mutated'] is False,
            'Raw to projected source mapping differs')
        mapping=[{'source_message_index':i,'raw_message_sha256':sha(json.dumps(raw['messages'][i],ensure_ascii=False).encode()),
            'projected_message_sha256':sha(json.dumps(visible[i],ensure_ascii=False).encode())} for i in range(n)]
        need(receipt['per_message_mapping']==mapping,'Complete per-message projection equality differs')
        chunks=[x for x in requests if x.get('kind')=='summary_chunk' and x.get('source_begin')==a and x.get('source_end')==b]
        need(chunks and all(x['source_sha256']==receipt['projected_source_sha256'] and
            x['source_chars']==receipt['projected_source_chars'] for x in chunks),'Actual compactor source is unrelated to projected trajectory')
        observed.append((a,b,receipt['projected_source_sha256']))
    needed={(x['source_begin'],x['source_end'],x['source_sha256']) for x in requests if x.get('kind')=='summary_chunk'}
    need(len(observed)==len(set(observed)) and set(observed)==needed,'Missing/duplicate projection receipt')
    return {'messages':visible,'proof':{'kind':'verified_actual_raw_to_acting_API_projection_v1',
        'raw_trajectory_file_sha256':sha((run/'trajectory.json').read_bytes()),
        'raw_full_indexed_trajectory_sha256':sha(indexed(raw['messages']).encode()),
        'projected_full_indexed_trajectory_sha256':sha(indexed(visible).encode()),
        'projection_receipts_sha256':sha(receipt_path.read_bytes()) if receipt_path.exists() else None,
        'projection_identity':identity,'complete_per_message_source_equality_verified':True,
        'first_two_projected_base_messages_verified':True,'raw_message_count':len(raw['messages']),
        'projected_message_count':len(visible),'projection_records':len(receipts),
        'raw_trajectory_preserved':True,'canonical_matched_policy_qualified':False}}


def validate_projection_receipts(run_dir,raw_trajectory):
    run=Path(run_dir).resolve();need(run.is_relative_to(LAB/'experiments'),'Only actual lab episode evidence permitted')
    need(json.loads((run/'trajectory.json').read_text())==raw_trajectory,'Actual raw trajectory bytes/value changed')
    argv=[str(ROOT/'benchmarks/agent-env/bin/python'),str(Path(__file__)),'--validate-run',str(run)]
    result=subprocess.run(argv,check=True,capture_output=True,text=True,timeout=90,
        env={**os.environ,'CUDA_VISIBLE_DEVICES':'','PYTHONDONTWRITEBYTECODE':'1','OMP_NUM_THREADS':'2',
            'MKL_NUM_THREADS':'2','LITELLM_LOCAL_MODEL_COST_MAP':'True'})
    value=json.loads(result.stdout);return value['messages'],value['proof']


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--validate-run',type=Path);args=parser.parse_args()
    need(args.validate_run is not None,'CPU validation run required')
    run=args.validate_run.resolve();need(run.is_relative_to(LAB/'experiments'),'Only lab evidence permitted')
    print(json.dumps(_validate_native(run,json.loads((run/'trajectory.json').read_text()))))
