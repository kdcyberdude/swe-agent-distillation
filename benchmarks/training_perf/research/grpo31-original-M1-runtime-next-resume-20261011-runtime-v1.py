"""PRIVATE, default-off request/capture helpers. No calibration or actor authority."""
import hashlib
import json
import os
from pathlib import Path
import signal
import stat
import sys
from types import ModuleType
import urllib.request

ROOT = Path('/home/kd/Desktop/proj/gemma_swe')
HERE = ROOT / 'benchmarks/training_perf/research'
CAPTURE = HERE / 'grpo31-original-M1-capture-next-resume-20261011-core-v1.py'
CAPTURE_SHA = '34c7980a49fb53cd9438ae8336d0f72c9fda933252c42ee7e226c8f3de09dadb'
CAPTURE_PREP = HERE / 'grpo31-original-M1-capture-next-resume-20261011-preparation-v1.json'
CAPTURE_PREP_SHA = '5772ff540392a9d33553813fceadab891bea85bc15b47b7b9f15fae8aaea18a3'
OPERAND = HERE / 'grpo31-ACTING-observer-profile-first-ACTING-original-operand-v1.json'
OPERAND_SHA = '793ecd7ceb960bee30a6bc92d3b0fe772eced80632685f828bd25c8effb59007'
BODY_SHA = '3afa1746f825596660c12d257e27373ce8ea26d0e8137d2073d86ac6f26f2166'


def require(ok, message):
    if not ok: raise ValueError(message)


def digest(raw): return hashlib.sha256(raw).hexdigest()


def content_identity(info):
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_uid, stat.S_IMODE(info.st_mode))


def content_read(path, before=None, cap=65536):
    path = Path(path); before = path.lstat() if before is None else before
    require(path.is_absolute() and path == path.resolve() and not path.is_symlink()
            and stat.S_ISREG(before.st_mode) and before.st_uid == os.getuid()
            and stat.S_IMODE(before.st_mode) == 0o600 and 0 < before.st_size <= cap,
            'Canonical owned bounded content record')
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(fd, 'rb') as stream:
        require(content_identity(os.fstat(stream.fileno())) == content_identity(before), 'Opened record identity')
        raw = stream.read(cap + 1)
        require(content_identity(os.fstat(stream.fileno())) == content_identity(before), 'Stable open record')
    require(len(raw) == before.st_size and len(raw) <= cap
            and content_identity(path.lstat()) == content_identity(before), 'Stable completed record content')
    return raw


def cleanup_API_preflight():
    require(Path(sys.executable).resolve() == Path('/usr/bin/python3').resolve()
            and callable(getattr(os, 'pidfd_open', None))
            and callable(getattr(signal, 'pidfd_send_signal', None)),
            'System Python coordinator with original callable PIDFD cleanup APIs')


def capture_core():
    raw = CAPTURE.read_bytes(); require(digest(raw) == CAPTURE_SHA, 'Frozen capture source')
    original = raw.decode()
    before = "    if (descriptor.cg_mode.name != 'FULL' or descriptor.num_tokens != 1"
    after = ("    if len(input_batch.req_ids) == 1 and input_batch.req_ids[0] in getattr(runner, '_grpo_v5_warmup_pending', set()):\n"
             "        return None  # Exact original internal sampler warmup; no arm or export.\n" + before)
    require(original.count(before) == 1, 'One pre-ACTING warmup seam')
    compiled = original.replace(before, after)
    old_episode = "request['episode'] == 'K6'"
    new_episode = "request['episode'] == 'ORIGINAL_FIRST_ACTING_REQUEST'"
    require(compiled.count(old_episode) == 1, 'One explicit diagnostic episode scope')
    compiled = compiled.replace(old_episode,new_episode)
    require(compiled.replace(new_episode,old_episode).replace(after, before) == original,
            'Whole capture inverse except exact warmup skip and diagnostic scope label')
    module = ModuleType('_private_original_M1_capture'); module.__file__ = str(CAPTURE)
    exec(compile(compiled, str(CAPTURE) + ':private_internal_warmup_guard', 'exec'), module.__dict__)
    module._original_source = original; module._compiled_source = compiled
    return module


def admission(assembly, manifest):
    ref = manifest['original_M1_runtime']['admission']; row = assembly.record(ref, 65536)
    require(row['schema'] == 'grpo31_original_M1_private_runtime_admission_v1'
            and row['root_authorized_once'] is True and row['diagnostic_only'] is True
            and row['phase'] == 'ACTING' and row['episode_replay'] is False and row['policy_version'] == 'base'
            and row['selected_layer'] == 5 and row['startup_admission'] == manifest['private_actor_startup']['admission']
            and row['manifest_path'] == str(Path(manifest['resource_request']['artifact_root']) / 'manifest.json')
            and row['capture_preparation'] == dict(path=str(CAPTURE_PREP), bytes=16156, sha256=CAPTURE_PREP_SHA)
            and row['request_wall_seconds'] == 30 and row['completion_token_cap'] == 2048
            and row['whole_GRPO_cycle_qualified'] is False and row['calibration_eligible'] is False,
            'Explicit fresh root exact first-ACTING request/capture authority')
    require(type(row['root_request_id']) is str and row['root_request_id'].startswith(manifest['id'] + '-M1-')
            and '/' not in row['root_request_id'] and len(row['root_request_id']) <= 128,
            'Unique owned native HTTP request identity')
    require(row['original_operand'] == dict(path=str(OPERAND),bytes=54131,sha256=OPERAND_SHA)
            and row['request_body_sha256'] == BODY_SHA
            and row['rendered_ID_policy'] == 'fresh_actual_native_before_request_receipt_same_issued_body_and_request_id',
            'Pinned original operand/fresh native rendered-ID source join')
    return row, ref


def diagnostic_request_body(assembly, manifest, row):
    operand = assembly.record(row['original_operand'],65536)
    raw = operand['request_body_utf8'].encode('utf-8')
    require(digest(raw) == BODY_SHA == operand['request_body_sha256'] == row['request_body_sha256'], 'Exact original request UTF8 bytes')
    original = json.loads(raw)
    require(isinstance(original.get('messages'), list) and original['messages']
            and original['max_tokens'] == 2048 and original['seed'] == 2026092902
            and original['temperature'] == original['top_p'] == 1 and original['top_k'] == original['min_p'] == 0
            and original.get('n', 1) == 1 and not original.get('lora_request'), 'Exact original single BASE sampling body')
    argv = manifest['actor_argv']; require('--served-model-name' in argv, 'Original served model alias')
    require(original['model'] == argv[argv.index('--served-model-name') + 1], 'Original q targets exact current actor alias')
    # Native X-Request-Id header selects the new request identity; body bytes are unchanged.
    require(len(raw) <= 65536, 'Original q diagnostic body64KiB cap')
    return original, raw


def create(path, raw):
    path = Path(path)
    require(path.is_absolute() and path == path.resolve() and not path.exists() and not path.is_symlink(), 'Fresh exact owned export')
    directory = path.parent.lstat()
    require(stat.S_ISDIR(directory.st_mode) and directory.st_uid == os.getuid()
            and stat.S_IMODE(directory.st_mode) == 0o700, 'Private owned export directory')
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, 'wb') as stream:
        require(stream.write(raw) == len(raw), 'Complete export write'); stream.flush(); os.fsync(stream.fileno())
    return dict(path=str(path), bytes=len(raw), sha256=digest(raw))


def install_capture(runner, assembly):
    manifest, _ = assembly.manifest_gate(Path(os.environ[assembly.ENV]), runtime=True)
    row, ref = admission(assembly, manifest)
    prep = assembly.record(row['capture_preparation'])
    core = capture_core()
    import torch  # Only after every inherited actual worker/manifest/startup guard.
    def authorize(runner, batch, descriptor):
        directory = Path(manifest['resource_request']['artifact_root'])
        ready_path = directory / 'M1' / 'owner-ready.json'
        ready_raw = content_read(ready_path); ready = json.loads(ready_raw)
        identity = runner._grpo31_resident_decode_startup_metadata
        require(ready['runtime_admission'] == ref and ready['actual_GPU_UUID_owner_join_verified'] is True
                and ready['startup_identity'] == {key: identity[key] for key in
                    ('pid','start_ticks','boot_id','invocation_id','cgroup')}, 'Current original owned startup→request join')
        request_path = Path(runner._grpo_request_receipt_v5)
        require(request_path.parent == directory / 'resident', 'Original native resident request receipt path')
        request_raw = content_read(request_path); request = json.loads(request_raw)
        expected_id = 'chatcmpl-' + row['root_request_id']
        require(request['event'] == 'zero_adapter_request_registered' and request['native_request_id'] == expected_id
                and request['native_request_id'] == runner._grpo_request_id_v5 == batch.req_ids[0]
                and len(request['prompt_sha256']) == 64 and request['prompt_token_count'] > 0
                and request['pid'] == identity['pid'] and request['boot_id'] == identity['boot_id']
                and request['invocation_id'] == identity['invocation_id'] and request['policy_version'] == 'base'
                and request['loaded_lora_adapter_ids'] == [], 'Exact native original first-ACTING rendered request')
        require(tuple(batch.input_ids.shape) == tuple(batch.positions.shape) == (1,), 'Exact post-prepare M1 token buffers')
        token = int(batch.input_ids[0].item()); position = int(batch.positions[0].item())
        require(position >= request['prompt_token_count'], 'Actual decode after original prompt preparation')
        _, body = diagnostic_request_body(assembly, manifest, row)
        return dict(phase='ACTING',episode='ORIGINAL_FIRST_ACTING_REQUEST',policy_version='base',native_request_id=expected_id,
            diagnostic_scope='exact original first-ACTING request; no episode replay/full ACTING/cycle claim',
            rendered_prompt_ids_sha256=request['prompt_sha256'],body_sha256=digest(body),
            root_runtime_authority=dict(admission=ref,owner_ready=dict(path=str(ready_path),bytes=len(ready_raw),sha256=digest(ready_raw))),
            resident_identity=ready['startup_identity'],prepared_token_witness=dict(native_request_id=expected_id,
                token_id=token,position=position,model_step=position-request['prompt_token_count']+1,
                source_join=dict(staged_runner_sha256=prep['source_sha256'][str(ROOT/'grpo_workstation_lab/adapters/vllm30_v2_capture_staged_v5/vllm/v1/worker/gpu/model_runner.py')],
                    input_ids_pointer=batch.input_ids.data_ptr(),positions_pointer=batch.positions.data_ptr(),
                    request_receipt=dict(path=str(request_path),bytes=len(request_raw),sha256=digest(request_raw)))))
    def export(raw, metadata):
        directory = Path(manifest['resource_request']['artifact_root']) / 'M1'
        binary = create(directory/'native-M1.bin', raw)
        companion = json.dumps(dict(schema='grpo31_original_M1_runtime_export_v1',binary=binary,
            metadata=metadata,runtime_admission=ref,calibration_eligible=False,wholecycle_qualified=False),
            sort_keys=True,separators=(',', ':'),allow_nan=False).encode()+b'\n'
        require(len(companion) <= 65536 and len(raw)+len(companion) <= 1048576, 'Combined once-only capture export1MiB')
        return create(directory/'native-M1.json',companion)
    state = core.install(runner,torch,enabled=True,preparation=prep,authorize_request=authorize,export_once=export)
    state['runtime_core'] = core
    return state


def prepare_capture(runner, batch, descriptor, dummy_run):
    return runner._grpo31_M1_capture['runtime_core'].prepare(runner,batch,descriptor,dummy_run)


def finish_capture(runner, batch, descriptor, dummy_run):
    return runner._grpo31_M1_capture['runtime_core'].finish(runner,batch,descriptor,dummy_run)


def request_and_capture(assembly, ops, owner, witness_row, witness_ref, manifest, out):
    row, ref = admission(assembly,manifest)
    # Parent has just executed the original live PID/start/invocation/cgroup/UUID witness gate.
    ready=dict(schema='grpo31_original_M1_owned_request_ready_v1',runtime_admission=ref,
        actual_GPU_UUID_owner_join_verified=True,startup_witness=witness_ref,
        startup_identity={key:witness_row[key] for key in ('pid','start_ticks','boot_id','invocation_id','cgroup')})
    create(out/'M1'/'owner-ready.json',json.dumps(ready,sort_keys=True,separators=(',', ':')).encode()+b'\n')
    _, body=diagnostic_request_body(assembly,manifest,row)
    port=manifest['resource_request']['ports'][0]
    request=urllib.request.Request('http://127.0.0.1:'+str(port)+'/v1/chat/completions',data=body,
        headers={'Content-Type':'application/json','X-Request-Id':row['root_request_id']},method='POST')
    with urllib.request.urlopen(request,timeout=30) as response:
        require(response.status==200,'Native original q diagnostic request completed')
        raw=response.read(1048577)
    require(len(raw)<=1048576,'Bounded native diagnostic completion response')
    # Do not manufacture output/quality evidence from a successful HTTP status.
    capture_path=out/'M1'/'native-M1.json'; capture_raw=content_read(capture_path)
    capture=json.loads(capture_raw)
    require(capture['schema']=='grpo31_original_M1_runtime_export_v1' and capture['runtime_admission']==ref
        and capture['metadata']['request']['native_request_id']=='chatcmpl-'+row['root_request_id']
        and capture['metadata']['represented_tensor_bytes']==150528 and capture['metadata']['device_flags_after_join']==[1,1]
        and capture['metadata']['dummy_run'] is False and capture['metadata']['graph_mode']=='FULL'
        and capture['binary']['path']==str(out/'M1'/'native-M1.bin')
        and 150536<=capture['binary']['bytes']<=1048576 and len(capture['binary']['sha256'])==64,
        'Actual native M1 once export metadata; raw tensor hash/read remains separately gated')
    binary=Path(capture['binary']['path']); info=binary.lstat()
    require(stat.S_ISREG(info.st_mode) and stat.S_IMODE(info.st_mode)==0o600 and info.st_uid==os.getuid()
        and not binary.is_symlink() and binary.resolve()==binary and info.st_size==capture['binary']['bytes'], 'Actual capture stat budget')
    result=dict(schema='grpo31_original_first_ACTING_request_capture_result_v1',runtime_admission=ref,
        HTTP_status=200,response_bytes=len(raw),response_sha256=digest(raw),capture_metadata=dict(path=str(capture_path),
        bytes=len(capture_raw),sha256=digest(capture_raw)),capture_binary=capture['binary'],
        scope='One exact original first-ACTING body/seed/native2048 cap; no episode replay/full ACTING/cycle/quality/timing gain',
        raw_tensor_independent_hash_pass=False,calibration_eligible=False,whole_GRPO_cycle_qualified=False)
    create(out/'M1'/'request-result.json',json.dumps(result,sort_keys=True,separators=(',', ':')).encode()+b'\n')
    return result


if __name__=='__main__':
    print('DEFAULT_OFF: fresh root original-request authority/private worker/owned parent required')
