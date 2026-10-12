"""Root-only, default-off current-boot identities; no library load or GPU action.

The small interpreter and vLLM native library get new full hashes. The model
keeps its earned full hash with a new stat/header observation; its old full-hash
boot remains explicit. This produces identity evidence, never actor authority.
"""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import signal
import struct
import time

ROOT=Path(__file__).resolve().parents[3]
HERE=Path(__file__).resolve().parent
PREFIX='baseline32k-vllm-batch-'
INTERPRETER=ROOT/'benchmarks/.venv/bin/python'
NATIVE=ROOT/'benchmarks/.venv/lib/python3.12/site-packages/vllm/_C_stable_libtorch.abi3.so'
MODEL=ROOT/'models/gemma-4-31b-it-qat-w4a16-ct/model.safetensors'
CONFIG=MODEL.parent/'config.json'
FULL=HERE/'large-SFT-postrestart-checkpoint-fullhash-20261010-result-v1.json'
FULL_SHA='df6695568dc945c594adeab872235e492bcbc96af9f6ca3aa2a8026680c66cb0'
BASE_SHA='1b9b1d622a93f02c0d33f98e502f233b5d707443af6ddc464ed0bf5498506c20'
HEADER_SHA='0392b8c3545a7c76e89e79aff4e82be9c4327a07ec21d40c66e5b5405eb2adcd'
CONFIG_SHA='b100d85e571c25b688e82919d819253063a1defb0e6cee3b9b1c1fbad99bd0c2'


def require(value,message):
    if not value:
        raise ValueError(message)


def stat4(value):
    s=value if isinstance(value,os.stat_result) else Path(value).stat()
    return [s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns]


def metadata(path,expected=None):
    path=Path(path)
    require(path.is_absolute() and path==path.resolve() and not path.is_symlink()
        and path.suffix=='.json' and 0<path.stat().st_size<=2**21,'Canonical bounded metadata')
    raw=path.read_bytes()
    digest=hashlib.sha256(raw).hexdigest()
    require(expected is None or digest==expected,'Exact metadata hash')
    return json.loads(raw),dict(path=str(path),bytes=len(raw),sha256=digest)


def write(name,value):
    path=HERE/(PREFIX+name)
    with path.open('x') as stream:
        stream.write(json.dumps(value,indent=2,allow_nan=False)+'\n')
    return metadata(path.resolve())[1]


def full_identity(path,expected_sha,expected_bytes):
    target=Path(path).resolve()
    before=stat4(target)
    require(before[2]==expected_bytes,'Exact bounded interpreter/native byte count')
    digest=hashlib.sha256()
    count=0
    fd=os.open(target,os.O_RDONLY|os.O_NOFOLLOW)
    with os.fdopen(fd,'rb') as stream:
        require(stat4(os.fstat(stream.fileno()))==before,'Initial identity FD/path join')
        while block:=stream.read(2**20):
            count+=len(block)
            require(count<=expected_bytes,'One bounded full pass')
            digest.update(block)
        require(stat4(os.fstat(stream.fileno()))==before==stat4(target),'Final identity FD/path join')
    require(count==expected_bytes and digest.hexdigest()==expected_sha,'New full hash agrees with earned immutable identity')
    return dict(path=str(path),realpath=str(target),stat=before,sha256=digest.hexdigest(),
        read_bytes=count,FD_path_stat_unchanged=True)


def model_bridge(boot):
    retained,retained_ref=metadata(FULL,FULL_SHA)
    before=stat4(MODEL)
    require(retained['passed'] is True and retained['full_payload_byte_identity_verified'] is True
        and retained['fd_and_path_stats_unchanged'] is True and retained['full_checkpoint_passes']==1
        and retained['logical_payload_bytes_read']==before[2] and retained['current_stat']==before
        and retained['full_SHA256']==BASE_SHA and retained['header_SHA256']==HEADER_SHA
        and retained['header_bytes']==266880,'Earned full hash and unchanged current file identity')
    config_raw=CONFIG.read_bytes()
    require(hashlib.sha256(config_raw).hexdigest()==CONFIG_SHA,'Unchanged model configuration')
    fd=os.open(MODEL,os.O_RDONLY|os.O_NOFOLLOW)
    with os.fdopen(fd,'rb') as stream:
        require(stat4(os.fstat(stream.fileno()))==before,'Initial model header FD/path join')
        prefix=stream.read(8)
        require(len(prefix)==8 and struct.unpack('<Q',prefix)[0]==266880,'Exact earned bounded header length')
        header=stream.read(266880)
        require(len(header)==266880 and stat4(os.fstat(stream.fileno()))==before==stat4(MODEL),'Final model header FD/path join')
    require(hashlib.sha256(header).hexdigest()==HEADER_SHA and isinstance(json.loads(header),dict),'New model header agrees with earned header')
    names=sorted(p.name for p in MODEL.parent.iterdir() if p.suffix in ('.safetensors','.bin','.pt','.pth'))
    require(names==['model.safetensors'],'No unreviewed additional weight file')
    return dict(kind='grpo31_crossboot_retained_fullhash_current_metadata_bridge_v2',status='pass',
        boot_id=boot,metadata_observed_boot_id=boot,metadata_observed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        model_path=str(MODEL),sha256=BASE_SHA,bytes=before[2],current_file_identity=dict(zip(('device','inode','size','mtime_ns'),before)),
        original_full_hash_matches=True,retained_full_hash_matches_expected=True,current_full_payload_byte_identity_reverified=False,
        retained_root_full_hash_receipt=retained_ref,retained_root_full_hash_observed_boot_id=retained['boot_id'],
        retained_full_hash_observed_utc=retained['utc'],current_header_sha256=HEADER_SHA,header_bytes_read_this_invocation=266888,
        model_payload_bytes_read_this_invocation=0,new_full_payload_rehashed=False,current_stat_observed_now=True,
        all_weight_filenames=names,config=dict(path=str(CONFIG),bytes=len(config_raw),sha256=CONFIG_SHA),
        actor_admitted=False,qualification_promoted=False,
        scope='Fresh current-boot stat/header observation plus unchanged earned file identity and historical full hash. The historical full-hash boot is retained; no current-boot full model payload hash is claimed.')


def produce(cost_path):
    started=time.monotonic()
    cost,cost_ref=metadata(cost_path)
    require(cost['schema']=='baseline32k_vllm_currentboot_identity_ROOT_COST_v2'
        and cost['root_authorized_identity_only'] is True and cost['source_review_passed'] is True
        and cost['producer_sha256']==hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        and cost['wall_limit_seconds']==30 and cost['model_payload_bytes_limit']==0
        and cost['small_full_hash_bytes_limit']==109929488 and cost['model_header_bytes_limit']==266888,
        'Explicit exact root-reviewed bounded identity-only cost decision')
    signal.alarm(30)
    boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    interpreter=full_identity(INTERPRETER,'0e4ca7ffd8a50025d2079a52de7d2d149bb6b28405615404ff8aae1be2298c38',31915456)
    interpreter.update(schema='root_currentboot_interpreter_full_identity_v1',passed=True,boot_id=boot,
        full_passes=1,framework_GPU_calls=0,root_cost=cost_ref,utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    interpreter_ref=write('interpreter-currentboot-v2.json',interpreter)
    native=full_identity(NATIVE,'7a283666e16f66348351ed0e877425016b09e1986a2a1086b0aaad08dbadd101',78014032)
    native.update(schema='root_native_library_currentboot_identity_v1',passed=True,boot_id=boot,
        full_hash_passes=1,framework_imports=0,GPU_calls=0,model_payload_bytes=0,
        root_cost=cost_ref,utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    native_ref=write('native-currentboot-v2.json',native)
    bridge=model_bridge(boot)
    bridge_ref=write('model-currentboot-v2.json',bridge)
    require(Path('/proc/sys/kernel/random/boot_id').read_text().strip()==boot,'Same live kernel boot throughout identity observation')
    result=dict(schema='baseline32k_vllm_currentboot_identity_bundle_v2',passed=True,boot_id=boot,
        identity_evidence_only=True,actor_authorized=False,root_cost=cost_ref,
        interpreter=interpreter_ref,native_library=native_ref,model_bridge=bridge_ref,
        previous_full_model_hash_boot=bridge['retained_root_full_hash_observed_boot_id'],
        small_full_hash_bytes=109929488,new_model_payload_hash_bytes=0,model_header_bytes=266888,
        GPU_calls=0,framework_imports=0,seconds=time.monotonic()-started)
    result_ref=write('identity-currentboot-v2.json',result)
    print(json.dumps(result_ref))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--produce',action='store_true')
    parser.add_argument('--root-cost',type=Path)
    args=parser.parse_args()
    if args.produce:
        require(args.root_cost is not None,'Explicit separate root cost receipt required')
        produce(args.root_cost)
    else:
        require(args.root_cost is None,'Default off')
        print('DEFAULT_OFF_NO_CURRENTBOOT_PAYLOAD_OR_AUTHORITY')
