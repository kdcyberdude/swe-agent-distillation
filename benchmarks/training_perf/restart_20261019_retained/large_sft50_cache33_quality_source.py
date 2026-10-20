"""Retarget four pinned quality scripts without changing their native/scoring gates."""
import hashlib
from pathlib import Path
HERE=Path(__file__).absolute().parent
PINS={
    'large_sft50_prepare_native_long_seed7_v1.py':'884c1814e844ac35581ae6547a60ce44fbe12b739ab1cf999eb06b636275b967',
    'large_sft50_watch_native_long_seed7_v1.py':'9e2467661755b7e5fae0debef4aa1a5edc71f2b27df6a5322563ce8ad2bf303d',
    'large_sft50_prepare_long_eval_seed7_v1.py':'54e6335bc12cfc15ac6000c01809a9a0fe94d795f4a89334e0758e56cf4efc48',
    'large_sft50_watch_long_eval_seed7_v1.py':'8bab8a2aa3b96828a438dbf212acde2db8fcc7756f76d49dcb16bce5c0901700'}
NATIVE=('large-sft50-native-long-quality-seed7-20261020-v1','large-sft50-cache33-native-long-quality-seed7-20261020-v1')
EVAL=('large-sft50-long-eval-seed7-20261020-v1','large-sft50-cache33-long-eval-seed7-20261020-v1')
CANDIDATE=('large-sft50-async-sustained-seed7-20261020-v1','large-sft50-cache33-isolatedCPU-sustained-seed7-20261020-v3')
PROOF=('async_sustained_seed7_readout_v1.json','cache33_sustained_seed7_readout_v3.json')
NATIVE_WATCH=('large_sft50_watch_native_long_seed7_v1.py','large_sft50_watch_cache33_native_seed7_v1.py')
EVAL_WATCH=('large_sft50_watch_long_eval_seed7_v1.py','large_sft50_watch_cache33_eval_seed7_v1.py')
QUALITY_READER=('large_sft_fresh_long_retained_quality_readout','large_sft_fresh_cache33_long_retained_quality_readout')
PATHS=('paths={archive,','paths={*quality_sources(),archive,')
SEAMS={
    'large_sft50_prepare_native_long_seed7_v1.py':[NATIVE_WATCH,NATIVE,CANDIDATE,PROOF,('native_long_seed7_','cache33_native_long_seed7_'),PATHS],
    'large_sft50_watch_native_long_seed7_v1.py':[NATIVE,('native_long_seed7_','cache33_native_long_seed7_')],
    'large_sft50_prepare_long_eval_seed7_v1.py':[EVAL_WATCH,EVAL,NATIVE,CANDIDATE,PROOF,QUALITY_READER,('long_eval_seed7_','cache33_long_eval_seed7_'),PATHS],
    'large_sft50_watch_long_eval_seed7_v1.py':[EVAL,NATIVE,QUALITY_READER,('long_eval_seed7_','cache33_long_eval_seed7_')]}


def quality_sources():return {Path(__file__).absolute(),*(HERE/name for name in PINS)}


def retarget(name):
    assert name in PINS;path=HERE/name;data=path.read_bytes()
    assert hashlib.sha256(data).hexdigest()==PINS[name],'Legacy quality source changed'
    original=data.decode();changed=original
    for before,after in SEAMS[name]:
        assert before in changed,before
        changed=changed.replace(before,after)
    inverse=changed
    for before,after in reversed(SEAMS[name]):inverse=inverse.replace(after,before)
    assert inverse==original,'Only declared producer/label/output/reader paths may change'
    return changed
