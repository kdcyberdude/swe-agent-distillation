"""Observe committed actions separately from native discarded prefill samples.

No sampler arithmetic or model-runner source is changed. The frozen observer
still checks every raw neutral distribution; native row-discard evidence decides
which observations become returned actions. Preparation imports no framework.
"""
import hashlib
import math
import os
from pathlib import Path

from e2b_cycle_runtime_witness_v1 import CycleWitness
from e2b_public_episode_v1 import require

HERE = Path(__file__).resolve().parent
SOURCE = HERE / 'e2b_chat_sampler_witness_v1.py'
SOURCE_SHA = 'a8a7fe3f143a1fefe20fe6cb8298d417cf51658a877c87a73cfd6d75ee73de22'
RUNNER = HERE.parents[2] / 'benchmarks/.venv/lib/python3.12/site-packages/vllm/v1/worker/gpu_model_runner.py'
RUNNER_SHA = '87c29d08c0bbf66993d8b984811e7325e35e6436242a773feb55ec88f16b2c51'
MAX_DISCARDED_PREFILL_CALLS = 32


def committed_row(runner, req):
    rows = list(runner.input_batch.req_ids)
    require(rows == [req.req_id] and runner.input_batch.num_reqs == 1,
            'Exact synchronous request-row mapping required')
    computed = int(runner.input_batch.num_computed_tokens_cpu[0])
    optimistic = int(runner.optimistic_seq_lens_cpu[0])
    tokens = int(req.num_tokens)
    discard = bool(runner.discard_request_mask.np[0])
    require(0 <= computed < optimistic <= tokens and tokens > 0
            and discard == (optimistic < tokens),
            'Native discard mask and optimistic sequence lengths disagree')
    return {'request_id': req.req_id, 'row_index': 0, 'worker_pid': os.getpid(),
            'num_computed_tokens': computed, 'optimistic_seq_len': optimistic,
            'request_num_tokens': tokens, 'discard': discard,
            'source': str(RUNNER), 'source_sha256': RUNNER_SHA,
            'scope': 'Actual native CPU discard mask at sampler call; checked unchanged after call'}


def validate_committed(witness):
    valid, discarded = witness['steps'], witness['discarded_prefill_steps']
    require(witness['committed_observer_sha256'] == hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
            and type(witness['all_sampled_calls_recorded']) is int
            and witness['all_sampled_calls_recorded'] == len(valid) + len(discarded)
            and 0 < len(valid) <= 512 and len(discarded) <= MAX_DISCARDED_PREFILL_CALLS,
            'Complete pinned committed/dummy sampler accounting required')
    indices = []
    for is_discarded, records in ((False, valid), (True, discarded)):
        for index, step in enumerate(records):
            row = step['commit_observation']
            require(row['worker_pid'] == witness['worker_pid']
                    and row['request_id'] == witness['internal_engine_request_id']
                    and row['row_index'] == 0 and row['source'] == str(RUNNER)
                    and row['source_sha256'] == RUNNER_SHA
                    and row['discard'] is is_discarded
                    and 0 <= row['num_computed_tokens'] < row['optimistic_seq_len'] <= row['request_num_tokens']
                    and row['discard'] == (row['optimistic_seq_len'] < row['request_num_tokens'])
                    and step['action_index'] == (None if is_discarded else index)
                    and step['passed'] is True and math.isfinite(step['sampling_logprob'])
                    and step['sampling_logprob'] <= 0,
                    'Native committed-row/source/index/density evidence differs')
            require(type(step['sampler_call_index']) is int, 'Actual sampler call index must be integer')
            indices.append(step['sampler_call_index'])
    require(sorted(indices) == list(range(len(indices))), 'Missing/repeated actual sampler call')


def module_source():
    raw = SOURCE.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == SOURCE_SHA, 'Frozen neutral observer changed')
    code = raw.decode()
    changes = [
        ('        def topk_forward(logits,generators,k,p):',
         "        state['discarded_prefill_steps'] = []\n        def topk_forward(logits,generators,k,p):"),
        ("            require(len(state['steps'])<state['max_steps'],'Extra sampled token beyond admitted completion limit')",
         "            commit = _committed_row(runner, req)\n"
         "            require(not commit['discard'] or len(state['discarded_prefill_steps']) < 32, 'Discarded prefill observer bound exceeded')\n"
         "            require(len(state['steps'])<state['max_steps'],'Extra sampled token beyond admitted completion limit')"),
        ("            state['steps'].append(step);state['raw']=None;state['topk']=None",
         "            require(_committed_row(runner, req) == commit, 'Native row commitment changed during sampler call')\n"
         "            step['commit_observation'] = commit\n"
         "            step['sampler_call_index'] = len(state['steps']) + len(state['discarded_prefill_steps'])\n"
         "            if commit['discard']:\n"
         "                step['action_index'] = None\n"
         "                state['discarded_prefill_steps'].append(step)\n"
         "            else:\n"
         "                state['steps'].append(step)\n"
         "            state['raw']=None;state['topk']=None"),
        ("'legacy_helper_changed':False,", "'legacy_helper_changed':False,\n"
         "            'discarded_prefill_steps':state['discarded_prefill_steps'],\n"
         "            'committed_observer_sha256':_observer_sha256(),\n"
         "            'all_sampled_calls_recorded':len(state['steps'])+len(state['discarded_prefill_steps']),"),
    ]
    for before, after in changes:
        require(code.count(before) == 1, 'Unique committed-observation seam changed')
        code = code.replace(before, after)
    return code, changes


code, SOURCE_SEAMS = module_source()
namespace = {'__name__': '_e2b_committed_neutral_observer', '__file__': str(SOURCE),
             '_committed_row': committed_row,
             '_observer_sha256': lambda: hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
exec(compile(code, str(SOURCE) + ':committed-prefill-observer', 'exec'), namespace)


class CommittedCycleWitness(CycleWitness):
    def e2b_begin_distribution_witness(self, *args, **kwargs):
        require(hashlib.sha256(RUNNER.read_bytes()).hexdigest() == RUNNER_SHA,
                'Native discard/bookkeeping source changed')
        return namespace['DensityWitness'].e2b_begin_distribution_witness(self, *args, **kwargs)

    e2b_take_distribution_witness = namespace['DensityWitness'].e2b_take_distribution_witness
