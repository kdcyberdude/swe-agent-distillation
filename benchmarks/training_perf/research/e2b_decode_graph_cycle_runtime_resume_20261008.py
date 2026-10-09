"""Production five-argument RPC around the source-qualified graph observer.

The original four immutable vocabulary hashes remain mandatory on every call.
Only a vLLM actor with the explicit worker environment imports the graph body.
"""
import hashlib
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = HERE / 'e2b_decode_graph_actor_runtime_v2_resume_20261008.py'
SOURCE_SHA = '450fbeee244f857d080867def295cb972f834cc30b6d17e263fbda5b48d91bcc'
ALLOWED_SEEDS = tuple(range(731731, 731737))
CLASS = 'e2b_decode_graph_cycle_runtime_resume_20261008.GraphCycleWitness'


def require(value, message):
    if not value:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def module_source():
    require(sha(SOURCE) == SOURCE_SHA, 'Frozen qualified graph observer changed')
    code = SOURCE.read_text()
    changes = (
        ('def rng_states(metadata):', 'def rng_states(metadata,expected_seed):'),
        ("require(records[0]['initial_seed']==731731,'Original request RNG seed changed')",
         "require(type(expected_seed) is int and expected_seed in _allowed_seeds and records[0]['initial_seed']==expected_seed,'Actual original request RNG seed changed')"),
        ('before=rng_states(metadata);output=observed_sampler(*a,**kw);after=rng_states(metadata)',
         "rows=list(runner.input_batch.req_ids)\n            require(len(rows)==1,'Actual request seed mapping differs')\n            expected_seed=runner.requests[rows[0]].sampling_params.seed\n            before=rng_states(metadata,expected_seed);output=observed_sampler(*a,**kw);after=rng_states(metadata,expected_seed)"),
    )
    for before, after in changes:
        require(code.count(before) == 1, 'Unique request-seed observation seam changed')
        code = code.replace(before, after)
    return code, changes


def binding():
    code, changes = module_source()
    return {'schema': 'e2b_graph_cycle_observer_binding_v1', 'module': str(Path(__file__).resolve()),
            'module_sha256': sha(__file__), 'declared_class': CLASS,
            'original_graph_runtime': str(SOURCE), 'original_graph_runtime_sha256': SOURCE_SHA,
            'source_fork_sha256': hashlib.sha256(code.encode()).hexdigest(),
            'seams': [list(pair) for pair in changes], 'begin_RPC_arguments': 5,
            'underlying_original_observer_arm': 'original', 'allowed_seeds': list(ALLOWED_SEEDS),
            'all_action_fourrow_hashes_retained': True,
            'sampling_or_probability_arithmetic_changed': False}


if os.environ.get('E2B_GRAPH_CYCLE_WORKER') == '1':
    code, _ = module_source()
    namespace = {'__name__': '_e2b_production_graph_observer', '__file__': str(SOURCE),
                 '_allowed_seeds': ALLOWED_SEEDS}
    exec(compile(code, str(SOURCE) + ':original-request-seed-observation', 'exec'), namespace)
    BaseGraphWitness = namespace['GraphActorWitness']

    class GraphCycleWitness(BaseGraphWitness):
        def e2b_cycle_runtime_witness_v1(self):
            fields = self.e2b_decode_graph_head()
            fields['graph_cycle_binding'] = binding()
            return fields

        def e2b_begin_distribution_witness(self, request_id, prompt_sha256,
                                         lora_alias, lora_directory, max_steps):
            result = super().e2b_begin_distribution_witness(
                request_id, prompt_sha256, lora_alias, lora_directory, max_steps, 'original')
            return {**result, 'graph_cycle_binding': binding()}

        def e2b_take_distribution_witness(self, request_id):
            result = super().e2b_take_distribution_witness(request_id)
            result['graph_cycle_binding'] = binding()
            return result
