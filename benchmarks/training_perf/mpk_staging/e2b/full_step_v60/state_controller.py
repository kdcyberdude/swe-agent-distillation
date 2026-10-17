"""Stock native worker, fresh reference, original checkpoint -> model diagnostic."""
import copy
import json
import os
from pathlib import Path
import inference_e2b_offline_batch_control as original
from inference_bench import serialize, write


def validate_controls(controls, expected):
    if len(controls) != 9 or len(expected) != 9:
        raise ValueError('Original nine-request warming history required')
    comparisons = []
    for actual, reference in zip(controls, expected, strict=True):
        for key in ('call', 'dataset', 'index', 'actual_prompt_token_ids'):
            if actual[key] != reference[key]:
                raise ValueError('Native control request differs: ' + key)
        changed = [key for key in ('token_ids', 'text', 'finish_reason', 'stop_reason') if actual[key] != reference[key]]
        comparisons.append(dict(call=actual['call'], index=actual['index'], changed_output_fields=changed))
    return dict(serial_controls_exact=all(not row['changed_output_fields'] for row in comparisons if row['call'] > 1),
        all_nine_exact=all(not row['changed_output_fields'] for row in comparisons), responses=comparisons,
        policy='Fresh same-process native reference for an unqualified model-step diagnostic; historical output differences recorded',
        full_quality_qualified=False, speed_qualified=False)


def worker(args, data):
    original.validate_inputs(data)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != original.UUID:
        raise ValueError('Require original physical GPU1')
    args.output.mkdir(parents=True, exist_ok=True)
    if any(path.name != 'cache' for path in args.output.iterdir()):
        raise ValueError('Never reuse previous model records')
    ipc = args.output / 'ipc'
    ipc.mkdir()
    os.environ.update(VLLM_ENABLE_V1_MULTIPROCESSING='0', TMPDIR=str(ipc), VLLM_RPC_BASE_PATH=str(ipc),
        VLLM_WORKER_MULTIPROC_METHOD='spawn', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
        OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MAX_JOBS='1', TORCHINDUCTOR_COMPILE_THREADS='1',
        ADK_NATIVE_IDENTITY_DIR=str(args.output / 'identity'), ADK_NATIVE_STATE_DIR=str(args.output / 'state'))
    for key in ('VLLM_CACHE_ROOT', 'TRITON_CACHE_DIR', 'TORCHINDUCTOR_CACHE_DIR', 'FLASHINFER_WORKSPACE_BASE', 'CUDA_CACHE_PATH'):
        os.environ[key] = str(args.output / 'cache' / key)
    from vllm import LLM, SamplingParams
    config = copy.deepcopy(data['config'])
    config['worker_extension_cls'] = 'native_extension.FullStepExport'
    llm = LLM(**config)
    target = None
    controls = []
    with (args.output / 'requests.jsonl').open('w') as requests, (args.output / 'outputs.jsonl').open('w') as outputs:
        for call, group in enumerate([data['requests']] + [[request] for request in data['requests'][:3]], 1):
            prompts = [dict(prompt_token_ids=request['prompt_token_ids']) for request in group]
            requests.write(json.dumps(dict(call=call, indices=[request['index'] for request in group], prompts=prompts,
                sampling=dict(temperature=0., max_tokens=512, seed=None, logprobs=None))) + '\n')
            requests.flush()
            replies = llm.generate(prompts, SamplingParams(temperature=0., max_tokens=512), use_tqdm=False)
            if len(replies) != len(group):
                raise ValueError('Missing native control reply')
            for request, reply in zip(group, replies, strict=True):
                row = serialize(reply)
                row['stop_reason'] = reply.outputs[0].stop_reason
                if (list(reply.prompt_token_ids) != request['prompt_token_ids'] or not 1 <= len(row['token_ids']) <= 512
                    or row['finish_reason'] not in ('stop', 'length') or row['metrics'] is None
                    or row['metrics']['is_corrupted'] or row['metrics']['num_preemptions']):
                    raise ValueError('Changed native input/work/stopping/preemption')
                controls.append(dict(call=call, dataset=request['dataset'], index=request['index'],
                    actual_prompt_token_ids=list(reply.prompt_token_ids), **row))
                outputs.write(json.dumps(controls[-1]) + '\n')
                outputs.flush()
                if call == 4:
                    if request['index'] != 85:
                        raise ValueError('Original final B1 request required')
                    target = row
    expected = [json.loads(line) for line in Path(args.spec['control_outputs']).read_text().splitlines()]
    comparison = validate_controls(controls, expected)
    write(args.output / 'native_control_comparison.json', comparison)
    if target is None or len(target['token_ids']) < 2:
        raise ValueError('Fresh complete native B1 reference required')
    reports = llm.collective_rpc('e2b_native_state', args=(original.UUID, data['requests'][2]['prompt_token_ids'], target['token_ids']))
    if len(reports) != 1 or reports[0]['skipped']:
        raise ValueError('Original loaded model-state evidence required')
    state = json.loads((args.output / 'state/state.json').read_text())
    reference = json.loads(Path(args.spec['raw_state']).read_text())
    keys = ('kind', 'name', 'dtype', 'shape', 'stride', 'bytes', 'sha256')
    records = lambda value: {row['name']: {key: row[key] for key in keys} for row in value['tensors']}
    if len(state['tensors']) != 621 or records(state) != records(reference):
        raise ValueError('Original621 loaded checkpoint tensors differ')
    write(args.output / 'native_completion.json', dict(completed=True, model_responses=9,
        reference_tokens=len(target['token_ids']), registered_tensors_equal=621,
        historical_comparison=comparison, config=config, full_quality_qualified=False,
        scope='Stock native worker and fresh same-process B1 reference; no activation recapture or historical335 gate'))
    from integration import run
    run(llm, args, data, target)
