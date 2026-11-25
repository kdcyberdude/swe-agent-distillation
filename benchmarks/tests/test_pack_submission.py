"""CPU checks for the Kaggle submission packager with the pinned organizer libraries (no inference)."""

import importlib.metadata
import importlib.util
import json
from pathlib import Path
import zipfile

import pytest

pytest.importorskip('swegemma')
np = pytest.importorskip('numpy')
if importlib.metadata.version('google-adk') != '1.36.1':
    pytest.skip('Requires the organizer ADK 1.36.1 wheel', allow_module_level=True)
from safetensors.numpy import save_file

HERE = Path(__file__).resolve().parents[1] / 'official_adk'
spec = importlib.util.spec_from_file_location('pack_submission', HERE / 'pack_submission.py')
pack = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pack)

HIDDEN, INTER, RANK = 64, 128, 8
MODULES = {'self_attn.q_proj': (HIDDEN, HIDDEN), 'mlp.down_proj': (HIDDEN, INTER)}  # (out, in)


def make_base(directory):
    tensors = {}
    for module, (out_f, in_f) in MODULES.items():
        tensors[f'model.language_model.layers.0.{module}.weight_packed'] = np.zeros((out_f, in_f // 8), np.int32)
    directory.mkdir()
    save_file(tensors, str(directory / 'model.safetensors'))
    return directory


def make_adapter(directory, rank=RANK, zero=False, extra_key=False):
    tensors = {}
    for module, (out_f, in_f) in MODULES.items():
        stem = f'base_model.model.model.language_model.layers.0.{module}'
        tensors[f'{stem}.lora_A.weight'] = np.ones((rank, in_f), np.float32)
        tensors[f'{stem}.lora_B.weight'] = np.zeros((out_f, rank), np.float32) if zero else np.ones((out_f, rank), np.float32)
    if extra_key:
        tensors['base_model.model.lm_head.lora_A.weight'] = np.ones((rank, HIDDEN), np.float32)
    directory.mkdir()
    save_file(tensors, str(directory / 'adapter_model.safetensors'))
    (directory / 'adapter_config.json').write_text(json.dumps(dict(
        peft_type='LORA', r=rank, lora_alpha=rank, target_modules=['q_proj', 'down_proj'], bias='none')))
    (directory / 'README.md').write_text('training notes that must not be shipped\n')
    return directory


def make_submission(directory, adapter='opd', evaluation=None, prompt='Fix the bug.\n'):
    (directory / 'prompts').mkdir(parents=True)
    (directory / 'prompts/system.md').write_text(prompt)
    (directory / 'agent.yaml').write_text(
        'agent_class: LlmAgent\nname: coder\nmodel: gemma-4-e4b-it-qat-w4a16-ct\n'
        + (f'adapter: {adapter}\n' if adapter else '')
        + 'instruction: !include prompts/system.md\ntools: [run_command, submit_patch]\n'
        'generate_content_config: {"max_output_tokens": 8192, "thinking_config": {"thinking_budget": 0}}\n')
    (directory / 'eval_config.yaml').write_text(json.dumps({'evaluation': evaluation or dict(
        timeout_seconds=300, max_tool_calls=100, max_time_minutes=3, max_turns=200)}))
    return directory


def run(tmp_path, *extra, submission=None, adapter_spec=None, tasks=None):
    tasks = tasks or tmp_path / 'tasks.jsonl'
    if not tasks.exists():
        tasks.write_text(json.dumps({'instance_id': 'demo_1', 'patch': '', 'test_patch': ''}) + '\n')
    base = tmp_path / 'base' if (tmp_path / 'base').exists() else make_base(tmp_path / 'base')
    argv = ['pack', str(submission or make_submission(tmp_path / 'sub')), '--output', str(tmp_path / 'out'),
            '--base-model', str(base), '--tasks-file', str(tasks), '--reference-zip', str(tmp_path / 'none.zip')]
    if adapter_spec is not False:
        argv += ['--adapter', adapter_spec or f"{make_adapter(tmp_path / 'lora')}:opd"]
    return pack.main(argv + list(extra))


def test_packs_deterministic_archive_with_only_peft_files(tmp_path):
    assert run(tmp_path) == 0
    out = tmp_path / 'out'
    with zipfile.ZipFile(out / 'submission.zip') as z:
        names = sorted(z.namelist())
        assert names == ['adapters/opd/adapter_config.json', 'adapters/opd/adapter_model.safetensors',
                         'agent.yaml', 'eval_config.yaml', 'prompts/system.md']
        assert {i.date_time for i in z.infolist()} == {(1980, 1, 1, 0, 0, 0)}
    config = json.loads(zipfile.ZipFile(out / 'submission.zip').read('adapters/opd/adapter_config.json'))
    assert config['base_model_name_or_path'] == 'google/gemma-4-E4B-it-qat-w4a16-ct'
    manifest = json.loads((out / 'manifest.json').read_text())
    assert manifest['submitted'] is False and manifest['archive']['sha256'] == pack.sha256(out / 'submission.zip')
    assert not [c for c in manifest['checks'] if c['status'] == 'FAIL']
    assert pack.main(['verify', str(out / 'submission.zip'), '--base-model', str(tmp_path / 'base'),
                      '--tasks-file', str(tmp_path / 'tasks.jsonl'), '--reference-zip', str(tmp_path / 'none.zip')]) == 0


@pytest.mark.parametrize('case', ['unreferenced', 'eval_typo', 'eval_null', 'too_long', 'rank', 'zero', 'lm_head',
                                  'leak', 'skill_name'])
def test_refuses(tmp_path, case):
    kwargs, extra = {}, []
    if case == 'unreferenced':
        kwargs['submission'] = make_submission(tmp_path / 'sub', adapter=None)
    elif case == 'eval_typo':
        kwargs['submission'] = make_submission(tmp_path / 'sub', evaluation=dict(max_tool_call=100))
    elif case == 'eval_null':
        kwargs['submission'] = make_submission(tmp_path / 'sub', evaluation=dict(
            timeout_seconds=300, max_tool_calls=None, max_time_minutes=3, max_turns=200))
    elif case == 'skill_name':
        sub = make_submission(tmp_path / 'sub')
        (sub / 'skills/repo_navigation').mkdir(parents=True)
        (sub / 'skills/repo_navigation/SKILL.md').write_text('---\nname: repo_navigation\ndescription: x\n---\nbody\n')
        kwargs['submission'] = sub
    elif case == 'too_long':
        kwargs['submission'] = make_submission(tmp_path / 'sub', evaluation=dict(timeout_seconds=300, max_tool_calls=100, max_time_minutes=60, max_turns=200))
    elif case == 'rank':
        kwargs['adapter_spec'] = f"{make_adapter(tmp_path / 'lora', rank=24)}:opd"
    elif case == 'zero':
        kwargs['adapter_spec'] = f"{make_adapter(tmp_path / 'lora', zero=True)}:opd"
    elif case == 'lm_head':
        kwargs['adapter_spec'] = f"{make_adapter(tmp_path / 'lora', extra_key=True)}:opd"
    elif case == 'leak':
        fix = '    return compute_the_reference_answer(value, strict=True)'
        lines = [fix, fix.replace('value', 'other'), fix.replace('strict', 'loose')]
        tasks = tmp_path / 'tasks.jsonl'
        tasks.write_text(json.dumps({'instance_id': 'demo_1', 'test_patch': '',
                                     'patch': '\n'.join('+' + l for l in lines)}) + '\n')
        kwargs['submission'] = make_submission(tmp_path / 'sub', prompt='\n'.join(lines) + '\n')
    assert run(tmp_path, *extra, **kwargs) == 1
    assert not (tmp_path / 'out' / 'submission.zip').exists()
