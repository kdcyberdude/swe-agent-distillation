"""Pack, verify and dry-run a Kaggle `gemma-4-developer-agent` submission.zip. It never submits.

Run with a Python that has the organizer wheels installed (adk_submission 0.2.13, swegemma 0.2.11,
google-adk 1.36.1); see "Submission packager" in README.md.

  pack     SUBMISSION_DIR [--adapter PEFT_DIR:NAME] --output DIR   preflight, then write submission.zip,
                                                                   manifest.json and SHA256SUMS
  verify   ZIP                                                     preflight the exact bytes of a packed zip
  dry-run  ZIP --tasks ID...                                       scorer-equivalent run with a scripted
                                                                   stand-in model (CPU, no GPU, no Docker)

Every check is reported; any FAIL refuses to pack (or makes verify/dry-run exit 1).
"""

import argparse
import contextlib
import hashlib
import http.server
import json
import os
from pathlib import Path
import re
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import zipfile

import yaml

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
# Competition data is untracked; a worktree falls back to the main checkout's data/.
DATA = REPO / 'data' if (REPO / 'data').is_dir() else Path(subprocess.run(
    ['git', '-C', str(REPO), 'rev-parse', '--path-format=absolute', '--git-common-dir'],
    capture_output=True, text=True).stdout.strip()).parent / 'data'

ALLOWED_MODELS = frozenset({  # organizer notebook cell 8 / Model Selection rules page
    'gemma-4-31b-it-qat-w4a16-ct', 'gemma-4-12b-it-qat-w4a16-ct',
    'gemma-4-e4b-it-qat-w4a16-ct', 'gemma-4-e2b-it-qat-w4a16-ct'})
HARNESS_TOOLS = ('run_command', 'submit_patch', 'get_status', 'read_file', 'edit_file', 'write_file',
                 'get_code_neighbors', 'search_similar_code', 'get_code_subgraph')
ROOT_CONFIGS = ('agent.yaml', 'agent.yml', 'root_agent.yaml', 'root_agent.yml')
# Keys the organizer notebook reads from eval_config.yaml (cell 10); anything else is silently ignored there.
EVAL_KEYS = {'timeout_seconds', 'verification_timeout_seconds', 'max_tool_calls', 'max_time_minutes',
             'max_turns', 'max_llm_calls'}
ADAPTER_NAME = re.compile(r'[A-Za-z0-9][A-Za-z0-9._-]*')
VLLM_LORA_RANKS = (1, 8, 16, 32, 64, 128)  # vllm 0.19.1 MaxLoRARanks, capped by the guide's max_lora_rank 128
# vllm 0.19.1 Gemma4ForConditionalGeneration: hf_to_vllm_mapper + packed_modules_mapping (qkv_proj, gate_up_proj).
LORA_KEY = re.compile(r'base_model\.model\.model\.language_model\.layers\.(\d+)\.'
                      r'(self_attn\.(?:q|k|v|o)_proj|mlp\.(?:gate|up|down)_proj)\.lora_([AB])\.weight')
VERIFIER_WORDS = ('FAIL_TO_PASS', 'PASS_TO_PASS', 'solution.parquet', 'test_patch', 'scoring-mask',
                  '_swegemma_junit', 'secret/solution')
SECRET_PATTERNS = {
    'email address': re.compile(r'[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+\.[A-Za-z]{2,}'),
    'Kaggle/API key': re.compile(r'(KAGGLE_KEY|"key"\s*:\s*"[0-9a-f]{32}"|\bsk-[A-Za-z0-9]{20,}|\bhf_[A-Za-z0-9]{30,})'),
}
TEXT_SUFFIXES = {'.yaml', '.yml', '.md', '.txt', '.py', '.json'}
SCORER_HOURS = 12.0   # Evaluation page; tasks run sequentially and >12 h fails the whole submission (host)
SAFE_HOURS = 11.0     # required worst-case margin below SCORER_HOURS
SCORER_TASKS = 120    # data-description page: "about 120 tasks" (public + private run together)
SKILL_NAME = re.compile(r'[a-z0-9]+(?:-[a-z0-9]+)*')  # snake_case names failed to compile on the scorer (forum)
CANONICAL_BASE = {'gemma-4-e4b-it-qat-w4a16-ct': 'google/gemma-4-E4B-it-qat-w4a16-ct',
                  'gemma-4-e2b-it-qat-w4a16-ct': 'google/gemma-4-E2B-it-qat-w4a16-ct',
                  'gemma-4-12b-it-qat-w4a16-ct': 'google/gemma-4-12b-it-qat-w4a16-ct',
                  'gemma-4-31b-it-qat-w4a16-ct': 'google/gemma-4-31b-it-qat-w4a16-ct'}
DEFAULT_REFERENCE_ZIP = 'benchmarks/inference_records/final-candidate-holdout-b/gemma-4-e4b-it-qat-w4a16-ct/submission.zip'


class Report:
    def __init__(self):
        self.rows = []

    def add(self, status, check, detail=''):
        self.rows.append((status, check, detail))
        print(f'[{status}] {check}' + (f': {detail}' if detail else ''), flush=True)

    def ok(self, check, detail=''):
        self.add('PASS', check, detail)

    def warn(self, check, detail):
        self.add('WARN', check, detail)

    def fail(self, check, detail):
        self.add('FAIL', check, detail)

    def guard(self, check, fn):
        """Run one check; an unexpected exception is a FAIL, never a silent pass."""
        try:
            fn()
        except Exception as error:  # noqa: BLE001 - every failure must be reported
            self.fail(check, f'{type(error).__name__}: {error}')

    @property
    def failed(self):
        return [row for row in self.rows if row[0] == 'FAIL']


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def safetensors_header(path):
    with open(path, 'rb') as handle:
        size = struct.unpack('<Q', handle.read(8))[0]
        header = json.loads(handle.read(size))
    header.pop('__metadata__', None)
    return header


def files_of(directory):
    return sorted(p for p in Path(directory).rglob('*') if p.is_file() or p.is_symlink())


# ----------------------------------------------------------------------------- preflight


def check_layout(root, r):
    from adk_submission import validate_directory
    from swegemma.config import ALLOWED_SUBMISSION_EXTENSIONS, MAX_SUBMISSION_SIZE_BYTES, build_submission_limits
    configs = [name for name in ROOT_CONFIGS if (root / name).is_file()]
    if len(configs) != 1:
        r.fail('layout.root_config', f'need exactly one of {ROOT_CONFIGS} at the root, found {configs}')
    else:
        r.ok('layout.root_config', configs[0])
    links = [str(p.relative_to(root)) for p in Path(root).rglob('*') if p.is_symlink()]
    (r.fail if links else r.ok)('layout.no_symlinks', ', '.join(links) or 'none')
    paths = files_of(root)
    bad = [str(p.relative_to(root)) for p in paths if p.suffix.lower() not in ALLOWED_SUBMISSION_EXTENSIONS]
    (r.fail if bad else r.ok)('layout.extensions', f'disallowed: {bad}' if bad else
                              f'{len(paths)} files, all in {sorted(ALLOWED_SUBMISSION_EXTENSIONS)}')
    hidden = [str(p.relative_to(root)) for p in paths if any(part.startswith('.') for part in p.relative_to(root).parts)]
    if hidden:
        r.fail('layout.hidden_files', f'{hidden} (editor/OS debris; remove)')
    total = sum(p.stat().st_size for p in paths)
    (r.ok if total < MAX_SUBMISSION_SIZE_BYTES else r.fail)(
        'layout.size', f'{total:,} bytes unpacked (limit < {MAX_SUBMISSION_SIZE_BYTES:,})')
    limits, _ = build_submission_limits()
    validate_directory(root, limits=limits)
    r.ok('layout.validate_directory', 'adk_submission.validate_directory with build_submission_limits()')


def check_eval_config(root, r, args):
    path = next((root / n for n in ('eval_config.yaml', 'eval_config.yml') if (root / n).is_file()), None)
    if path is None:
        return r.fail('eval_config.present', 'no eval_config.yaml: omitted budgets mean no per-task limit on the '
                      'scorer (host), so one stuck task can push the sequential run past 12 h')
    raw = yaml.safe_load(path.read_text(encoding='utf-8')) or {}
    if not isinstance(raw, dict) or not isinstance(raw.get('evaluation'), dict):
        return r.fail('eval_config.schema', 'expected a mapping with an `evaluation:` section')
    section = raw['evaluation']
    unknown = (set(raw) - {'evaluation'}) | (set(section) - EVAL_KEYS)
    if unknown:
        r.fail('eval_config.keys', f'unknown keys {sorted(unknown)} are ignored by the scorer (typo?)')
    else:
        r.ok('eval_config.keys', f'{path.name}: {sorted(section)}')
    required = ('timeout_seconds', 'max_tool_calls', 'max_time_minutes', 'max_turns')
    values = {}
    for key in required:
        value = section.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
            r.fail(f'eval_config.{key}', f'{value!r}: must be an explicit positive number (null crashes the '
                   'reference reader; an omitted key means unlimited)')
        else:
            values[key] = value
    if len(values) < len(required):
        return values
    if values['max_tool_calls'] < 20 or values['max_turns'] < 20 or values['max_time_minutes'] < 2:
        r.warn('eval_config.bounds', f'very small budget {values}; the sample submission ships demo values')
    else:
        r.ok('eval_config.bounds', json.dumps(values))
    if values['timeout_seconds'] > 300:
        r.warn('eval_config.timeout_seconds', f"{values['timeout_seconds']}s per command; published default 300s")
    if section.get('verification_timeout_seconds', 300) != 300:
        r.warn('eval_config.verification', 'verification timeout is fixed at 300s on the scorer; value ignored')
    worst = (args.startup_minutes + args.scorer_tasks * (values['max_time_minutes'] + args.setup_minutes)) / 60
    detail = (f"worst case {args.startup_minutes:g} min server start + {args.scorer_tasks} sequential tasks x "
              f"({values['max_time_minutes']:g} min cap + {args.setup_minutes:g} min setup) = {worst:.1f} h; "
              f'the scorer fails the whole submission past {SCORER_HOURS:g} h')
    if worst <= SAFE_HOURS:
        r.ok('eval_config.total_time', detail)
    elif args.accept_time_risk:
        r.warn('eval_config.total_time', detail + f' (> {SAFE_HOURS:g} h margin; accepted with --accept-time-risk)')
    else:
        r.fail('eval_config.total_time', detail + f' (> {SAFE_HOURS:g} h margin); lower max_time_minutes '
               'or pass --accept-time-risk')
    return values


def check_skills(root, r):
    skills = sorted(p.parent for p in Path(root).rglob('SKILL.md'))
    if not skills:
        return
    bad = []
    for skill in skills:
        text = skill.joinpath('SKILL.md').read_text(encoding='utf-8')
        meta = yaml.safe_load(text.split('---')[1]) if text.startswith('---') else {}
        name = (meta or {}).get('name')
        if not SKILL_NAME.fullmatch(skill.name) or name != skill.name:
            bad.append(f'{skill.relative_to(root)} (frontmatter name {name!r})')
    (r.fail if bad else r.ok)('skills.names', f'need kebab-case dir == frontmatter name: {bad}' if bad else
                              f'{len(skills)} skills, kebab-case names match frontmatter')


def scorer_server(root, port=8000):
    """The organizer notebook's model/adapter validation and VllmServer (not started)."""
    from adk_submission import VllmConfig, VllmServer, discover_adapters
    from adk_submission.discovery import discover_declared_models
    from swegemma.config import ALLOWED_ADAPTER_EXTENSIONS
    declared = discover_declared_models(root)
    if len(declared) != 1:
        raise ValueError(f'expected exactly 1 declared model, got {sorted(declared)}')
    model = next(iter(declared))
    if model not in ALLOWED_MODELS:
        raise ValueError(f'unsupported model {model!r}; allowed {sorted(ALLOWED_MODELS)}')
    adapters = discover_adapters(str(root), adapter_extensions=ALLOWED_ADAPTER_EXTENSIONS)
    adapter_map = getattr(adapters, 'adapters', None) or {}
    for name in adapter_map:
        if not ADAPTER_NAME.fullmatch(name):
            raise ValueError(f'unsafe adapter name {name!r}')
    ranks = [x for info in adapter_map.values() if (x := getattr(info, 'rank', None)) is not None and x > 0]
    config = VllmConfig(
        model=f'/kaggle/input/models/google/gemma-4/other/{model}/2', port=port, host='127.0.0.1',
        tool_call_parser='gemma4', reasoning_parser='gemma4', max_model_len=32768, dtype='bfloat16',
        gpu_memory_utilization=0.90, enable_auto_tool_choice=True, enable_lora=bool(adapter_map),
        max_loras=max(1, len(adapter_map)), max_lora_rank=max(ranks) if ranks else 128,
        scheduler_reserve_full_isl=False, tensor_parallel_size=4, startup_timeout=60 * 20,
        extra_args=(('--hf-overrides', '{"architectures": ["Gemma4ForCausalLM"], "model_type": "gemma4"}')
                    if model == 'gemma-4-12b-it-qat-w4a16-ct' else ()))
    server = VllmServer(config, adapter_manifest=adapters)
    registry = server.create_model_registry(aliases=[model], model_prefix='openai/', api_key='EMPTY')
    return model, adapters, server, registry


def walk(agent, depth=0):
    yield agent, depth
    for child in getattr(agent, 'sub_agents', []) or []:
        yield from walk(child, depth + 1)
    for tool in getattr(agent, 'tools', []) or []:
        inner = getattr(tool, 'agent', None)
        if inner is not None:
            yield from walk(inner, depth + 1)


def check_compile(root, r, expect_model):
    from adk_submission import compile_submission
    from swegemma.config import build_submission_limits
    from swegemma.harness.agent_runner import resolve_swegemma_adapter
    model, adapters, server, registry = scorer_server(root)
    (r.ok if model == expect_model else r.fail)('model.single_declared', f'{model} (expected {expect_model})')
    adapter_map = getattr(adapters, 'adapters', None) or {}
    cmd = server.build_cmd()
    lora = cmd[cmd.index('--lora-modules') + 1:] if '--lora-modules' in cmd else []
    r.ok('scorer.vllm_command', ' '.join(a for a in cmd if not a.startswith('/kaggle/working'))[:400])

    def dummy(name):
        def tool(**kwargs):
            return '{"status": "ok"}'
        tool.__name__, tool.__doc__ = name, f'{name} (preflight stand-in)'
        return tool

    limits, constraints = build_submission_limits()
    agent = compile_submission(
        submission_dir=root, tool_registry={name: dummy(name) for name in HARNESS_TOOLS},
        model_registry=registry, limits=limits, generation_constraints=constraints,
        adapter_manifest=adapters,
        adapter_resolver_fn=lambda base, info: resolve_swegemma_adapter(base, info, registry))
    tree, used = [], set()
    for node, depth in walk(agent):
        llm = getattr(node, 'model', None)
        target = getattr(llm, 'model', llm) if llm is not None else None
        tools = [getattr(t, 'name', getattr(t, '__name__', type(t).__name__)) for t in getattr(node, 'tools', []) or []]
        tree.append(f'{"  " * depth}{type(node).__name__} {node.name} -> {target} tools={tools}')
        if isinstance(target, str):
            served = target.split('/', 1)[-1]
            if served in adapter_map:
                used.add(served)
            elif served != model:
                r.fail('model.routing', f'agent {node.name} routes to {target!r}, neither {model} nor an adapter')
        gcc = getattr(node, 'generate_content_config', None)
        if gcc is not None:
            check_generation(node.name, gcc, bool(adapter_map), r)
    r.ok('compile.official', 'compile_submission succeeded:\n    ' + '\n    '.join(tree))
    unused = sorted(set(adapter_map) - used)
    if unused:
        r.fail('adapter.referenced', f'adapters {unused} are shipped but no agent declares `adapter:` for them '
               '(the trained weights would never be used)')
    elif adapter_map:
        r.ok('adapter.referenced', f'{sorted(used)} routed via openai/<adapter>; vLLM --lora-modules {lora}')
    return model, adapter_map


def check_generation(name, gcc, has_adapters, r):
    data = gcc.model_dump(exclude_none=True) if hasattr(gcc, 'model_dump') else dict(gcc)
    out = data.get('max_output_tokens')
    thinking = data.get('thinking_config') or {}
    budget = thinking.get('thinking_budget')
    if out is None:
        r.warn(f'generation.{name}.max_output_tokens', 'unset: host default 16,384 makes vLLM 0.19.1 reject '
               'prompts > 16,384 tokens (README: 13-15/45 E4B episodes); set 8192')
    elif out > 8192:
        r.warn(f'generation.{name}.max_output_tokens', f'{out} > 8192: the scorer rejects any prompt longer than '
               f'32768-{out} tokens')
    if thinking.get('thinking_level') is not None and has_adapters:
        r.warn(f'generation.{name}.thinking_level', 'guide: with LoRA on vLLM omit thinking_level; use thinking_budget')
    if budget and out and budget >= out:
        r.warn(f'generation.{name}.thinking_budget', f'thinking_budget {budget} >= max_output_tokens {out}')
    r.ok(f'generation.{name}', json.dumps(data, sort_keys=True))


def check_adapters(root, adapter_map, base_dir, allow_zero, r):
    if not adapter_map:
        return r.ok('adapter.none', 'no adapters/ (base model only)')
    base = None
    if base_dir:
        index = Path(base_dir) / 'model.safetensors.index.json'
        shards = (sorted({Path(base_dir) / f for f in json.loads(index.read_text())['weight_map'].values()})
                  if index.is_file() else [Path(base_dir) / 'model.safetensors'])
        base = {}
        for shard in shards:
            base.update(safetensors_header(shard))
    for name, info in sorted(adapter_map.items()):
        directory = Path(info.path)
        directory = directory if directory.is_dir() else directory.parent
        present = sorted(p.name for p in directory.iterdir())
        if present != ['adapter_config.json', 'adapter_model.safetensors']:
            r.fail(f'adapter.{name}.files', f'{present}; expected exactly adapter_config.json + adapter_model.safetensors')
        config = json.loads((directory / 'adapter_config.json').read_text())
        rank, problems = config.get('r'), []
        if config.get('peft_type') != 'LORA':
            problems.append(f"peft_type {config.get('peft_type')!r}")
        if rank not in VLLM_LORA_RANKS:
            problems.append(f'r={rank} not in {VLLM_LORA_RANKS}')
        if config.get('bias', 'none') != 'none':
            problems.append('bias must be none')
        if config.get('modules_to_save'):
            problems.append('modules_to_save unsupported by vLLM')
        for flag in ('use_dora', 'use_qalora'):
            if config.get(flag):
                problems.append(f'{flag} unsupported')
        if not isinstance(config.get('lora_alpha'), (int, float)) or 'target_modules' not in config:
            problems.append('lora_alpha/target_modules missing (vLLM PEFTHelper requires them)')
        if isinstance(rank, int) and rank > 64:
            r.warn(f'adapter.{name}.rank', f'r={rank}: the host has confirmed scored adapters only up to rank 64')
        (r.fail if problems else r.ok)(f'adapter.{name}.config', '; '.join(problems) if problems else
                                       f"LORA r={rank} alpha={config['lora_alpha']} rslora={config.get('use_rslora', False)}")
        header = safetensors_header(directory / 'adapter_model.safetensors')
        bad_keys = [k for k in header if not LORA_KEY.fullmatch(k)]
        if bad_keys:
            r.fail(f'adapter.{name}.keys', f'{len(bad_keys)} tensors outside the vLLM 0.19.1 Gemma4 language-model '
                   f'LoRA targets, e.g. {bad_keys[:3]}')
        else:
            r.ok(f'adapter.{name}.keys', f'{len(header)} tensors map to language_model.model.layers.*.(q|k|v|o|gate|up|down)_proj')
        pairs, mismatches = {}, []
        for key, meta in header.items():
            match = LORA_KEY.fullmatch(key)
            if match:
                pairs.setdefault((match[1], match[2]), {})[match[3]] = meta['shape']
        for (layer, module), ab in sorted(pairs.items()):
            if set(ab) != {'A', 'B'} or ab['A'][0] != rank or ab['B'][1] != rank:
                mismatches.append(f'{layer}.{module}: {ab}')
                continue
            if base is not None:
                stem = f'model.language_model.layers.{layer}.{module}'
                if f'{stem}.weight_packed' in base:  # compressed-tensors int4: 8 values per int32
                    out_f, in_f = base[f'{stem}.weight_packed']['shape'][0], base[f'{stem}.weight_packed']['shape'][1] * 8
                elif f'{stem}.weight' in base:
                    out_f, in_f = base[f'{stem}.weight']['shape']
                else:
                    mismatches.append(f'{stem}: not in base model')
                    continue
                if ab['A'][1] != in_f or ab['B'][0] != out_f:
                    mismatches.append(f'{stem}: lora A{ab["A"]} B{ab["B"]} vs base [{out_f}, {in_f}]')
        (r.fail if mismatches else r.ok)(
            f'adapter.{name}.shapes', '; '.join(mismatches[:5]) if mismatches else
            f'{len(pairs)} A/B pairs, rank {rank}' + (f', all match {base_dir}' if base is not None else ' (no --base-model given)'))
        if base is None:
            r.warn(f'adapter.{name}.base', 'shapes not compared with base weights; pass --base-model')
        check_adapter_values(name, directory / 'adapter_model.safetensors', allow_zero, r)


def check_adapter_values(name, path, allow_zero, r):
    import numpy as np
    from safetensors.numpy import load_file
    tensors = load_file(str(path))
    nonfinite = [k for k, v in tensors.items() if not np.isfinite(v).all()]
    b_norm = float(np.sqrt(sum(float((v.astype(np.float64) ** 2).sum()) for k, v in tensors.items() if '.lora_B.' in k)))
    if nonfinite:
        r.fail(f'adapter.{name}.finite', f'NaN/Inf in {nonfinite[:3]}')
    else:
        r.ok(f'adapter.{name}.finite', f'{len(tensors)} tensors finite, dtypes {sorted({str(v.dtype) for v in tensors.values()})}')
    if b_norm == 0.0:
        (r.warn if allow_zero else r.fail)(f'adapter.{name}.trained', 'all lora_B are zero: an untrained (identity) adapter')
    else:
        r.ok(f'adapter.{name}.trained', f'||B||_F = {b_norm:.4g}')


def reference_lines(tasks_path):
    """Added lines of public reference fixes/tests, keyed by line -> {(instance, kind)}."""
    index = {}
    if not tasks_path or not Path(tasks_path).is_file():
        return index
    for raw in Path(tasks_path).read_text(encoding='utf-8').splitlines():
        task = json.loads(raw)
        for kind in ('patch', 'test_patch'):
            for line in (task.get(kind) or '').splitlines():
                if line.startswith('+') and not line.startswith('+++'):
                    text = line[1:].strip()
                    if len(text) >= 30:
                        index.setdefault(text, set()).add((task['instance_id'], kind))
    return index


def check_content(root, tasks_path, r):
    index = reference_lines(tasks_path)
    if not index:
        r.warn('content.reference_fixes', f'no reference tasks at {tasks_path}; fix-leak scan skipped')
    hits, words, secrets, homes = {}, [], [], []
    for path in files_of(root):
        if path.suffix.lower() not in TEXT_SUFFIXES:
            continue
        rel = str(path.relative_to(root))
        text = path.read_text(encoding='utf-8', errors='replace')
        for line in {l.strip() for l in text.splitlines()}:
            for source in index.get(line, ()):
                hits.setdefault((rel, *source), set()).add(line)
        words += [f'{rel}: {w}' for w in VERIFIER_WORDS if w in text]
        for label, pattern in SECRET_PATTERNS.items():
            found = pattern.findall(text)
            if found:
                secrets.append(f'{rel}: {label} ({len(found)} match)')
        if '/home/' in text:
            homes.append(rel)
    strong = {k: v for k, v in hits.items() if len(v) >= (3 if k[2] == 'patch' else 5)}
    if strong:
        r.fail('content.reference_fixes', '; '.join(f'{f} has {len(v)} lines of {i} {kind}' for (f, i, kind), v in
                                                     sorted(strong.items())[:5]))
    elif hits:
        r.warn('content.reference_fixes', f'{len(hits)} isolated line matches (likely generic): '
               + '; '.join(f'{f}~{i}/{kind}' for f, i, kind in sorted(hits)[:5]))
    elif index:
        r.ok('content.reference_fixes', f'no lines of the {len({s for v in index.values() for s in v})} public '
             'reference fixes/test patches')
    (r.fail if words else r.ok)('content.verifier_internals', '; '.join(words) or 'none')
    (r.fail if secrets else r.ok)('content.secrets', '; '.join(secrets) or 'no emails or API keys')
    if homes:
        r.warn('content.local_paths', f'/home/ paths in {homes}')


def check_training_match(root, training_config, model_adapters, r):
    if not training_config:
        return
    train = json.loads(Path(training_config).read_text())
    agent = yaml.load((root / 'agent.yaml').read_text(), Loader=_IncludeLoader)
    gcc = agent.get('generate_content_config') or {}
    budget = (gcc.get('thinking_config') or {}).get('thinking_budget')
    for key, have, want in (('max_output_tokens', gcc.get('max_output_tokens'), train.get('max_output_tokens')),
                            ('thinking_budget', budget, train.get('thinking_budget'))):
        if want is not None and have != want:
            r.warn(f'training.{key}', f'submission {have} vs OPD training {want}')
        else:
            r.ok(f'training.{key}', f'{have}')


class _IncludeLoader(yaml.SafeLoader):
    pass


_IncludeLoader.add_constructor('!include', lambda loader, node: f'<include {loader.construct_scalar(node)}>')


def preflight(root, args, r):
    root = Path(root).resolve()
    r.guard('layout', lambda: check_layout(root, r))
    budgets = {}
    r.guard('eval_config', lambda: budgets.update(check_eval_config(root, r, args) or {}))
    r.guard('skills', lambda: check_skills(root, r))
    adapters = {}

    def compile_step():
        model, adapter_map = check_compile(root, r, args.expect_model)
        adapters.update(adapter_map)
    r.guard('compile', compile_step)
    r.guard('adapter', lambda: check_adapters(root, adapters, args.base_model, args.allow_zero_adapter, r))
    r.guard('content', lambda: check_content(root, args.tasks_file, r))
    r.guard('training', lambda: check_training_match(root, args.training_config, adapters, r))
    return budgets


# ----------------------------------------------------------------------------- packing


def stage(args, workdir):
    """Copy the submission dir (and an optional PEFT adapter) into a clean staging dir."""
    source = Path(args.submission_dir).resolve()
    staged = Path(workdir) / 'submission'
    ignore = shutil.ignore_patterns('__pycache__', '*.pyc', '.DS_Store', '.git*', '*.swp', '*~')
    shutil.copytree(source, staged, symlinks=True, ignore=ignore)
    for spec in args.adapter or []:
        path, _, name = spec.rpartition(':')
        if not path or not ADAPTER_NAME.fullmatch(name):
            raise SystemExit(f'--adapter needs PEFT_DIR:NAME with NAME matching {ADAPTER_NAME.pattern}: {spec!r}')
        target = staged / 'adapters' / name
        if target.exists():
            raise SystemExit(f'{target.relative_to(staged)} already exists in the submission dir')
        target.mkdir(parents=True)
        shutil.copyfile(Path(path) / 'adapter_model.safetensors', target / 'adapter_model.safetensors')
        config = json.loads((Path(path) / 'adapter_config.json').read_text())  # never README/optimizer state
        # Unused by the loader; replace the local training path with the public base id.
        config['base_model_name_or_path'] = CANONICAL_BASE[args.expect_model]
        (target / 'adapter_config.json').write_text(json.dumps(config, indent=2, sort_keys=True) + '\n')
    return staged


def write_zip(staged, archive):
    """Deterministic zip: files only (no dir entries), sorted, fixed timestamps, 0644, deflate."""
    with zipfile.ZipFile(archive, 'x', compression=zipfile.ZIP_DEFLATED, allowZip64=True) as output:
        for path in files_of(staged):
            info = zipfile.ZipInfo(path.relative_to(staged).as_posix(), date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            with open(path, 'rb') as src, output.open(info, 'w', force_zip64=path.stat().st_size > 2**31) as dst:
                shutil.copyfileobj(src, dst, 1 << 20)


def check_zip(archive, staged, reference, r):
    with zipfile.ZipFile(archive) as z:
        bad = z.testzip()
        (r.fail if bad else r.ok)('zip.crc', f'corrupt member {bad}' if bad else 'all CRCs valid')
        infos = z.infolist()
        names = [i.filename for i in infos]
        unsafe = [n for n in names if n.startswith('/') or '..' in Path(n).parts or '\\' in n]
        (r.fail if unsafe else r.ok)('zip.paths', f'unsafe {unsafe}' if unsafe else 'relative POSIX paths only')
        if staged is not None:
            want = {p.relative_to(staged).as_posix(): p for p in files_of(staged)}
            mismatch = sorted(set(want) ^ {i.filename for i in infos if not i.is_dir()})
            (r.fail if mismatch else r.ok)('zip.members', f'differ: {mismatch}' if mismatch else f'{len(want)} files == staged dir')
            changed = [n for n in want if hashlib.sha256(z.read(n)).hexdigest() != sha256(want[n])]
            (r.fail if changed else r.ok)('zip.bytes', f'changed {changed}' if changed else 'every member byte-identical to its source')
        roots = [n for n in names if n in ROOT_CONFIGS]
        (r.ok if len(roots) == 1 else r.fail)('zip.root_config', f'{roots} at archive root (no wrapper folder)')
    if reference and Path(reference).is_file():
        with zipfile.ZipFile(reference) as ref:
            ref_names = [i.filename for i in ref.infolist()]
            ref_methods = {i.compress_type for i in ref.infolist()}
            ours = set(names)
            problems = []
            if not any(n in ROOT_CONFIGS for n in ref_names):
                problems.append('reference has no root config')
            if any(i.is_dir() for i in ref.infolist()) != any(n.endswith('/') for n in names):
                problems.append('directory-entry convention differs')
            methods = {i.compress_type for i in infos}
            if not methods <= ref_methods | {zipfile.ZIP_STORED}:
                problems.append(f'compression {methods} vs reference {ref_methods}')
            shared = sorted(set(ref_names) & ours)
            (r.fail if problems else r.ok)(
                'zip.layout_vs_reference', '; '.join(problems) if problems else
                f'same root layout/conventions as {reference} (shared members {shared}; '
                f'added {sorted(ours - set(ref_names))[:6]}; not in ours {sorted(set(ref_names) - ours)})')
    else:
        r.warn('zip.layout_vs_reference', f'reference archive {reference} not found')


def write_manifest(out, archive, staged, args, r, budgets):
    from importlib import metadata
    commit = subprocess.run(['git', '-C', str(REPO), 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(['git', '-C', str(REPO), 'status', '--porcelain'], capture_output=True, text=True).stdout.strip())
    files = {p.relative_to(staged).as_posix(): {'sha256': sha256(p), 'bytes': p.stat().st_size} for p in files_of(staged)}
    manifest = {
        'competition': 'gemma-4-developer-agent',
        'created_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'submitted': False,
        'archive': {'path': archive.name, 'sha256': sha256(archive), 'bytes': archive.stat().st_size},
        'unpacked_bytes': sum(f['bytes'] for f in files.values()),
        'files': files,
        'source_submission_dir': str(Path(args.submission_dir).resolve()),
        'adapters': {spec.rpartition(':')[2]: {'source': spec.rpartition(':')[0],
                                                'adapter_model_sha256': sha256(Path(spec.rpartition(':')[0]) / 'adapter_model.safetensors')}
                     for spec in args.adapter or []},
        'base_model_checked': args.base_model,
        'budgets': budgets,
        'checks': [dict(status=s, check=c, detail=d) for s, c, d in r.rows],
        'tooling': {p: metadata.version(p) for p in ('adk-submission', 'swegemma', 'google-adk')},
        'repository_commit': commit, 'repository_dirty': dirty,
    }
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    (out / 'SHA256SUMS').write_text(f"{manifest['archive']['sha256']}  {archive.name}\n"
                                    f"{sha256(out / 'manifest.json')}  manifest.json\n")


def cmd_pack(args):
    out = Path(args.output).resolve()
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f'{out} is not empty; choose a new output directory')
    out.mkdir(parents=True, exist_ok=True)
    r = Report()
    staged = stage(args, out)
    budgets = preflight(staged, args, r)
    if r.failed:
        print(f'\nREFUSED: {len(r.failed)} failing checks; nothing packed. Staged copy left at {staged}')
        return 1
    archive = out / 'submission.zip'
    write_zip(staged, archive)
    check_zip(archive, staged, args.reference_zip, r)
    with tempfile.TemporaryDirectory(dir=out) as tmp:  # what the scorer will see after extraction
        with zipfile.ZipFile(archive) as z:
            z.extractall(tmp)
        print('\n-- preflight again on the extracted archive --')
        preflight(tmp, args, r)
    if r.failed:
        archive.rename(out / 'submission.zip.REJECTED')
        print(f'\nREFUSED: {len(r.failed)} failing checks after packing; archive renamed to submission.zip.REJECTED')
        return 1
    write_manifest(out, archive, staged, args, r, budgets)
    print(f'\nPACKED {archive} sha256={sha256(archive)} ({archive.stat().st_size:,} bytes). '
          f'{sum(1 for x in r.rows if x[0] == "WARN")} warnings. NOT submitted.')
    return 0


def cmd_verify(args):
    r = Report()
    archive = Path(args.zip).resolve()
    with tempfile.TemporaryDirectory() as tmp:
        with zipfile.ZipFile(archive) as z:
            z.extractall(tmp)
        check_zip(archive, None, args.reference_zip, r)
        preflight(tmp, args, r)
    manifest = archive.parent / 'manifest.json'
    if manifest.is_file():
        want = json.loads(manifest.read_text())['archive']['sha256']
        (r.ok if want == sha256(archive) else r.fail)('manifest.sha256', f'archive sha256 {"matches" if want == sha256(archive) else "DIFFERS FROM"} manifest.json')
    print(f'\n{"FAILED" if r.failed else "VERIFIED"}: {archive} sha256={sha256(archive)}')
    return 1 if r.failed else 0


# ----------------------------------------------------------------------------- dry run


class StubModel(http.server.BaseHTTPRequestHandler):
    """OpenAI-compatible stand-in for the scorer's vLLM server. Scripted, task-agnostic actions only:
    look around, run 16 no-op commands while reporting long prompts (so the host compactor fires), write one
    harmless file, submit. It never sees or applies reference fixes."""
    log = []
    step = 0  # per-task progress; history alone is not enough because compaction truncates it

    def log_message(self, *a):
        pass

    def do_GET(self):
        self._send({'object': 'list', 'data': [{'id': m, 'object': 'model'} for m in self.server.models]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        tools = [t['function']['name'] for t in body.get('tools') or []]
        done = sum(1 for m in body.get('messages', []) if m.get('role') == 'tool')
        StubModel.log.append({'model': body.get('model'), 'tools': tools, 'tool_results': done,
                              'messages': len(body.get('messages', [])), 'stream': bool(body.get('stream')),
                              'max_tokens': body.get('max_tokens') or body.get('max_completion_tokens'),
                              'sampling': {k: body[k] for k in ('temperature', 'top_p', 'top_k', 'seed') if k in body},
                              'extra': {k: body[k] for k in body if k in ('chat_template_kwargs', 'thinking_token_budget',
                                                                         'skip_special_tokens')}})
        plan = []
        if 'run_command' in tools:
            plan += [('run_command', {'command': 'git status --short | head -5 && ls | head -20'})]
            plan += [('run_command', {'command': 'true'})] * 16
            plan += [('run_command', {'command': "printf 'dry run marker\\n' > DRY_RUN_NOTE.txt"})]
        elif 'write_file' in tools:
            plan += [('write_file', {'filepath': 'DRY_RUN_NOTE.txt', 'content': 'dry run marker\n'})]
        if 'submit_patch' in tools:
            plan.append(('submit_patch', {}))
        if tools and done == 0 and 'For context:' not in json.dumps(body.get('messages', [])):
            StubModel.step = 0  # first call of a new task (tasks run sequentially)
        if tools:
            done, StubModel.step = StubModel.step, StubModel.step + 1
        if not tools or done >= len(plan):
            message, finish = {'role': 'assistant', 'content': 'Summary: dry run finished.' if not tools else 'Done.'}, 'stop'
        else:
            name, arguments = plan[done]
            message = {'role': 'assistant', 'content': None, 'tool_calls': [
                {'id': f'call_{done}_{len(StubModel.log)}', 'type': 'function',
                 'function': {'name': name, 'arguments': json.dumps(arguments)}}]}
            finish = 'tool_calls'
        response = {'id': f'stub-{len(StubModel.log)}', 'object': 'chat.completion', 'created': int(time.time()),
                    'model': body.get('model'), 'choices': [{'index': 0, 'message': message, 'finish_reason': finish}],
                    'usage': {'prompt_tokens': 15000 if tools else 2000, 'completion_tokens': 10,
                              'total_tokens': 15010 if tools else 2010}}
        if body.get('stream'):
            self.send_response(200)
            self.send_header('Content-Type', 'text/event-stream')
            self.end_headers()
            delta = dict(message)
            if delta.get('tool_calls'):
                delta['tool_calls'] = [dict(c, index=0) for c in delta['tool_calls']]
            for chunk in ({'choices': [{'index': 0, 'delta': delta, 'finish_reason': None}]},
                          {'choices': [{'index': 0, 'delta': {}, 'finish_reason': finish}], 'usage': response['usage']}):
                chunk.update(id=response['id'], object='chat.completion.chunk', created=response['created'], model=body.get('model'))
                self.wfile.write(f'data: {json.dumps(chunk)}\n\n'.encode())
            self.wfile.write(b'data: [DONE]\n\n')
        else:
            self._send(response)

    def _send(self, payload):
        data = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def free_port():
    with contextlib.closing(socket.socket()) as s:
        s.bind(('127.0.0.1', 0))
        return s.getsockname()[1]


def cmd_dry_run(args):
    """The organizer notebook's scoring flow on extracted zip bytes, with a scripted stand-in model."""
    import asyncio
    import pandas as pd
    from google.adk.agents.context_cache_config import ContextCacheConfig
    from google.adk.apps._configs import EventsCompactionConfig
    from swegemma.config import EvalConfig, build_submission_limits
    from swegemma.evaluate import Evaluator
    from swegemma.models import load_tasks
    out = Path(args.output).resolve()
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f'{out} is not empty')
    out.mkdir(parents=True, exist_ok=True)
    agent_dir = out / 'submission'
    with zipfile.ZipFile(args.zip) as z:
        z.extractall(agent_dir)
    data = Path(args.data_dir).resolve()
    port = free_port()
    model, adapters, server, registry = scorer_server(agent_dir, port=port)
    served = sorted({model, *(getattr(adapters, 'adapters', None) or {})})
    httpd = http.server.ThreadingHTTPServer(('127.0.0.1', port), StubModel)
    httpd.models = served
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    raw = yaml.safe_load((agent_dir / 'eval_config.yaml').read_text()) if (agent_dir / 'eval_config.yaml').is_file() else {}
    section = (raw or {}).get('evaluation', raw or {})
    turns = section.get('max_turns', section.get('max_llm_calls'))
    limits, constraints = build_submission_limits()
    tasks = [t for t in load_tasks(data / 'tasks.jsonl') if t.instance_id in set(args.tasks)]
    if len(tasks) != len(set(args.tasks)):
        raise SystemExit(f'unknown task ids among {args.tasks}')
    config = EvalConfig(
        tasks_path=data / 'tasks.jsonl', snapshots_dir=data / 'snapshots', results_dir=out / 'results',
        submission_dir=agent_dir, models=registry, sandbox='subprocess',
        timeout_seconds=int(section.get('timeout_seconds', 300)),
        verification_timeout_seconds=int(section.get('verification_timeout_seconds', 300)),
        max_time_minutes=float(section.get('max_time_minutes', 60.0)),
        max_tool_calls=int(section.get('max_tool_calls', 100)), max_turns=int(turns) if turns is not None else None,
        limits=limits, generation_constraints=constraints, adapter_manifest=adapters,
        context_cache_config=ContextCacheConfig(min_tokens=2048, ttl_seconds=1800, cache_intervals=10),
        events_compaction_config=EventsCompactionConfig(compaction_interval=15, overlap_size=2,
                                                        token_threshold=14336, event_retention_size=5),
        graph_dir=str(data / 'graphs'), embeddings_dir=str(data / 'embeddings'), wheels_dir=data / 'wheels',
        verbose=False, display_mode='quiet')
    evaluator = Evaluator(config)
    rows, results = [], []
    for index, task in enumerate(tasks, start=1):
        started = time.time()
        result = asyncio.run(evaluator.evaluate_task(task=task, task_index=index, total_tasks=len(tasks)))
        patch = (result.agent_patch or '').strip()
        rows.append({'id': task.instance_id, 'prediction': patch if patch else 'NO_PATCH'})
        results.append({'id': task.instance_id, 'resolved': result.resolved, 'patch_chars': len(patch),
                        'tool_calls': result.tool_calls, 'error': getattr(result, 'error', None),
                        'test_exit_code': result.test_exit_code, 'seconds': round(time.time() - started, 1)})
        print(json.dumps(results[-1]), flush=True)
    httpd.shutdown()
    frame = pd.DataFrame(rows, columns=['id', 'prediction'])
    frame.to_parquet(out / 'submission.parquet', index=False)
    back = pd.read_parquet(out / 'submission.parquet')
    requests = StubModel.log
    adapter_names = set(getattr(adapters, 'adapters', None) or {})
    routed = sorted({str(q['model']) for q in requests})
    checks = {
        'parquet_schema': list(back.columns) == ['id', 'prediction'] and len(back) == len(tasks),
        'every_task_patched': all(r['prediction'] != 'NO_PATCH' and 'DRY_RUN_NOTE.txt' in r['prediction'] for r in rows),
        'no_task_errors': not any(r['error'] for r in results),
        'verification_ran': all(r['test_exit_code'] is not None for r in results),
        'model_calls': len(requests) > 0,
        'all_calls_use_adapter': (not adapter_names) or all(m in adapter_names for m in routed),
        'compaction_ran': any(not q['tools'] for q in requests),
    }
    summary = {'zip': str(Path(args.zip).resolve()), 'zip_sha256': sha256(args.zip), 'tasks': results,
               'served_model_ids': routed, 'requests': len(requests), 'request_log_sample': requests[:3],
               'checks': checks, 'note': 'scripted stand-in model: validates packaging/routing/harness plumbing, not accuracy'}
    (out / 'dry_run_summary.json').write_text(json.dumps(summary, indent=2, default=str) + '\n')
    (out / 'model_requests.jsonl').write_text(''.join(json.dumps(q, default=str) + '\n' for q in requests))
    for name, passed in checks.items():
        print(f'[{"PASS" if passed else "FAIL"}] dry_run.{name}')
    print(f'served model ids requested: {routed}; summary: {out / "dry_run_summary.json"}')
    return 0 if all(checks.values()) else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)

    def common(p):
        p.add_argument('--expect-model', default='gemma-4-e4b-it-qat-w4a16-ct', choices=sorted(ALLOWED_MODELS))
        p.add_argument('--base-model', help='base checkpoint dir for adapter shape checks (ideally the Kaggle '
                       'google/gemma-4/other/<model>/2 download)')
        p.add_argument('--tasks-file', default=str(DATA / 'tasks.jsonl'),
                       help='public tasks.jsonl whose reference fixes must not appear in the submission')
        p.add_argument('--reference-zip', default=str(REPO / DEFAULT_REFERENCE_ZIP))
        p.add_argument('--scorer-tasks', type=int, default=SCORER_TASKS, help='hidden tasks run sequentially')
        p.add_argument('--setup-minutes', type=float, default=1.0, help='per-task sandbox setup counted in the 12 h')
        p.add_argument('--startup-minutes', type=float, default=10.0,
                       help='vLLM start (E4B+rank-128 LoRA took ~7 min on 4xL4); may count toward 12 h')
        p.add_argument('--accept-time-risk', action='store_true',
                       help=f'downgrade the worst-case > {SAFE_HOURS:g} h check to a warning')
        p.add_argument('--allow-zero-adapter', action='store_true', help='allow an untrained (B=0) adapter (dry runs)')
        p.add_argument('--training-config', help='OPD run config.json to compare generation settings with')

    pack = sub.add_parser('pack')
    pack.add_argument('submission_dir')
    pack.add_argument('--adapter', action='append', metavar='PEFT_DIR:NAME',
                      help='copy adapter_config.json + adapter_model.safetensors into adapters/NAME/')
    pack.add_argument('--output', required=True)
    common(pack)
    verify = sub.add_parser('verify')
    verify.add_argument('zip')
    common(verify)
    dry = sub.add_parser('dry-run')
    dry.add_argument('zip')
    dry.add_argument('--tasks', nargs='+', required=True, help='public instance ids, e.g. httpx_3672')
    dry.add_argument('--data-dir', default=str(DATA))
    dry.add_argument('--output', required=True)
    args = parser.parse_args(argv)
    return {'pack': cmd_pack, 'verify': cmd_verify, 'dry-run': cmd_dry_run}[args.command](args)


if __name__ == '__main__':
    sys.exit(main())
