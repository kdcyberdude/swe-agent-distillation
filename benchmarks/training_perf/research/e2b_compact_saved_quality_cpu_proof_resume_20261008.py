"""Bounded CPU seam/default-off/adapter-loading and fake-collective proof."""
import ast
from contextlib import nullcontext
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PLAN = HERE / 'e2b-compact-saved-quality-resume-20261008-preparation-plan-v1.json'
ENTRY = HERE / 'e2b_compact_saved_quality_resume_20261008.py'
OUTPUT = HERE / 'e2b-compact-saved-quality-resume-20261008-cpu-proof-v1.json'


def main():
    began = time.monotonic()
    if OUTPUT.exists():
        raise ValueError('Create-only CPU proof')
    spec = importlib.util.spec_from_file_location('_cpu_saved_entry', ENTRY)
    entry = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(entry)
    if 'torch' in sys.modules:
        raise ValueError('Entry default import unexpectedly loaded Torch')
    plan = json.loads(PLAN.read_text())
    for path, expected in plan['source_sha256'].items():
        if entry.sha(path) != expected:
            raise ValueError('Prepared source pin changed')
    source = Path(plan['sft_worker']).read_text()
    fork = entry.fork_source(source)
    compile(fork, 'declared-evaluation-fork', 'exec')
    original_main = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == 'main')
    fork_main = next(n for n in ast.parse(fork).body if isinstance(n, ast.FunctionDef) and n.name == 'main')
    seam_index = next(i for i, n in enumerate(fork_main.body)
        if isinstance(n, ast.Expr) and isinstance(n.value, ast.Call)
        and isinstance(n.value.func, ast.Name) and n.value.func.id == '_saved_evaluation_seam')
    if not isinstance(fork_main.body[seam_index + 1], ast.Return):
        raise ValueError('Evaluation seam must return before training')
    kept = fork_main.body[:seam_index] + fork_main.body[seam_index + 2:]
    if [ast.dump(n) for n in kept] != [ast.dump(n) for n in original_main.body]:
        raise ValueError('Original main changed beyond the one explicit seam')
    if any(isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == 'AdamW'
           for statement in fork_main.body[:seam_index] for n in ast.walk(statement)):
        raise ValueError('Optimizer exists before the evaluation return')
    negatives = []
    with tempfile.TemporaryDirectory(prefix='e2b-saved-quality-cpu-') as temporary:
        directory = Path(temporary)
        run = subprocess.run([sys.executable, str(ENTRY), '--plan', str(PLAN), '--output', str(directory / 'defaultoff')],
                             check=True, capture_output=True, text=True, timeout=20)
        if (directory / 'defaultoff').exists() or json.loads(run.stdout)['GPU_calls'] != 0:
            raise ValueError('Default-off created output or used GPU')
        # A dispatch-false --run must reject before importing Torch or touching outputs.
        sys.argv = [str(ENTRY), '--plan', str(PLAN), '--output', str(directory / 'unadmitted'), '--run']
        try:
            entry.main()
        except ValueError as error:
            if 'no GPU dispatch admission' not in str(error):
                raise
        else:
            raise ValueError('Unadmitted run was accepted')
        if 'torch' in sys.modules or (directory / 'unadmitted').exists():
            raise ValueError('Unadmitted run crossed default-off boundary')
        import torch
        from safetensors.torch import save_file
        torch.set_num_threads(2)
        class Toy(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.lora_A = torch.nn.Parameter(torch.zeros(2, 3, dtype=torch.bfloat16))
                self.lora_B = torch.nn.Parameter(torch.zeros(3, 2, dtype=torch.bfloat16))
        policy = Toy()
        values = {'lora_A': torch.arange(6, dtype=torch.bfloat16).reshape(2, 3),
                  'lora_B': torch.arange(6, dtype=torch.bfloat16).reshape(3, 2)}
        def saved(values, name):
            path = directory / (name + '.safetensors')
            save_file(values, str(path))
            return {'path': str(path), 'sha256': entry.sha(path)}
        valid = saved(values, 'valid')
        positive = entry.load_saved_adapters(policy, valid, torch)
        for name, bad in (
            ('missing_name', {'lora_A': values['lora_A']}),
            ('extra_name', {**values, 'lora_other': torch.zeros(1, dtype=torch.bfloat16)}),
            ('shape', {**values, 'lora_A': torch.zeros(3, 2, dtype=torch.bfloat16)}),
            ('dtype', {**values, 'lora_A': values['lora_A'].float()}),
            ('nonfinite', {**values, 'lora_A': torch.full((2, 3), float('inf'), dtype=torch.bfloat16)})):
            try:
                entry.load_saved_adapters(policy, saved(bad, name), torch)
            except ValueError:
                negatives.append(name)
            else:
                raise ValueError('Invalid saved adapter admitted: ' + name)
        try:
            entry.load_saved_adapters(policy, {**valid, 'sha256': '0' * 64}, torch)
        except ValueError:
            negatives.append('file_sha')
        policy.lora_A.grad = torch.zeros_like(policy.lora_A)
        try:
            entry.load_saved_adapters(policy, valid, torch)
        except ValueError:
            negatives.append('existing_gradient')
        policy.lora_A.grad = None
        from research import sft_quality_nll_v1 as scorer
        fixture = json.loads(Path(plan['quality_inputs']).read_text())
        original_reference = scorer.reference.selected_logprobs
        original_sync = torch.cuda.synchronize
        scorer.reference.selected_logprobs = lambda states, head, ids, positions, **keywords: -torch.ones(len(positions))
        torch.cuda.synchronize = lambda *arguments, **keywords: None
        class FakeDist:
            live = True
            @classmethod
            def barrier(cls):
                pass
            @classmethod
            def is_initialized(cls):
                return cls.live
            @classmethod
            def destroy_process_group(cls):
                cls.live = False
        config = SimpleNamespace(use_cache=True, final_logit_softcapping=30.)
        def fake_evaluate(label, optimizer):
            scorer.score_local(policy, fixture, hidden=lambda ids: torch.zeros(len(ids), 2),
                head=None, config=config, device=torch.device('cpu'), native_context=nullcontext,
                rank=0, world_size=6, optimizer=optimizer)
        witness = {'plan_sha256': entry.sha(PLAN), 'executed_source_fork_sha256': plan['executed_source_fork_sha256']}
        try:
            entry.evaluate_saved({'saved_adapters': {'selected_saved': valid, 'compact_saved': valid}}, witness,
                directory / 'fakecollective', policy, fake_evaluate,
                SimpleNamespace(model='e2b', attention='eager', softmax='torch', checkpoint_cache='none'),
                torch, FakeDist, 0, 6, torch.device('cpu'), plan['uuids'])
        finally:
            scorer.reference.selected_logprobs = original_reference
            torch.cuda.synchronize = original_sync
        if not witness['completed'] or not witness['NCCL_closed'] or witness['backward_calls'] or witness['optimizer_constructions']:
            raise ValueError('Fake-collective evaluation witness failed')
        for label in ('selected_saved', 'compact_saved'):
            w = witness['evaluations'][label]
            if not w['state_preserved'] or not w['rng_preserved'] or w['physical_forward_calls'] != 11:
                raise ValueError('Actual native score_local observation failed')
        if torch.cuda.is_initialized():
            raise ValueError('CPU proof initialized CUDA')
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    if peak > 2 * 1024 ** 3:
        raise ValueError('CPU proof exceeds2GiB')
    report = {'status': 'PASS_CPU_ONLY_NO_MODEL_OR_GPU', 'entry_sha256': entry.sha(ENTRY),
              'plan_sha256': entry.sha(PLAN), 'proof_source_sha256': entry.sha(Path(__file__)),
              'executed_source_fork_sha256': plan['executed_source_fork_sha256'],
              'original_main_AST_equal_after_removing_exact_two_inserted_statements': True,
              'return_precedes_optimizer_and_training': True, 'defaultoff_no_Torch_import_output_or_GPU': True,
              'dispatch_false_run_rejected_before_Torch': True, 'positive_copy_bytes': positive,
              'negative_cases_rejected': negatives, 'actual_score_local_with_mocked_logprob_reference': witness,
              'scope': 'CPU toy adapters/fake collective/mocked scorer reference test observer control flow; no base model, CUDA, real NLL or multi-rank runtime validation',
              'cpu_affinity': sorted(os.sched_getaffinity(0)), 'threads': torch.get_num_threads(),
              'peak_rss_bytes': peak, 'elapsed_seconds': time.monotonic() - began, 'CUDA_initialized': False}
    with OUTPUT.open('x') as stream:
        json.dump(report, stream, indent=2); stream.write('\n')
    print(json.dumps({k: v for k, v in report.items() if k not in ('positive_copy_bytes', 'actual_score_local_with_mocked_logprob_reference')}))


if __name__ == '__main__':
    main()
