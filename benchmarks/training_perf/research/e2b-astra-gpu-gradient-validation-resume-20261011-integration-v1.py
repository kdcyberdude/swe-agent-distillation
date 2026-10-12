"""Exact namespace interception for the admitted gradient scheduling source fork."""
import ast
import hashlib
import importlib.util
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
PREFIX = 'e2b-astra-gpu-gradient-validation-resume-20261011'
TARGET_NAME = '_e2b_pointer_product_sealed_sft'


def require(value, message):
    if not value:
        raise ValueError(message)


def sha_text(value):
    return hashlib.sha256(value.encode()).hexdigest()


def replace_exact(source, changes):
    changed = source
    for before, after in changes:
        require(changed.count(before) == 1 and after not in changed, 'Exact integration seam: ' + before)
        changed = changed.replace(before, after)
    restored = changed
    for before, after in reversed(changes):
        require(restored.count(after) == 1, 'Exact integration inverse seam')
        restored = restored.replace(after, before)
    require(restored == source, 'Integration source inverse')
    ast.parse(changed)
    return changed


def candidate_module():
    path = HERE / (PREFIX + '-candidate-v2.py')
    spec = importlib.util.spec_from_file_location('_gradient_scheduling_source_candidate', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def witness_source(source):
    options = [
        ('original_SFT_source_forks=0', 'original_SFT_source_forks=gradient_fork_count(), gradient_validation_scheduling_fork=gradient_fork_summary()'),
        ("'original_SFT_source_forks': 0", "'original_SFT_source_forks': gradient_fork_count(), 'gradient_validation_scheduling_fork': gradient_fork_summary()"),
    ]
    matches = [pair for pair in options if pair[0] in source]
    require(len(matches) == 1, 'Exactly one original source-fork witness style')
    return replace_exact(source, matches)


def training_source(source):
    candidate = candidate_module()
    scheduled = candidate.fork_source(source)
    changed = replace_exact(scheduled, [
        ('source_sha256 = sha(Path(__file__))', 'source_sha256 = _gradient_validation_rendered_sha256'),
    ])
    restored = changed.replace('source_sha256 = _gradient_validation_rendered_sha256', 'source_sha256 = sha(Path(__file__))')
    require(candidate.inverse_source(restored) == source, 'Whole scheduled+metadata SFT inverse')
    return changed


class Route:
    def __init__(self, plan, original_load):
        self.plan, self.original_load = plan, original_load
        self.calls = 0
        self.modules = []
        self.loaded = []
        self.restored = False
        self.witness_paths = {plan[key] for key in ('softmax_entry', 'norm_entry', 'composition_entry')}

    def summary(self):
        return dict(kind='ordered_gradient_validation_transfer_batching_v2',
                    exact_namespace=TARGET_NAME, calls=self.calls,
                    original_source_sha256=self.plan['source_sha256'][self.plan['sft_worker']],
                    rendered_source_sha256=self.plan['gradient_validation']['rendered_sft_sha256'],
                    scheduling_candidate_sha256=self.plan['gradient_validation']['candidate_sha256'],
                    every_update_hash_preserved=True, per_update_finite_checks_preserved=True,
                    norm_reduction_order_and_clip_unchanged=True, update1_exports_preserved=True,
                    whole_source_inverse_equal=True)

    def count(self):
        return self.calls

    def load(self, path, name):
        path = str(Path(path).resolve())
        require(path in self.plan['source_sha256'], 'Loaded module not source pinned: ' + path)
        if Path(path).suffix != '.py':
            require(path in self.plan['native_libraries'].values(), 'Only original native libraries bypass source rendering')
            digest = hashlib.sha256()
            with Path(path).open('rb') as stream:
                for block in iter(lambda: stream.read(1 << 20), b''):
                    digest.update(block)
            require(digest.hexdigest() == self.plan['source_sha256'][path], 'Original native library pin')
            module = self.original_load(path, name)
            self.loaded.append(dict(path=path, namespace=name, original_sha256=digest.hexdigest(),
                                    rendered_sha256=digest.hexdigest(), declared_change='none'))
            return module
        source = Path(path).read_text()
        require(sha_text(source) == self.plan['source_sha256'][path], 'Loaded module source changed')
        changed = None
        if path == self.plan['sft_worker']:
            require(name == TARGET_NAME and self.calls == 0, 'Exact once-only final pointer SFT namespace')
            changed = training_source(source)
            require(sha_text(changed) == self.plan['gradient_validation']['rendered_sft_sha256'], 'Rendered SFT source pin')
            self.calls += 1
        elif path in self.witness_paths:
            changed = witness_source(source)
            require(sha_text(changed) == self.plan['gradient_validation']['rendered_wrapper_sha256'][path], 'Rendered metadata-only wrapper pin')
        if changed is None:
            module = self.original_load(path, name)
        else:
            spec = importlib.util.spec_from_file_location(name, path)
            module = importlib.util.module_from_spec(spec)
            sys.modules[name] = module
            module.__dict__.update(gradient_fork_count=self.count, gradient_fork_summary=self.summary,
                                   _gradient_validation_rendered_sha256=sha_text(changed))
            exec(compile(changed, path + ':declared_gradient_scheduling_v2', 'exec'), module.__dict__)
        self.loaded.append(dict(path=path, namespace=name, original_sha256=sha_text(source),
                                rendered_sha256=sha_text(changed) if changed else sha_text(source),
                                declared_change='gradient_scheduling_and_source_metadata' if path == self.plan['sft_worker']
                                else 'source_fork_witness_only' if changed else 'none'))
        if hasattr(module, 'load'):
            self.modules.append((module, module.load))
            module.load = self.load
        return module

    def restore(self):
        for module, original in reversed(self.modules):
            module.load = original
        self.restored = all(module.load is original for module, original in self.modules)
        require(self.restored, 'Module loader hooks restored')


if __name__ == '__main__':
    print('{"status":"DEFAULT_OFF_SOURCE_ONLY","framework_imports":0,"GPU_calls":0}')
