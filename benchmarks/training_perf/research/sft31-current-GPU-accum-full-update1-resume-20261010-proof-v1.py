"""Source-only integration proof; no framework, arrays, admission or GPU."""
import ast
from contextlib import contextmanager
import copy
import hashlib
import importlib.abc
import importlib.util
import inspect
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
PREFIX = "sft31-current-GPU-accum-full-update1-resume-20261010-"
OLD = "sft31-current-replica-original6-training-resume-20261010-"

class FrameworkBlock(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, *args):
        if fullname.split('.')[0] in {'torch', 'numpy', 'transformers', 'safetensors'}:
            raise RuntimeError('Framework forbidden in source proof: ' + fullname)

def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()

def fake_prior_main():
    pass

def main():
    began = time.monotonic()
    checks = []
    def check(ok, label):
        if not ok:
            raise AssertionError(label)
        checks.append(label)
    sys.path.insert(0, str(HERE))
    guard = FrameworkBlock()
    sys.meta_path.insert(0, guard)
    try:
        entry = load(HERE / (PREFIX + 'entry-v1.py'), 'owned_update1_source')
        controller = load(HERE / (PREFIX + 'controller-v1.py'), 'owned_update1_controller_source')
        installer = load(HERE / (PREFIX + 'installer-v1.py'), 'owned_update1_installer_source')
        old_entry = load(HERE / (OLD + 'entry-v2.py'), 'old_R32_entry_source')
        plan = json.loads((HERE / (PREFIX + 'preparation-v1.json')).read_text())
        for kind in ('entry', 'installer'):
            inverse = json.loads((HERE / (PREFIX + kind + '-inverse-v1.json')).read_text())
            source = Path(inverse['new_path']).read_text()
            check(digest(source) == inverse['new_sha256'], kind + ' current source pin')
            for before, after in reversed(inverse['seams']):
                check(source.count(after) == 1, kind + ' exact unique inverse seam')
                source = source.replace(after, before)
            check(source == Path(inverse['original_path']).read_text(), kind + ' complete source inverse')
        source = controller.controller_source()
        reverse = source
        for before, after in reversed(controller.SEAMS):
            check(reverse.count(after) == 1, 'controller unique inverse seam')
            reverse = reverse.replace(after, before)
        check(reverse == controller.prior.controller_source(), 'complete rendered controller inverse')
        compile(source, 'held_controller', 'exec')
        snapshot = Path(plan['selected_worker_snapshot']).read_text()
        old_training = old_entry.training_source(snapshot, 'candidate')
        training = entry.training_source(snapshot, 'candidate')
        check(training.count('    torch.set_num_threads(2)') == 1
              and training.replace('    torch.set_num_threads(2)', '    torch.set_num_threads(4)') == old_training,
              'complete training body inverse: host threads only, tensor arithmetic unchanged')
        compile(training, 'held_training', 'exec')
        original_main = inspect.getsource(entry.original.load_prior().main)
        rank_main = entry.route_main_source(original_main)
        compile(rank_main, 'held_rank_main', 'exec')
        check("len(os.sched_getaffinity(0))==12" in rank_main
              and "os.environ.get('OMP_NUM_THREADS')=='2'" in rank_main
              and 'signal.alarm(240)' in rank_main, 'actual rank CPU12/math2/240s guards')
        check(entry.gpu_accum_architecture_gates(plan), 'actual pinned SM89 and SM120 C0 operation closures')
        bad = copy.deepcopy(plan)
        bad['GPU_accum_full_update1']['architecture_prerequisites']['SM120'] = bad['GPU_accum_full_update1']['architecture_prerequisites']['SM89']
        try:
            entry.gpu_accum_architecture_gates(bad)
        except ValueError:
            check(True, 'wrong architecture closure rejects')
        else:
            raise AssertionError('wrong architecture accepted')
        # Execute the actual compiled outer run and nested candidate initializer.
        # Main is a scalar spy; real main is separately compiled above, never run.
        seen = []
        def probe(endpoints, initializer, ready, marker):
            check(endpoints == {'candidate': 1}, 'actual outer namespace endpoint1')
            check(initializer('factory', 'policy', 'base') == ('candidate_policy', 'mesh'), 'actual nested initializer callback')
            check(ready is entry.raw_training_ready and marker is entry.strict_training_step, 'actual compiled callback aliases')
        outer = entry.raw_outer_source(inspect.getsource(entry.original.run))
        scope = {**vars(entry.original), **vars(entry), 'admission': lambda _: plan,
                 'read': lambda _: {'token': 'source_only'}, 'write': lambda *a: None,
                 'os': SimpleNamespace(getppid=lambda: 2, getpid=lambda: 1, getpgrp=lambda: 1, environ={'LOCAL_RANK': '0'}),
                 'ctypes': SimpleNamespace(CDLL=lambda _: SimpleNamespace(prctl=lambda *a: 0)),
                 'load_prior': lambda: SimpleNamespace(main=fake_prior_main),
                 'route_main_source': lambda _: 'def main():\n    probe(ENDPOINTS, _row_only_init_policy, _raw_training_ready, _strict_training_step)\n',
                 '_raw_route_init': lambda *a: ('candidate_policy', 'mesh'),
                 '_raw_route_context': entry.raw_route_context,
                 '_raw_frozen_weight_flag': entry.raw_frozen_weight_flag,
                 '_raw_enable_host_input_cache': entry.raw_enable_host_input_cache,
                 '_raw_init_memory_finish': entry.raw_init_memory_finish,
                 '_raw_training_ready': entry.raw_training_ready, '_strict_training_step': entry.strict_training_step,
                 'probe': probe}
        # vars(prior) is used by the real outer namespace: provide scalar spy there.
        scope['load_prior'] = lambda: SimpleNamespace(main=fake_prior_main, probe=probe)
        exec(compile(outer, 'actual_outer_namespace', 'exec'), scope)
        scope['run']('candidate', HERE)
        # Exercise real installer build ownership with register-mutates-then-raises.
        original_forward, private_forward = object(), object()
        native_backward = lambda *a: None
        native = SimpleNamespace(NAME='owned', tiled_attention_forward=original_forward,
                                 _ReleasedInputsBackward=SimpleNamespace(backward=native_backward))
        private = SimpleNamespace(tiled_attention_forward=private_forward)
        class Registry(dict):
            def register(self, name, value):
                self[name] = value
                if value is private_forward and self.fail:
                    raise primary
        class Scope:
            def __init__(self, *a):
                self.source_inverse = {'original_backward_sha256':'a','strict_backward_sha256':'b',
                    'original_CPU_accumulation_cast_return_and_tensor_operations_unchanged':True}
            def finish(self, completed):
                seen.append(('finish', completed))
                return {'source_inverse':self.source_inverse, 'strict_region_counts':{'warmup':120,'productive':120}, 'complete_backward_calls':120,
                        'False5_complete_backward_returns':120, 'regions_restored_before_CPU_accumulation':240}
        private._native_order_original_backward_source_sha256 = 'original'
        private._native_order_candidate_source = plan['GPU_accum_full_update1']['candidate']['path']
        primary = ValueError('registration primary')
        registry = Registry(owned=original_forward); registry.fail = True
        try:
            installer.build(native, private, None, registry, SimpleNamespace(Scope=Scope), 0, 'candidate')
        except ValueError as error:
            check(error is primary and registry['owned'] is original_forward and seen[-1] == ('finish', False),
                  'actual installer mutation failure preserves primary and restores original dispatch')
        else:
            raise AssertionError('constructor failure lost')
        registry.fail = False
        owner = installer.build(native, private, None, registry, SimpleNamespace(Scope=Scope), 0, 'candidate')
        record = owner.finish(True)
        check(record['registry_restored'] and record['native_class_unchanged']
              and record['regions_restored_before_accumulation'] == 240
              and record['source_inverse']['accumulator_device'] == 'gpu', 'actual installer successful update1 cleanup/generic count receipt')
        # Actual new outer context preserves a productive primary if cleanup throws;
        # cleanup-only errors reject. The inherited corrected inner source is unchanged.
        @contextmanager
        def inner(*args):
            yield
        class FailedFinish:
            def finish(self, completed):
                raise OSError('secondary finish')
        saved_inner, saved_write = entry._original_raw_route_context, entry.write
        entry._original_raw_route_context, entry.write = inner, lambda *args: None
        try:
            primary = ValueError('productive primary')
            entry.STRICT_SCOPES.append(FailedFinish())
            try:
                with entry.raw_route_context(None, HERE, 0, 'candidate', plan):
                    raise primary
            except ValueError as error:
                check(error is primary and not entry.STRICT_SCOPES, 'actual outer productive primary survives cleanup failure')
            entry.STRICT_SCOPES.append(FailedFinish())
            try:
                with entry.raw_route_context(None, HERE, 0, 'candidate', plan):
                    pass
            except RuntimeError:
                check(not entry.STRICT_SCOPES, 'cleanup-only failure rejects and clears owned scopes')
            else:
                raise AssertionError('cleanup-only falsely completed')
        finally:
            entry._original_raw_route_context, entry.write = saved_inner, saved_write
        check(plan['endpoint_updates'] == {'candidate':1} and plan['budget']['CPU_threads'] == 12
              and plan['future_queue_schema']['timeout_seconds'] == 300
              and plan['future_queue_schema']['command'] == plan['held_commands']['controller'], 'protected endpoint/resource/queue metadata alignment')
        check(not any(k.split('.')[0] in {'torch','numpy','transformers','safetensors'} for k in sys.modules), 'no framework imported')
        return {'schema':'GPU_accum_update1_source_proof_v1', 'passed':True, 'checks':checks,
                'CPU_seconds':time.monotonic()-began, 'training_source_sha256':digest(training),
                'controller_source_sha256':digest(source), 'actual_admission_executed':False,
                'actual_CUDA_install_or_training':False, 'payload_bytes_read':0,
                'qualification':{k:False for k in ('numerical','pilot','performance','sustained','hardware_limit')},
                'limits':['Compiled outer namespace uses scalar main spy; actual main compiled but not run.',
                          'Installer lifecycle uses scalar fake strict scope/registry, not framework or CUDA.',
                          'Root must freshly hash full source registry and execute actual AP/MF admission.']}
    finally:
        sys.meta_path.remove(guard)

if __name__ == '__main__':
    print(json.dumps(main(), indent=2))
