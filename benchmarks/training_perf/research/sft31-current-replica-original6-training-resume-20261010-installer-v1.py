"""Default-off immutable replica32 dispatch with original-six lifetime counts."""
import importlib.util
import inspect
from pathlib import Path
import textwrap

HERE = Path(__file__).resolve().parent
BASE = HERE / "sft31-current-attention-native-order-replicas-resume-20261010-replica-full-update-installer-v1.py"


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


base = load(BASE, "immutable_replica_update1_installer_for_original6")
require = base.require
FINISH_SEAMS = (
    ('{"warmup": 120, "productive": 120}', '{"warmup": 120, "productive": 720}'),
    ('and strict_record["complete_backward_calls"] == 120,',
     'and strict_record["complete_backward_calls"] == 420\n'
     '                            and strict_record["False5_complete_backward_returns"] == 420\n'
     '                            and strict_record["regions_restored_before_CPU_accumulation"] == 840,'),
    ('"Original60 layers/two query chunks, replica32 warmup/reset/update1 counts"',
     '"Original60 layers/two query chunks, replica32 warmup/reset/original6 counts"'),
)


def finish_source():
    original = inspect.getsource(base.OwnedDispatch.finish)
    changed = original
    for before, after in FINISH_SEAMS:
        require(changed.count(before) == 1 and after not in changed, "Exact original-six count seam")
        changed = changed.replace(before, after, 1)
    inverse = changed
    for before, after in reversed(FINISH_SEAMS):
        inverse = inverse.replace(after, before, 1)
    require(inverse == original, "Whole update1 registry/lifetime cleanup inverse")
    return original, changed


namespace = dict(vars(base))
exec(compile(textwrap.dedent(finish_source()[1]), __file__ + ":only_original6_count_checks", "exec"), namespace)
OwnedDispatch = type("OriginalSixOwnedReplicaDispatch", (base.OwnedDispatch,), {"finish": namespace["finish"]})
namespace.update(OwnedDispatch=OwnedDispatch)
exec(compile(inspect.getsource(base.build), __file__ + ":unchanged_owned_constructor_rollback", "exec"), namespace)
build = namespace["build"]
exec(compile(inspect.getsource(base.install), __file__ + ":unchanged_private_replica32_install", "exec"), namespace)
install = namespace["install"]


if __name__ == "__main__":
    print('{"default_off":true,"framework_imports":0,"GPU_calls":0}')
