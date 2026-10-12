"""Default-off private actor worker; root's existing owned lifecycle must launch it."""
import argparse
import hashlib
import json
from pathlib import Path
from types import ModuleType

ASSEMBLY = Path(__file__).with_name('baseline32k-vllm-batch-assembly-v1.py')
ASSEMBLY_SHA = 'ff77f15d81b1b1f9c2341ac31a9187095ef5a53e51b4a8801f40d459613eb7a4'


def load():
    raw = ASSEMBLY.read_bytes()
    if hashlib.sha256(raw).hexdigest() != ASSEMBLY_SHA:
        raise ValueError('Frozen private startup assembly')
    module = ModuleType('_private_startup_assembly')
    module.__file__ = str(ASSEMBLY)
    exec(compile(raw, str(ASSEMBLY), 'exec'), module.__dict__)
    return module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker', action='store_true')
    parser.add_argument('--manifest')
    args = parser.parse_args()
    if not args.worker:
        print(json.dumps(dict(status='DEFAULT_OFF_PRIVATE_ACTOR_WORKER', actor_launches=0, framework_imports=0)))
        return
    if not args.manifest or not Path(args.manifest).is_absolute():
        raise ValueError('Exact absolute root-owned startup manifest')
    load().run_worker(Path(args.manifest))


if __name__ == '__main__':
    main()
