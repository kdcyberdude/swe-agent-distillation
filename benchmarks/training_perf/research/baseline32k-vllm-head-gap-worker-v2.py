"""Default-off private actor worker; root's existing owned lifecycle must launch it."""
import argparse
import hashlib
import json
from pathlib import Path
from types import ModuleType

ASSEMBLY = Path(__file__).with_name('baseline32k-vllm-head-gap-assembly-v2.py')
ASSEMBLY_SHA = 'cc41aa7b86aff97ce571c60d0e7adcf21eb6cc99583c6af2b4d3f37cf1e5ad8b'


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
