"""Default-off current authority map union over the frozen private actor assembler."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
from types import ModuleType

ROOT = Path('/home/kd/Desktop/proj/gemma_swe')
HERE = ROOT / 'benchmarks/training_perf/research'
PREFIX = 'grpo31-current-boot-startup-authority-resume-20261011-'
PRIOR = HERE / (PREFIX + 'helper-v1.py')
PRIOR_SHA = 'ea6f60df0673259a350b76e9e4151680254c7217644d603b777156bf59bd0bfc'
ASSEMBLY = HERE / 'grpo31-private-actor-megakernel-startup-resume-20261011-assembly-v1.py'
ASSEMBLY_SHA = '3d84f18e09a4f18caa42690e17a20e82e9383fe65782ebed9c2343a3ae85f513'
DIAGNOSTIC = HERE / (PREFIX + 'diagnostic-plan-v1.json')
DIAGNOSTIC_SHA = 'fd30e9ef2a80d53835661b068cbab65c306b5225fc1bef40db83c257bcf78ae1'
PREPARATION = HERE / (PREFIX + 'preparation-v2.json')


def load(path, expected):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError('Frozen current authority/assembler source')
    module = ModuleType('_private_current_boot_' + path.stem)
    module.__file__ = str(path)
    exec(compile(raw, str(path), 'exec'), module.__dict__)
    return module


def current_source_union(manifest, source_map):
    """Keep every preexisting source and all non-source manifest fields exact."""
    result = copy.deepcopy(manifest)
    original = manifest['source_sha256']
    if not all(name not in original or original[name] == digest for name, digest in source_map.items()):
        raise ValueError('Conflicting original/current authority source')
    result['source_sha256'].update(source_map)
    if not all(result['source_sha256'][name] == digest for name, digest in source_map.items()):
        raise ValueError('Complete original diagnostic source map')
    inverse = copy.deepcopy(result); inverse['source_sha256'] = copy.deepcopy(original)
    if inverse != manifest:
        raise ValueError('Only reviewed source map union may change')
    return result


def build_current_manifest(admission_spec):
    prior = load(PRIOR, PRIOR_SHA)
    assembly = load(ASSEMBLY, ASSEMBLY_SHA)
    _, diagnostic_ref = prior.metadata(DIAGNOSTIC, DIAGNOSTIC_SHA)
    raw, preparation_ref = prior.metadata(PREPARATION)
    preparation = json.loads(raw)
    plan, _ = assembly.admission(admission_spec)
    if plan['original_diagnostic_packet'] != diagnostic_ref or plan['root_current_boot_authority_preparation'] != preparation_ref:
        raise ValueError('Exact frozen current diagnostic and authority preparation')
    if preparation['schema'] != 'grpo31_current_boot_startup_authority_preparation_v2' or not preparation['source_proof_passed']:
        raise ValueError('Current authority source proof')
    # Original build/model_witness is executed only by a separately admitted
    # root. This source task never invokes that model/header path.
    manifest = assembly.build(admission_spec)
    result = current_source_union(manifest, preparation['source_sha256'])
    result['source_sha256'][str(PREPARATION.relative_to(ROOT))] = preparation_ref['sha256']
    return result


def owned_startup_command(manifest, cpus):
    return load(PRIOR, PRIOR_SHA).owned_startup_command(manifest, cpus)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assemble', action='store_true')
    parser.add_argument('--admission')
    args = parser.parse_args()
    if not args.assemble:
        print(json.dumps(dict(status='DEFAULT_OFF_CURRENT_BOOT_ASSEMBLY',actor_launches=0,model_payload_bytes=0)))
        return
    if not args.admission or not Path(args.admission).is_absolute():
        raise ValueError('Exact absolute separately root-admitted startup authority')
    prior = load(PRIOR, PRIOR_SHA)
    _, spec = prior.metadata(Path(args.admission))
    print(json.dumps(build_current_manifest(spec), indent=2))


if __name__ == '__main__':main()
