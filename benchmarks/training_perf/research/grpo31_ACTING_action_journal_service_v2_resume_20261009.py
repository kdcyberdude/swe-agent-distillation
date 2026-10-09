"""Fresh namespace satisfying the unchanged RESUMHEADPP1 service guard."""
from pathlib import Path
from types import FunctionType
import grpo31_ACTING_action_journal_service_resume_20261009 as old
import grpo31_ACTING_action_journal_core_v2_resume_20261009 as d

IDENTITIES = {'control':'RESUMHEADPP1ACTJCTOCT09V2', 'journal':'RESUMHEADPP1ACTJCOCT09V2'}
PORTS = {'control':8094, 'journal':8095}
SITE = Path(__file__).with_name('grpo31-ACTING-action-journal-site-v2')

namespace = dict(old.namespace, d=d, SITE=SITE, __file__=str(Path(__file__).resolve()),
    IDENTITIES=IDENTITIES, PORTS=PORTS)


def source_pins():
    packet = d.read(d.PLAN)
    return {**packet['source_sha256'], str(d.PLAN.relative_to(d.ROOT)):d.sha(d.PLAN)}


namespace['source_pins'] = source_pins
for name in ('_build', 'worker', 'owned', 'request', 'runtime_admission', 'build'):
    value = getattr(old, name); constants = tuple('grpo31-ACTING-action-journal-runtime-preparation-v2.json'
        if item == 'grpo31-ACTING-action-journal-runtime-preparation-v1.json' else item for item in value.__code__.co_consts)
    namespace[name] = FunctionType(value.__code__.replace(co_consts=constants), namespace, value.__name__, value.__defaults__, value.__closure__)
globals().update({name:value for name,value in namespace.items() if not name.startswith('__')})

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--worker',action='store_true'); parser.add_argument('--manifest',type=Path)
    args = parser.parse_args(); d.require(args.worker and args.manifest, 'Explicit actual service manifest'); worker(args.manifest.resolve())
