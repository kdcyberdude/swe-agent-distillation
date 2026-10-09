"""Fresh retry routes; original native/CURRENT and executed-fsync reader."""
from pathlib import Path
from types import FunctionType
import grpo31_ACTING_action_journal_CPU_readout_resume_20261009 as old

HERE, ROOT = old.HERE, old.ROOT
PREFIX='grpo31-ACTING-action-journal-retry-'
MODES=('journal',)
require, sha, read = old.require, old.sha, old.read
assess=old.assess


def route(mode):
    require(mode in MODES,'One fresh journal retry')
    return (HERE/(PREFIX+'CPU-'+mode+'-ready-preparation-v1.json'),
        HERE/(PREFIX+'CPU-'+mode+'-admitted-plan-v1.json'),HERE/(PREFIX+'CPU-'+mode+'-result-v1.json'))


def main():
    namespace=dict(old.base.__dict__,__file__=str(Path(__file__).resolve()),MODES=MODES,route=route,assess=assess)
    value=old.base.main
    FunctionType(value.__code__,namespace,value.__name__,value.__defaults__,value.__closure__)()


if __name__=='__main__':main()
