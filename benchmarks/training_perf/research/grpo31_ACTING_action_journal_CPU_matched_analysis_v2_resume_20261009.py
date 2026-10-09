"""Fresh scalar analysis routes for the original control and corrected journal."""
from pathlib import Path
from types import FunctionType
import grpo31_ACTING_action_journal_CPU_matched_analysis_resume_20261009 as old

HERE,ROOT=old.HERE,old.ROOT
PREFIX='grpo31-ACTING-action-journal-CPU-matched-analysis-v2-'
PREP=HERE/(PREFIX+'ready-preparation-v1.json')
ACTUAL=HERE/(PREFIX+'admitted-plan-v1.json')
OUTPUT=HERE/(PREFIX+'result-v1.json')
require,sha,read=old.require,old.sha,old.read
original,qualified=old.original,old.qualified
scalar_comparison,assess=old.scalar_comparison,old.assess


def main():
    namespace=dict(original.__dict__,__file__=str(Path(__file__).resolve()),PREP=PREP,ACTUAL=ACTUAL,assess=assess)
    for name in ('admission','main'):
        value=original.__dict__[name]
        namespace[name]=FunctionType(value.__code__,namespace,value.__name__,value.__defaults__,value.__closure__)
    namespace['main']()


if __name__=='__main__':main()
