"""Correct outer clock provenance; keep v1 packet and signed assessment intact."""
from sft31_row_only_cached6_isolated_perf_readout_resume_20261009_v1 import *

VERSION='v2'
PREP, BOUND, AP = (HERE/(STEM+x+'-'+VERSION+'.json') for x in ('preparation','bound-preparation','admitted-plan'))
RESULT=HERE/(STEM+'result-'+VERSION+'.json')

isolation=lift(isolation, (("datetime.fromisoformat(receipt['started_utc'])",
    "datetime.fromisoformat(read(PAIR/'launch.json')['started_utc'])"),))
analyze=lift(analyze, isolation=isolation)
admission=lift(old.admission, PREP=PREP, BOUND=BOUND, AP=AP)
main=lift(main, AP=AP, RESULT=RESULT, admission=admission, analyze=analyze)


if __name__=='__main__':main()
