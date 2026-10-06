"""Fresh episode3 and rigorously validated raw-to-API projection segment bridge."""
import sys
from pathlib import Path
from types import FunctionType
sys.path[:0]=[str(Path(__file__).resolve().parent),str(Path(__file__).resolve().parents[1]/'orchestration')]
import long32k_summary_episode_entry_v2 as previous
import summary_fidelity_API_projection_v1 as projection
ID='LONG32KSUMMARYEPISODE3';UNIT='grpo-lab-long32ksummaryepisode3.service'
_scope={**previous._scope,'ID':ID,'UNIT':UNIT}
_scope['_validate']=previous._validate


def compaction_evidence(run_dir):
    raw=previous.previous.load(run_dir/'trajectory.json')
    visible,proof=projection.validate_projection_receipts(run_dir,raw)
    def projected_load(path):
        if Path(path).resolve()==(run_dir/'trajectory.json').resolve():return {**raw,'messages':visible}
        return previous.previous.load(path)
    function=FunctionType(previous.previous.compaction_evidence.__code__,
        {**previous.previous.__dict__,'load':projected_load})
    result=function(run_dir);result['raw_to_acting_API_projection_proof']=proof
    result['source_coverage_scope']='exact full acting-API-projected source messages, with raw trajectory preserved and indexed mapping verified'
    return result


_scope['compaction_evidence']=compaction_evidence
previous.previous.require(previous.main.__code__.co_consts.count('base/attempt_01_seed_2026100302')==1,
    'Frozen episode2 attempt shape changed')
main=FunctionType(previous.main.__code__.replace(co_consts=tuple(
    'base/attempt_02_seed_2026100302' if value=='base/attempt_01_seed_2026100302' else value
    for value in previous.main.__code__.co_consts)),_scope)
_validate=previous._validate;native_join=previous.native_join
R=previous.previous.R;G=previous.previous.G;actor=previous.previous.actor
require=previous.previous.require;load=previous.previous.load


if __name__=='__main__':main()
