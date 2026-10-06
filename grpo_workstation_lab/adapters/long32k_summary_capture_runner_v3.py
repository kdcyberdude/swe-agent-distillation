"""Episode3 exact API-source projection; every original neutral/raw capture retained."""
import sys
from pathlib import Path
from types import FunctionType
sys.path.insert(0,str(Path(__file__).resolve().parent))
import long32k_summary_capture_runner_v2 as previous
import summary_fidelity_API_projection_v1 as projection
BASE_URL=previous.BASE_URL
RUN=Path(__file__).resolve().parents[1]/'experiments/LONG32KSUMMARYEPISODE3/base/attempt_02_seed_2026100302'
_scope={**previous.__dict__,'RUN':RUN}
bind=FunctionType(previous.bind.__code__,_scope)
_original_install=previous.previous.frozen.capture3.install_competition_context


def install_competition_context():
    competition=_original_install()
    import resum_context
    original=competition._summarize_incremental
    class APIProjectedCompetition32k(competition):
        def _summarize_incremental(self,full,entries,*,source_begin,source_end):
            return projection.projected_incremental(original,self,full,entries,
                source_begin=source_begin,source_end=source_end)
    resum_context.ContextManager=APIProjectedCompetition32k
    return APIProjectedCompetition32k


def main():
    bind(sys.argv)
    previous.previous.frozen.capture3.install_competition_context=install_competition_context
    previous.previous.frozen.main()


if __name__=='__main__':main()
