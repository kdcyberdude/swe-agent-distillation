"""Bind the exact native rank writer schema; retain all other PM reader gates."""
import inspect
from pathlib import Path
import e2b_sft_AV_current_bandwidth_resume_20261008_readout_v2 as route

HERE = Path(__file__).resolve().parent
ORIGINAL_READER_SHA = '819d489195dfa0e18c793d904e528a802d298fea82983caa7828c53926066888'
WRITER = r'        (args.output / f"rank{rank}.json").write_text(json.dumps({"rank": rank, "rows": rows}, indent=2) + "\n")'
BEFORE = "        require(read(job / f'worker/rank{rank}.json') == result['per_rank'][rank], 'Actual full raw rank/result differs')"
AFTER = "        original_rank_writer(read(job / f'worker/rank{rank}.json'), result['per_rank'][rank], rank, sft)"


def original_rank_writer(raw, merged, rank, source):
    require = route.prior.require
    require(source.splitlines().count(WRITER) == 1, 'Exact archived original SFT rank writer source seam differs')
    require(set(raw) == {'rank', 'rows'} and raw['rank'] == merged['rank'] == rank
            and raw['rows'] == merged['rows'], 'Original raw rank schema/rank/ENTIRE rows differ')


def source_delta(original):
    require = route.prior.require
    require(original.count(BEFORE) == 1 and AFTER not in original, 'Unique original full-rank equality seam')
    changed = original.replace(BEFORE, AFTER, 1)
    require(changed.replace(AFTER, BEFORE, 1) == original, 'Only exact native rank writer schema check may change')
    return changed


def prepared():
    route.prepared()
    prior = route.prior
    prior.require(prior.sha(prior.__file__) == ORIGINAL_READER_SHA, 'Frozen original all-six PM reader source changed')
    prior.CPU_PREP = HERE / 'e2b_sft_AV_current_bandwidth_resume_20261008-readout-preparation-v3.json'
    prior.CPU_ADMITTED = HERE / 'e2b_sft_AV_current_bandwidth_resume_20261008-readout-admitted-plan-v4.json'
    source = inspect.getsource(prior.analyze)
    changed = source_delta(source)
    namespace = {**vars(prior), 'original_rank_writer': original_rank_writer}
    exec(compile(changed, str(Path(__file__).resolve()) + ':native_rank_schema_only', 'exec'), namespace)
    prior.analyze = namespace['analyze']
    return prior


if __name__ == '__main__':
    prepared().main()
