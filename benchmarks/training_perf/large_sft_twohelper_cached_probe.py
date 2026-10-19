"""Run the helper gate with the current model's existing immutable setup cache."""
import json
from pathlib import Path
from types import FunctionType

try:
    from . import large_sft_twohelper_doc_probe as parent
    from . import large_sft_global_setup_cache as setup
except ImportError:
    import large_sft_twohelper_doc_probe as parent
    import large_sft_global_setup_cache as setup


def rank_main(rank,plan,output,init_method):
    with setup.binding() as proof:parent.rank_main(rank,plan,output,init_method)
    path=output/f'rank{rank}.json';result=json.loads(path.read_text())
    result['existing_model_setup_cache']=proof
    path.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


_main=FunctionType(parent._main.__code__,{**parent._main.__globals__,'rank_main':rank_main},'main')


def main():
    _main()
    import sys
    output=Path(sys.argv[sys.argv.index('--output')+1]);path=output/'result.json';report=json.loads(path.read_text())
    assert report['rank_reports'][4]['whole_KV_tensor_word_checks']==8
    assert all(row['existing_model_setup_cache']['closed'] for row in report['rank_reports'])
    report.update(schema='large_sft_twohelper_current_setup_cache_probe_v1',scope=__doc__,helper_arithmetic_proof_reused=True,
        fresh_arithmetic_word_checks=0,whole_KV_tensor_word_checks=8,existing_model_setup_cache_preserved=True)
    path.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':main()
