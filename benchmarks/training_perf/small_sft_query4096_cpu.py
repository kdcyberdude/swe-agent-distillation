"""Reuse the five-case isolated CPU factory harness for one query schedule."""
from pathlib import Path

if __name__=='__main__':
    source = Path(__file__).with_name('small_sft_receiver_heads_cpu.py').read_text()
    # Apply its final factory-test selection without changing the shared harness.
    source = source.replace('test_small_sft_receiver_heads.py','test_small_sft_query4096.py')
    source = source.replace('Five independent factory/closure/registry/native-compressed/source-preservation checks for receiver head4 with source head4 unchanged',
        'Five independent query4096/sourcehead2/receiverhead1 factory ownership/fullcoverage/score and product preservation checks')
    exec(compile(source,__file__+':CPU','exec'))
