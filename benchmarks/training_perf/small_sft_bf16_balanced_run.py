"""Opt-in BF16/F32 small SFT with exact compact masks and heterogeneous frozen MLP work."""
from pathlib import Path
import runpy


if __name__=='__main__':
    runpy.run_path(str(Path(__file__).with_name('research')/'small_sft_util50_head_run.py'),run_name='__main__')
