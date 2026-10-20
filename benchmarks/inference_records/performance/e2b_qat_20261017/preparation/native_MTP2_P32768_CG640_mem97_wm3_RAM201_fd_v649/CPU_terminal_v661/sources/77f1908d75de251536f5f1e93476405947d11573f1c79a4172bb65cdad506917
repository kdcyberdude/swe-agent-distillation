"""Accepted forensic entrypoint; preserve the original failure-retention body."""
from pathlib import Path
import runpy

audit=runpy.run_path(str(Path(__file__).with_name('retain_RAM201_failure_v651.py')),
                    run_name='__main__')['audit']
