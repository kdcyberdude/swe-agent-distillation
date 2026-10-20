"""Accepted audit entrypoint; preserve the original strict RAM201 audit body."""
from pathlib import Path
import runpy

audit=runpy.run_path(str(Path(__file__).with_name('retain_and_audit_RAM201_v650.py')),
                    run_name='__main__')['audit']
