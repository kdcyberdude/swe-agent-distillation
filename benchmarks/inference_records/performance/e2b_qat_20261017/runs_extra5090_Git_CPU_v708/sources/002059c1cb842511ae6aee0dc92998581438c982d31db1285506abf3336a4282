"""Checkpoint all byte-verified inference evidence, preserving a unique commit marker."""
import json
from pathlib import Path
import runpy
from types import SimpleNamespace

if __name__=='__main__':
    here=Path(__file__).resolve().parent
    namespace=runpy.run_path(str(here/'commit_extra5090_v708.py'),run_name='__main__')
    closed=json.loads((here/'native_MTP2_extra5090_144_128_fd_v668/closed_audit_v668.json').read_text())
    audit=SimpleNamespace(RUN=Path(closed['run']),RECORD=namespace['records'][0])
