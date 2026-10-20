"""Verify every original screen payload and preserve both strict CPU receipts."""
from pathlib import Path
import runpy
from types import SimpleNamespace

if __name__=='__main__':
    namespace=runpy.run_path(str(Path(__file__).resolve().with_name('retain_extra5090_payload_v689.py')),run_name='__main__')
    audit=SimpleNamespace(RUN=namespace['run'],RECORD=Path(namespace['result']['records'][0]))
