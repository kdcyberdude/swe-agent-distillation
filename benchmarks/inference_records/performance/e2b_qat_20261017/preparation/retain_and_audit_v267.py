"""Close V261 independently, then inventory its same-capture named kernels."""
from pathlib import Path
import runpy

if __name__ == '__main__':
    here = Path(__file__).resolve().parent
    closed = runpy.run_path(str(here/'retain_and_audit_v262.py'), run_name='__main__')
    runpy.run_path(str(here/'retain_and_audit_v266.py'), run_name='__main__')
    audit = closed['audit']
