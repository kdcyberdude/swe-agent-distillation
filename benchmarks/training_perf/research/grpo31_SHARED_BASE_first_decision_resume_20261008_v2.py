"""Held original shared-BASE diagnostic with the earned system-Python cleanup API."""
import os
from pathlib import Path
import signal
import sys

import grpo31_SHARED_BASE_first_decision_resume_20261008 as original

HERE = Path(__file__).resolve().parent
PREFIX = 'grpo31-shared-BASE-first-decision-resume-20261008'


def interpreter_gate(executable, version, os_module, signal_module):
    if not (executable == '/usr/bin/python3' and version == '3.12.3'
            and callable(getattr(os_module,'pidfd_open',None))
            and callable(getattr(signal_module,'pidfd_send_signal',None))):
        raise ValueError('Exact earned system Python cleanup features required before any launch/request')


def prepared():
    # Only private module globals are routed; original source and cleanup body stay intact.
    original.__file__ = str(Path(__file__).resolve())
    original.PREPARATION = HERE/(PREFIX+'-preparation-v2.json')
    original.ACTUAL = HERE/(PREFIX+'-admitted-plan-v2.json')
    original.TEMPLATE = HERE/(PREFIX+'-held-service-template-v2.json')
    original.scope, original.controller_source_seams = original.prepared()
    return original


if __name__ == '__main__':
    if '--run' in sys.argv:
        interpreter_gate(sys.executable,sys.version.split()[0],os,signal)
    prepared().main()
