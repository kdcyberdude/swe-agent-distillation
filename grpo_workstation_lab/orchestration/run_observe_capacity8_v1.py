import os
from pathlib import Path

os.execv('/usr/bin/python3', ['/usr/bin/python3', str(Path(__file__).with_name('observe_capacity8_v1.py'))])
