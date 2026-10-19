"""One original100Hz/10Hz/original100Hz model+counter screen, same full timing."""
from pathlib import Path

source = Path(__file__).with_name('small_sft62_pm_deferred_bracket.py').read_text()
edits = [
    ("script = 'small_sft62_all_rms_counters_deferred.py' if deferred else 'small_sft62_all_rms_counters.py'", "script = 'small_sft62_pm100_counters.py'"),
    ("        with (a.output/(name+'.log')).open('x') as log:", "        if not deferred: command.append('--baseline')\n        with (a.output/(name+'.log')).open('x') as log:"),
    ('Actual deferred C++/header/controller/prefix CPU proof required','Actual100ms C++/prefix/owner CPU proof required'),
    ('One original/deferred/original two-update counter/model bracket.', 'One100Hz/10Hz/100Hz two-update counter/model bracket.'),
    ('Every original hardware sample, byte/timestamp/image/prefix/cap guard retained',
     'Original online decoding;100ms sample periods and100 complete trailing samples retain ten-second guard and every original byte/timestamp/image/cap/coverage gate'),
]
for before,after in edits:
    if source.count(before) != 1: raise ValueError('Original bracket seam changed: '+before)
    source = source.replace(before,after,1)
exec(compile(source,__file__+':bracket','exec'),globals())
