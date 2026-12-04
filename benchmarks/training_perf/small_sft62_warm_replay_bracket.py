"""Original complete seven-update comparison with explicit warmup-only support evidence."""
from pathlib import Path

import small_sft62_static_replay_bracket as parent
from small_sft62_sustained_worker import replace_exact

text = replace_exact(Path(parent.__file__).read_text(), [
    ('small_sft62_static_replay_model.py','small_sft62_warm_replay_model.py'),
    ("if not proof['passed'] or proof['layers'] != list(range(15,35)):",
     "if not proof['passed'] or proof['layers'] != list(range(15,35)) or proof['warmup_guarded_calls']!=60 or proof['warmup_layers']!=list(range(15,35)) or proof['calls']!=480:"),
    ('All actual outside-support gradient checks required','All complete warmup support checks and original480replay calls required'),
    ('Every outside-support incoming gradient coordinate checked exactly for zero;',
     'Every outside-support incoming gradient coordinate checked exactly for zero during the complete warmup; later support follows the pinned shared-KV/positionwise invariant;')])
exec(compile(text,__file__+':bracket','exec'),globals())
