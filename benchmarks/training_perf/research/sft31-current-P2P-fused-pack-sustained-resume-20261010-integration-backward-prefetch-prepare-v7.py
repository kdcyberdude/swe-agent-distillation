"""Held integration V7 metadata successor; no GPU or root admission outputs."""
import hashlib
import importlib.util
from pathlib import Path

_v7_here = Path(__file__).resolve().parent
_v7_prefix = 'sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-backward-prefetch-'
_v7_path = _v7_here / (_v7_prefix + 'prepare-v6.py')
if hashlib.sha256(_v7_path.read_bytes()).hexdigest() != '355e4685d19dabcc1649aec7ea6e2d2cc99157c7221ba207779ca9f2130962bd':
    raise ValueError('Frozen V6 held preparation source')
_v7_spec = importlib.util.spec_from_file_location('private_backward_V6_prepare_definitions', _v7_path)
_v6_prepare = importlib.util.module_from_spec(_v7_spec)
_v7_spec.loader.exec_module(_v6_prepare)
_v7_source = _v6_prepare.worker.seams.change(_v6_prepare._v6_source, (
    ("PREFIX+'worker-v6.py'", "PREFIX+'worker-v7.py'"),
    ("f'prepare-{mode}-v5.json'", "f'prepare-{mode}-v6.json'"),
    ('7d5c584a09f3188e774656cef5f095726d9528442fd152c77fd1ab1131f1ff62', '8bc1bf172fbe68303d345c316f3fc1e9ebc309254b40c7c50b2871496fa2357b'),
    ('f04665ed9ebea17558a29da71f1e337d4f274165b93163acd7c722d2625345ed', 'a805b64f1349ee5bc13db74e3be19d35e4de6088636ed80b08bf113a450c4de4'),
    ('_backward_prefetch_resume_20261010_v6', '_backward_prefetch_resume_20261010_v7'),
    ('default_off_continuous_combined_backward_prefetch_successor_v6', 'default_off_continuous_combined_backward_prefetch_successor_v7'),
    ("PREFIX+'controller-v6.py'", "PREFIX+'controller-v7.py'"),
    ("f'queue-manifest-{mode}-v6.json'", "f'queue-manifest-{mode}-v7.json'"),
    ("('worker-v6.py','controller-v6.py','prepare-v6.py','proof-v6.py','guide-v6.md')",
     "('worker-v7.py','controller-v7.py','prepare-v7.py','integration-launchproof-v7.py','guide-v7.md')"),
    ("PREFIX+'proof-v6.json'", "PREFIX+'integration-launchproof-v7.json'"),
    ('for mode,target in worker.PREPS.items():', "for mode,target in [('integration', worker.PREPS['integration'])]:")))
exec(compile(_v7_source, __file__ + ':whole_V6_held_prepare_names_inverse', 'exec'), globals())
