"""Held V6 successor; only the exact guarded earned-binding declaration added."""
import hashlib
import importlib.util
from pathlib import Path

_v6_here=Path(__file__).resolve().parent
_v6_prefix='sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-backward-prefetch-'
_v6_path=_v6_here/(_v6_prefix+'prepare-v5.py')
_v6_original=_v6_path.read_text()
if hashlib.sha256(_v6_original.encode()).hexdigest()!='722349462b49b1e253fe64c5f5ec60777931b93fd50f2f9e617d2d3420f75409':
    raise ValueError('Frozen V5 held preparation provider')
_v6_spec=importlib.util.spec_from_file_location('frozen_backward_V5_prepare',_v6_path)
_v5=importlib.util.module_from_spec(_v6_spec);_v6_spec.loader.exec_module(_v5)
_v6_source=_v5.worker.seams.change(_v6_original,(
    ("OLD='sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-ready-fix-'","OLD='"+_v6_prefix+"'"),
    ("PREFIX+'worker-v5.py'","PREFIX+'worker-v6.py'"),
    ("f'prepare-{mode}-v4.json'","f'prepare-{mode}-v5.json'"),
    ('45448ec94c84e1c4bd9358da57d144bca1076ebcf15602910c6e7013967df320','7d5c584a09f3188e774656cef5f095726d9528442fd152c77fd1ab1131f1ff62'),
    ('5fe03b0d6de2818f9ac53913fe5866a09dbd7a3b496b0f5b2643eff810934bc4','f04665ed9ebea17558a29da71f1e337d4f274165b93163acd7c722d2625345ed'),
    ('_backward_prefetch_resume_20261010_v5','_backward_prefetch_resume_20261010_v6'),
    ('default_off_continuous_combined_backward_prefetch_successor_v5','default_off_continuous_combined_backward_prefetch_successor_v6'),
    ("PREFIX+'controller-v5.py'","PREFIX+'controller-v6.py'"),
    ("f'queue-manifest-{mode}-v5.json'","f'queue-manifest-{mode}-v6.json'"),
    ("('worker-v5.py','controller-v5.py','prepare-v5.py','proof-v5.py','guide-v5.md')","('worker-v6.py','controller-v6.py','prepare-v6.py','proof-v6.py','guide-v6.md')"),
    ("PREFIX+'proof-v5.json'","PREFIX+'proof-v6.json'")))
exec(compile(_v6_source,__file__+':whole_V5_prepare_names_inverse','exec'),globals())
