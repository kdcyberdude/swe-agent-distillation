"""Measured follow-up: transfer12288 frozen MLP rows with the same persistent bank transport."""
import importlib.util
from pathlib import Path
HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('bank12_parent',HERE/'small_sft_util50_peer_bank_binding.py')
base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
original_load=base.load

def selected(path,name):
    module=original_load(path,name)
    if path.name=='small_sft_util50_peer_bank.py':
        original=module.PeerMLP
        def peer(torch,dist,rank,rows):
            assert rows==8192
            return original(torch,dist,rank,12288)
        module.PeerMLP=peer
    return module
base.load=selected
binding=base.binding
