"""Return partner rows early so its next attention block overlaps our own MLP."""
from pathlib import Path
source=Path(__file__).with_name('small_sft_util50_peer_mlp.py').read_text()
old="""        own = run(module, x)
        receive.wait()
        peer = peer.detach().requires_grad_(True)
        tail = run(module, peer)
        send, payload = self.send(tail);send.wait()
"""
new="""        receive.wait()
        peer = peer.detach().requires_grad_(True)
        tail = run(module, peer)
        send, payload = self.send(tail)
        own = run(module, x)
        send.wait()
"""
assert source.count(old)==1;source=source.replace(old,new)
old="""        own = run(module, x, incoming)
        receive.wait()
        dx = run(module, peer, gradient)
        send, payload = self.send(dx);send.wait()
"""
new="""        receive.wait()
        dx = run(module, peer, gradient)
        send, payload = self.send(dx)
        own = run(module, x, incoming)
        send.wait()
"""
assert source.count(old)==1;source=source.replace(old,new)
exec(compile(source,__file__,'exec'))
