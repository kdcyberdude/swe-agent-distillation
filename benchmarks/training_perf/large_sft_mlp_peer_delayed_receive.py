"""Avoid a pending output receive during persistent Marlin forward kernels."""
import inspect

try:
    from . import large_sft_mlp_peer as parent
except ImportError:
    import large_sft_mlp_peer as parent

ROWS,TILE = parent.ROWS,parent.TILE
REPORTS,FAILED_STATES = parent.REPORTS,parent.FAILED_STATES
interval,binding = parent.interval,parent.binding


def build(torch):
    source = inspect.getsource(parent.build)
    seams = [
        ('            self.post(remote_x,True,frame)\n'
         '            received = self.post(remote_y,False,frame)\n',
         '            self.post(remote_x,True,frame).wait()\n'),
        ('                local_y = tuple(original(part) for part in local_x)\n'
         '            received.wait()\n',
         '                local_y = tuple(original(part) for part in local_x)\n'
         '            received = self.post(remote_y,False,frame)\n'
         '            received.wait()\n'),
        ('            own_y = original(x)\n            received.wait()\n',
         '            received.wait()\n            own_y = original(x)\n')]
    original = source
    for before,after in seams:
        assert source.count(before) == 1
        source = source.replace(before,after)
    inverse = source
    for before,after in reversed(seams):
        assert inverse.count(after) == 1
        inverse = inverse.replace(after,before)
    assert inverse == original, 'Only forward transport placement changes'
    namespace = dict(vars(parent))
    exec(compile(source,__file__+':forward_placement_inverse','exec'),namespace)
    return namespace['build'](torch)
