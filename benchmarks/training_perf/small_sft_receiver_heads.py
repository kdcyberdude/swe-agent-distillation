"""Use four independent heads per receiver VJP batch; retain the current math."""
import inspect

import small_sft_gradient_layout as parent


def build(torch, *, column_output=False, arena=None, register=False):
    if column_output is not False:
        raise ValueError('This screen retains the original row-output accumulation')
    owned = parent.build(torch,column_output=False,arena=arena,register=register)
    arch = torch.cuda.get_device_capability()[0]
    assert arch in (8,12)
    cells = dict(zip(owned.vjp.__code__.co_freevars,owned.vjp.__closure__))
    cell = cells['group_heads']
    previous = cell.cell_contents
    assert previous==(4 if arch==8 else 1)
    cell.cell_contents = 4
    assert inspect.getclosurevars(owned.vjp).nonlocals['group_heads']==4
    owned.proof.update(group_heads=4,previous_group_heads=previous,
        receiver_head_batch_only=True,query_rows=2048)
    return owned
