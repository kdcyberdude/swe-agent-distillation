"""Early-installed observer copies are graph operations, not tracing snapshots.

Requires installation after native load_model and BEFORE compilation/warmup.
No Torch import/device operations at module import. Caller allocates real fixed
buffers and validates original model shapes before using this helper.
"""
def capture_last_row(value,buffer,row_count):
    # Slice has fixed output shape even when compiled batch size is symbolic.
    # Both mutations must be retained by Dynamo/Inductor/CUDA graph execution.
    buffer.copy_(value[-1:])
    row_count.fill_(value.shape[0])


def install_mlp_copies(mlp,records,handles):
    """records contain preallocated x/native/row_count per linear and GELU row."""
    linear,gelu=records['linear'],records['gelu']
    def linear_pre(module,args):
        capture_last_row(args[0],linear['x'],linear['row_count'])
    def gate_post(module,args,out):
        value=out[0] if isinstance(out,tuple) else out
        capture_last_row(value,linear['native'],linear['out_row_count'])
        capture_last_row(value,gelu['x'],gelu['row_count'])
    def down_pre(module,args):
        capture_last_row(args[0],gelu['native'],gelu['out_row_count'])
    handles.extend([mlp.gate_up_proj.register_forward_pre_hook(linear_pre),
                    mlp.gate_up_proj.register_forward_hook(gate_post),
                    mlp.down_proj.register_forward_pre_hook(down_pre)])
