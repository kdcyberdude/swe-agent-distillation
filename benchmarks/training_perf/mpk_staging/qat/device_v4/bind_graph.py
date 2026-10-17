"""Bind two tiny original-weight tasks to an actual uncompiled MPK runtime."""


def bind(runtime,activation,tiles,outputs):
    if runtime.mode!='onepass' or runtime._is_compiled or runtime.target_cc not in (89,120):
        raise ValueError('Require fresh actual SM89/SM120 ONEPASS runtime')
    if len(tiles)!=2 or len(outputs)!=2:
        raise ValueError('Representative graph requires both original tiny tiles')
    x=runtime.attach_input(activation,name='original_qat_activation')
    bound=[]
    for i,((packed,scales),output) in enumerate(zip(tiles,outputs,strict=True)):
        w=runtime.attach_input(packed,name=f'original_qat_tile{i}_packed')
        s=runtime.attach_input(scales,name=f'original_qat_tile{i}_scales')
        y=runtime.attach_input(output,name=f'original_qat_tile{i}_output')
        runtime.gemma31b_original_qat_tile_layer(x,w,s,y);bound.append(y)
    return bound
