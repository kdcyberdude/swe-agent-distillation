"""Concrete native partial/event plan; actual compute/epilogue remain external."""
import importlib.util,sys
from pathlib import Path
BASE=Path(__file__).parent.parent/'full_projection_v8/native_plan.py'
spec=importlib.util.spec_from_file_location('bound_native_qat_plan_v8',BASE);native=importlib.util.module_from_spec(spec);sys.modules[spec.name]=native;spec.loader.exec_module(native)
def build(N,K,sms):
    source=native.plan(N,K,sms);nodes=[];buffers=[]
    for reduction in source['reductions']:
        col=reduction['output_tile'];members=sorted([c for c in source['chunks'] if c['output_tile']==col],key=lambda c:c['slice_idx'])
        width=source['config']['thread_N'];capacity=16*width;name=f'partial_fragments_tile{col}'
        buffers.append(dict(name=name,dtype='FP32',shape=[len(members),capacity],layout='nativeC_tmp Mblock8 groups0/2/4/6 only',alignment=16))
        dependencies=[]
        for row,chunk in enumerate(members):
            task=f'native_CTA{chunk["native_CTA"]}_tile{col}_slice{row}'
            nodes.append(dict(name=task,kind='missing_original_native_CTA_compute',depends=[],native_config=source['config'],chunk=chunk,output_buffer=name,output_row=row,output_float_offset=row*capacity,
                output_contract='Originalpost-CTA-reduction FP32 fragments, noBF16partial or nativeglobal-lock wait'))
            dependencies.append(task)
        reduce=f'ordered_reduce_tile{col}'
        nodes.append(dict(name=reduce,kind='implemented_ordered_FP32_fragment_reduction',depends=dependencies,inputs=[name],output=f'reduced_native_fragments_tile{col}',tile_N=width,slices=len(members)))
        nodes.append(dict(name=f'native_epilogue_tile{col}',kind='missing_original_native_BF16_epilogue',depends=[reduce],inputs=[f'reduced_native_fragments_tile{col}'],output_N_begin=col*width,output_N_end=(col+1)*width,output_dtype='OriginalBF16'))
    return dict(namespace='gemma31b.original-qat-marlin-fragments/v1',M=1,N=N,K=K,sms=sms,native_config=source['config'],buffers=buffers,nodes=nodes,scope='Executable CPU eventplan, missingnativecompute/epilogue explicitly unlowerable')
def emit(plan,backend):
    # Fail before any backend mutation; never replace missing native compute.
    if not callable(getattr(backend,'original_native_CTA_compute',None)) or not callable(getattr(backend,'original_native_BF16_epilogue',None)):
        raise NotImplementedError('Exact original native CTA compute and BF16 epilogue are required before eventDAG lowering')
    if not callable(getattr(backend,'ordered_FP32_fragments',None)):raise NotImplementedError('Ordered native-fragment reducer required')
    return backend.lower_native_fragment_plan(plan)
