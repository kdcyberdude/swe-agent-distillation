"""E2B actual-native binding/assembly atop the shared admitted ONEPASS factory.

No duplicated constructor/meta logic; never load symbolic malloc-weight code as
inference. No imports, CUDA objects or model execution occur on module import.
"""
import json
from pathlib import Path
import uuid


def create_factory(config_path,spec_path,expected_spec_sha256,max_tokens,caller_stream):
    config=json.loads(Path(config_path).read_text())
    if caller_stream is None:raise ValueError('actual existing caller stream required')
    def factory(raw,identity,first_token):
        # Shared factory validates admission, source/dependency/image pins BEFORE
        # lazy Torch/Mirage imports. Its output buffers are real GPU tensors.
        from runtime_factory_v1.factory import make_runtime
        bundle=make_runtime(spec_path,expected_spec_sha256,caller_stream,raw['prompt_token_ids'],first_token)
        runtime=bundle.runtime;bridge=None
        try:
            import torch
            import mirage
            from bridge import E2BBridge,normalize_native_export,inspect_tensor,validate_bindings
            from decode_graph_v3 import graph
            from lowerer import E2BLowerer
            from onepass import OutputRuntime,OnePassStep
            normalized=normalize_native_export(raw,identity,first_token,1)
            bridge=E2BBridge(normalized,config['text_config']['layer_types'],identity['uuid'],
                             uuid.uuid4().hex,max_tokens,(1,106,50))
            token=bundle.token;position=bundle.position;logits=bundle.outputs['logits_softcap']
            captures={};capture_tensors={}
            with torch.cuda.stream(bundle.stream):
                for layer,owner,d,window in ((0,0,256,512),(4,4,512,0),(15,13,256,512)):
                    query=torch.empty((1,8*d),dtype=torch.bfloat16,device=token.device)
                    control=torch.empty((8,d),dtype=torch.bfloat16,device=token.device)
                    capture_tensors[f'layers.{layer}.q_rope']=query
                    capture_tensors[f'layers.{layer}.attention']=control
                    cache=raw['symbols'][f'cache.{owner}']
                    captures[str(layer)]=dict(owner=owner,head_dim=d,window=window,
                        query=query,control_output=control,keys=cache['k'],values=cache['v'],
                        native_contract=raw['attention_contracts'][str(layer)])
            bindings=dict(bridge.bindings)
            for name,t in capture_tensors.items():bindings[name]=inspect_tensor(name,t,True)
            for name,t in [('token',token),('position',position),('logits_softcap',logits)]:
                bindings[name]=inspect_tensor(name,t,True)
            validate_bindings(bindings)
            symbols=bridge.bind_runtime(runtime)
            for i in range(15):
                symbols[f'cache.{i}']={'k':symbols[f'cache.{i}.k'],'v':symbols[f'cache.{i}.v']}
            symbols['token']=runtime.attach_input(token,name='token')
            symbols['position']=runtime.attach_input(position,name='position')
            out=runtime.attach_input(logits,name='logits_softcap')
            capture_symbols={name:runtime.attach_input(tensor,name="capture_"+name) for name,tensor in capture_tensors.items()}
            wrapped=OutputRuntime(runtime,out,capture_symbols)
            lowered=E2BLowerer(wrapped,symbols,mirage.bfloat16,mirage.float32,
                               runtime.gemma4_kv_store_layer,runtime.gemma4_attention_layer).build(graph(config))
            if lowered['logits'].guid!=out.guid:raise ValueError('actual output buffer was not used')
            output=Path(bundle.spec['output_dir'])
            manifest={'scope':'actual original native pointers, no duplicated/reloaded weights',
                      'raw_metadata_sha256':raw['raw_metadata_sha256'],
                      'bindings':{name:{'shape':b.shape,'stride':b.stride,'dtype':b.dtype,
                        'pointer':b.pointer,'root_storage_pointer':b.storage_pointer,
                        'storage_bytes':b.storage_bytes,'writable':b.writable} for name,b in bindings.items()}}
            (output/'native_binding_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
            # Code generation/init uses original native attached pointers, and
            # therefore differs from CPU-only symbolic malloc-weight artifacts.
            runtime.compile(output_dir=str(output))
            return OnePassStep(runtime,token,position,logits,raw,bundle.stream,bridge,bundle,captures)
        except BaseException:
            try:runtime.finalize()
            finally:
                if bridge is not None:bridge.cancel()
            raise
    return factory
