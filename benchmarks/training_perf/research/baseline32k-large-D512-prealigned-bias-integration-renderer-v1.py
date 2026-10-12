"""Default-off exact native leaf seam; never edit the frozen original worker."""
import hashlib
SOURCE_SHA='35598fe519463229686f9b9742042761645aa1318dc0d9fd129dad8a658e7479'
BEFORE='''        from gemma512_attention_router_v2 import install_gemma512_router
        restore_attention=install_gemma512_router(torch,result)
'''
AFTER='''        from gemma512_attention_router_v2 import capture_owned_modules, install_gemma512_router
        from transformers.models.gemma4.modeling_gemma4 import Gemma4TextAttention as _owned_attention_class
        _owned_D512_modules=capture_owned_modules(model,_owned_attention_class)
        restore_attention=install_gemma512_router(torch,result,owned_modules=_owned_D512_modules)
'''
def render(source):
    assert hashlib.sha256(source.encode()).hexdigest()==SOURCE_SHA
    assert source.count(BEFORE)==1
    candidate=source.replace(BEFORE,AFTER,1)
    assert candidate.replace(AFTER,BEFORE,1)==source
    compile(candidate,'<NEW owned large D512 leaf>','exec',dont_inherit=True)
    return candidate
if __name__=='__main__':
    print('{"default_off":true,"framework_GPU_Docker_queue_calls":0,"source_files_changed":false}')
