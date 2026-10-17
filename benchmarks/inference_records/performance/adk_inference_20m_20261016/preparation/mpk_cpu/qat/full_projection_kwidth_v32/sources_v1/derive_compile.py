"""Execute only pinned compile-command AST; no Torch import or CUDA probing."""
import ast,hashlib,os,subprocess,sysconfig
from pathlib import Path
from types import SimpleNamespace
STAGE=Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016/mpk_staging_v9/source')
SOURCE=STAGE/'python/mirage/mpk/persistent_kernel.py'
EXPECTED='58c089e0c301fc6fef1871bf855dc058fb412bf87210d4169dcc9881920039e1'
COMMON_KEYS=('step','tokens','input_tokens','output_tokens','num_new_tokens','prompt_lengths','qo_indptr_buffer','paged_kv_indptr_buffer_0','paged_kv_indices_buffer_0','paged_kv_last_page_len_buffer_0','paged_kv_indices_snapshot_0')
def compiler_function(torch_origin,process_module=subprocess):
    raw=SOURCE.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=EXPECTED:raise ValueError('Exact patched K-width stage compile function source changed')
    tree=ast.parse(raw);names={'_detect_cxx_standard','_spec_decode_enabled','get_compile_command'}
    nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
    if len(nodes)!=3:raise ValueError('Exact native compiler AST helpers required')
    ns={'os':os,'subprocess':process_module,'torch':SimpleNamespace(__file__=torch_origin)}
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(SOURCE),'exec'),ns)
    return ns['get_compile_command']
def config(target=120):
    return dict(workers=4,local=4,remote=0,cutlass=False,target=target,mode='onepass',max_num_batched_requests=1,max_num_batched_tokens=1,max_tokens_per_request=1,max_num_pages=1024,max_seq_length=32768,kv_groups=1,qat_tile=False,qat_projection=True,ordered_reducer=True,fp8=False,gdn=False)
def derive(generated,binary,torch_origin,settings=None,process_module=subprocess,python_include=None):
    setting=config() if settings is None else settings
    if setting.get('target') not in (89,120) or setting!=config(setting.get('target')):raise ValueError('Compilation must match exact originalQATprojection runtime4/4/0+B1/32768/FalseCUTLASS contract')
    mpk=SimpleNamespace(mode=setting['mode'],max_num_batched_requests=1,max_num_batched_tokens=1,max_tokens_per_request=1,max_num_pages=1024,max_seq_length=32768,kv_groups=[None],meta_tensors=dict.fromkeys(COMMON_KEYS),spec_decode_config=None,_gemma31b_original_qat_tile=False,_qwen_original_fp8_n64=False,_qwen_original_gdn_mtp5=False,_gemma31b_native_ordered_fp32=True,_gemma31b_native_projection=True)
    command=compiler_function(torch_origin,process_module) (mpk,setting['target'],'/usr/local/cuda/bin/nvcc',str(generated),python_include or sysconfig.get_path('include'),str(STAGE),str(STAGE/'include'),str(STAGE/'deps'),'','','','',str(binary),True,False,num_workers=4,num_local_schedulers=4,num_remote_schedulers=0,use_cutlass_kernel=False,test_mode=False)
    required=['-DMAX_WORKER_PER_SCHEDULER=2','-DMIRAGE_USE_CUTLASS_KERNEL=0','-DMPK_GEMMA31B_NATIVE_ORDERED_FP32','-DMPK_GEMMA31B_NATIVE_PROJECTION','--expt-relaxed-constexpr','-DMODE_ONEPASS','-DMPK_ENABLE_PROFILING','-DMPK_MAX_SEQ_LENGTH=32768']
    if any(x not in command for x in required) or any(x in command for x in ('-use_fast_math','--use_fast_math','-arch=native','-DMPK_GEMMA31B_ORIGINAL_QAT_TILE','-DMPK_QWEN_ORIGINAL_FP8_N64','-DMPK_QWEN_ORIGINAL_GDN_MTP5')):raise ValueError('Actual staged compiler flags violate QAT contract')
    return command

# Coordinator sets STAGE/SOURCE to a NEW isolated patched/rebuilt snapshot,
# preserving EXPECTED source pin. No original sealed stage is modified.
