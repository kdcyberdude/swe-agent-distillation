"""Read-only source/FP32 fixture review. No CUDA/Torch/compiler/model imports."""
from pathlib import Path
import hashlib,importlib.util,json,struct,sys
ROOT=Path(__file__).resolve().parents[2];QAT=ROOT/'qat'
def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m

def run():
    ext=load('review_native_extract',QAT/'native_cta_v10/extract.py');old,new,removed=ext.extract();selected=(QAT/'native_cta_v10/original_CTA_partials.cuh').read_text()
    layout=load('review_native_layout',QAT/'full_projection_tasks_v9/layout.py')
    contract=load('review_native_binding',QAT/'native_cta_v10/contract.py')
    findings={'extractor_matches_selected_header':new==selected,'selected_header_sha256':hashlib.sha256(selected.encode()).hexdigest(),'derived_header_sha256':hashlib.sha256(new.encode()).hexdigest(),'native_sha256':hashlib.sha256(old.encode()).hexdigest()}
    start=old.index('  // Start global fetch and register load pipelines.');end=old.index('      if (slice_count > 1 && !use_atomic_add) {',start)
    findings['entire_pipeline_and_local_reduction_byte_preserved']=old[start:end] in new
    findings['removed_block_contains_native_global_reduce_and_BF16_write']=('global_reduce_fp32(slice_idx == 0, last);' in removed and 'write_result(last);' in removed)
    findings['virtual_grid_replacement_complete']=('gridDim.x' not in new and 'blockIdx.x' not in new)
    fixtures=[]
    for n in (64,128):
        actual={contract.fragment_index(n,l,g,f) for l in range(n//2) for g in (0,2,4,6) for f in range(4)}
        expected=set(layout.active_indices(n));mapping=contract.native_B1_epilogue_map(n)
        fixtures.append({'tileN':n,'active_float_indices':len(actual),'capacity':layout.capacity(n),'active_indices_match':actual==expected,'epilogue_output_indices':len(mapping),'epilogue_in_active_fragments':set(mapping)<=actual})
    findings['layout_fixtures']=fixtures
    # Exact non-associative float32 fold: native curr += previous, in slice_idx order.
    f32=layout.f32;values=[2.0**24,1.,-(2.0**24)];native=values[0]
    for v in values[1:]:native=f32(v+native)
    other=f32(values[0]+f32(values[1]+values[2]))
    findings['ordered_FP32_fixture']={'native_slice_fold':native,'reassociated_fold':other,'distinguishes_reassociation':native!=other}
    rejects=[]
    for N,K,sms in ((5376,21504,128),(43008,5376,170)):
        try:contract.binding(N,K,sms);rejects.append(False)
        except NotImplementedError:rejects.append(True)
    findings['selected256_rejected']=all(rejects)
    plan=contract.binding(5376,21504,170);findings['representative128_binding']={'config':plan['config'],'tasks':len(plan['tasks']),'row_count':plan['partials']['shape'][0],'all_rows_once':sorted(r for t in plan['tasks'] for r in t['output_rows'])==list(range(plan['partials']['shape'][0]))}
    multi=contract.binding(8384,5376,170)
    findings['virtual_CTA_vs_chunk_integration_fixture']={'N':8384,'K':5376,'sms':170,'threads':multi['config']['threads'],'native_CTA_tasks':len(multi['tasks']),'per_chunk_v9_compute_nodes':sum(len(t['chunks']) for t in multi['tasks']),'max_chunks_in_one_CTA':max(len(t['chunks']) for t in multi['tasks']),'scope':'valid planner-shape fixture, not asserted to be original loaded-model projection'}
    return findings
if __name__=='__main__':print(json.dumps(run(),indent=2))
