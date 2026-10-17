"""Audit original Graph consumers and explicitly avoid the rejected layout ABI."""
import argparse,hashlib,json
from pathlib import Path
from make_patch import BASE
UPSTREAM=Path('/alex/gemma_swe_artifacts/mirage_inference_20261015/mirage')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def audit():
    entries=[];deps=list((UPSTREAM/'build/CMakeFiles/mirage_runtime.dir').rglob('*.o.d'))
    for p in sorted(deps):
        raw=p.read_text()
        if '/include/mirage/kernel/graph.h' not in raw:continue
        tokens=raw.replace('\\\n',' ').split();sources=[v for v in tokens if v.endswith(('.cc','.cpp','.cu'))]
        entries.append(dict(dependency_file=str(p),dependency_sha256=sha(p),target=tokens[0].rstrip(':'),source_translation_units=sources))
    core=UPSTREAM/'python/mirage/_cython/core.cpp';lines=core.read_text().splitlines();alloc=[dict(line=i+1,source=t.strip()) for i,t in enumerate(lines) if 'new mirage::kernel::Graph(' in t]
    old=UPSTREAM/'include/mirage/kernel/graph.h';staged=BASE/'include/mirage/kernel/graph.h'
    return dict(CPU_only=True,final_patch_class_layout_change=False,final_patch_modified_headers=[],final_CPP_rebuilds=['src/kernel/graph.cc','src/kernel/runtime.cc','src/kernel/task_register.cc'],relink_required=['libmirage_runtime.a','mirage core extension'],header_sha256=dict(upstream=sha(old),stage8=sha(staged)),unchanged_Graph_header_equals_upstream=old.read_bytes()==staged.read_bytes(),dependency_files_scanned=len(deps),Graph_header_consumer_count=len(entries),Graph_header_consumers=entries,Cython_core=dict(generated_source=str(core),generated_source_sha256=sha(core),Graph_allocations=alloc,object=str(UPSTREAM/'build/temp.linux-x86_64-cpython-312/python/mirage/_cython/core.o'),object_dependency_file_available=False),rejected_layout_draft_requirements='ChangingGraphsizeof would invalidate ALLlistedGraphheader consumers plus Cythoncore.o allocation, requiring full affectedTU recompilation/extensionABI rebuild. No unchangedcore.o reuse for thatdraft.',selected_no_layout_scope='Existing per-Graph task_config tuple storage/type/layout unchanged; only type133 fourthint word gets hosttag then decoded before FullTaskDesc. No globalpointer metadata map; no newGraphmember. Upstreamcore.o reuse remains conditional on unchangedheaderABI, verified below.')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();x=audit();a.output.write_text(json.dumps(x,indent=2)+'\n');print(json.dumps({k:x[k] for k in ('dependency_files_scanned','Graph_header_consumer_count','unchanged_Graph_header_equals_upstream')}))
