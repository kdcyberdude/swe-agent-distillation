"""Finish the retained CPU-only preparation using its verified frozen checkpoint."""
import ast
import hashlib
import json
from pathlib import Path
import runpy

HERE=Path(__file__).resolve().parent
PREP=HERE/'native_MTP2_balanced144_112_fd_v622'


def sha(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


if __name__=='__main__':
    original=HERE/'prepare_native_MTP2_balanced_v622.py'
    assert not (PREP/'job.json').exists() and not (PREP/'run_spec.json').exists()
    prior_source=PREP/'first_CPU_binding_failure_source.py'
    if prior_source.exists():assert sha(prior_source)==sha(original)
    else:prior_source.write_bytes(original.read_bytes())
    failure=dict(source_sha256=sha(original),
            error='Offline native binding assertion used the pre-runtime flag index.',
            cause='server_objects prepends pipeline/model/DP flags to extra_args.',
            stage='Before spec/job creation or GPU submission.',
            remedy='Keep the original failed source and frozen prepared bytes. '
                'Reverify the checkpoint, locate max-num-seqs by name in the real frozen binding, '
                'and preserve the exact before/after configuration inverse.')
    prior_failure=PREP/'first_CPU_binding_failure.json'
    if prior_failure.exists():assert json.loads(prior_failure.read_text())==failure
    else:
        with prior_failure.open('x') as stream:stream.write(json.dumps(failure,indent=2)+'\n')
    source=original.read_text()
    begin=source.index('    PREP.mkdir();RUNTIME.mkdir();prepared=')
    end=source.index('    validate_inputs(spec,draft_tokens=2);validate_joint(spec)',begin)
    checkpoint='''    prepared=RUNTIME/'prepared'
    assert PREP.is_dir() and prepared.is_dir()
    original=read(PRIOR/'prepared_sources/run-config.json')
    config=read(prepared/'run-config.json');flags=config['vllm_extra_args']
    position=flags.index('--max-num-seqs')+1
    assert flags[position]=='144' and original['vllm_extra_args'][position]=='128'
    initial=BASE/'preparation/host_supply_restored_v476/compaction_state_initial.json'
    state=RUNTIME/'compaction_state'
    assert sha(initial)==sha(state/'state.json')=='6a31192a3e606dafe7b3808143f81dda788091b1f159ec414392771f997b61ed'
    assert config['port']==22440 and config['compaction_state_dir']==str(state)
    inverse=deepcopy(config);inverse['vllm_extra_args'][position]='128'
    inverse.update({key:original[key] for key in ('port','compaction_state_dir')})
    assert inverse==original
    hashes={name:sha(prepared/name) for name in old_spec['prepared_sources_sha256']}
    assert {name for name in hashes if hashes[name]!=old_spec['prepared_sources_sha256'][name]}=={'run-config.json'}
    spec=deepcopy(old_spec)
    spec.update(prepared=str(prepared),prepared_sources_sha256=hashes,batch_size_per_gpu=144,
        batch_sizes_per_gpu=BATCHES,records=str(BASE/'runs_native_MTP2_balanced144_112_fd_v622'))
'''
    library=dict(sha=sha)
    tree=ast.parse((HERE/'native_MTP2_P32768_CG640_mem97_wm3_fd_v502_cache/initial_prepare.py').read_text())
    function=next(node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name=='derive')
    exec(compile(ast.Module(body=[function],type_ignores=[]),'<pure-position-aware-source-derivation>','exec'),library)
    target=HERE/'prepare_native_MTP2_balanced_checkpoint_v623.py'
    proof=library['derive'](original,target,[(source[begin:end],checkpoint),
        ("    assert bound['extra_args'][position]=='144'\n    bound['extra_args'][position]='128'",
         "    native_position=bound['extra_args'].index('--max-num-seqs')+1\n"
         "    assert bound['extra_args'][native_position]=='144'\n"
         "    bound['extra_args'][native_position]='128'"),
        ('    sources=[Path(__file__),',
         "    sources=[Path(__file__),BASE/'preparation/prepare_native_MTP2_balanced_v622.py',"
         "BASE/'preparation/finalize_native_MTP2_balanced_v623.py',")])
    with (PREP/'checkpoint_derivation_v623.json').open('x') as stream:
        stream.write(json.dumps(dict(passed=True,derivation=proof,
            scope='Readonly, hash-verified existing checkpoint instead of recreating setup; '
                  'correct only the offline flag assertion. Frozen config/model/worker bytes remain intact.'),indent=2)+'\n')
    runpy.run_path(str(target),run_name='__main__')
