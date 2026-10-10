"""Support V5: exact closed-source reuse with the real metadata contract."""
import ast,hashlib
from pathlib import Path
_h5=Path(__file__).resolve().parent
_p5='sft31-current-combined-route-profile-resume-20261010-'
_old5=_h5/(_p5+'diagnostic-runtime-support-v4.py')
_raw5=_old5.read_bytes()
if hashlib.sha256(_raw5).hexdigest()!='611acc17b08d51d6ddcb713266d27a4d3038399b958b5ed5f98f7837aba412d2':raise ValueError('Frozen support4 control')
_original5=_raw5.decode()
_changes5=[("_name2 + '-v4.json'", "_name2 + '-v5.json'"), ("    require(meta.source_pass.bytes==0,'No actual source/archive pass in the reuse phase')\n", '')]
_source5=_original5
for _before5,_after5 in _changes5:
    if _source5.count(_before5)!=1:raise ValueError('One exact support5 metadata/identity seam')
    _source5=_source5.replace(_before5,_after5,1)
_inverse5=_source5.replace(_changes5[0][1],_changes5[0][0],1)
# The removed stateless predicate belongs immediately before the retained archive copy.
_anchor5='    result=dict(archive)'
if _inverse5.count(_anchor5)!=1:raise ValueError('Exact removed metadata-attribute seam')
_inverse5=_inverse5.replace(_anchor5,_changes5[1][0]+_anchor5,1)
if _inverse5!=_original5:raise ValueError('Whole frozen support4 metadata/identity inverse')
_name5=__name__
try:
    __name__='private_support5_definitions_before_physical_entry'
    exec(compile(_source5,__file__+':whole_frozen_support4_metadata_identity_inverse','exec'),globals())
finally:__name__=_name5
_load5=load
_OUTER_CHANGES5=[('    meta.source_bytes = meta.source_pass.bytes',
    "    meta.source_bytes = archive['source_archive_bytes_this_invocation']\n    require(meta.source_bytes == 0, 'Verified closed-source reuse with zero archive phase bytes')"),
    ('source_registry_or_archive_rehash_bytes=meta.source_pass.bytes,','source_registry_or_archive_rehash_bytes=meta.source_bytes,')]

def load():
    reader,runtime,helpers,source_close,controller,worker=_load5()
    reader._provider_bytes+=len(_raw5)
    original=reader._composed_source
    changed=change(original,_OUTER_CHANGES5)
    inverse=changed
    for before,after in reversed(_OUTER_CHANGES5):
        require(inverse.count(after)==1,'Exact reuse-accounting inverse')
        inverse=inverse.replace(after,before,1)
    require(inverse==original and 'source_pass' not in changed,'Whole composed outer-close accounting inverse; no invented metadata counter')
    actual_close=next(node for node in ast.parse(changed).body if isinstance(node,ast.FunctionDef) and node.name=='close')
    namespace={**vars(reader)}
    exec(compile(ast.Module(body=[actual_close],type_ignores=[]),__file__+':actual_composed_metadata_reuse_accounting','exec'),namespace)
    cells=dict(zip(reader.close.__code__.co_freevars,reader.close.__closure__))
    require('original' in cells,'Actual scoped controller-callback restoration wrapper')
    cells['original'].cell_contents=namespace['close']
    reader._prior_composed_source=original
    reader._composed_source=changed
    require(vars(runtime.Metadata()).keys()=={'values','pins','bytes'},'Real actual metadata constructor contract')
    return reader,runtime,helpers,source_close,controller,worker

if __name__=='__main__':main()
