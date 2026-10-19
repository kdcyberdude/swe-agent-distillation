"""Default-off global forward pack reuse across every pipeline document.

Keep the admitted decoder class at construction AND after each frame reset.
Require an accepted baseline model pilot and separate decoder byte admission
before this successor can run. All original worker/lease/norm/loss gates stay.
"""
from types import FunctionType,SimpleNamespace

try:
    from . import large_sft_global_native_pack_layer as native_pack
    from . import large_sft_token_pipeline_diagnostics as original
    from . import large_sft_token_pipeline_loss_readout as losses
except ImportError:
    import large_sft_global_native_pack_layer as native_pack
    import large_sft_token_pipeline_diagnostics as original
    import large_sft_token_pipeline_loss_readout as losses

parent=original.parent.layers
_initialize=FunctionType(parent.Stage.__init__.__code__,{**parent.Stage.__init__.__globals__,
    'GlobalLayer':native_pack.GlobalLayer},'__init__')
_initialize.__kwdefaults__=parent.Stage.__init__.__kwdefaults__
_global=SimpleNamespace(**{**vars(parent.stage.fast.global_layer),'provider':native_pack.provider})
_fast=SimpleNamespace(**{**vars(parent.stage.fast),'global_layer':_global})
_reset=FunctionType(parent.stage.Stage.reset.__code__,{**parent.stage.Stage.reset.__globals__,'fast':_fast},'reset')


class Stage(parent.Stage):
    __init__=_initialize
    reset=_reset

    def finish(self):
        indices=[]
        for layer in self.layers:
            if layer.index%6!=5:continue
            export=layer.frame.forward_operation.__globals__['_native_probability']
            assert export.__code__.co_consts==(None,False),'Global frame reset lost native probability parts'
            indices.append(layer.index)
        report=super().finish()
        return {**report,'global_native_probability_parts_layers':indices}


def validate_plan(plan):
    checked=original.validate_plan(plan)
    assert plan['global_native_probability_parts_forward'] is True
    for key in ('native_pack_decoder_admission','baseline_pipeline_pilot_acceptance'):
        record=plan[key];assert record and record.get('sha256'),key
        assert original.base.sha(record['path'])==record['sha256']
        evidence=original.base.read(record['path'])
        if key=='native_pack_decoder_admission':
            assert evidence['admitted']
            for name,digest in evidence['source_sha256'].items():assert plan['source_sha256'][name]==digest
        else:
            assert evidence['passed'] and evidence['all18_native_masked_document_losses_within5percent']
            assert evidence['records']['job']==plan['baseline_pipeline_job']
    return checked


_layers=SimpleNamespace(**{**vars(parent),'Stage':Stage})
rank_main=FunctionType(original.rank_main.__code__,{**original.rank_main.__globals__,'layers':_layers},'rank_main')
main=FunctionType(original.main.__code__,{**original.main.__globals__,'rank_main':rank_main,
    'validate_plan':validate_plan,'__file__':__file__},'main')


def validate_results(plan,results):
    report=losses.validate_results(plan,results);checked=0
    for result in results:
        _,first,last=next(row for row in plan['token_stages'] if row[0]==result['rank'])
        expected=[index for index in range(first,last) if index%6==5]
        for row in result['rows']:
            for document in row['documents']:
                assert document['execution']['global_native_probability_parts_layers']==expected
                checked+=len(expected)
    assert checked==180
    return {**report,'native_global_forward_dispatch_scopes_checked':checked}


def readout(directory):
    audit=FunctionType(losses.readout.__code__,{**vars(losses),'validate_results':validate_results},'readout')
    return audit(directory)


if __name__=='__main__':main()
