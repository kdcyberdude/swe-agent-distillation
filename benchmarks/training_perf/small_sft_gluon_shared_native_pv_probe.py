"""Retained32K bracket for the compiler-admitted shared-Q/native-PV layout."""
import inspect
import small_sft_forward_resources_probe as parent
from small_sft_query_resident_fit_probe import rewrite


if __name__ == '__main__':
    source = rewrite(inspect.getsource(parent.main))
    edits = [
        ('import small_sft_query_resident_fit as candidate',
         'import small_sft_gluon_shared_native_pv as implementation\n'
         '    import small_sft_gluon_shared_query as interface\n'
         '    from types import SimpleNamespace\n'
         '    candidate = SimpleNamespace(CONFIGS=interface.CONFIGS, native=interface.native,\n'
         '        source=implementation.source,\n'
         '        forward=lambda torch,q,k,v,case: implementation.forward(torch,q,k,v))'),
        ('native_max_absolute_error=float(error.abs().max()),',
         'native_max_absolute_error=float(error.abs().max()),\n'
         '                       native_max_error_over_reference_peak=float(error.abs().max()/reference.float().abs().max()),'),
    ]
    for before, after in edits:
        if source.count(before)!=1:
            raise ValueError('Exact original seven-sample primal bracket required')
        source = source.replace(before, after, 1)
    scope = {**vars(parent), '__doc__':__doc__}
    exec(compile(source, __file__+':probe', 'exec'), scope)
    scope['main']()
