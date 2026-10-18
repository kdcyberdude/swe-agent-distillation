"""Original actual32K seven-event/wall bracket for a pinned BF16/F32 FA2 primal."""
import inspect
import small_sft_forward_resources_probe as parent
from small_sft_query_resident_fit_probe import rewrite as original


def rewrite(source):
    source=original(source)
    edits=[
        ('import small_sft_query_resident_fit as candidate','import small_sft_flashinfer_forward as candidate'),
        ("    args = parser.parse_args()", "    parser.add_argument('--library',type=Path,required=True)\n    args = parser.parse_args()"),
        ("    native = candidate.native()", "    candidate.initialize(args.library)\n    native = candidate.native()"),
        ('native_max_absolute_error=float(error.abs().max()),',
         'native_max_absolute_error=float(error.abs().max()),\n                       native_max_error_over_reference_peak=float(error.abs().max()/reference.float().abs().max()),\n                       native_LSE_max_absolute_error=float((lse-reference_lse).abs().max()),'),
    ]
    for before,after in edits:
        if source.count(before)!=1:raise ValueError('Exact original seven-sample primal bracket required')
        source=source.replace(before,after,1)
    return source


if __name__=='__main__':
    scope={**vars(parent),'__doc__':__doc__}
    exec(compile(rewrite(inspect.getsource(parent.main)),__file__+':probe','exec'),scope)
    scope['main']()
