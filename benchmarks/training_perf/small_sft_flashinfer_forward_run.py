"""Exclusive six-board lease; original actual32K brackets on physical0/2."""
from pathlib import Path


if __name__=='__main__':
    source=Path(__file__).with_name('small_sft_forward_pipeline_run.py').read_text()
    edits=[
        ('small_sft_forward_pipeline_probe.py','small_sft_flashinfer_forward_probe.py'),
        ("    args = parser.parse_args()", "    parser.add_argument('--library',type=Path,required=True)\n    args = parser.parse_args()"),
        ("'--capture',str(args.capture),'--output',str(folder)]", "'--capture',str(args.capture),'--output',str(folder),'--library',str(args.library)]"),
        ("'inner2'","'flashinfer_fa2'"),
        ("len(row['seconds'])==5","len(row['seconds'])==7 and len(row['wall_seconds'])==7"),
        ('original loop geometry/precision','private single VO-split BF16/F32 D512 versus original native'),
        ('native-before/candidate/native-after5samples','native-before/candidate/native-after7samples'),
    ]
    for before,after in edits:
        if source.count(before)!=1:raise ValueError('Exact existing bounded primal controller required')
        source=source.replace(before,after,1)
    exec(compile(source,__file__+':controller','exec'))
