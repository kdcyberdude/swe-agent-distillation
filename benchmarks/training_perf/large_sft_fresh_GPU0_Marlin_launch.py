"""Bound the existing native-kernel launch prototype to GPU0 large-SFT MLPs.

No device kernel is compiled. Mode0 is the installed dispatcher; mode1 uses
its64x128/128-thread kernel and mode2 its48x128/two-CTA launch family.
Numerical/proxy costs do not admit actual model activations or training.
"""
import argparse,inspect,textwrap
from pathlib import Path
try:
    from . import inference_adk_qat_marlin_launch as parent
except ImportError:
    import inference_adk_qat_marlin_launch as parent

ROWS=(334,357,396,398,413,468,1024)
SHAPES={(43008,5376),(5376,21504)}
M_GUARD='(m != 334 && m != 357 && m != 396 && m != 398 && m != 413 && m != 468 && m != 1024)'
CPP_SEAMS=(
    ('(m != 128 && m != 8192)',M_GUARD),
    ('!((k == 1536 && (n == 2560 || n == 5120 || n == 12288 || n == 24576)) ||\n          (n == 1536 && (k == 6144 || k == 12288)))',
     '!((k == 5376 && n == 43008) || (k == 21504 && n == 5376))'),
    ('(sms != 128 && sms != 170)','sms != 170'),
    ('bounded E2B projection contract','bounded large-SFT MLP contract'))


def transformed(original,seams):
    changed=original
    for before,after in seams:
        assert changed.count(before)==1,before
        changed=changed.replace(before,after,1)
    inverse=changed
    for before,after in reversed(seams):inverse=inverse.replace(after,before,1)
    assert inverse==original
    return changed


def cpp_source():return transformed(Path(parent.__file__).with_suffix('.cpp').read_text(),CPP_SEAMS)


def python_function(function,seams):
    source=transformed(textwrap.dedent(inspect.getsource(function)),seams);scope={**vars(parent),'SHAPES':SHAPES,'ROWS':ROWS}
    exec(compile(source,__file__+':bounded_'+function.__name__,'exec'),scope)
    return scope[function.__name__]


class Adapter(parent.Adapter):
    run=python_function(parent.Adapter.run,(
        ('m in (128, 8192)','m in ROWS'),('sms in (128, 170)','sms == 170')))


compile_adapter=python_function(parent.compile_adapter,(
    ('for m in (128, 8192):','for m in ROWS:'),
    ('*([None] * 6), 128, 2560, 1536, 0,','*([None] * 6), 1024, 43008, 5376, 0,'),
    ("b'bounded E2B'","b'bounded large-SFT'")))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--header',type=Path,required=True);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    assert parent.sha(args.header)=='8d3671759c43a0219f51e3a1f32c94ef5d70ecc99e264100f4015a781d94bb99'
    args.output.mkdir(parents=True,exist_ok=False);source=args.output/'large_SFT_launch.cpp';source.write_text(cpp_source())
    compile_adapter(source,args.header,args.output)
