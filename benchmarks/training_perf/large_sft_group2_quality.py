"""Run the unchanged native group4 held-out scorer after group2 training."""
try:
    from . import large_sft_quality as parent
    from . import large_sft_run as base
except ImportError:
    import large_sft_quality as parent
    import large_sft_run as base


def native_namespace(namespace):
    cursor=base.load(base.RESEARCH/'sft31-32k-context-resume-20261011-grouped-owner-cursor-v1.py','native_quality_cursor4')
    path=base.RESEARCH/'sft31-32k-context-resume-20261011-grouped-native-forward-v1.py'
    globals_=dict(namespace['grouped_forward'].__globals__)
    exec(compile(path.read_text(),str(path),'exec'),globals_)
    return {**namespace,'cursor':cursor,'grouped_forward':globals_['forward']}


def evaluate(namespace):
    if not namespace['plan'].get('quality_fixture'):return None
    return parent.evaluate(native_namespace(namespace))
