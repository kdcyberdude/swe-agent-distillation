"""Calibrated original native depth computation, two passive local KV additions."""
import ast
import inspect
from types import FunctionType
depth_source=__import__('baseline32k-large-grpo-depth-sweep-native-runtime-v2')
globals().update({name:value for name,value in vars(depth_source).items() if not name.startswith('__')})
observer=__import__('baseline32k-large-grpo-depth-window-observer-v1')
FIXTURE=HERE/'baseline32k-large-grpo-depth-window-native-input-v1.json'
PREP=HERE/'baseline32k-large-grpo-depth-window-native-PREP-v1.json'
AP=HERE/'baseline32k-large-grpo-depth-window-native-admitted-v1.json'
DEPTH_CONTROL=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/baseline32k-large-grpo-native-depth-sweep-v2'
def operation():
    return dict(depth_source.operation(),local_full_KV_layers=[21,25],local_full_KV_positions=[586,1610],
        local_full_KV_D=256,local_full_KV_heads=16,local_full_KV_bytes=33554432,
        all60_original_current_fields_repeatability_required=True)
for name,value in vars(depth_source).items():
    if isinstance(value,FunctionType) and value.__globals__ is vars(depth_source) and name not in ('operation','run_native'):
        function=FunctionType(value.__code__,globals(),value.__name__,value.__defaults__,value.__closure__)
        function.__kwdefaults__=value.__kwdefaults__;globals()[name]=function
original_run_source=inspect.getsource(depth_source.run_native)
before="if row['index']==5 else";after="if row['index'] in (5,21,25) else"
require(original_run_source.count(before)==1,'Exactly extend declared field sets for two localwindows')
revised_run_source=original_run_source.replace(before,after,1)
require(revised_run_source.replace(after,before,1)==original_run_source,'Full original native closure/calibration source inverse')
_scope=dict(globals());exec(compile(ast.parse(revised_run_source),__file__+':unchanged_depth_closure','exec'),_scope)
depth_run_native=_scope['run_native']
def run_native(output,fixture,factory=None,sampling_factory=None):
    result=depth_run_native(output,fixture,factory,sampling_factory)
    require(read(DEPTH_CONTROL/'receipt.json')['exit_code']==0,'Actual immutable originalnative2 control')
    closure=read(Path(output)/'native-depth-sweep.json');reference=read(DEPTH_CONTROL/'worker/native-depth-sweep.json')
    repeated=all(row['fields'][field]['sha256']==old['fields'][field]['sha256']
        for row,old in zip(closure['rows'],reference['rows']) for field in ('Q','KV_current','O'))
    require(repeated,'Every original60 current Q/KV/O field reproduces before localwindow attribution')
    for index in (21,25):
        row=closure['rows'][index];layout=row['attended_layout'];field=row['fields']['KV_attended']
        require(field['shape']==[16,1024,512] and field['bytes']==16777216
            and layout['logical_positions']==[586,1610] and layout['logical_pages']==list(range(36,101))
            and layout['physical_tail_values_copied']==0 and layout['attended_positions']==1024,
            'Actual65 physicalpages onlydefined local1024 keypositions; no omitted/extra values')
    write(Path(output)/'native-depth-window-calibration.json',dict(checked_at_UTC=utc(),
        original_all60_current_Q_KV_O_reproduced=True,local_full_windows_complete=True,
        original_depth_control=str(DEPTH_CONTROL),original_depth_control_sha256=sha(DEPTH_CONTROL/'worker/native-depth-sweep.json'),
        native_depth_calibration_sha256=sha(Path(output)/'native-depth-sweep-calibration.json'),
        local_window_layers=[21,25],local_window_positions=[586,1610],original_math_changed=False,
        backward_steps=0,optimizer_steps=0,numerical_qualified=False,training_quality_qualified=False))
    return dict(result,original_current_depth_reproduced=True,two_local_windows_complete=True)
