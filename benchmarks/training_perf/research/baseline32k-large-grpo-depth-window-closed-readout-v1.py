"""Actual closed paired localwindows; original60 current/control gates required."""
import ast
previous=__import__('baseline32k-large-grpo-depth-sweep-closed-readout-v2')
source=previous.revised
changes=[
    ("PREFIX='baseline32k-large-grpo-depth-sweep-'","PREFIX='baseline32k-large-grpo-depth-window-'"),
    ('baseline32k-large-grpo-native-depth-sweep-v2','baseline32k-large-grpo-native-depth-window-v1'),
    ('baseline32k-large-grpo-learner-depth-sweep-v1','baseline32k-large-grpo-learner-depth-window-v1'),
    ("PREFIX+args.closed+'-readout-v2.json'","PREFIX+args.closed+'-readout-v1.json'"),
    ("        if index==5:shapes['KV_attended']=[4,1610,1024]",
     "        if index==5:shapes['KV_attended']=[4,1610,1024]\n        elif index in (21,25):shapes['KV_attended']=[16,1024,512]"),
    ("                'Only actual first-global1610 attended positions; no physical padding/future credit')",
     "                'Only actual first-global1610 attended positions; no physical padding/future credit')\n"
     "        elif index in (21,25):\n"
     "            layout=row['attended_layout']\n"
     "            require(layout['logical_positions']==[586,1610] and layout['attended_positions']==1024\n"
     "                and layout['masked_future_or_physical_padding_values_copied']==0,\n"
     "                'Only actual local1024 attended positions, no masked/future/physical tail')"),
    ("    return result,value\ndef paired_readout():",
     "    local_path=NATIVE/'worker/native-depth-window-calibration.json';local=read(local_path)\n"
     "    require(local['original_all60_current_Q_KV_O_reproduced'] and local['local_full_windows_complete'],\n"
     "        'Every original native60 currentfield reproduces before attended-window attribution')\n"
     "    result.update(native_window_calibration=ref(local_path),native_all60_current_fields_reproduced=True,\n"
     "        local_full_KV_layers=[21,25],local_full_KV_positions=[586,1610])\n"
     "    return result,value\ndef paired_readout():"),
    ("    parity=[read(LEARNER/f'worker/rank{rank}.parity.json') for rank in range(6)]",
     "    local_path=LEARNER/'worker/rank1.learner-depth-window-calibration.json';local=read(local_path)\n"
     "    require(local['original_all60_current_Q_KV_O_reproduced'] and local['original_q_guard_changed'] is False,\n"
     "        'Every original learner60 currentfield reproduces; original q rejection preserved')\n"
     "    result.update(learner_window_calibration=ref(local_path),learner_all60_current_fields_reproduced=True)\n"
     "    parity=[read(LEARNER/f'worker/rank{rank}.parity.json') for rank in range(6)]"),
    ("            if field=='KV_attended':global_outliers=metric['largest_absolute_differences']",
     "            if field=='KV_attended':\n"
     "                if global_outliers is None:global_outliers={}\n"
     "                global_outliers[str(a['index'])]=metric['largest_absolute_differences']"),
    ('first_global_attended_KV_largest_absolute_differences=global_outliers',
     'attended_KV_largest_absolute_differences_by_layer=global_outliers')]
revised=source
for before,after in changes:
    previous.original.require(revised.count(before)==1,'One exact declared window/readout/control seam '+before[:70])
    revised=revised.replace(before,after,1)
inverse=revised
for before,after in reversed(changes):inverse=inverse.replace(after,before,1)
previous.original.require(inverse==source,'Whole readout inverse; same original metrics/closure/resource/qualification scope')
if __name__=='__main__':
    namespace=dict(__name__='__main__',__file__=__file__)
    exec(compile(ast.parse(revised),__file__+':closed_local_windows','exec'),namespace)
