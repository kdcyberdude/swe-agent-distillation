"""Preserve every cohort claim/abort/readiness check with shorter polling sleep."""
import inspect
import linecache
import textwrap

POLL_SECONDS=0.0001


def bind(module):
    function=module.CohortGate.__call__
    source=textwrap.dedent(inspect.getsource(function))
    before='time.sleep(0.002)';after='time.sleep(0.0001)'
    assert source.count(before)==1 and after not in source
    changed=source.replace(before,after,1);assert changed.replace(after,before,1)==source
    filename=__file__+':cohort_poll'
    linecache.cache[filename]=(len(changed),None,changed.splitlines(True),filename)
    namespace=dict(function.__globals__)
    exec(compile(changed,filename,'exec'),namespace)
    module.CohortGate.__call__=namespace['__call__']
    return module
