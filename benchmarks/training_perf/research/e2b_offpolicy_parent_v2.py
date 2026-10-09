"""Root /tokenize routing repair over the immutable off-policy V1 parent.

Only tokenize URL routing and the parent result version change. No transport,
framework, actor, container or GPU work occurs during preparation/import.
"""
from pathlib import Path

from e2b_offpolicy_admission_v1 import require, sha

SOURCE = Path(__file__).with_name('e2b_offpolicy_parent_v1.py')
SOURCE_SHA = '644401eed1274fa20e4b5fc2bebad0b6a6fcf6d95cd4e94fd95aed7c75257fde'
ROUTE_BEFORE = "if path == '/collective_rpc' else"
ROUTE_AFTER = "if path in ('/collective_rpc', '/tokenize') else"


def module_source():
    require(sha(SOURCE) == SOURCE_SHA, 'Immutable off-policy V1 parent changed')
    code = SOURCE.read_text()
    repair = ("    require(code.count(ROUTE_BEFORE)==1, 'Original HTTP routing seam changed')\n"
              "    code=code.replace(ROUTE_BEFORE,ROUTE_AFTER)\n    return code\n")
    replacements = (
        ('e2b_prospective_offpolicy_parent_v1', 'e2b_prospective_offpolicy_parent_v2', 2),
        ('mandatory=(Path(__file__).resolve(),SOURCE,HERE/',
         "mandatory=(Path(__file__).resolve(),HERE/'e2b_offpolicy_parent_v1.py',SOURCE,HERE/", 1),
        ('    return code\n', repair, 1),
    )
    for before, after, count in replacements:
        require(code.count(before) == count, 'Original private parent seam changed: '+before)
        code = code.replace(before, after)
    return code


def prepared():
    namespace = {'__name__': '_e2b_offpolicy_parent_v2', '__file__': str(Path(__file__).resolve()),
                 'ROUTE_BEFORE': ROUTE_BEFORE, 'ROUTE_AFTER': ROUTE_AFTER}
    exec(compile(module_source(), str(SOURCE)+':tokenize-routing-repair', 'exec'), namespace)
    return namespace['prepared']()


if __name__ == '__main__':
    prepared().main()
