"""Original native accepted-work bounds with explicit256dispatch witnesses."""
import ast
import inspect

import MTP4_decode_pairs_native_audit as parent


def analyze_native(job,run,spec):
    source=inspect.getsource(parent.analyze_native);changed=source
    replacements=(("r['token_budget'] == 1024","r['token_budget'] == 256"),
        ("r['total_tokens'] <= 1024","r['total_tokens'] <= 256"))
    for before,after in replacements:
        assert changed.count(before)==1;changed=changed.replace(before,after)
    restored=changed
    for before,after in reversed(replacements):restored=restored.replace(after,before)
    assert ast.dump(ast.parse(restored))==ast.dump(ast.parse(source))
    namespace=parent.analyze_native.__globals__.copy()
    exec(compile(changed,inspect.getsourcefile(parent.analyze_native),'exec'),namespace)
    return namespace['analyze_native'](job,run,spec)
