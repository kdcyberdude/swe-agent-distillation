"""Use256/1024 dispatch with the unchanged2K compiled engine and native pairing."""
import ast
import copy
import hashlib
import inspect
import json
from pathlib import Path
import textwrap

import inference_31b_mtp4_decode_pairs as pairs

if hashlib.sha256(Path(pairs.__file__).read_bytes()).hexdigest()!='f2c70858ef3695440e001be8c61e8f15a3dbea40032ec9986b6deb2b02549bd5':
    raise ValueError('Screened paired scheduler source changed')


def derive_schedule():
    native=pairs.DecodePairsScheduler.schedule
    original=ast.parse(textwrap.dedent(inspect.getsource(native)));tree=copy.deepcopy(original)
    class Budget(ast.NodeTransformer):
        def visit_keyword(self,node):
            return node if node.arg == "native_scheduled_token_capacity" else self.generic_visit(node)
        def visit_Constant(self,node):
            return ast.Name(id='_dispatch_budget',ctx=ast.Load()) if type(node.value) is int and node.value==1024 else node
    tree=Budget().visit(tree);function=tree.body[0]
    function.args.kwonlyargs.append(ast.arg(arg='mode_snapshot'));function.args.kw_defaults.append(None)
    modes=[n for n in function.body if isinstance(n,ast.Assign) and len(n.targets)==1
        and isinstance(n.targets[0],ast.Name) and n.targets[0].id=='mode']
    if len(modes)!=1:raise ValueError('Original single mode read changed')
    original_mode=copy.deepcopy(modes[0].value);modes[0].value=ast.Name(id='mode_snapshot',ctx=ast.Load())
    function.body.insert(0,ast.parse('_dispatch_budget = self.max_num_scheduled_tokens').body[0])
    candidate=copy.deepcopy(ast.fix_missing_locations(tree))
    # Restore the exact original AST: only the dispatch constants and coherent
    # mode snapshot change. Callbacks, eligibility, pairing and rotation stay.
    function.body.pop(0);function.args.kwonlyargs.pop();function.args.kw_defaults.pop()
    modes[0].value=original_mode
    class Restore(ast.NodeTransformer):
        def visit_Name(self,node):
            return ast.Constant(value=1024) if node.id=='_dispatch_budget' else node
    restored=Restore().visit(tree)
    assert ast.dump(restored,include_attributes=False)==ast.dump(original,include_attributes=False)
    namespace=native.__globals__.copy()
    exec(compile(candidate,'<native-paired-dispatch-budget>','exec'),namespace)
    return namespace['schedule']


BUDGET_SCHEDULE=derive_schedule()


class SmallBudgetScheduler(pairs.DecodePairsScheduler):
    def schedule(self,throttle_prefills=False):
        mode=json.loads(pairs.MODE.read_text());budget=mode.get('token_budget',1024)
        if type(budget) is not int or budget not in (256,1024):raise ValueError('Require predeclared256/1024dispatch')
        saved=self.max_num_scheduled_tokens
        if saved!=1024:raise ValueError('Native configured1K capacity changed')
        self.max_num_scheduled_tokens=budget
        try:return BUDGET_SCHEDULE(self,throttle_prefills,mode_snapshot=mode)
        finally:self.max_num_scheduled_tokens=saved
