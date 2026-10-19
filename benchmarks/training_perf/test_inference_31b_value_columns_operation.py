import ast
import builtins

import inference_31b_value_columns_operation as driver


def test_q5_byte_identity_and_original_FP64_checks_are_both_binding(monkeypatch):
    sources=[]
    def compile_source(source,*args):sources.append(source);return builtins.compile(source,*args)
    monkeypatch.setattr(driver,'compile',compile_source,raising=False)
    driver.operation(lambda native:None,2)
    tree=sources[0]
    loop=next(n for n in ast.walk(tree) if isinstance(n,ast.For) and ast.unparse(n.target)=='(length, count)')
    gates=[n for n in loop.body if (isinstance(n,ast.Assign) and ast.unparse(n.targets[0])=='passed')
        or (isinstance(n,ast.AugAssign) and ast.unparse(n.target)=='passed')]
    assert len(gates)==3
    code=builtins.compile(ast.Module(body=gates,type_ignores=[]),'gates','exec')
    def passed(exact=True,FP64=True):
        values=dict(count=5,errors=dict(eager=dict(native=dict(passed=FP64),columns2=dict(passed=True))),
            difference=dict(eager=dict(normalized_RMS_error=0.)),identical=dict(eager=exact,cuda_graph=exact))
        exec(code,values);return values['passed']
    assert passed() and not passed(exact=False) and not passed(FP64=False)


def test_operation_builder_does_not_modify_original_worker(monkeypatch):
    original=driver.inspect.getsource(driver.parent.worker)
    builder=lambda native:None
    candidate=driver.operation(builder,4)
    assert candidate.__globals__['_column_builder'] is builder
    assert driver.inspect.getsource(driver.parent.worker)==original
    assert candidate.__globals__['reference_selected'] is driver.parent.reference_selected
