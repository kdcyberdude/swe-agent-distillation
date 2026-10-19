"""Add only the native response ID to a private frozen ADK runtime's log."""
import ast


def patch(source):
    before="streaming=bool(kwargs.get('stream'))))"
    after="streaming=bool(kwargs.get('stream')), response_id=getattr(response,'id',None)))"
    assert source.count(before)==1
    changed=source.replace(before,after)
    original=ast.parse(source);tree=ast.parse(changed);removed=[]
    for node in ast.walk(tree):
        if not isinstance(node,ast.Call) or not isinstance(node.func,ast.Name) or node.func.id!='dict':continue
        kinds=[keyword for keyword in node.keywords if keyword.arg=='type' and isinstance(keyword.value,ast.Constant) and keyword.value.value=='finish']
        if kinds:
            extra=[keyword for keyword in node.keywords if keyword.arg=='response_id'];assert len(extra)==1
            node.keywords.remove(extra[0]);removed.append(extra[0])
    assert len(removed)==1 and ast.dump(tree,include_attributes=False)==ast.dump(original,include_attributes=False)
    return changed
