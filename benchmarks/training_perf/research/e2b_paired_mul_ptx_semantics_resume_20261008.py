"""Strict parser for the separately documented packed BF16 multiply forms.

No claim about universal native CUDA FTZ or SASS equivalence. Full retained
native/candidate/output byte comparisons remain a separate required gate.
"""
import re


def require(value,reason):
    if not value:raise ValueError(reason)


def compiled_semantics(source,physical):
    target=re.search(r'\.target\s+sm_(\d+)[af]?\b',source)
    require(target is not None and physical in (2,1) and int(target.group(1))=={2:89,1:120}[physical],
            'Compiled PTX architecture differs')
    instructions=[]
    pattern=re.compile(r'^\s*(?:(@!?%\w+)\s+)?([a-z]\w*(?:\.[a-z0-9_]+)*)\s+(.+);\s*$')
    for line in source.splitlines():
        clean=line.split('//',1)[0]
        require(not re.match(r'^\s*(?:@!?%\w+\s+)?(?:bra|brx|call|jmp)(?:\.|\s)',clean),
                'Unexpected compiled control flow')
        match=pattern.match(clean)
        if match:instructions.append((match.group(1),match.group(2),match.group(3)))
    floating=[(index,*value) for index,value in enumerate(instructions)
              if set(value[1].split('.'))&{'bf16','bf16x2','f32','f64','f16','f16x2'}]
    expected='fma.rn.bf16x2' if physical==2 else 'mul.rn.bf16x2'
    require(len(floating)==8 and all(predicate is None and opcode==expected for _,predicate,opcode,_ in floating),
            'Only eight exact packed RN product instructions with no other floating arithmetic/modifiers admitted')
    arguments=[(index,[argument.strip() for argument in values.split(',')]) for index,_,_,values in floating]
    require(all(len(values)==(4 if physical==2 else 3)
                and all(re.fullmatch(r'%r\d+',value) for value in values) for _,values in arguments),
            'Packed product register operands differ')
    zero=None
    if physical==2:
        addends={values[3] for _,values in arguments}
        require(len(addends)==1,'Packed product addends differ')
        addend=addends.pop();definitions=[]
        for index,(_,opcode,values) in enumerate(instructions):
            first=values.split('}',1)[0] if values.lstrip().startswith('{') else values.split(',',1)[0]
            if addend in re.findall(r'%r\d+',first):definitions.append((index,opcode,values))
        require(len(definitions)==1 and definitions[0][1]=='mov.b32','Negative-zero addend must have exactly one constant definition')
        values=[value.strip() for value in definitions[0][2].split(',')]
        try:bits=int(values[1],0)&0xffffffff
        except (ValueError,IndexError):raise ValueError('Invalid packed negative-zero constant')
        require(values[0]==addend and len(values)==2 and bits==0x80008000
                and all(index>definitions[0][0] for index,_ in arguments),'Both addend lanes must be immutable negative zero before all uses')
        zero={'register':addend,'bits_hex':'0x80008000','definitions':1,'both_lanes_negative_zero':True}
    return {'form':'PACKED_BF16_RN_FMA_WITH_TWO_NEGATIVE_ZERO_ADDENDS' if physical==2 else 'PACKED_BF16_RN_MULTIPLY',
        'PTX_opcode':expected,'instruction_count':8,'packed_lanes_per_instruction':2,'target_architecture':int(target.group(1)),
        'negative_zero_addend':zero,'other_floating_arithmetic':0,'modifiers_or_predicated_products':0,
        'original_FP32_instruction_gate_passed':False,
        'scope':'Separately documented PTX RN primitive form; no universal native CUDA FTZ/SASS equivalence. Full retained BF16 bytes and finite outputs remain required.'}
