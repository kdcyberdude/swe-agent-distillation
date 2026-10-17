"""Isolated CPU build/export of Mirage's block-scaled FP8 Triton graph.

The original Mirage checkout, objects, Python extension and serving image stay
unchanged. GPU admission and numerical/performance qualification are separate.
"""
import argparse
import difflib
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def patched(name,source):
    if name=='src/threadblock/matmul.cc':
        old='  C.data_type = A.data_type;'
        assert source.count(old)==1
        return source.replace(old,'''  C.data_type = A.data_type == type::DT_FLOAT8 &&
                        B.data_type == type::DT_FLOAT8
                    ? type::DT_FLOAT32
                    : A.data_type;''')
    old='    adjusted_dims.push_back(round_up_to_power_of_2(stensor.dim[i]));'
    assert source.count(old)==1
    source=source.replace(old,'''    // FP32 scale inputs broadcast over an FP8 tile; scalar dimensions stay 1.
    bool scalar_scale = stensor.data_type == type::DT_FLOAT32 &&
                        stensor.owner_op->op_type == type::TB_INPUT_OP &&
                        stensor.dim[i] == 1;
    adjusted_dims.push_back(scalar_scale ? 1 : round_up_to_power_of_2(stensor.dim[i]));''')
    old='''                               int forloop_range,
                               int block_size) {'''
    assert source.count(old)==1
    source=source.replace(old,'''                               int forloop_range,
                               int block_size,
                               int adjusted_size) {''')
    old='  std::string result = fmt(base_expr, round_up_to_power_of_2(block_size));'
    assert source.count(old)==2
    source=source.replace(old,'  std::string result = fmt(base_expr, adjusted_size);',1)
    old='g.forloop_range, stensor.dim[i]));'
    assert source.count(old)==1
    source=source.replace(old,'g.forloop_range, stensor.dim[i], adjusted_dims[i]));')
    old='''          stride[i] = stride[i + 1] * dtensor.dim[i + 1];
        }
'''
    assert source.count(old)==2
    source=source.replace(old,old+'''        if (dtensor.owner_op->op_type == type::KN_INPUT_OP) {
          auto const *source_op = static_cast<kn::KNInputOp const *>(dtensor.owner_op);
          stride.assign(source_op->input_strides.begin(), source_op->input_strides.end());
        }
''')
    old='''               fmt("stensor$.to(tl.float32)", input0.guid),
               fmt("stensor$.to(tl.float32)", input1.guid));'''
    assert source.count(old)==2
    source=source.replace(old,'''               input0.data_type == type::DT_FLOAT8
                   ? fmt("stensor$", input0.guid)
                   : fmt("stensor$.to(tl.float32)", input0.guid),
               input1.data_type == type::DT_FLOAT8
                   ? fmt("stensor$", input1.guid)
                   : fmt("stensor$.to(tl.float32)", input1.guid));''')
    old='''               fmt("stensor$", input1.guid));
      }
      case type::TB_DIV_OP'''
    assert source.count(old)==1
    return source.replace(old,'''               fmt("stensor$", input1.guid));
        break;
      }
      case type::TB_DIV_OP''')


def build(base,output,patcher=patched):
    output.mkdir(parents=True,exist_ok=False)
    commands=[];pins={};replacements={};patch=[]
    def run(command):
        commands.append(command)
        subprocess.run(command,check=True,stdout=log,stderr=subprocess.STDOUT,timeout=120)
    flags={line.split(' = ')[0]:shlex.split(line.split(' = ',1)[1])
           for line in (base/'build/CMakeFiles/mirage_runtime.dir/flags.make').read_text().splitlines() if ' = ' in line}
    with (output/'build.log').open('w') as log:
        for name in ('src/threadblock/matmul.cc','src/triton_transpiler/transpile_tb.cc'):
            original=(base/name).read_text();changed=patcher(name,original)
            source=output/name;source.parent.mkdir(parents=True,exist_ok=True);source.write_text(changed)
            pins[str(base/name)]=sha(base/name)
            patch.extend(difflib.unified_diff(original.splitlines(True),changed.splitlines(True),fromfile='a/'+name,tofile='b/'+name))
            obj=output/(name.replace('/','_')+'.o')
            run(['/usr/bin/g++',*flags['CXX_DEFINES'],*flags['CXX_INCLUDES'],*flags['CXX_FLAGS'],'-o',str(obj),'-c',str(source)])
            replacements['CMakeFiles/mirage_runtime.dir/'+name+'.o']=str(obj)
        line=(base/'build/CMakeFiles/mirage_runtime.dir/link.txt').read_text().splitlines()[0]
        objects=shlex.split(line)[3:]
        pins.update({str(base/'build'/name):sha(base/'build'/name) for name in objects})
        objects=[replacements.get(n,str(base/'build'/n)) for n in objects]
        archive=output/'libmirage_runtime.a';run(['/usr/bin/ar','qcs',str(archive),*objects])
        package=output/'python/mirage';package.mkdir(parents=True)
        for source in (base/'python/mirage').rglob('*.py'):
            target=package/source.relative_to(base/'python/mirage');target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,target)
        (package/'lib').symlink_to(base/'python/mirage/lib',target_is_directory=True)
        core_object=base/'build/temp.linux-x86_64-cpython-312/python/mirage/_cython/core.o'
        pins[str(core_object)]=sha(core_object)
        z3=base.parent/'venv/lib/python3.12/site-packages/z3/lib'
        cuda=Path('/usr/local/cuda-13/targets/x86_64-linux/lib')
        paths=[output,z3,cuda,base/'build/abstract_subexpr/release',base/'build/formal_verifier/release']
        extension=package/'core.cpython-312-x86_64-linux-gnu.so'
        run(['/usr/bin/g++','-shared','-fPIC','-fopenmp',str(core_object),
             *['-L'+str(p) for p in paths],'-lmirage_runtime','-lcudadevrt','-lcudart_static','-lcudart','-lcuda',
             '-lz3','-lgomp','-lrt','-labstract_subexpr','-lformal_verifier',
             *['-Wl,-rpath,'+str(p) for p in paths[1:]],'-o',str(extension)])
    (output/'mirage_fp8_triton.patch').write_text(''.join(patch))
    (output/'build_completion.json').write_text(json.dumps(dict(completed=True,gpu_executed=False,
        base=str(base),base_pins=pins,commands=commands,extension_sha256=sha(extension),
        patch_sha256=sha(output/'mirage_fp8_triton.patch'),source_sha256=sha(Path(__file__)),
        scope='CPU incremental compiler build, original objects reused and hashed; no GPU execution or qualification.'),indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':
        raise ValueError('This build is CPU-only; hide every GPU')
    build(args.base,args.output)
