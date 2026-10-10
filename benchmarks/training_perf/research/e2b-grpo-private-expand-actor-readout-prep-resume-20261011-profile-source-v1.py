"""Default-off source patch preparation; this file cannot launch an actor."""
import argparse
import ast
import hashlib
import json

CURRENT_PRIVATE_FORK_SHA = '9937293e5448d6352cf8a952787919e3b6944ecdeeaabe27e306672877c1d726'
PROFILE_CONFIG = dict(profiler='torch', ignore_frontend=True, delay_iterations=8, max_iterations=16,
    torch_profiler_with_stack=False, torch_profiler_with_flops=False, torch_profiler_with_memory=False,
    torch_profiler_use_gzip=False, torch_profiler_dump_cuda_time_total=False, torch_profiler_record_shapes=True)

def require(value, message):
    if not value: raise ValueError(message)

def profile_command(original_argv, output):
    require(original_argv.count('--compilation-config') == 1 and '--enforce-eager' not in original_argv
            and '--profiler-config' not in original_argv, 'Current graph1 original command required')
    config = json.loads(original_argv[original_argv.index('--compilation-config') + 1])
    require(config == dict(mode=0, cudagraph_mode='FULL_DECODE_ONLY', cudagraph_capture_sizes=[1],
                           cudagraph_specialize_lora=True, cudagraph_num_of_warmups=1), 'Unchanged actual graph configuration')
    return original_argv + ['--profiler-config', json.dumps(dict(PROFILE_CONFIG,
            torch_profiler_dir=str(output / 'torch-profile')), separators=(',',':'))]

def build(current_private_source):
    require(hashlib.sha256(current_private_source.encode()).hexdigest() == CURRENT_PRIVATE_FORK_SHA,
            'Exact source-qualified current actor body')
    before = "request_began=time.monotonic();response,http_raw,status=http('/v1/chat/completions',request,60)"
    clock_end = 'elapsed=time.monotonic()-request_began'
    seams = [("argv=_actor_command(packet,plan['graph_arm'])", "argv=_profile_actor_command(packet,plan['graph_arm'],output)"),
        (before, "rpc('profile',[True,'E2B_GRAPH_DECODE_DIAGNOSTIC'],output/'profile-start.json')\n                " + before),
        (clock_end, clock_end + "\n                rpc('profile',[False],output/'profile-stop.json')")]
    source = current_private_source
    for old,new in seams:
        require(source.count(old) == 1, 'Unique native-profile seam')
        source = source.replace(old,new,1)
    inverse = source
    for old,new in reversed(seams):
        require(inverse.count(new) == 1, 'Unique native-profile inverse')
        inverse = inverse.replace(new,old,1)
    require(inverse == current_private_source, 'Whole current actor source inverse')
    ast.parse(source)
    return source, seams

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    print(json.dumps(dict(status='SOURCE_PREPARATION_ONLY_DEFAULT_OFF', GPU_calls=0, services_started=0,
        framework_imports=0, dispatch_ready=False, missing='fresh source/authority/lease/cost permit and physical factory proof')))

if __name__ == '__main__': main()
