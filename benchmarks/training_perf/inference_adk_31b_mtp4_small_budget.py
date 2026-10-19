"""Matched1024/256/1024 paired replays, then gated native12/120s at256."""
import argparse
import ast
import hashlib
import inspect
import json
from pathlib import Path

import inference_adk_31b_mtp4_pairs_cpu as parent

CONFIGURE = parent.configure
CAMPAIGN = parent.base.campaign
SCREEN = parent.screen
SCHEDULER = 'inference_31b_mtp4_small_budget.SmallBudgetScheduler'


def mode(directory,budget):
    path = directory/'request_pipeline_mode.json'
    value = json.loads(path.read_text()); value['token_budget'] = budget
    temporary = directory/'small_budget_mode.tmp'
    temporary.write_text(json.dumps(value)); temporary.replace(path)


def configure(benchmark,spec,cache):
    CONFIGURE(benchmark,spec,cache)
    normalize,docker = benchmark.normalize,benchmark.docker_command
    def configured(config,prepared=None):
        value = normalize(config,prepared); args = value['vllm_extra_args']
        index = args.index('--scheduler-cls')+1
        assert args[index] == parent.pairs.SCHEDULER
        args[index] = SCHEDULER
        return value
    def mounted(config,prepared,directory,name):
        command = docker(config,prepared,directory,name)
        mode(directory,256)
        return command
    benchmark.normalize,benchmark.docker_command = configured,mounted


class PhasePost(parent.PhasePost):
    def __call__(self,port,route,payload=None):
        if route == 'v1/completions':
            with self.lock:
                phase = json.loads((self.directory/'request_pipeline_mode.json').read_text())['phase']
                if phase != self.phase:
                    budget = 256 if phase == 'isolated6' else 1024
                    rows = parent.feedback(self.post,port,True)
                    mode(self.directory,budget)
                    self.changes.append(dict(phase=phase,token_budget=budget,results=rows))
                    (self.directory/'feedback_mode_changes.json').write_text(json.dumps(self.changes,indent=2)+'\n')
                    self.phase = phase
        return self.post(port,route,payload)


def paired_history_screen(post):
    source = inspect.getsource(parent.base.history.screen)
    changes = (
        ("len(r['scheduled']) != 1", "(not 1 <= len(r['scheduled']) <= 2 or (len(r['scheduled']) == 2 and (not isolated or not set(r['scheduled']) <= set(r['pure_decode_request_ids']) or any(not 0 < n <= 5 for n in r['scheduled'].values()))))"),
        ("r['token_budget'] != 1024", "r['token_budget'] != (256 if phase == 'isolated6' else 1024)"),
        ("r['total_tokens'] <= 1024", "r['total_tokens'] <= (256 if phase == 'isolated6' else 1024)"))
    changed = source
    for before,after in changes:
        assert changed.count(before) == 1
        changed = changed.replace(before,after)
    restored = changed
    for before,after in reversed(changes): restored = restored.replace(after,before)
    assert ast.dump(ast.parse(restored)) == ast.dump(ast.parse(source))
    namespace = parent.base.history.screen.__globals__.copy(); namespace['post'] = post
    exec(compile(changed,inspect.getsourcefile(parent.base.history.screen),'exec'),namespace)
    return namespace['screen']


def campaign(selected,config,directory,worker,*,clock):
    mode(directory,256)
    return CAMPAIGN(selected,config,directory,worker,clock=clock)


def screen(selected,config,directory,worker,*,clock,spec):
    result=SCREEN(selected,config,directory,worker,clock=clock,spec=spec)
    result['scope']=('Matched six-history1024/256/1024 prefill dispatch with CPU feedback in all three phases. '
        'Original8public/repeat and18frozen token/text/finish/top5/5e-4 gates, six retained references, '
        'singleton prefills and pure decode pairs precede native12/120s at256. Native2K compile/1K configured '
        'capacity/14336KV reserve/seven slots/cacheA130/precision/sampler/verifier unchanged. '
        'No full quality, native task quality, warmed600s or50pct qualification.')
    (directory/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


def run(args,spec):
    module=Path(spec['small_budget_module'])
    assert module.parent==Path(spec['scheduler_module']).parent
    assert hashlib.sha256(module.read_bytes()).hexdigest()==spec['small_budget_module_sha256']
    before = parent.configure,parent.PhasePost,parent.paired_history_screen,parent.base.campaign,parent.screen
    parent.configure,parent.PhasePost,parent.paired_history_screen,parent.base.campaign,parent.screen = configure,PhasePost,paired_history_screen,campaign,screen
    try: return parent.run(args,spec)
    finally: parent.configure,parent.PhasePost,parent.paired_history_screen,parent.base.campaign,parent.screen = before


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('--spec',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True); args=parser.parse_args()
    run(args,json.loads(args.spec.read_text()))
