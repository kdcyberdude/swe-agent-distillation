"""Default-off original6 centered learner controller; no timing/quality promotion."""
import argparse
import importlib.util
from pathlib import Path
import signal

HERE=Path(__file__).resolve().parent
PREFIX="sft31-current-attention-centered-BF16-training-resume-20261010-"


def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module);return module


worker=load(HERE/(PREFIX+"worker-original6-v1.py"),"held_centered_original6_worker")
prior=load(HERE/(PREFIX+"controller-v1.py"),"earned_centered_Adam1_controller")
ROOT,PREP,AP,require=worker.ROOT,worker.PREP,worker.AP,worker.require
SEAMS=((PREFIX+"worker-v1.py",PREFIX+"worker-original6-v1.py"),
    ('centered-attention-update1-backward-rank','centered-attention-original6-backward-rank'),
    ('completed_update1_export','completed_original6_export'),
    ('regions_restored"] == 360','regions_restored"] == 1260'),
    ('BF16_input_mm"] == 64320','BF16_input_mm"] == 225120'),
    ('Actual allsix NEW manual240FW/120VJP/360restores/64320mm and registry cleanup',
     'Actual allsix NEW manual840FW/420VJP/1260restores/225120mm and registry cleanup'),
    ('CENTERED_BF16_ATTENTION_UPDATE1_COMPLETED_ALL_QUALIFICATION_HELD',
     'CENTERED_BF16_ATTENTION_ORIGINAL6_COMPLETED_ALL_QUALIFICATION_HELD'),
    ("'productive_Adam_updates':1", "'productive_Adam_updates':6"),
    ('Original warmup/reset/batch0/220LoRA/BF16 linearVJP/globalclip/Adam1',
     'Original warmup/reset/batches0..5/220LoRA/BF16 linearVJP/globalclip/Adam1..6'),
    ('new240FW/120VJP counts replace old SDPA strict scopes.',
     'new840FW/420VJP counts replace old SDPA strict scopes.'),
    ('update1 state diagnostics cannot promote', 'sixupdate state diagnostics cannot promote'))


def controller_source():
    return worker.change(prior.controller_source(),SEAMS)


def run(output):
    scope={**vars(prior.prior.prior.prior.prior.prior.grouped.original),"__file__":str(Path(__file__).resolve()),
        "PREP":PREP,"AP":AP,"admission":worker.admission}
    # The same earned controller dictionary provides stdlib/lifetime symbols.
    exec(compile(controller_source(),__file__+":held_centered_original6_controller","exec"),scope)
    scope["controller"](output)


def main():
    parser=argparse.ArgumentParser();parser.add_argument("--run",action="store_true");parser.add_argument("--plan",type=Path);parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    if not args.run:print('{"default_off":true,"framework_imports":0,"GPU_calls":0}');return
    require(args.plan==AP and args.output,"Exact new original6 controller")
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError("Whole285s centered original6 controller")))
    signal.alarm(285)
    try:run(args.output)
    finally:signal.alarm(0)


if __name__=="__main__":main()
