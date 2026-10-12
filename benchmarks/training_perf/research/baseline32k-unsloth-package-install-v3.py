"""Same bounded CPU installer; one original selected hash per direct wheel URL."""
import ast
import inspect

previous=__import__('baseline32k-unsloth-package-install-v2')
base=previous.base
HERE=previous.HERE
INGRESS=HERE/'baseline32k-unsloth-wheel-ingress-PREP-v3.json'
EXPECTED='5330755f5d1b47cbc64f8f0fc82d5f2c46a0cd612ebd4c8ad678e7b5187fa99e'
source=inspect.getsource(previous.stage_ingress)
changes=[('208246','206634'),('208247','206635'),
    ('c2b9e3572ae0e14361beaad166d81affd4acb2a52616b8eee0a2ba977d7b3ba4','1188de4f707d06b0c13d5b47235034b96d969e10f99714924248045d4a53b5d2'),
    ('requirements-v2.txt','requirements-v3.txt'),
    ("p.open('xb').write(r)","p.open('xb').write(r) if not p.exists() else None")]
revised=source
for before,after in changes:
    assert before in revised;revised=revised.replace(before,after)
inverse=revised
for before,after in reversed(changes):inverse=inverse.replace(after,before)
assert inverse==source
stage_scope=dict(vars(previous),INGRESS=INGRESS,EXPECTED=EXPECTED)
exec(compile(ast.parse(revised),__file__+':one_selected_hash_per_URL','exec'),stage_scope)
stage=stage_scope['stage_ingress']
run_source=previous.revised.replace("+name+'-v2.log'","+name+'-v3.log'").replace('install-process-group-v2.pid','install-process-group-v3.pid')
assert run_source.replace("+name+'-v3.log'","+name+'-v2.log'").replace('install-process-group-v3.pid','install-process-group-v2.pid')==previous.revised
scope=dict(previous.scope,__file__=__file__,stage_ingress=stage,
    RECEIPT=HERE/'baseline32k-unsloth-package-install-v3.json',INTENT=HERE/'baseline32k-unsloth-package-install-intent-v3.json')
exec(compile(ast.parse(run_source),__file__+':separate_receipts_only','exec'),scope)


def check_ingress():
    commands=stage();argv=commands['exact_hash_pinned_sync'];argv[6:6]=['--offline','--dry-run']
    result=base.subprocess.run(argv,text=True,capture_output=True,timeout=20)
    assert len(result.stdout)+len(result.stderr)<4*2**20
    report=dict(source_SHA256=base.sha(__file__),ingress_SHA256=base.sha(INGRESS),
        exit_code=result.returncode,stdout=result.stdout,stderr=result.stderr,
        archive_hash_conflict='Conflicting archive URL hashes' in result.stderr,
        GPU_calls=0,offline=True,dry_run=True,packages_installed=0,
        scope='Actual offline parser/resolver diagnostic only; unavailable offline wheel metadata is not installation or ABI evidence.')
    base.write(HERE/'baseline32k-unsloth-wheel-ingress-check-v3.json',report)
    print(base.json.dumps(report))


if __name__=='__main__':
    parser=base.argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',action='store_true');parser.add_argument('--check-ingress',action='store_true');args=parser.parse_args()
    assert not(args.run and args.check_ingress)
    if args.run or args.check_ingress:
        assert base.os.sched_getaffinity(0)=={46} and base.os.environ.get('CUDA_VISIBLE_DEVICES')==''
        if args.run:raise SystemExit(scope['run']())
        check_ingress()
    else:print('{"default_off":true,"whole_installer_source_inverse":true,"GPU_calls":0,"package_downloads":0}')
