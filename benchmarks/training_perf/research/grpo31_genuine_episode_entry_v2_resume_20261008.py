"""Original entry with a scalar control witness before its unchanged guard."""
import ast
import hashlib
from pathlib import Path

PRIOR=Path(__file__).with_name('grpo31_genuine_episode_entry_resume_20261008.py')
if hashlib.sha256(PRIOR.read_bytes()).hexdigest()!='54cb841321cdf4982002c0c75ae0fb326590ac453e2d994cc9a641046fefec8d':
    raise ValueError('Frozen original genuine entry changed')
_tree=ast.parse(PRIOR.read_text());SEAMS=0
for node in ast.walk(_tree):
    if isinstance(node,ast.FunctionDef) and node.name=='main':
        for index,statement in enumerate(node.body):
            if isinstance(statement,ast.Expr) and ast.unparse(statement).startswith("authority.require(args.manifest.resolve() == Path(manifest['resource_request']['artifact_root'])"):
                node.body[index:index]=ast.parse("""
authority.write(args.manifest.parent/'actual-pre-episode-controls.json',dict(
    manifest_path=str(args.manifest.resolve()),artifact_root=manifest['resource_request']['artifact_root'],
    CPU_affinity=sorted(os.sched_getaffinity(0)),CUDA_VISIBLE_DEVICES=os.environ.get('CUDA_VISIBLE_DEVICES'),
    CPU_thread_environment={key:os.environ.get(key) for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')},
    episode_timeout_seconds=manifest['episode_timeout_seconds'],retry_count=manifest['retry_count'],
    bounded_attempt_index=manifest['bounded_attempt_index'],requested_attempt_index=args.index,
    planned_attempts=len(manifest['episodes']),invocation_id=os.environ.get('INVOCATION_ID')))
""").body;SEAMS+=1;break
if SEAMS!=1:raise ValueError('Exact original pre-admission witness seam changed')
exec(compile(ast.fix_missing_locations(_tree),str(PRIOR),'exec'),globals())
