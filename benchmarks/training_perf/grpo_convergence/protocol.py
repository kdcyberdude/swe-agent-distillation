"""Pinned official Sudoku cohort; no framework or GPU imports."""
import ast
from contextlib import contextmanager, redirect_stdout
import hashlib
import io
import json
from pathlib import Path

NOTEBOOK_SHA = 'f0898a0dd682ca81ece31497ed18d690656fed79ef5c5e291b593985b63279c3'
CELLS = (10, 18, 20, 29, 33, 35, 37, 39)
TARGETS = ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']
INTERVAL = 600
SECONDS = 7200
# Separate sampled strategies are the experimental units, not 64 correlated
# puzzles solved by one strategy. Fix before inspecting any model results.
EVAL_SEEDS = tuple(range(20000, 20064))
QUALITY_MARGIN = .05  # absolute held-out success rate; paired strategy draws


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def notebook(path):
    if sha(path) != NOTEBOOK_SHA:
        raise ValueError('The selected upstream notebook changed')
    return json.loads(Path(path).read_text())


def namespace(path, helpers):
    """Execute pinned game/prompt/rewards, omitting only the helper import.

    The native worker receives the same helpers without importing Unsloth's
    global model patches. Notebook demonstrations and install cells are skipped.
    """
    source = notebook(path)
    scope = {'__name__': 'official_sudoku_rewards', **helpers}
    for index in CELLS:
        tree = ast.parse(''.join(source['cells'][index]['source']))
        tree.body = [node for node in tree.body if not (
            isinstance(node, ast.ImportFrom) and node.module == 'unsloth')]
        with redirect_stdout(io.StringIO()):
            exec(compile(tree, f'{path}:cell{index}', 'exec'), scope)
    return scope


def config(path, completion, max_steps, output):
    tree = ast.parse(''.join(notebook(path)['cells'][43]['source']))
    call = next(node.value for node in tree.body if isinstance(node, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == 'training_args' for t in node.targets))
    values = {item.arg: (completion if isinstance(item.value, ast.Name) else ast.literal_eval(item.value))
              for item in call.keywords}
    values.update(max_steps=max_steps, output_dir=str(output), save_strategy='no', disable_tqdm=True)
    return values


@contextmanager
def numpy_seed(np, seed):
    saved = np.random.get_state()
    np.random.seed(seed)
    try:
        yield
    finally:
        np.random.set_state(saved)


def heldout(scope, responses):
    """Fresh fixed puzzles; use the unchanged notebook game and strategy executor."""
    result = []
    for text in responses:
        function = scope['extract_function'](text)
        rows = []
        valid = False
        try:
            if function is not None:
                ok, info = scope['check_python_modules'](function)
                if ok and 'error' not in info:
                    strategy = scope['create_locked_down_function'](function)
                    valid = True
                    for seed in EVAL_SEEDS:
                        game = scope['SudokuGame'](difficulty=40, seed=seed)
                        try:
                            moves, state = scope['execute_strategy'](strategy, game)
                            rows.append(dict(seed=seed, moves=moves, solved=moves == 40 or state == 'success'))
                        except TimeoutError:
                            rows.append(dict(seed=seed, moves=0, solved=False, timeout=True))
        except Exception as error:
            rows.append(dict(error=type(error).__name__ + ': ' + str(error)))
        result.append(dict(valid_function=valid, puzzles=rows,
            success_rate=sum(row.get('solved', False) for row in rows) / len(EVAL_SEEDS),
            response_sha256=hashlib.sha256(text.encode()).hexdigest()))
    return result
