"""Exercise the actual derived archive helper on tiny retained CPU fixtures."""
import ast
import hashlib
import json
from pathlib import Path
import shutil

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / 'retain_and_audit_v424.py'
OUTPUT = Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/hardware_copy_CPU_v424')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    with path.open('x') as stream:
        stream.write(json.dumps(value, indent=2) + '\n')


if __name__ == '__main__':
    node, = [node for node in ast.parse(SOURCE.read_text()).body
             if isinstance(node, ast.FunctionDef) and node.name == 'preserve_hardware_copy']
    namespace = dict(Path=Path, sha=sha, write=write, shutil=shutil)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(SOURCE), 'exec'), namespace)
    preserve = namespace['preserve_hardware_copy']
    OUTPUT.mkdir()
    passed = []
    for case in ('complete', 'missing', 'corrupt', 'outside_scope', 'symlink', 'existing_destination'):
        run = OUTPUT / case / 'run'
        run.mkdir(parents=True)
        manifest = {}
        for directory in ('performance', 'batch_tuning', 'step_work', 'kernel_profile'):
            source = run / directory / 'nested/fixture.json'
            source.parent.mkdir(parents=True)
            source.write_bytes((directory + '\n').encode())
            manifest[str(source)] = dict(bytes=source.stat().st_size, sha256=sha(source))
        destination = OUTPUT / case / 'archive'
        source = Path(next(iter(manifest)))
        if case == 'missing':
            manifest[str(run / 'performance/missing.json')] = dict(bytes=1, sha256='0' * 64)
        elif case == 'corrupt':
            source.write_bytes(b'changed')
        elif case == 'outside_scope':
            extra = run / 'actor.log'
            extra.write_bytes(b'actor')
            manifest[str(extra)] = dict(bytes=extra.stat().st_size, sha256=sha(extra))
        elif case == 'symlink':
            alias = run / 'performance/alias.json'
            alias.symlink_to(source)
            manifest[str(alias)] = dict(bytes=source.stat().st_size, sha256=sha(source))
        elif case == 'existing_destination':
            destination.mkdir()
            (destination / 'sentinel').write_bytes(b'keep')
        before = {str(p): p.read_bytes() for p in run.rglob('*') if p.is_file()}
        if case == 'complete':
            copies = preserve(run, manifest, destination)
            assert set(copies) == set(manifest)
            assert json.loads((destination / 'manifest.json').read_text()) == copies
            for name, expected in manifest.items():
                copied = Path(copies[name]['destination'])
                assert copied.read_bytes() == Path(name).read_bytes()
                assert copied.stat().st_ino != Path(name).stat().st_ino
            copied.write_bytes(b'private archive mutation')
        else:
            try:
                preserve(run, manifest, destination)
            except (AssertionError, ValueError, FileNotFoundError, FileExistsError):
                pass
            else:
                raise AssertionError('Invalid archive input accepted: ' + case)
            if case == 'existing_destination':
                assert (destination / 'sentinel').read_bytes() == b'keep'
                assert [p.name for p in destination.iterdir()] == ['sentinel']
            else:
                assert not destination.exists()
        assert before == {str(p): p.read_bytes() for p in run.rglob('*') if p.is_file()}
        passed.append(case)
    result = dict(passed=True, cases=passed, source_sha256=sha(SOURCE),
        fixture_source_sha256=sha(Path(__file__)), fixtures=str(OUTPUT),
        scope='Six tiny CPU fixture cases execute the actual derived helper AST. All fixtures retained '
              'on /alex. Complete-copy bytes/index/private inodes and source immutability pass; missing, '
              'corrupt, out-of-scope, symlink and preexisting destinations reject before writes. '
              'No runtime placement, inference, real metric archive or MFU/quality qualification.')
    write(HERE / 'hardware_copy_CPU_v424.json', result)
    print(json.dumps(result))
