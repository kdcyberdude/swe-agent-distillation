"""Materialize and package declarative ADK submissions, without running agents."""

import json
from pathlib import Path
import shutil
import zipfile


HERE = Path(__file__).resolve().parent


# Profile name -> (agent name, ADK tools). Both share generation settings and budgets.
PROFILE_AGENTS = {
    'mini-swe': ('mini_swe', ['run_command', 'submit_patch']),
    'pi': ('pi', ['read_file', 'run_command', 'edit_file', 'write_file', 'submit_patch']),
}


def write_mini_submission(directory, c, profile='mini-swe'):
    name, tools = PROFILE_AGENTS[profile]
    directory = Path(directory)
    (directory / 'prompts').mkdir(parents=True)
    shutil.copyfile(HERE / 'profiles' / profile / 'system.md', directory / 'prompts/system.md')
    # 8192, not the host default 16384: the scorer's vLLM rejects any prompt longer than
    # 32768 - max_output_tokens, and agent prompts often exceed 16384 before compaction.
    generation = dict(temperature=.2, top_p=.95, max_output_tokens=8192,
                      thinking_config=dict(thinking_budget=4096, include_thoughts=True))
    if c['model'] == 'Qwen3.8-27B-FP8':
        generation.update(temperature=1., top_k=20,
                          thinking_config=dict(include_thoughts=True))
    if c['model'] == 'Inkling-2-Mini':
        # Model-card sampling (temperature 1); reasoning effort is a chat-template argument.
        generation.update(temperature=1., top_p=1., thinking_config=dict(include_thoughts=True))
    generation.update({key: c[key] for key in ('max_output_tokens', 'temperature', 'top_p', 'seed')
                       if c.get(key) is not None})
    if c.get('thinking_budget') is not None:
        generation['thinking_config']['thinking_budget'] = c['thinking_budget']
    # JSON generation settings are valid YAML; the organizer loader resolves !include.
    (directory / 'agent.yaml').write_text(
        f"agent_class: LlmAgent\nname: {name}\nmodel: {json.dumps(c['model'])}\n"
        'instruction: !include prompts/system.md\n'
        f"tools: [{', '.join(tools)}]\n"
        'generate_content_config: ' + json.dumps(generation) + '\n')
    write_evaluation_budget(directory, c)


def write_evaluation_budget(directory, c):
    evaluation = dict(timeout_seconds=c['command_timeout'], max_tool_calls=c['max_tool_calls'] or 200,
                      max_time_minutes=c['task_minutes'], max_turns=c['max_turns'] or 800)
    (Path(directory) / 'eval_config.yaml').write_text(json.dumps({'evaluation': evaluation}, indent=2) + '\n')


def archive_submission(directory, archive):
    directory = Path(directory)
    paths = sorted(directory.rglob('*'))
    if any(path.is_symlink() for path in paths):
        raise ValueError('Submission archives cannot contain symlinks')
    files = [path for path in paths if path.is_file()]
    if sum(path.stat().st_size for path in files) >= 3 * 1024 ** 3:
        raise ValueError('Submission must be smaller than 3 GiB unpacked')
    with zipfile.ZipFile(archive, 'x', compression=zipfile.ZIP_DEFLATED) as output:
        for path in files:
            output.write(path, path.relative_to(directory).as_posix())
