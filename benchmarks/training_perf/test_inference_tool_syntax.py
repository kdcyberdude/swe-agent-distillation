from types import SimpleNamespace

from benchmarks.training_perf.inference_tool_syntax import valid_bash_calls


def test_tool_schema_validation_checks_required_command_type_without_executing_it():
    def call(name, arguments):
        return SimpleNamespace(function=SimpleNamespace(name=name, arguments=arguments))
    assert valid_bash_calls([call("bash", '{"command":"exit 99"}')])
    assert valid_bash_calls([call("bash", '{"command":""}')])
    assert not valid_bash_calls([call("bash", '{"command":[]}')])
    assert not valid_bash_calls([call("other", '{"command":"ls"}')])
    assert not valid_bash_calls([])
