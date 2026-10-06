"""Frozen public runner with grounded summaries and classified raw transport."""
import ast
import inspect
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import fresh_grounded_K6_common_v1 as common
import grounded_summary_compaction_v2 as grounded
import postupdate27_capture_runner_v1 as frozen

_original_capture = frozen.capture1.capture_request
_original_context = frozen.capture3.install_competition_context
_original_proxy = frozen.capture2.require_proxy


def install_capture(binding):
    allowed = (common.MODEL, binding["policy"]["alias"])
    def capture_request(kwargs):
        model = kwargs.get("model")
        common.require(model in tuple("hosted_vllm/" + alias for alias in allowed),
                       "Root-bound policy alias required")
        from types import FunctionType
        request, kind = FunctionType(_original_capture.__code__,
            {**_original_capture.__globals__, "MODEL": model})(kwargs)
        if request.get("extra_body", {}).get("chat_template_kwargs") == {"enable_thinking": False}:
            common.require(model == "hosted_vllm/" + common.MODEL, "Frozen base summary required")
            request = {**request, "api_base": binding["summary"]["base_url"]}
            kind = "frozen_compactor"
        return request, kind
    frozen.capture1.capture_request = capture_request
    frozen.capture1.runpy = SimpleNamespace(run_path=frozen.run_frozen_entry)
    frozen.capture2.EXPECTED_SERVICE_URL = binding["acting"]["base_url"]

    def transport(run_dir, url):
        if frozen.capture2.REQUEST_KIND.get() == "agent":
            return _original_proxy(run_dir, url)
        common.require(str(url) == binding["summary"]["base_url"] + "/chat/completions",
                       "Frozen external summary endpoint changed")
        common.service_gate(binding, "summary")
        service = binding["summary"]
        owner = common.load(service["owner_path"])
        return {"proxy_upstream_endpoint": service["base_url"],
                "transport_kind": "root_owned_external_compactor_direct_loopback",
                "summary_main_pid": owner["main_pid"],
                "summary_main_start_ticks": owner["main_start_ticks"],
                "summary_invocation_id": owner["invocation_id"],
                "summary_server_config_sha256": service["server_config_sha256"]}

    # Preserve the frozen HTTP body/capture implementation; change its single
    # model guard and transport witness for the separately frozen compactor.
    function = frozen.capture2.install_http_capture
    tree = ast.parse(inspect.getsource(function))
    old = ast.parse("parsed.get('model') != prior.MODEL.split('/', 1)[1]", mode="eval").body
    count = 0
    class ModelGuard(ast.NodeTransformer):
        def visit_Compare(self, node):
            nonlocal count
            if ast.dump(node) == ast.dump(old):
                count += 1
                return ast.parse("parsed.get('model') not in ALLOWED_MODELS", mode="eval").body
            return self.generic_visit(node)
    tree = ModelGuard().visit(tree)
    common.require(count == 1, "Frozen single HTTP model guard changed")
    ast.fix_missing_locations(tree)
    namespace = {**function.__globals__, "ALLOWED_MODELS": allowed, "require_proxy": transport}
    exec(compile(tree, function.__code__.co_filename, "exec"), namespace)
    frozen.capture2.install_http_capture = namespace[function.__name__]

    def context():
        competition = grounded.install_grounded_compaction(_original_context())
        import resum_context
        resum_context.ContextManager = competition
        return competition
    frozen.capture3.install_competition_context = context


def main():
    path = Path(os.environ["GRPO_LAB_GROUNDED_K6_MANIFEST"]).resolve()
    common.require(path.is_relative_to(common.LAB / "experiments"), "Actual collector manifest required")
    manifest = common.load(path)
    binding = common.validate_binding(manifest["binding"])
    output = Path(sys.argv[sys.argv.index("--output-dir") + 1]).resolve()
    matching = [row for row in manifest["episodes"] if Path(row["output_directory"]) == output]
    common.require(len(matching) == 1 and matching[0]["argv"][1:] == sys.argv,
                   "Exact prespecified fresh episode command required")
    common.require(not (output / "result.json").exists(), "Fresh capture required")
    common.train_task(manifest["instance_id"])
    common.service_gate(binding, "acting")
    common.service_gate(binding, "summary")
    install_capture(binding)
    # capture3 -> capture2 -> capture1 preserves original raw capture and runner.
    frozen.capture3.main()


if __name__ == "__main__":
    main()
