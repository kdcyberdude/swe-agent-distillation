import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest

import torch


ADAPTER = (Path(__file__).resolve().parents[1] /
           "adapters/vllm30_v2_resident_identity_v3.py")
SPEC = importlib.util.spec_from_file_location("resident_identity", ADAPTER)
witness = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = witness
SPEC.loader.exec_module(witness)
VLLM = Path(__file__).resolve().parents[2] / "benchmarks/.venv/lib/python3.12/site-packages/vllm"


def typed(module, name, **attrs):
    instance = type(name, (), {"__module__": module})()
    instance.__dict__.update(attrs)
    return instance


def fixture(rank=0):
    layer_index = rank * 20
    prefix = f"model.language_model.layers.{layer_index}."
    names = (prefix + "input_layernorm.weight",
             prefix + "post_attention_layernorm.weight",
             prefix + "self_attn.o_proj.weight_shape")
    _, selected = witness.selected_safetensors(witness.WEIGHTS, names)
    norm1 = torch.nn.Parameter(torch.frombuffer(bytearray(selected[names[0]]["bytes"]), dtype=torch.bfloat16).clone())
    norm2 = torch.nn.Parameter(torch.frombuffer(bytearray(selected[names[1]]["bytes"]), dtype=torch.bfloat16).clone())
    shape = torch.frombuffer(bytearray(selected[names[2]]["bytes"]), dtype=torch.int64).clone()
    quant_module = "vllm.model_executor.layers.quantization.compressed_tensors"
    scheme = typed(quant_module + ".schemes.compressed_tensors_wNa16", "CompressedTensorsWNA16",
                   kernel=typed("vllm.model_executor.kernels.linear.mixed_precision.marlin",
                                "MarlinLinearKernel"), num_bits=4, group_size=32, symmetric=True)
    projection = typed("vllm.model_executor.layers.linear", "RowParallelLinear",
                       weight_shape=shape, weight_packed=torch.zeros(4, dtype=torch.int32),
                       weight_scale=torch.zeros(4, dtype=torch.bfloat16), scheme=scheme,
                       quant_method=typed(quant_module + ".compressed_tensors",
                                          "CompressedTensorsLinearMethod"))
    layer = typed("vllm.model_executor.models.gemma4", "Gemma4DecoderLayer",
                  input_layernorm=typed("vllm.model_executor.layers.layernorm", "RMSNorm", weight=norm1),
                  post_attention_layernorm=typed("vllm.model_executor.layers.layernorm", "RMSNorm", weight=norm2),
                  self_attn=typed("vllm.model_executor.models.gemma4", "Gemma4Attention", o_proj=projection))
    layers = [None] * 60
    layers[layer_index] = layer
    text = typed("vllm.model_executor.models.gemma4", "Gemma4Model",
                 start_layer=layer_index, end_layer=layer_index + 20, layers=layers)
    language_model = typed("vllm.model_executor.models.gemma4", "Gemma4ForCausalLM", model=text)
    model = typed("vllm.model_executor.models.gemma4_mm", "Gemma4ForConditionalGeneration", language_model=language_model)
    hf = typed("transformers.models.gemma4.configuration_gemma4", "Gemma4Config",
               architectures=["Gemma4ForConditionalGeneration"], model_type="gemma4",
               quantization_config={"format": "pack-quantized"})
    model_cfg = typed("vllm.config", "ModelConfig", model=str(witness.CHECKPOINT),
                      max_model_len=65536, hf_config=hf)
    cfg = typed("vllm.config", "VllmConfig", model_config=model_cfg,
                parallel_config=typed("vllm.config", "ParallelConfig", pipeline_parallel_size=3,
                                      tensor_parallel_size=1),
                lora_config=typed("vllm.config", "LoRAConfig", max_lora_rank=32),
                load_config=typed("vllm.config", "LoadConfig", load_format="auto"),
                quant_config=typed(quant_module + ".compressed_tensors", "CompressedTensorsConfig",
                                   get_name=lambda: "compressed-tensors"))
    return typed("vllm.v1.worker.gpu.model_runner", "GPUModelRunner", vllm_config=cfg,
                 model=model, lora_manager=typed("vllm.lora.worker_manager",
                                                 "LRUCacheWorkerLoRAManager",
                                                 list_adapters=lambda: set()))


class ResidentIdentityTests(unittest.TestCase):
    def test_selected_bytes_tie_each_pp_stage_to_local_file(self):
        for rank in range(3):
            with self.subTest(rank=rank):
                record = witness.capture_base_resident(fixture(rank), pp_rank=rank,
                                                       vllm_root=VLLM, require_cuda=False)
                self.assertEqual(record["pp_layers"], [20 * rank, 20 * (rank + 1)])
                self.assertEqual(record["model_class"], "vllm.model_executor.models.gemma4_mm.Gemma4ForConditionalGeneration")
                self.assertEqual(record["quant_config_name"], "compressed-tensors")
                self.assertTrue(all(x["resident_name"].startswith("language_model.model.") for x in record["selected_tensors"]))
                self.assertEqual(len(record["selected_tensors"]), 3)
                self.assertTrue(all(x["byte_equal"] for x in record["selected_tensors"]))
                self.assertEqual([x["requires_grad"] for x in record["selected_tensors"]],
                                 [True, True, False])
                self.assertFalse(record["packed_requires_grad"])
                self.assertFalse(record["scale_requires_grad"])
                self.assertFalse(record["weight_shape_requires_grad"])
                self.assertEqual(set(record["quant_samples"]), {"packed", "scale"})
                self.assertFalse(record["full_resident_weight_equivalence_verified"])

    def test_wrong_outer_inner_and_quant_classes_are_attributable(self):
        runner = fixture()
        runner.model = runner.model.language_model
        with self.assertRaisesRegex(witness.ResidentGuardError, "outer_model_class"):
            witness.capture_base_resident(runner, pp_rank=0, vllm_root=VLLM,
                                          require_cuda=False)
        runner = fixture()
        runner.model.language_model = typed("bad", "WrongInner")
        with self.assertRaisesRegex(witness.ResidentGuardError, "language_model_class"):
            witness.capture_base_resident(runner, pp_rank=0, vllm_root=VLLM,
                                          require_cuda=False)
        runner = fixture()
        runner.model.language_model.model = typed("bad", "WrongText")
        with self.assertRaisesRegex(witness.ResidentGuardError, "text_model_class"):
            witness.capture_base_resident(runner, pp_rank=0, vllm_root=VLLM,
                                          require_cuda=False)
        runner = fixture()
        runner.vllm_config.quant_config = typed("bad", "WrongQuant")
        with self.assertRaisesRegex(witness.ResidentGuardError, "quant_config_class"):
            witness.capture_base_resident(runner, pp_rank=0, vllm_root=VLLM,
                                          require_cuda=False)

    def test_one_changed_resident_byte_rejected(self):
        runner = fixture()
        with torch.no_grad():
            runner.model.language_model.model.layers[0].input_layernorm.weight[0] += 1
        with self.assertRaisesRegex(ValueError, "resident tensor bytes differ"):
            witness.capture_base_resident(runner, pp_rank=0, vllm_root=VLLM,
                                          require_cuda=False)

    def test_wrong_pp_partition_rejected(self):
        with self.assertRaisesRegex(ValueError, "PP partition"):
            witness.capture_base_resident(fixture(), pp_rank=1, vllm_root=VLLM,
                                          require_cuda=False)

    def test_wrong_quant_structure_rejected(self):
        runner = fixture()
        runner.model.language_model.model.layers[0].self_attn.o_proj.scheme.group_size = 64
        with self.assertRaisesRegex(ValueError, "compressed W4A16"):
            witness.capture_base_resident(runner, pp_rank=0, vllm_root=VLLM,
                                          require_cuda=False)
        runner = fixture()
        runner.model.language_model.model.layers[0].self_attn.o_proj.scheme.kernel = typed(
            "bad", "WrongKernel")
        with self.assertRaisesRegex(ValueError, "compressed W4A16"):
            witness.capture_base_resident(runner, pp_rank=0, vllm_root=VLLM,
                                          require_cuda=False)

    def test_source_backed_parameter_flags_fail_on_drift(self):
        runner = fixture()
        runner.model.language_model.model.layers[0].input_layernorm.weight.requires_grad_(False)
        with self.assertRaisesRegex(ValueError, "selected serving parameter flag"):
            witness.capture_base_resident(runner, pp_rank=0, vllm_root=VLLM,
                                          require_cuda=False)
        for name in ("weight_packed", "weight_scale", "weight_shape"):
            with self.subTest(name=name):
                runner = fixture()
                projection = runner.model.language_model.model.layers[0].self_attn.o_proj
                tensor = getattr(projection, name)
                setattr(projection, name, typed("fixture", "BadParameter",
                                                dtype=tensor.dtype, shape=tensor.shape,
                                                requires_grad=True, numel=tensor.numel,
                                                device=tensor.device))
                expected_error = ("selected serving parameter flag" if name == "weight_shape"
                                  else "compressed W4A16")
                with self.assertRaisesRegex(ValueError, expected_error):
                    witness.capture_base_resident(runner, pp_rank=0, vllm_root=VLLM,
                                                  require_cuda=False)

    def test_post_request_rechecks_live_selected_bytes(self):
        runner = fixture()
        before = witness.capture_base_resident(runner, pp_rank=0, vllm_root=VLLM,
                                               require_cuda=False)
        post = witness.capture_after_request(runner, pp_rank=0, before=before,
                                             vllm_root=VLLM, require_cuda=False)
        self.assertTrue(post["selected_base_identity_unchanged"])
        with torch.no_grad():
            runner.model.language_model.model.layers[0].post_attention_layernorm.weight[0] += 1
        with self.assertRaisesRegex(ValueError, "resident tensor bytes differ"):
            witness.capture_after_request(runner, pp_rank=0, before=before,
                                          vllm_root=VLLM, require_cuda=False)

    def test_dummy_load_rejected(self):
        runner = fixture()
        runner.vllm_config.load_config.load_format = "dummy"
        with self.assertRaisesRegex(ValueError, "configuration differs"):
            witness.capture_base_resident(runner, pp_rank=0, vllm_root=VLLM,
                                          require_cuda=False)

    def test_loaded_adapter_and_nonzero_request_rejected(self):
        runner = fixture()
        runner.lora_manager.list_adapters = lambda: {1}
        with self.assertRaisesRegex(ValueError, "no loaded LoRA"):
            witness.capture_base_resident(runner, pp_rank=0, vllm_root=VLLM,
                                          require_cuda=False)
        witness.require_base_request(typed("fixture", "Request", lora_request=None))
        with self.assertRaisesRegex(ValueError, "has a LoRA"):
            witness.require_base_request(typed("fixture", "Request", lora_request=object()))

    def test_unlisted_source_tensor_rejected(self):
        with self.assertRaisesRegex(ValueError, "tensor missing"):
            witness.selected_safetensors(witness.WEIGHTS, ("missing",))

    def test_require_cuda_does_not_mislabel_cpu_fixture_as_live(self):
        with self.assertRaisesRegex(ValueError, "not on GPU"):
            witness.capture_base_resident(fixture(), pp_rank=0, vllm_root=VLLM)

    def test_create_only_receipt(self):
        with tempfile.TemporaryDirectory() as directory:
            first = witness.write_receipt(Path(directory), 0, {"policy_version": "base"})
            self.assertEqual(first.read_text(), '{"policy_version":"base"}\n')
            with self.assertRaises(FileExistsError):
                witness.write_receipt(Path(directory), 0, {"policy_version": "base"})

    def test_source_pin_drift_rejected(self):
        relative = next(iter(witness.VLLM_PINS))
        original = witness.VLLM_PINS[relative]
        try:
            witness.VLLM_PINS[relative] = "0" * 64
            with self.assertRaisesRegex(ValueError, "installed vLLM source changed"):
                witness.check_small_source_pins(VLLM)
        finally:
            witness.VLLM_PINS[relative] = original


if __name__ == "__main__":
    unittest.main()
