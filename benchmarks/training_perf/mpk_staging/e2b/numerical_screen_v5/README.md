# Actual-input persistent operation screen, v5

CPU-ready only. No new MPK callback or model code has been run on a GPU by this
agent. Existing norm/GELU/RoPE strict native-bit gates and linear represented-input
FP64 limits (relativeL2<=0.01 and maxerror/referenceRMS<=0.1) are unchanged.
Linear native-BF16 mismatches are separately reported diagnostics, not silently
promoted to bit equality. This short screen must pass before expensive full-model
qualification; passing does not establish full-model quality or serving speed.

Integration into the primary's next immutable outer-controller version:

1. Add this directory to pinned PYTHONPATH; select
   `worker_extension_cls='capture.E2BNumericalCapture'`. It inherits the original
   v4 `E2BNativePrefillExport` APIs without changing them.
2. Preserve original native control warming and settings. Immediately before
   original call4/case85, invoke `llm.collective_rpc('e2b_numerical_arm')`.
   Execute the unchanged native full request. Require the original fresh native
   target gate, then `rows=llm.collective_rpc('e2b_numerical_take')[0]` in MP0.
   This captures eight read-only original B1 records: layer0/15 preFF norm,
   gate/up and activation; layer0/4 sliding/full Q/K rotary. No prompt changes.
3. Create a SEPARATE fresh common-factory RuntimeBundle using a sealed numerical
   spec (own output/trace directory; same exact source/architecture/backend pins).
   Call `screen.run(rows, config_dict, bundle, new_output_directory)`; finally
   synchronize its existing caller stream and finalize that numerical runtime.
   Full-model generation uses another fresh bundle. Never reuse compiled
   numerical graph as the model graph.
4. The function compiles real registered MPK operations, including dependent
   norm->linear->GELU chains. Every weight is an actual original live native
   tensor. It reuses exact retained actual-input snapshots for layer0/15; their
   original represented BF16 weight hashes must match current live weights.
   No random/synthetic/default model inputs or weights are available.
5. Any failed numerical/native-bit gate aborts before full-model candidate.
   Retain reports, input/output tensors, exact dispatch, generated code and trace.

Native dispatch is a material unresolved dependency until the first admitted
capture: Gemma4MLP uses GeluAndMul. Its `forward_native` explicitly materializes
BF16 GELU before multiply, whereas `forward_cuda` invokes the custom CUDA op.
The v3 MPK MODE6 materializes BF16 before multiply. The capture records actual
`_forward_method.__qualname__`; the screen always requires exact native output.
Both staged and fused FP64 diagnostic formulas are retained as interpretations;
no formula or tolerance is switched to hide a native mismatch. If strict GELU
fails, implement the selected original arithmetic in a NEW versioned callback,
then repeat only affected numerical gates before continuing.

Original cache reuse:
`retained_inventory_v1.json` pins closed GPU1 actual-input report SHA623624ed...
and layer0/layer15 snapshot SHAsd126eda.../0a829812.... Approved CPU Torch
weights_only/map_location=cpu inspection passed, CUDA tripwire active,
0.91seconds/634696KiB RSS. The snapshots contain actual BF16x/native/candidate
and FP64reference, no model weights. No GPU data was loaded during CPU work.

Remaining admission inputs are coordinator-owned: exact queue spec+command,
source/image/dependency pins, live owner/lease/resource checks, shared-memory
launch-budget closure, timeout and artifacts cleanup. Target is physicalGPU1
UUIDGPU-5e863c21-e0f3-44d3-5f6e-806a9e1efb67; GPU6 excluded. Proposed integration
uses the already-needed original case85 control, avoiding a duplicate335-token
native run. This agent requests no autonomous GPU execution.
