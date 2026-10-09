# Held original large-SFT gate/up grouped-output training pair

Both arms retain the qualified immutable CPU layout cache, original row initializer, six updates, Adam, masks/inputs/precision, LoRA and410dense frozen FSDP owners. Candidate alone reuses the unused contiguous gate/up base-output sibling inside one explicit original TextMLP X-tile generation. Original native Marlin arithmetic/slices and saved-dense-W input VJP remain percall. q/k/v/o/down are unchanged.

The private TextMLP function brackets the original gate→activation→up→multiply expression before down. It binds existing recomputed wrappers' `_original_forward` on60layers without changing params/modules/state keys. Checkpoint early-stop or failure clears immediately and rethrows the original exception; the next generation starts empty. Original files remain byte-stable. Candidate retains at most44,040,192B unused sibling; the original transient fullY can be88,080,384B.

CPU source proof passed using virtual values and an actual compiled original native-function route: sixty-layer installation, control recomputation/candidate hit, input-version miss, outside-generation delegation, interrupted lifecycle and exact method cleanup. These checks import no framework or fixture. Actual CUDA training input identities/cache hits and gradient/state equivalence remain pending. Prior operation52.77% is only forward-operation evidence.3.31–5.53s Marlin sums overlap other work and are not exposed savings.

Files: `sft31-current-grouped-training-binding-resume-20261009-{helper,reuse-helper,worker,controller}-v1.py`, preparation/manifest/source-proof-v1.json and CPU-source-proof-v1.py. Manifest is default off, environment={}, held for root. Root may create exact admitted-plan-v1.json by changing only flags/source overlay/hold reason and adding its pinned review, then manifest overlay all AP sources+AP SHA. Worker protects every other preparation field and checks the full closure.

Root command after admission is the manifest command:

```
/home/kd/Desktop/proj/gemma_swe/benchmarks/.venv/bin/python /home/kd/Desktop/proj/gemma_swe/benchmarks/training_perf/research/sft31-current-grouped-training-binding-resume-20261009-controller-v1.py --run --plan /home/kd/Desktop/proj/gemma_swe/benchmarks/training_perf/research/sft31-current-grouped-training-binding-resume-20261009-admitted-plan-v1.json --output '{output}'
```

Use the existing queue with one exclusive0–5 performance lease, CPU24/math4/RAM208GiB, original22/30GiB card caps,600s perrank/630s perchild/1380s controller/1440s queue and2GiB outputs. Candidate then control uses inherited checkpoint conditioning and original no-quality-forward argv. Parent owns live leases, source checks, quiet window and dispatch. No outside GPU probe/browser/watcher build/CPU hashing or storage work during the comparison.

Retain each arm rankN.result.json, row-only-initializer-rankN.json, layout-reuse-rankN.json and grouped-training-binding-rankN.json; original gradient/Adam/trajectory/terminal tensors and all controller/lease/time/board-energy receipts. New grouped receipt records warmup+training aggregate calls/hits/lifecycle and first12scalar identity pairs; no per-update hit breakdown is invented. Required source/cache/gradient/fullstate/earnedpilot/isolation joins must precede promotion. A new thin CPU reader should reuse current readout semantics with explicit both-arms CPU cache and new grouped receipts, never silently relax its old candidate-only admission.

Compare fresh matching loop and child scopes; useful MFU is useful FLOPs/nominal BF16 capacity proxy. DRAM/PCIe rates and time to equivalent quality are unknown. No best/MFU/quality/hardware-limit promotion from operation or source proof. Sustained >50% useful MFU over productive hours remains the goal; this bounded pair screens one concrete unchanged-arithmetic contribution.
