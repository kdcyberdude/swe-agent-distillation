# Correct native Gemma text-head configuration

The765root-only override was rejected before any request because Gemma constructs its language model with config.text_config. Eight CPUcontrols now include exact native config merge/submodel/dtype functions on real CPUPretrainedConfig, reproducing root-only failure and checking a native root+text_config override. All original numerical, runtime/actualprocessor/draft, sampling/cache/output and work-accounting guards remain. Two420sGPUdiagnostics remain unsubmitted until CPUqualification and sourcecheckpoint. No quality orMFU claim.
