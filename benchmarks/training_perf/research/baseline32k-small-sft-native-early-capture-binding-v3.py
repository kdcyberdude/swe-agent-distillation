"""Metadata-only retry: exact immutable v2 native capture class and helpers."""
prior=__import__('baseline32k-small-sft-native-early-capture-binding-v2')
Capture,CompletedBeforeClip=prior.Capture,prior.CompletedBeforeClip
tensor_metadata,mask_rows=prior.tensor_metadata,prior.mask_rows
