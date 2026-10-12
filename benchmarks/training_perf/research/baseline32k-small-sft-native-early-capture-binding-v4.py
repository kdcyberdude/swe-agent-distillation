"""Frozen v3 capture; v4 changes output routing only."""
prior=__import__('baseline32k-small-sft-native-early-capture-binding-v3')
Capture,CompletedBeforeClip=prior.Capture,prior.CompletedBeforeClip
tensor_metadata,mask_rows=prior.tensor_metadata,prior.mask_rows
