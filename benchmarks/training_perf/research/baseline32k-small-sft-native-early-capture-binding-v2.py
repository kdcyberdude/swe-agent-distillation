"""V1 capture unchanged, with deadline/stop exceptions escaping archive handlers."""
prior=__import__('baseline32k-small-sft-native-early-capture-binding-v1')
CompletedBeforeClip=prior.CompletedBeforeClip
tensor_metadata,mask_rows=prior.tensor_metadata,prior.mask_rows

class Capture(prior.Capture):
    def error(self,error):
        if isinstance(error,(TimeoutError,KeyboardInterrupt,SystemExit)):
            raise error
        return super().error(error)
