"""CPU metadata/alias guards; allocate only meta tensors for full vocabulary."""
from types import SimpleNamespace as NS
import unittest

import torch

from inference_31b_mtp_embedding import share_native_embedding


class NativeEmbeddingSharing(unittest.TestCase):
    def fixture(self):
        target_embedding=torch.nn.Embedding(262144,5376,device='meta',dtype=torch.bfloat16)
        draft_embedding=torch.nn.Embedding(262144,1024,device='meta',dtype=torch.bfloat16)
        head=torch.nn.Linear(1024,262144,bias=False,device='meta',dtype=torch.bfloat16)
        head.weight=draft_embedding.weight
        draft=NS(model=NS(backbone_hidden_size=5376,hidden_size=1024,vocab_size=262144,embed_tokens=draft_embedding),lm_head=head)
        target=NS(model=NS(config=NS(hidden_size=5376,num_hidden_layers=60),embed_tokens=target_embedding))
        return draft,target

    def test_exact_native_embedding_object_and_draft_head_are_preserved(self):
        draft,target=self.fixture();original_head=draft.lm_head;weight=original_head.weight
        result=share_native_embedding(draft,target)
        self.assertIs(draft.model.embed_tokens,target.model.embed_tokens)
        self.assertIs(draft.lm_head,original_head);self.assertIs(draft.lm_head.weight,weight)
        self.assertEqual(result['extra_embedding_weight_bytes'],0)
        self.assertEqual(result['target_embedding_shape'],[262144,5376])
        self.assertTrue(result['assistant_own_output_head_preserved'])

    def test_wrong_backbone_rejected_before_mutation(self):
        draft,target=self.fixture();old=draft.model.embed_tokens;draft.model.backbone_hidden_size=1024
        with self.assertRaises(ValueError):share_native_embedding(draft,target)
        self.assertIs(draft.model.embed_tokens,old)

    def test_wrong_dtype_rejected_before_mutation(self):
        draft,target=self.fixture();old=draft.model.embed_tokens
        target.model.embed_tokens.weight=torch.nn.Parameter(torch.empty(262144,5376,device='meta',dtype=torch.float16))
        with self.assertRaises(ValueError):share_native_embedding(draft,target)
        self.assertIs(draft.model.embed_tokens,old)

    def test_incomplete_vocabulary_rejected(self):
        draft,target=self.fixture();target.model.embed_tokens=torch.nn.Embedding(128,5376,device='meta',dtype=torch.bfloat16)
        with self.assertRaises(ValueError):share_native_embedding(draft,target)

    def test_noncontiguous_target_layout_rejected(self):
        draft,target=self.fixture()
        target.model.embed_tokens.weight=torch.nn.Parameter(torch.empty(5376,262144,device='meta',dtype=torch.bfloat16).t())
        with self.assertRaises(ValueError):share_native_embedding(draft,target)

    def test_repeated_binding_rejected(self):
        draft,target=self.fixture();share_native_embedding(draft,target)
        with self.assertRaises(ValueError):share_native_embedding(draft,target)


if __name__=='__main__':
    torch.set_num_threads(1);unittest.main()
