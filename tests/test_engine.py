import unittest
from types import SimpleNamespace
import torch
from torch import nn
from llm_sensitivity.engine import batches, evaluate, proxy_scores, perturbed, perturbation_rows, locate, token_nll


class Block(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.attn, self.mlp = nn.Linear(dim, dim), nn.Linear(dim, dim)
    def forward(self, x):
        return x + self.attn(x).tanh() + self.mlp(x).tanh()


class SmallModel(nn.Module):
    """A tiny tied-weight decoder surface for numerical invariants, no download."""
    def __init__(self):
        super().__init__()
        self.transformer = nn.Module()
        self.transformer.wte = nn.Embedding(11, 8)
        self.transformer.wpe = nn.Embedding(12, 8)
        self.transformer.h = nn.ModuleList([Block(8), Block(8)])
        self.dropout = nn.Dropout(.9)
        self.calls = 0
    def forward(self, input_ids, attention_mask):
        self.calls += 1
        x = self.transformer.wte(input_ids) + self.transformer.wpe(torch.arange(input_ids.size(1)))
        for block in self.transformer.h: x = block(x)
        return SimpleNamespace(logits=self.dropout(x) @ self.transformer.wte.weight.T)


class EngineTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1)
        self.model = SmallModel()
        self.payload = {'input_ids': torch.tensor([[1,2,3,0], [4,5,0,0], [2,4,6,8]]),
                        'attention_mask': torch.tensor([[1,1,1,0],[1,1,0,0],[1,1,1,1]])}
        self.data = batches(self.payload, 2)

    def test_ppl_independent_of_batch_partition(self):
        a = evaluate(self.model, batches(self.payload, 1))
        b = evaluate(self.model, batches(self.payload, 3))
        self.assertAlmostEqual(a['nll'], b['nll'], places=5)
        self.assertEqual(a['tokens'], 6)

    def test_padding_targets_are_ignored_but_real_eos_remains(self):
        logits = torch.zeros(1, 4, 3)
        ids = torch.tensor([[1, 0, 0, 0]])
        mask = torch.tensor([[1, 1, 0, 0]])
        loss, count = token_nll(logits, ids, mask)
        logits[0, 1:] = torch.tensor([100., -100., -100.])
        changed, _ = token_nll(logits, ids, mask)
        self.assertEqual(count, 1)
        self.assertEqual(loss.item(), changed.item())

    def test_perturbation_restored_on_exception(self):
        before = {k: v.clone() for k,v in self.model.state_dict().items()}
        with self.assertRaises(RuntimeError):
            with perturbed(self.model, 'embedding:0', 'additive', .1, 4):
                raise RuntimeError('test')
        for k,v in self.model.state_dict().items(): self.assertTrue(torch.equal(v, before[k]))

    def test_shared_backward_and_deterministic_proxy(self):
        units = ['embedding:0', 'block:0', 'block:1']
        scores, cost = proxy_scores(self.model, self.data, units)
        self.assertEqual(self.model.calls, len(self.data))
        self.assertEqual(cost['backward_batches'], len(self.data))
        again, _ = proxy_scores(self.model, self.data, units)
        self.assertEqual(scores, again)

    def test_zero_perturbation(self):
        rows, _ = perturbation_rows(self.model, self.data, ['embedding:0'], 'scaling', 0, runs=1)
        self.assertEqual(rows[0]['delta_ppl'], 0)
        self.assertEqual(rows[0]['top1_flip_rate'], 0)

    def test_fine_output_and_calibration(self):
        rows, info = locate(self.model, self.data, ['embedding:0','block:0','block:1'],
                            coarse_to_fine=True, top_blocks=1, calibrate=1, runs=1)
        self.assertEqual(len(rows), 2)
        self.assertTrue(all(r['unit'].startswith(('block_attn:', 'block_ffn:')) for r in rows))
        self.assertEqual(sum(r['calib_score'] is not None for r in rows), 1)
        self.assertIn('fine_proxy', info['costs'])

    def test_invalid_masks_rejected(self):
        payload = {'input_ids': torch.tensor([[1, 2, 3]]), 'attention_mask': torch.tensor([[0,1,1]])}
        with self.assertRaises(ValueError): batches(payload, 1)


if __name__ == '__main__': unittest.main()
