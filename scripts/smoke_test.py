"""Exercise actual GPT-2 baseline -> coarse/fine -> calibration on CPU, no download.

Random weights and artificial tokens verify execution only, not scientific quality.
"""
import argparse
from pathlib import Path
import torch
from transformers import GPT2Config, GPT2LMHeadModel
from llm_sensitivity.engine import batches, perturbation_rows, locate, seed_all
from llm_sensitivity.cli import write_csv, write_json
from llm_sensitivity.ranking import evaluate_ranking


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', default='runs/smoke')
    args = parser.parse_args()
    out = Path(args.out)
    seed_all(7)
    torch.set_num_threads(1)
    model = GPT2LMHeadModel(GPT2Config(vocab_size=31, n_positions=16, n_ctx=16, n_embd=16,
                                     n_layer=2, n_head=2, bos_token_id=0, eos_token_id=0))
    payload = {'input_ids': torch.randint(1, 31, (4, 8)), 'attention_mask': torch.ones(4, 8, dtype=torch.long)}
    payload['attention_mask'][0, -3:] = 0
    payload['input_ids'][0, -3:] = 0
    data = batches(payload, 2)
    fine = [f'{kind}:{i}' for i in range(2) for kind in ('block_attn','block_ffn')]
    truth_rows, cost = perturbation_rows(model, data, fine, 'additive', 1e-3, runs=2, seed=100)
    write_csv(out/'metrics.csv', truth_rows)
    rows, info = locate(model, data, ['embedding:0','block:0','block:1'], coarse_to_fine=True,
                        top_blocks=1, calibrate=2, epsilon=1e-3, runs=2, seed=200)
    write_csv(out/'final_rank.csv', rows)
    truth = {u: sum(r['delta_ppl'] for r in truth_rows if f"{r['unit_type']}:{r['unit_id']}" == u)/2 for u in fine}
    metrics = evaluate_ranking({r['unit']:r['fused_score'] for r in rows}, truth, allow_partial=True)
    assert len(rows) == 2 and all(r['unit'].startswith(('block_attn:', 'block_ffn:')) for r in rows)
    write_json(out/'validation.json', {'status':'passed', 'purpose':'execution smoke test; random GPT-2, artificial tokens',
                                       'baseline_cost':cost, 'locator':info, 'evaluation':metrics})
    print(f'GPT-2 CPU smoke test passed -> {out}')


if __name__ == '__main__': main()
