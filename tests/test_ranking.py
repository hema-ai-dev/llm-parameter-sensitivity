import unittest
from llm_sensitivity.ranking import canonical_unit, average_ranks, spearman, evaluate_ranking, fuse_scores


class RankingTests(unittest.TestCase):
    def test_embedding_alias(self):
        self.assertEqual(canonical_unit('embedding:-1'), 'embedding:0')
        with self.assertRaises(ValueError): canonical_unit('embedding:2')

    def test_ties_use_average_ranks(self):
        self.assertEqual(average_ranks([3, 1, 1]), [3, 1.5, 1.5])
        self.assertAlmostEqual(spearman([3, 1, 1], [3, 1, 2]), 0.866025403784)
        self.assertIsNone(spearman([1, 1], [2, 3]))

    def test_reject_different_universes(self):
        with self.assertRaises(ValueError): evaluate_ranking({'a': 1}, {'a': 1, 'b': 2})

    def test_partial_recall_counts_missing_units(self):
        result = evaluate_ranking({'a': 1}, {'a': 2, 'b': 1}, ks=(2,), allow_partial=True)
        self.assertEqual(result['recall@2'], 0.5)
        self.assertLess(result['ndcg@2'], 1)
        self.assertEqual(result['coverage'], 0.5)

    def test_perfect_and_reversed(self):
        truth = {'a': 3, 'b': 2, 'c': 1}
        self.assertEqual(evaluate_ranking(truth, truth)['ndcg@3'], 1)
        result = evaluate_ranking({'a': 1, 'b': 2, 'c': 3}, truth)
        self.assertAlmostEqual(result['spearman_selected'], -1)

    def test_fusion_endpoints_and_ties(self):
        scores = fuse_scores({'a': 5, 'b': 5, 'c': 1}, {'a': 2, 'b': 1}, alpha=1)
        self.assertEqual(scores['a'], scores['b'])
        self.assertGreater(scores['b'], scores['c'])


if __name__ == '__main__': unittest.main()
