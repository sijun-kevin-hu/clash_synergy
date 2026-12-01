import copy
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from torch import nn

from models.augmentation import swap_sides
from models.independent_deck import IndependentDeckNet, count_parameters
from models.interaction_deck import InteractionDeckNet, match_independent_capacity
from models.predict_independent_deck import predict, load_checkpoint
from models.train_independent_deck import fit_player_stat_transform, raw_player_stats, transform_player_stats, load_matches
from tests.test_independent_deck import tiny_dataset, write_matches

ROOT = Path(__file__).resolve().parents[1]


class InteractionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_all_modes_invariant_and_differentiable(self):
        torch.manual_seed(8)
        ids, levels = torch.randint(0, 20, (3, 2, 8)), torch.rand(3, 2, 8)
        shuffled_ids, shuffled_levels = ids.clone(), levels.clone()
        for side in (0, 1):
            order = torch.randperm(8)
            shuffled_ids[:, side] = ids[:, side, order]
            shuffled_levels[:, side] = levels[:, side, order]
        for mode in ('independent', 'self', 'cross', 'full'):
            for stats_dim in (0, 9):
                with self.subTest(mode=mode, stats_dim=stats_dim):
                    model = InteractionDeckNet(vocab_size=20, embed_dim=8, encoder_hidden=16,
                        encoder_out=8, mlp_hidden=8, attention_heads=2, ff_hidden=16,
                        attention_mode=mode, player_stat_dim=stats_dim, dropout=0.1).eval()
                    stats = torch.randn(3, stats_dim) if stats_dim else None
                    output = model(ids, levels, stats)
                    torch.testing.assert_close(output, model(shuffled_ids, shuffled_levels, stats), atol=1e-6, rtol=1e-5)
                    self.assertEqual(tuple(output.shape), (3,))
                    nn.BCEWithLogitsLoss()(output, torch.tensor([0., 1., 0.])).backward()
                    for name, parameter in model.named_parameters():
                        self.assertIsNotNone(parameter.grad, name)
                        self.assertTrue(torch.isfinite(parameter.grad).all(), name)
                    self.assertEqual(bool(model.self_blocks), mode in ('self', 'full'))
                    self.assertEqual(bool(model.cross_blocks), mode in ('cross', 'full'))

    def test_independent_is_unchanged_and_cross_reads_opponent(self):
        kwargs = dict(vocab_size=20, embed_dim=8, encoder_hidden=8, encoder_out=8, mlp_hidden=8, dropout=0.)
        baseline = IndependentDeckNet(**kwargs).eval()
        independent = InteractionDeckNet(**kwargs, attention_mode='independent', attention_heads=2)
        independent.load_state_dict(baseline.state_dict())
        ids, levels = torch.randint(0, 20, (2, 2, 8)), torch.rand(2, 2, 8)
        torch.testing.assert_close(baseline(ids, levels), independent(ids, levels))
        changed = ids.clone(); changed[:, 1] = (changed[:, 1] + 1) % 20
        for mode in ('self', 'cross', 'full'):
            model = InteractionDeckNet(**kwargs, attention_mode=mode, attention_heads=2).eval()
            first = model.encode_decks(ids, levels)[0]
            altered = model.encode_decks(changed, levels)[0]
            if mode == 'self':
                torch.testing.assert_close(first, altered)
            else:
                self.assertGreater((first - altered).abs().max().item(), 1e-6)

    def test_parameter_match_both_feature_modes(self):
        for stat_dim in (0, 9):
            architecture = dict(vocab_size=124, embed_dim=32, encoder_hidden=64,
                encoder_out=64, mlp_hidden=64, dropout=.1, player_stat_dim=stat_dim)
            attention = dict(attention_heads=4, attention_layers=1, ff_hidden=128)
            matched, target = match_independent_capacity(architecture, attention)
            actual = count_parameters(IndependentDeckNet(**matched))
            self.assertLessEqual(abs(actual - target) / target, .1)
            self.assertGreater(matched['mlp_hidden'], architecture['mlp_hidden'])

    def test_swap_matches_raw_preprocessing_and_is_involution(self):
        rows = tiny_dataset()[:4]
        rows[0]['p1']['prior_observed_win_rate'] = None
        rows[1]['p2']['prior_observed_win_rate'] = None
        rows[2]['p1']['starting_trophies'] = 9000
        rows[3]['p2']['prior_observed_games'] = 90
        raw = np.stack([raw_player_stats(row) for row in rows])
        transform = fit_player_stat_transform(raw, np.ones(4, dtype=bool))
        normalized = torch.from_numpy(transform_player_stats(raw, transform))
        ids, levels, labels = torch.randint(0, 20, (4, 2, 8)), torch.rand(4, 2, 8), torch.tensor([0., 1., 0., 1.])
        swapped = swap_sides(ids, levels, labels, normalized, transform)
        expected_rows = copy.deepcopy(rows)
        for row in expected_rows:
            row['p1'], row['p2'] = row['p2'], row['p1']
        expected = transform_player_stats(np.stack([raw_player_stats(row) for row in expected_rows]), transform)
        np.testing.assert_allclose(swapped[3], expected, atol=1e-5)
        restored = swap_sides(*swapped[:3], swapped[3], transform)
        for before, after in zip((ids, levels, labels, normalized), restored):
            torch.testing.assert_close(before, after, atol=1e-5, rtol=1e-5)
        deck_only = swap_sides(ids, levels, labels)
        self.assertIsNone(deck_only[3])
        torch.testing.assert_close(deck_only[2], 1-labels)

    def test_training_and_shared_inference_all_modes(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / 'matches.jsonl'; rows = tiny_dataset(); write_matches(source, rows)
            for mode in ('independent', 'self', 'cross', 'full'):
                for features in ('deck-only', 'with-player-stats'):
                    with self.subTest(mode=mode, features=features):
                        output = root / mode / features
                        command = [sys.executable, str(ROOT / 'models/train_independent_deck.py'),
                            '--input', str(source), '--output-dir', str(root / mode),
                            '--features', features, '--attention', mode, '--epochs', '2',
                            '--batch-size', '8', '--threads', '1', '--encoder-out', '8',
                            '--encoder-hidden', '8', '--embed-dim', '8', '--mlp-hidden', '8',
                            '--ff-hidden', '16', '--attention-heads', '2']
                        if mode == 'independent': command.append('--match-full-parameters')
                        run = subprocess.run(command, capture_output=True, text=True)
                        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
                        model, config = load_checkpoint(output, torch.device('cpu'))
                        report = json.loads((output / 'metrics.json').read_text())
                        self.assertNotIn('test', report)
                        self.assertTrue(report['side_swap'])
                        self.assertEqual(config['parameter_count'], count_parameters(model))
                        scored = predict(output, [rows[12]], device=torch.device('cpu'))
                        self.assertTrue(np.isfinite(scored['p1_win_probability']).all())

    def test_chronology_and_equal_time_boundary_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / 'matches.jsonl'
            rows = tiny_dataset()
            rows[12]['battle_time'] = rows[0]['battle_time']
            write_matches(source, rows)
            with self.assertRaisesRegex(ValueError, 'equal-time'):
                load_matches(source, 'deck-only', False)
            rows = tiny_dataset(); rows.reverse(); write_matches(source, rows)
            with self.assertRaisesRegex(ValueError, 'chronological'):
                load_matches(source, 'deck-only', False)

    def test_invalid_attention_sizes(self):
        for settings in ({'attention_mode': 'bad'}, {'attention_heads': 3}, {'attention_layers': 0}):
            with self.assertRaises(ValueError):
                InteractionDeckNet(vocab_size=10, **settings)


if __name__ == '__main__':
    unittest.main()
