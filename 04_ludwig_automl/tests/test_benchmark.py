"""Check shared folds, probability semantics, and rejection of stale results.

Run: python -m unittest discover -s tests -v
Framework adapters are replaced here; full framework training requires installation.
"""
import json
from pathlib import Path
import pickle
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

import benchmark
import pipeline


class BenchmarkTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        for module in (pipeline, benchmark):
            patcher = patch.object(module, 'ROOT', self.root)
            patcher.start()
            self.addCleanup(patcher.stop)
        (self.root / 'artifacts').mkdir()
        self.y = np.tile([0, 1], 12)
        self.folds = list(StratifiedKFold(3, shuffle=True, random_state=42).split(self.y, self.y))
        self.data = {
            'train': pd.DataFrame({'PassengerId': [f'{i:04d}_01' for i in range(24)]}),
            'test': pd.DataFrame({'PassengerId': ['0090_01', '0091_01']}),
            'sample_submission': pd.DataFrame({'PassengerId': ['0090_01', '0091_01'],
                                               'Transported': [False, False]}),
            'y': self.y, 'folds': self.folds,
        }
        features = {'x': pd.DataFrame({'row': np.arange(24)}),
                    'test': pd.DataFrame({'row': [24, 25]}), 'cats': []}
        for name, value in [('prepared.pkl', self.data), ('features.pkl', features)]:
            with (self.root / 'artifacts' / name).open('wb') as stream:
                pickle.dump(value, stream)
        self.params = {'prepare': {'seed': 42}, 'benchmark': {'ludwig': {}, 'lightautoml': {}}}

    def fake_fit(self, x, y, valid, valid_y, test, cats, config, seed, folder):
        self.assertFalse(set(x.row) & set(valid.row))
        self.assertEqual(len(x) + len(valid), len(self.y))
        np.testing.assert_array_equal(y, self.y[x.row])
        np.testing.assert_array_equal(valid_y, self.y[valid.row])
        self.assertEqual(seed, 42 + len(self.calls) + 1)
        self.calls.append(valid.row.tolist())
        return valid_y * 0.6 + 0.2, np.array([0.2, 0.8])

    def train_fake(self, name):
        self.calls = []
        with patch.object(benchmark, f'fit_{name}', self.fake_fit):
            benchmark.train(name, self.params)
        self.assertEqual(self.calls, [b.tolist() for _, b in self.folds])

    def test_shared_folds_evaluation_and_stale_artifact_rejection(self):
        for name in ('ludwig', 'lightautoml'):
            self.train_fake(name)
            benchmark.evaluate(name)
            out = self.root / 'results' / 'benchmark' / name
            metrics = json.loads((out / 'metrics.json').read_text())
            self.assertEqual(metrics['oof_accuracy_05'], 1.0)
            self.assertEqual(pd.read_csv(out / 'submission.csv').Transported.tolist(), [False, True])
        # A previous model must not be evaluated against new feature artifacts.
        with (self.root / 'artifacts/features.pkl').open('ab') as stream:
            stream.write(b'changed')
        with self.assertRaisesRegex(ValueError, 'stale'):
            benchmark.evaluate('ludwig')

    def test_rejects_reordered_predictions(self):
        self.train_fake('ludwig')
        path = self.root / 'artifacts/benchmark/ludwig/oof_predictions.csv'
        pd.read_csv(path).iloc[::-1].to_csv(path, index=False)
        with self.assertRaisesRegex(ValueError, 'do not match'):
            benchmark.evaluate('ludwig')

    def test_binary_probability_is_positive_class_not_confidence(self):
        frame = pd.DataFrame({'Transported_probabilities': [[0.9, 0.1], [0.2, 0.8]],
                              'Transported_probability': [0.9, 0.8]})
        np.testing.assert_allclose(benchmark.ludwig_probability(frame, 2), [0.1, 0.8])
        for invalid in ([np.nan], [1.01], [0.2, 0.4]):
            with self.assertRaises(ValueError):
                benchmark.probability(invalid, 1)

    def test_catboost_and_combined_report(self):
        params = {**self.params,
                  'train': {'iterations': 4, 'depth': 2, 'learning_rate': 0.1,
                            'l2_leaf_reg': 5, 'early_stopping_rounds': 2, 'thread_count': 2},
                  'tracking': {'log_every': 2}}
        pipeline.train(params)
        benchmark.evaluate('catboost')
        for name in ('ludwig', 'lightautoml'):
            self.train_fake(name)
            benchmark.evaluate(name)
        benchmark.compare()
        frame = pd.read_csv(self.root / 'results/benchmark/comparison.csv')
        self.assertEqual(set(frame.model), set(benchmark.MODELS))
        self.assertTrue(frame.oof_accuracy_05.is_monotonic_decreasing)
        self.assertTrue((frame.fit_predict_seconds >= 0).all())


if __name__ == '__main__':
    unittest.main()
