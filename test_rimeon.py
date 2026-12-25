"""Run from repository root with python -m unittest -v."""
import json
import unittest
from pathlib import Path
import cv2
import numpy as np
import torch
from core import load, predict, tensor


def read(name):
    return json.loads(Path(name).read_text())


class RimeonTests(unittest.TestCase):
    def test_split_integrity(self):
        rows = read("data.json")
        self.assertEqual(len(set(row[1] for row in rows)), len(rows))
        self.assertEqual(np.bincount([r[3] for r in rows]).tolist(), [855, 32, 60, 194])

    def test_benchmark(self):
        labels = [row[2] for row in read('data.json') if row[3] == 3]
        for runs, correct in [('ad', [33, 32, 51, 36]), ('bc', [40, 31, 51, 49])]:
            first, second = [read(f'{run}.json') for run in runs]
            self.assertEqual(first['pred'], second['pred'])
            for run in (first, second):
                self.assertEqual(run['y'], labels)
                cm = np.zeros((4, 4), dtype=int)
                np.add.at(cm, (labels, run['pred']), 1)
                self.assertEqual(cm.tolist(), run['cm'])
                self.assertEqual(cm.diagonal().tolist(), correct)
                self.assertEqual(np.shape(run['ms']), (5, 194))
                self.assertTrue(np.all(np.array(run['ms']) > 0))

    def test_cpu_inference(self):
        images = [cv2.resize(cv2.imread(f'{n}.png'), (96, 96),
                             interpolation=cv2.INTER_AREA)
                  for n in ('park', 'walker', 'car', 'bike')]
        x = tensor(images)
        for version in ('22', '23'):
            model = load(version)
            self.assertEqual(sum(p.numel() for p in model.parameters()), 117300)
            scores = predict(model, x)
            self.assertEqual(scores.shape, (4, 4))
            if version == '23':
                self.assertEqual(scores.argmax(1).tolist(), [0, 1, 2, 3])
            np.testing.assert_allclose(scores.sum(1), 1, atol=1e-6)
            np.testing.assert_allclose(scores, predict(model, torch.flip(x, [3])), atol=1e-5)
            if version == '23':
                print('Illustrations (class IDs):', scores.argmax(1).tolist())
