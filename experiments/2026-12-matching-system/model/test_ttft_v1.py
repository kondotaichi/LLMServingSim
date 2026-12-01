import unittest

from ttft_v1 import ALPHA, GAMMA, predict_burst


class ModelTest(unittest.TestCase):
    def predict(self, **kwargs):
        params = dict(pp=1, batch_tokens=4096, kv_tokens=16384,
                      input_tokens=1024, output_tokens=64, concurrency=1)
        return predict_burst(**(params | kwargs))

    def test_single(self):
        p, = self.predict()
        self.assertAlmostEqual(p.ttft_ms, ALPHA * 1024)
        self.assertEqual((p.weak_ms, p.strong_ms), (0, 0))

    def test_batch_boundary_and_partial_batch(self):
        p = self.predict(concurrency=5)
        self.assertEqual(p[3].weak_ms, 0)
        self.assertAlmostEqual(p[4].weak_ms, ALPHA * 4096)
        self.assertAlmostEqual(p[4].prefill_ms, ALPHA * 1024)

    def test_pipeline_interval(self):
        p = self.predict(pp=2, concurrency=5)
        self.assertAlmostEqual(p[4].weak_ms, ALPHA * 4096 / 2)

    def test_capacity_waves(self):
        for pp in (1, 2):
            p = self.predict(pp=pp, concurrency=5, kv_tokens=2176)
            d = GAMMA[pp] * 63
            for actual, expected in zip(p, [0, 0, d, d, 2*d]):
                self.assertAlmostEqual(actual.strong_ms, expected)

    def test_independent_coefficients(self):
        p = self.predict(concurrency=3, kv_tokens=2176, alpha=0.2, gamma=2)
        self.assertAlmostEqual(p[2].prefill_ms, 0.2 * 3072)
        self.assertAlmostEqual(p[2].strong_ms, 126)

    def test_out_of_scope(self):
        for kwargs in (dict(kv_tokens=1024), dict(pp=4),
                       dict(input_tokens=768), dict(output_tokens=65),
                       dict(alpha=float("nan")), dict(concurrency=0)):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.predict(**kwargs)


if __name__ == "__main__":
    unittest.main()
