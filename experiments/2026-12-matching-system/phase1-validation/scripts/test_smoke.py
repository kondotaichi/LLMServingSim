import unittest

from smoke import cases, compare, config_for


class FakeMemory:
    def __init__(self, pp, vram):
        self.pp = pp
        self.weight = 8 * 1024**3 // pp
        self.npu_mem = round(vram * 1024**3)
        self.mem_for_kv = self.npu_mem - self.weight

    def get_kv(self, tokens):
        return 131072 * tokens // self.pp


class SmokeTest(unittest.TestCase):
    def test_case_matrix(self):
        rows = list(cases())
        self.assertEqual(len(rows), 8)
        for c in rows:
            weak = c["concurrency"] * c["input_tokens"] > c["batch_tokens"]
            strong = c["concurrency"] > c["kv_tokens"] // (c["input_tokens"] + c["output_tokens"])
            self.assertEqual((weak, strong), {
                "none": (False, False), "weak": (True, False),
                "strong": (False, True), "both": (True, True),
            }[c["category"]])
            cluster, meta = config_for(c, FakeMemory)
            self.assertEqual(meta["effective_k"], c["kv_tokens"])
            self.assertEqual(cluster["nodes"][0]["instances"][0]["pp_size"], c["pp"])

    def test_comparison(self):
        c = next(iter(cases()))
        c["effective_k"] = c["kv_tokens"]
        rows = [dict(TTFT="100000000", preempt_count="0", swap_out_count="0",
                     queueing_before_ttft_ns="0", prefill_service_ns="100000000")]
        r = compare(c, rows)
        self.assertEqual(r["sim_mean_ms"], 100.0)
        self.assertEqual(r["status"], "clean")
        self.assertEqual(compare(c, rows, 1)["status"], "preemption_or_swap")


if __name__ == "__main__":
    unittest.main()
