"""Hand-computed mechanism tests and archived snapshot integrity checks."""
import copy
from dataclasses import FrozenInstanceError, asdict, replace
import json
from pathlib import Path
import tempfile
import unittest

from snapshot_ttft import (Coefficients, Completion, Unsupported, normalize_snapshot,
                           predict, read_decision_prefix, rounded)
from evaluate_snapshot_ttft import analyze, batch_diagnostic, frozen_coefficients, metrics


COEFF = Coefficients(1.0, 10.0, 10.0)


def request(i=0, length=32, output=2, computed=0, ready=0):
    return dict(id=i, input_tokens=length, output_tokens=output, computed_tokens=computed,
                prefill=computed < length, arrival_ns=0, kv_ready_ns=ready,
                evicted=False, swap_state=None, recompute_target_tokens=0)


def fixture(waiting=(), running=(), amounts=(), now=5000000, capacity=128, budget=32,
            target_length=16, target_output=2, start=0):
    q = dict(amounts)
    used = sum(rounded(r["computed_tokens"]+q.get(r["id"], 0), 16) for r in (*running, *waiting))
    batches = [dict(batch_id=0, start_ns=start, fired=[0], ended=[],
                    total_tokens=sum(q.values()), num_prefill=sum(r["prefill"] for r in running),
                    num_decode=sum(not r["prefill"] for r in running), kv_bytes=0,
                    scheduled_tokens={str(i): n for i, n in amounts}, requests=list(running))] if running else []
    return dict(schema="matching09a_v1", target_id=9, input_tokens=target_length,
                output_tokens=target_length+target_output, decision_ns=now, nominal_arrival_ns=0,
                instances=[dict(instance_id=0, pp=1, tp=1, batch_tokens=budget, max_num_seqs=128,
                    first_npu=0, capacity_bytes=1000+capacity, used_bytes=1000+used,
                    free_bytes=capacity-used, weight_bytes=1000, kv_budget_bytes=capacity,
                    kv_bytes_per_token=1, prefix_caching=False, cpu_kv_swap=False,
                    chunked_prefill=True, future_queued_count=0, waiting=list(waiting), inflight=batches)])


class AdapterTests(unittest.TestCase):
    def test_target_length_v1_v2(self):
        a = fixture()
        b = copy.deepcopy(a)
        b.update(schema="matching09a_v2", output_tokens=2)
        self.assertEqual(normalize_snapshot(a).target, normalize_snapshot(b).target)

    def test_boundary_applies_delta_once_without_mutation(self):
        raw = fixture(running=[request()], amounts=[(0, 16)])
        original = copy.deepcopy(raw)
        event = Completion(0, 1, raw["decision_ns"])
        a = normalize_snapshot(raw, event)
        self.assertEqual(a.requests[0].computed, 16)
        self.assertEqual(a.raw_requests[0].computed, 0)
        self.assertIsNone(a.inflight)
        self.assertEqual(a.snapshot_phase, "post_completion_boundary_adapted")
        self.assertEqual(a.observed_completion, event)
        self.assertEqual(a, normalize_snapshot(raw, event))
        self.assertEqual(raw, original)
        with self.assertRaises(FrozenInstanceError):
            a.requests[0].computed = 20
        with self.assertRaisesRegex(Unsupported, "duplicate_boundary"):
            normalize_snapshot(raw, event, phase="post_events")

    def test_boundary_o1_releases_and_pool_precedes_waiting(self):
        raw = fixture(running=[request(0, 16, 1), request(1)], amounts=[(0, 16), (1, 16)],
                      waiting=[request(2)])
        s = normalize_snapshot(raw, Completion(0, 1, raw["decision_ns"]))
        self.assertEqual(s.boundary_completed, (0,))
        self.assertEqual(s.queue, (1, 2))
        self.assertEqual(sum(rounded(r.computed, 16) for r in s.requests), 16)

    def test_bad_or_future_boundary(self):
        raw = fixture(running=[request()], amounts=[(0, 16)])
        for event in (None, Completion(1, 1, 5000000), Completion(0, 2, 5000000),
                      Completion(0, 1, 5000001), Completion(0, 1, 4999999)):
            with self.subTest(event=event), self.assertRaisesRegex(Unsupported, "unsupported_boundary"):
                normalize_snapshot(raw, event)

    def test_stops_reading_at_snapshot(self):
        raw = fixture()
        def lines():
            yield "[Controller] INFO NPU[0] iteration 1 finished, 5000000 cycles\n"
            yield "[Router] MATCHING_09A "+json.dumps(raw)+"\n"
            raise AssertionError("Future outcome read")
        got, event = read_decision_prefix(lines())
        self.assertEqual(got, raw)
        self.assertEqual(event, Completion(0, 1, 5000000))

    def test_no_future_completion_backfill(self):
        raw = fixture(running=[request()], amounts=[(0, 16)])
        lines = ["MATCHING_09A "+json.dumps(raw),
                 "[Controller] NPU[0] iteration 1 finished, 5000000 cycles"]
        got, event = read_decision_prefix(lines)
        self.assertIsNone(event)
        with self.assertRaisesRegex(Unsupported, "unsupported_boundary"):
            normalize_snapshot(got, event)

    def test_rejects_memory_mismatch(self):
        raw = fixture(waiting=[request(computed=16)])
        raw["instances"][0]["used_bytes"] += 16
        with self.assertRaisesRegex(Unsupported, "inconsistent_memory"):
            normalize_snapshot(raw)

    def test_invalid_domains(self):
        edits = [("pp", 2, "unsupported_parallelism"), ("tp", 2, "unsupported_parallelism"),
                 ("future_queued_count", 1, "unknown_future_queue"),
                 ("prefix_caching", True, "unsupported_scheduler_mode"),
                 ("cpu_kv_swap", True, "unsupported_scheduler_mode"),
                 ("chunked_prefill", False, "unsupported_scheduler_mode")]
        for field, value, reason in edits:
            raw = fixture()
            raw["instances"][0][field] = value
            with self.subTest(field=field), self.assertRaisesRegex(Unsupported, reason):
                normalize_snapshot(raw)

    def test_duplicate_and_target_ids(self):
        for waiting, reason in (([request(), request()], "duplicate_request"),
                                ([request(9)], "target_already_present")):
            with self.assertRaisesRegex(Unsupported, reason):
                normalize_snapshot(fixture(waiting=waiting))

    def test_evicted_progress_and_recompute(self):
        for field, value in (("evicted", True), ("swap_state", "swapping_out"), ("recompute_target_tokens", 16)):
            r = request()
            r[field] = value
            with self.assertRaisesRegex(Unsupported, "unsupported_eviction_or_swap"):
                normalize_snapshot(fixture(waiting=[r]))

    def test_invalid_scheduled_chunk(self):
        raw = fixture(running=[request(length=16)], amounts=[(0, 17)])
        with self.assertRaisesRegex(Unsupported, "invalid_scheduled_tokens"):
            normalize_snapshot(raw, phase="post_events")

    def test_rejects_missing_schema_and_threshold(self):
        with self.assertRaisesRegex(Unsupported, "invalid_schema"):
            normalize_snapshot({})
        with self.assertRaisesRegex(Unsupported, "unsupported_scheduler_config"):
            normalize_snapshot(fixture(), long_prefill_threshold=4)


class PredictorTests(unittest.TestCase):
    def test_empty_target_and_o1(self):
        s = normalize_snapshot(fixture(target_output=1))
        for method in ("static", "progress_aware", "full_asynchronous"):
            p = predict(s, COEFF, method)
            self.assertEqual(p["decision_latency_ms"], 16)
            self.assertEqual(p["first_token_ns"], 21000000)
            self.assertEqual(p["arrival_latency_ms"], 21)
            self.assertEqual(p["trace"][-1]["used_after"], 0)

    def test_partial_prefill_and_decode_mixed(self):
        raw = fixture(waiting=[request(0, 32, 2, 16), request(1, 16, 3, 16)], budget=64)
        p = predict(normalize_snapshot(raw), COEFF)
        self.assertEqual(p["decision_latency_ms"], 42)
        self.assertEqual(p["trace"][0]["scheduled"], [(1, 1), (0, 16), (9, 16)])

    def test_residual_service_not_full_duration(self):
        raw = fixture(running=[request()], amounts=[(0, 16)])
        s = normalize_snapshot(raw, phase="post_events")
        p = predict(s, COEFF)
        self.assertEqual(p["decision_latency_ms"], 43)
        self.assertEqual(p["trace"][0]["duration_ms"], 11)
        self.assertEqual(p["trace"][0]["reserved_tokens"], 16)
        self.assertEqual(p["first_schedule_ms"], 11)

    def test_running_decode_residual(self):
        raw = fixture(running=[request(0, 16, 2, 16)], amounts=[(0, 1)], now=3000000)
        p = predict(normalize_snapshot(raw, phase="post_events"), COEFF)
        self.assertEqual(p["decision_latency_ms"], 23)
        self.assertEqual(p["trace"][0]["used_after"], 0)

    def test_overdue_no_fake_completion(self):
        for now in (16000000, 17000000):
            raw = fixture(running=[request()], amounts=[(0, 16)], now=now)
            p = predict(normalize_snapshot(raw, phase="post_events"), COEFF)
            self.assertEqual(p["reason"], "overdue_inflight")
            self.assertIsNone(p["decision_latency_ms"])
            self.assertEqual(p["trace"], [])

    def test_boundary_vs_progress_ablation(self):
        raw = fixture(running=[request()], amounts=[(0, 16)])
        s = normalize_snapshot(raw, Completion(0, 1, 5000000))
        self.assertEqual(predict(s, COEFF)["decision_latency_ms"], 32)
        self.assertEqual(predict(s, COEFF, "progress_aware")["decision_latency_ms"], 58)

    def test_static_resets_progress(self):
        s = normalize_snapshot(fixture(waiting=[request(computed=16)]))
        self.assertEqual(predict(s, COEFF, "static")["decision_latency_ms"], 58)
        self.assertEqual(predict(s, COEFF, "progress_aware")["decision_latency_ms"], 32)

    def test_individual_completion_frees_capacity(self):
        s = normalize_snapshot(fixture(waiting=[request(0, 16, 2, 16)], capacity=32))
        p = predict(s, COEFF)
        self.assertEqual(p["decision_latency_ms"], 26)
        self.assertEqual(p["trace"][0]["completed"], [0])
        self.assertEqual(p["trace"][0]["used_after"], 0)

    def test_impossible_kv_risk_and_limit(self):
        s = normalize_snapshot(fixture(capacity=0))
        p = predict(s, COEFF)
        self.assertEqual(p["status"], "predicted_risk")
        self.assertIsNone(p["decision_latency_ms"])
        self.assertEqual(predict(normalize_snapshot(fixture()), COEFF, max_steps=0)["reason"], "numerical_limit")

    def test_decode_growth_blocked_is_not_free_memory(self):
        s = normalize_snapshot(fixture(waiting=[request(0, 16, 3, 16)], capacity=16))
        p = predict(s, COEFF)
        self.assertEqual(p["reason"], "no_legal_progress")
        self.assertEqual(p["trace"], [])

    def test_max_sequences_before_decode_sort(self):
        raw = fixture(waiting=[request(0, 16, 1), request(1, 16, 3, 16)])
        raw["instances"][0]["max_num_seqs"] = 1
        p = predict(normalize_snapshot(raw), COEFF)
        self.assertEqual(p["trace"][0]["scheduled"], [(0, 16)])

    def test_chunked_target_service_and_queue(self):
        p = predict(normalize_snapshot(fixture(target_length=40, budget=16)), COEFF)
        self.assertEqual(p["decision_latency_ms"], 40)
        self.assertEqual(p["service_ms"], 40)
        self.assertEqual(p["queue_ms"], 0)
        self.assertEqual(len(p["trace"]), 3)

    def test_known_readiness(self):
        s = normalize_snapshot(fixture())
        s = replace(s, target=replace(s.target, ready_ns=15000000))
        p = predict(s, COEFF)
        self.assertEqual(p["decision_latency_ms"], 26)
        self.assertEqual(p["first_schedule_ms"], 10)

    def test_no_input_mutation_or_nondeterminism(self):
        s = normalize_snapshot(fixture(waiting=[request(computed=16)]))
        original = asdict(s)
        first = predict(s, COEFF)
        self.assertEqual(first, predict(s, COEFF))
        self.assertEqual(asdict(s), original)

    def test_coefficient_validation(self):
        for alpha in (0, -1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                Coefficients(alpha, 1, 1)


class EvaluationTests(unittest.TestCase):
    def test_batch_diagnostic_checks_tokens_not_only_request_ids(self):
        log = "\n".join([
            "[Controller] iteration 1 finished, 5000000 cycles",
            "[TraceGenerator] Batch #1: total_len=17 req_ids=[0, 9]",
            "[Controller] iteration 2 finished, 25000000 cycles",
            "MATCHING_PREFILL req=9 tokens=16"])
        p = dict(trace=[dict(kind="batch", scheduled=[(0, 1), (9, 16)],
                             prefill_tokens=16, num_decode=1, duration_ms=26)])
        d = batch_diagnostic(log, 5000000, 25000000, p)
        self.assertTrue(d["batch_sequence_aligned"])
        self.assertEqual(d["aligned_by_batch_type"]["mixed"]["bias_ms"], 6)
        p["trace"][0]["scheduled"] = [(0, 2), (9, 15)]
        self.assertFalse(batch_diagnostic(log, 5000000, 25000000, p)["batch_sequence_aligned"])

    def test_frozen_coefficients(self):
        c = frozen_coefficients()
        self.assertEqual(c, Coefficients(0.02032981640625, 5.651123858713064, 5.676767775784311))

    def test_metric_coverage_and_undefined_r2(self):
        rows = [dict(status="supported", error_ms=2, observed_decision_ms=10,
                     queue_error_ms=1, service_error_ms=1),
                dict(status="unsupported", reason="overdue_inflight")]
        m = metrics(rows)
        self.assertEqual(m["coverage"], .5)
        self.assertEqual(m["mae_ms"], 2)
        self.assertIsNone(m["r2"])
        self.assertEqual(m["reasons"], {"overdue_inflight": 1})

    def test_output_never_overwritten(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out/"sentinel").write_text("preserve")
            with self.assertRaises(FileExistsError):
                analyze(Path("nonexistent"), out)
            self.assertEqual((out/"sentinel").read_text(), "preserve")

    def test_output_cannot_extend_source_campaign(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "outside the source"):
                analyze(Path(tmp), Path(tmp)/"new_analysis")


if __name__ == "__main__":
    unittest.main()
