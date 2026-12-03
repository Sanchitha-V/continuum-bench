import http.client
import json
import threading
import urllib.error
import urllib.parse
import urllib.request

import cv2
import numpy as np
import pandas as pd
import pytest

from src.benchmark_simulator import TIERS, run_empirical_benchmark, simulate_frames, summarize
from src.decision_matrix import DecisionMatrixEngine, weights_from_env
from src.processor import MAX_BYTES, make_server


def test_simulation_is_reproducible_with_seed():
    pd.testing.assert_frame_equal(simulate_frames(50, seed=1), simulate_frames(50, seed=1))
    assert not simulate_frames(50, seed=1).equals(simulate_frames(50, seed=2))


def test_summary_percentiles_are_ordered_and_tiers_ordered_by_latency():
    s = summarize(simulate_frames(500, seed=3)).set_index("tier")
    for _, r in s.iterrows():
        assert r.p50_rtt_ms <= r.p95_rtt_ms <= r.p99_rtt_ms
    means = [s.loc[t["tier"], "mean_rtt_ms"] for t in TIERS]
    assert means == sorted(means)


def test_run_writes_both_csvs_and_ranks_descending(tmp_path):
    df = run_empirical_benchmark(60, str(tmp_path), seed=0, weights=(0.5, 0.3, 0.2))
    assert (tmp_path / "raw_telemetry_trials.csv").exists()
    assert len(pd.read_csv(tmp_path / "raw_telemetry_trials.csv")) == 60 * len(TIERS)
    assert pd.read_csv(tmp_path / "decision_matrix_scores.csv").shape[0] == len(TIERS)
    assert df["decision_score"].is_monotonic_decreasing


def test_weights_change_the_winner():
    trials = summarize(simulate_frames(200, seed=5)).to_dict("records")
    assert DecisionMatrixEngine(1, 0, 0).compute_scores(trials).iloc[0]["tier"].startswith("Edge")
    assert DecisionMatrixEngine(0, 0, 1).compute_scores(trials).iloc[0]["tier"].startswith("Cloud")
    with pytest.raises(ValueError):
        DecisionMatrixEngine(0, 0, 0)


@pytest.fixture
def worker():
    server = make_server("127.0.0.1", 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


def _post(url, data):
    req = urllib.request.Request(url, data=data, method="POST")
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_processor_counts_contours_in_a_real_jpeg(worker):
    img = np.zeros((120, 160, 3), np.uint8)
    cv2.rectangle(img, (20, 20), (80, 80), (255, 255, 255), -1)
    ok, buf = cv2.imencode(".jpg", img)
    code, body = _post(worker, buf.tobytes())
    assert code == 200 and body["status"] == "ok" and body["contours_found"] >= 1


def test_processor_rejects_corrupt_and_empty_bodies(worker):
    assert _post(worker, b"not a jpeg")[0] == 400
    assert _post(worker, b"")[0] == 400


def test_weights_from_env_and_empty_matrix(monkeypatch):
    monkeypatch.setenv("WEIGHT_LATENCY", "0.7")
    monkeypatch.setenv("WEIGHT_COST", "0.2")
    monkeypatch.setenv("WEIGHT_ACCURACY", "0.1")
    assert weights_from_env() == (0.7, 0.2, 0.1)
    assert DecisionMatrixEngine().compute_scores([]).empty


def test_processor_rejects_oversized_body(worker):
    req = urllib.request.Request(
        worker,
        data=b"x" * (MAX_BYTES + 1),
        headers={"Content-Length": str(MAX_BYTES + 1)},
        method="POST",
    )
    with pytest.raises(urllib.error.HTTPError) as exc:
        urllib.request.urlopen(req)
    assert exc.value.code == 400


def test_invalid_frame_count_and_zero_latency_guard():
    with pytest.raises(ValueError):
        simulate_frames(0)
    scored = DecisionMatrixEngine().compute_scores(
        [
            {"tier": "Edge", "mean_rtt_ms": 0.0, "system_cost_unit": 1.0, "accuracy_score": 0.9},
            {"tier": "Cloud", "mean_rtt_ms": 100.0, "system_cost_unit": 5.0, "accuracy_score": 0.99},
        ]
    )
    assert not scored["decision_score"].isna().any()


def test_processor_enforces_optional_bearer_token(worker, monkeypatch):
    monkeypatch.setenv("PROCESSOR_AUTH_TOKEN", "test-token")
    img = np.zeros((40, 40, 3), np.uint8)
    _, buf = cv2.imencode(".jpg", img)
    assert _post(worker, buf.tobytes())[0] == 401
    req = urllib.request.Request(
        worker,
        data=buf.tobytes(),
        headers={"Authorization": "Bearer test-token"},
        method="POST",
    )
    with urllib.request.urlopen(req) as r:
        assert r.status == 200


def test_processor_rejects_bad_content_length(worker):
    parsed = urllib.parse.urlparse(worker)
    conn = http.client.HTTPConnection(parsed.hostname, parsed.port, timeout=5)
    conn.putrequest("POST", "/")
    conn.putheader("Content-Length", "not-an-int")
    conn.endheaders()
    resp = conn.getresponse()
    assert resp.status == 400
    conn.close()


def test_processor_health_and_matrix_validation(worker, monkeypatch):
    from src.processor import _env_port

    with urllib.request.urlopen(f"{worker}/health") as r:
        assert r.status == 200 and json.loads(r.read()) == {"status": "ok"}
    with pytest.raises(urllib.error.HTTPError) as exc:
        urllib.request.urlopen(f"{worker}/unknown")
    assert exc.value.code == 404
    monkeypatch.setenv("PROCESSOR_PORT", "70000")
    with pytest.raises(ValueError, match="PROCESSOR_PORT"):
        _env_port("PROCESSOR_PORT", 5001)
    monkeypatch.setenv("PORT", "not-a-port")
    with pytest.raises(ValueError, match="PORT"):
        _env_port("PORT", 5001)
    with pytest.raises(ValueError):
        DecisionMatrixEngine().compute_scores([{"tier": "X", "mean_rtt_ms": 10.0}])
    with pytest.raises(ValueError):
        DecisionMatrixEngine().compute_scores(
            [{"tier": "X", "mean_rtt_ms": -1.0, "system_cost_unit": 1.0, "accuracy_score": 0.9}]
        )

