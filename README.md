# ContinuumBench

[![CI](https://github.com/Sanchitha-V/continuum-bench/actions/workflows/ci.yml/badge.svg)](https://github.com/Sanchitha-V/continuum-bench/actions)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A reproducible **simulation** that compares running a computer-vision workload on three compute tiers - **Edge** (on-device), **Fog** (LAN gateway) and **Cloud** (WAN data centre) - and ranks them with a weighted multi-criteria score. It also includes a small standalone OpenCV worker service.

> **Important:** the per-tier latency, jitter, cost and accuracy values in `src/benchmark_simulator.py` are *assumed parameters*, not measurements from real hardware. Results show how the scoring behaves under those assumptions; they are not evidence about real devices.

## What it does

```mermaid
flowchart LR
    P[Tier parameters<br/>RTT, jitter, cost, accuracy, drop rate] --> S[Seeded frame simulation]
    S --> R[(results/raw_telemetry_trials.csv)]
    S --> M[Per-tier stats: mean, p50, p95, p99, loss]
    M --> D[Weighted decision matrix]
    D --> T[(results/decision_matrix_scores.csv)]
```

1. **Simulate** `N` frames per tier. Each round-trip time is `max(2 ms, Normal(base_rtt, jitter))`; frames are dropped with a fixed probability. A seed makes runs identical.
2. **Summarise** delivered frames per tier: mean, median, P95, P99 RTT, plus loss rate.
3. **Score** each tier with a weighted sum (weights are normalised to 1):

   `score_i = w_L · (L_min / L_i) + w_C · (C_min / C_i) + w_A · (A_i / A_max)`

   where `L` is mean RTT, `C` relative cost (both lower-is-better) and `A` accuracy (higher-is-better). Default weights: latency 0.5, cost 0.3, accuracy 0.2.

## Quick start

```bash
git clone https://github.com/Sanchitha-V/continuum-bench.git
cd continuum-bench
python3 -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
python app.py                       # 100 frames/tier, seed 42
python app.py --frames 500 --seed 7 --out results
```

Example output (seed 42, 100 frames):

```
                    tier  mean_rtt_ms  p95_rtt_ms  p99_rtt_ms  loss_rate  ...  decision_score
Edge (Raspberry Pi/SIMD)         14.6        17.2        18.6       0.00  ...           0.984
    Fog (Local LAN Node)         37.3        48.9        51.1       0.01  ...           0.510
  Cloud (WAN DataCenter)        110.0       158.7       167.3       0.03  ...           0.326
```

Change the weights via `.env` (copy `.env.example`) - e.g. weight accuracy heavily and Cloud wins.

## Vision worker (optional, standalone)

`src/processor.py` is a threaded HTTP service (`ThreadingHTTPServer`): `GET /health` returns readiness status, and `POST /` accepts a JPEG and returns `{"status", "proc_ms", "contours_found"}` (Gaussian blur → Canny → contours).

```bash
python -m src.processor --port 5001          # binds to 127.0.0.1 by default
curl -s http://127.0.0.1:5001/health
curl -s --data-binary @frame.jpg http://127.0.0.1:5001/
```

Set `PROCESSOR_AUTH_TOKEN` in `.env` to require `Authorization: Bearer <token>` before exposing it beyond localhost (e.g. `--host 0.0.0.0`). Decoded frames above `4096 × 4096` pixels and requests over `5 MB` are rejected with HTTP `400`. The worker honors `PROCESSOR_PORT` or PaaS `PORT` and shuts down cleanly on `SIGTERM`. The simulator does **not** call this worker yet; wiring real measured latencies into the benchmark is a natural next step.

## Docker / Production Deployment

```bash
docker build -t continuum-bench .
docker run --rm -p 5001:5001 -e PROCESSOR_AUTH_TOKEN="replace-with-token" continuum-bench
```

The container runs the `ThreadingHTTPServer` OpenCV worker as non-root `appuser`, binds `0.0.0.0:${PORT:-5001}`, and defines a Docker `HEALTHCHECK` against `GET /health`. To run the simulation CLI inside the container instead:

```bash
docker run --rm continuum-bench python app.py --frames 200 --seed 42 --out /tmp/results
```

## Design Trade-offs & Limitations

- **Gaussian RTT assumption:** Real WAN links have heavy-tailed/bursty latency spikes rather than symmetric Gaussian jitter; swap `rng.gauss` in `simulate_frames` for log-normal or trace replay if modeling congestion.
- **Ratio normalization vs. TOPSIS:** `min/value` scoring is transparent and invariant to unit scaling as long as values are positive, though extreme outliers in one tier can compress differences between the remaining tiers.
- **Stdlib `ThreadingHTTPServer`:** Intentional to keep zero external web framework dependencies while still avoiding single-client head-of-line blocking; under heavy production load, move the OpenCV pipeline behind an ASGI/WSGI worker pool.

## Tests

```bash
pip install -r requirements.txt -r requirements-dev.txt
pytest -q
```

Covers seed reproducibility, percentile ordering, CSV output, weight sensitivity of the ranking, metric validation, and the worker (`/health`, optional Bearer auth, real JPEG in, `400` on corrupt/empty/oversized/malformed bodies, and `PORT` validation).

## Layout

```
app.py                       CLI entry point
src/benchmark_simulator.py   simulation + statistics
src/decision_matrix.py       weighted scoring
src/processor.py             standalone OpenCV HTTP worker
tests/                       pytest suite
pyproject.toml               package metadata + pytest config
Dockerfile                   non-root worker container build
```

## License

MIT - see [LICENSE](LICENSE).
