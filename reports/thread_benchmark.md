# Thread-Count Benchmark (Intel Core i5-12450H)

Measured on this machine using `.\train.ps1 -Config tiny -Steps 200 -Threads <N>` (1 layer, 2 heads, d_model=32, 45,666 params, batch_size=16, PyTorch 2.15.0+cpu, FP32).

| Threads | Pure Train Time (200 steps) | ms/step | Steps/s | Final Loss | Notes |
|---:|---:|---:|---:|---:|---|
| 1 | 38.62 s | 193.1 | 5.18 | 0.3662 | Single thread baseline |
| **4** | **23.26 s** | **116.3** | **8.60** | 0.3662 | **Fastest — matches the 4 P-cores** |
| 8 | 27.33 s | 136.7 | 7.32 | 0.3662 | Slower due to hybrid P/E core + OpenMP overhead |
| 12 | 32.02 s | 160.1 | 6.25 | 0.3662 | Hyperthread over-subscription slows small matmuls |

## Decision
Set `"num_threads": 4` in `configs/default.json`, `configs/tiny.json`, and `configs/smoke.json`.
