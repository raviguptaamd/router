# MPC Integration for vLLM Router (Orbit)

This document describes how to enable Model Predictive Control (MPC) augmentation
for the vLLM router's load balancing policies.

## Overview

MPC augmentation improves routing decisions by:
1. Predicting future queue states over a finite horizon
2. Computing optimal routing weights that minimize latency
3. Adapting to heterogeneous server capacities

**Key Finding**: MPC provides 15-16% mean latency improvement and 37% tail latency
improvement when server capacities differ by 2-4×. No benefit for homogeneous deployments.

## Architecture

```
                    ┌─────────────────────┐
                    │  MPC Controller     │
                    │  (Python sidecar)   │
                    │  - QP optimization  │
                    │  - Weight computation│
                    └─────────┬───────────┘
                              │ HTTP /weights
                    ┌─────────▼───────────┐
                    │   vLLM Router       │
                    │   (Rust)            │
                    │   - MpcPowerOfTwo   │
                    │   - Weight-adjusted │
                    │     PO2 selection   │
                    └─────────┬───────────┘
                              │
            ┌─────────────────┼─────────────────┐
            ▼                 ▼                 ▼
      ┌──────────┐      ┌──────────┐      ┌──────────┐
      │ vLLM     │      │ vLLM     │      │ vLLM     │
      │ Server 1 │      │ Server 2 │      │ Server 3 │
      └──────────┘      └──────────┘      └──────────┘
```

## Quick Start

### 1. Start the MPC Controller

```bash
# Install dependencies
pip install fastapi uvicorn httpx cvxpy osqp

# Start controller
python scripts/mpc_controller.py \
    --port 8090 \
    --router-metrics-url http://localhost:8000/metrics
```

### 2. Configure Router for MPC

When starting the vLLM router, use the `mpc_power_of_two` policy:

```bash
# Example router configuration
./vllm-router \
    --policy mpc_power_of_two \
    --mpc-controller-url http://localhost:8090 \
    --mpc-enabled true \
    --workers http://server1:8000,http://server2:8000
```

### 3. Runtime Control

The MPC controller exposes HTTP endpoints for runtime configuration:

```bash
# Check current weights
curl http://localhost:8090/weights

# Disable MPC (revert to vanilla PO2)
curl -X POST http://localhost:8090/disable

# Re-enable MPC
curl -X POST http://localhost:8090/enable

# Update parameters
curl -X POST http://localhost:8090/config \
    -H "Content-Type: application/json" \
    -d '{"horizon": 10, "lambda_reg": 0.5}'
```

## When to Use MPC

| Server Configuration | MPC Recommendation |
|---------------------|-------------------|
| Homogeneous (equal capacity) | **Disable** - adds overhead |
| 2× capacity difference | **Enable** - 15.7% improvement |
| 4× capacity difference | **Enable** - 16.2% improvement |
| 6×+ capacity difference | **Enable** - 7.5% improvement |
| Bursty workloads | **Enable** - 37% P99 improvement |

## Configuration Parameters

### MPC Controller Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `horizon` | 10 | Prediction horizon (steps) |
| `dt` | 0.1 | Control timestep (seconds) |
| `target_q` | 5.0 | Target queue depth |
| `lambda_reg` | 0.5 | Regularization coefficient |
| `min_weight` | 0.1 | Minimum routing weight |
| `max_weight` | 3.0 | Maximum routing weight |
| `alpha_smoothing` | 0.3 | Weight update smoothing |

### Router Configuration

| Flag | Default | Description |
|------|---------|-------------|
| `--mpc-enabled` | false | Enable MPC augmentation |
| `--mpc-controller-url` | None | MPC controller endpoint |
| `--mpc-weight-refresh-ms` | 100 | Weight refresh interval |

## Algorithm Details

### MPC Formulation

At each control step, the MPC controller solves:

```
minimize  Σₖ [(qₖ₊₁ - q*)² + λ(wₖ - 1)²]
subject to:
    qₖ₊₁ = qₖ + Δt(λ_arr × pₖ - μ)
    pₖ = wₖ / Σⱼwⱼ
    w_min ≤ wₖ ≤ w_max
```

Where:
- `qₖ`: Predicted queue depth at step k
- `wₖ`: Routing weight (decision variable)
- `pₖ`: Routing probability
- `q*`: Target queue depth
- `λ`: Regularization coefficient
- `μ`: Service rate (estimated)
- `λ_arr`: Arrival rate (estimated)

### Weighted PO2 Selection

With MPC weights, Power-of-Two-Choices compares:
```
score_i = load_i / weight_i
```

Workers with higher MPC weights (predicted to handle more load) have lower
effective scores and are more likely to be selected.

## Fallback Behavior

If the MPC controller is unavailable:
1. Router continues with vanilla PO2 (weights = 1.0)
2. Warning logged every 10 seconds
3. Automatic reconnection when controller returns

## Performance Overhead

- MPC controller: ~1ms per optimization (QP solve)
- Router weight fetch: ~0.1ms (local HTTP)
- Memory: ~50MB for controller process

## Troubleshooting

### MPC Not Taking Effect

1. Check controller health: `curl http://localhost:8090/health`
2. Verify `enabled: true` in response
3. Check router logs for weight updates

### High Latency Variance

1. Increase `lambda_reg` for smoother weight changes
2. Reduce `horizon` if service rates are unpredictable
3. Increase `alpha_smoothing` for slower adaptation

### Controller Memory Growth

1. Restart controller periodically (weights persist in router)
2. Set `max_tree_size` in cache-aware configs

## References

- [Orbit Paper](../jsspp_paper/orbit_jsspp.pdf) - Full algorithm details
- [vLLM Router Documentation](../README.md) - Base router usage
- [MPC Theory](https://en.wikipedia.org/wiki/Model_predictive_control)
