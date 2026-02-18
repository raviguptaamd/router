#!/usr/bin/env python3
"""
MPC Controller Sidecar for vLLM Router

This service runs alongside the vLLM router and computes optimal routing weights
using Model Predictive Control. The router periodically fetches weights via HTTP.

Usage:
    python mpc_controller.py --router-metrics-url http://localhost:8000/metrics \
                             --port 8090

The controller exposes:
    GET /weights - Returns current MPC weights for each worker
    GET /health - Health check
    POST /config - Update MPC parameters
"""

import argparse
import asyncio
import time
import json
import logging
from collections import defaultdict
from typing import Dict, Optional

import httpx
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

# Optional: cvxpy for full MPC optimization
try:
    import cvxpy as cp
    import numpy as np
    HAS_CVXPY = True
except ImportError:
    HAS_CVXPY = False
    print("WARNING: cvxpy not available, using heuristic weight computation")

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# =============================================================================
# Configuration
# =============================================================================

class MpcParams(BaseModel):
    horizon: int = 10
    dt: float = 0.1
    target_q: float = 5.0
    lambda_reg: float = 0.5
    min_weight: float = 0.1
    max_weight: float = 3.0
    alpha_smoothing: float = 0.3


class ControllerState:
    def __init__(self):
        self.params = MpcParams()
        self.weights: Dict[str, float] = {}
        self.queue_depths: Dict[str, int] = {}
        self.service_rates: Dict[str, float] = {}
        self.arrival_rate: float = 0.0
        self.last_update: float = 0.0
        self.enabled: bool = True


state = ControllerState()


# =============================================================================
# Rate Estimation
# =============================================================================

class RateEstimator:
    """Estimate rate using sliding window + EWMA."""
    
    def __init__(self, window_sec: float = 0.5, alpha: float = 0.3):
        self.window = window_sec
        self.alpha = alpha
        self.count = 0
        self.last_time = time.monotonic()
        self.rate = 0.0
    
    def tick(self, n: int = 1):
        now = time.monotonic()
        self.count += n
        elapsed = now - self.last_time
        
        if elapsed >= self.window:
            instant_rate = self.count / elapsed
            self.rate = self.alpha * instant_rate + (1 - self.alpha) * self.rate
            self.count = 0
            self.last_time = now
    
    def get(self) -> float:
        return self.rate


# Global rate estimators
arrival_estimator = RateEstimator()
service_estimators: Dict[str, RateEstimator] = defaultdict(RateEstimator)


# =============================================================================
# MPC Optimization
# =============================================================================

def compute_weights_mpc(
    queue_depths: Dict[str, int],
    service_rates: Dict[str, float],
    arrival_rate: float,
    current_weights: Dict[str, float],
    params: MpcParams,
) -> Dict[str, float]:
    """Compute optimal weights using MPC optimization."""
    
    if not HAS_CVXPY or not queue_depths:
        return compute_weights_heuristic(queue_depths, service_rates, params)
    
    workers = list(queue_depths.keys())
    n = len(workers)
    
    if n == 0:
        return {}
    
    # Normalize queue depths
    avg_q = max(1.0, sum(queue_depths.values()) / n)
    q_scaled = {w: queue_depths[w] / avg_q for w in workers}
    
    new_weights = {}
    total_weight = max(sum(current_weights.values()), 0.01)
    
    for wid in workers:
        q0 = q_scaled.get(wid, 1.0)
        mu = service_rates.get(wid, 1.0)
        if mu < 0.01:
            mu = 1.0
        
        try:
            # QP optimization
            H = params.horizon
            w = cp.Variable(H)
            q = cp.Variable(H + 1)
            
            constraints = [q[0] == q0]
            cost = 0
            
            for k in range(H):
                p_i = w[k] / total_weight
                constraints += [
                    q[k + 1] == q[k] + params.dt * (arrival_rate * p_i - mu) / max(avg_q, 0.01),
                    q[k + 1] >= 0,
                    w[k] >= params.min_weight,
                    w[k] <= params.max_weight,
                ]
                cost += cp.square(q[k + 1] - params.target_q) + params.lambda_reg * cp.square(w[k] - 1.0)
            
            prob = cp.Problem(cp.Minimize(cost), constraints)
            prob.solve(solver=cp.OSQP, warm_start=True, verbose=False)
            
            if w.value is not None:
                w_new = float(w.value[0])
                w_old = current_weights.get(wid, 1.0)
                # Smooth update
                w_smooth = params.alpha_smoothing * w_new + (1 - params.alpha_smoothing) * w_old
                new_weights[wid] = max(params.min_weight, min(params.max_weight, w_smooth))
            else:
                new_weights[wid] = current_weights.get(wid, 1.0)
                
        except Exception as e:
            logger.warning(f"MPC solve failed for {wid}: {e}")
            new_weights[wid] = current_weights.get(wid, 1.0)
    
    return new_weights


def compute_weights_heuristic(
    queue_depths: Dict[str, int],
    service_rates: Dict[str, float],
    params: MpcParams,
) -> Dict[str, float]:
    """Simple heuristic weight computation when cvxpy is not available."""
    
    if not queue_depths:
        return {}
    
    # Weight inversely proportional to normalized queue depth
    avg_q = max(1.0, sum(queue_depths.values()) / len(queue_depths))
    
    weights = {}
    for wid, q in queue_depths.items():
        # Lower queue depth -> higher weight (attract more traffic)
        q_ratio = q / avg_q
        # Also consider service rate if available
        mu = service_rates.get(wid, 1.0)
        mu_factor = min(2.0, max(0.5, mu))  # Bound service rate factor
        
        # Weight formula: faster servers and shorter queues get higher weights
        weight = mu_factor / max(0.1, q_ratio)
        weights[wid] = max(params.min_weight, min(params.max_weight, weight))
    
    return weights


# =============================================================================
# FastAPI Application
# =============================================================================

app = FastAPI(title="MPC Controller")


@app.get("/health")
async def health():
    return {"status": "ok", "enabled": state.enabled, "cvxpy": HAS_CVXPY}


@app.get("/weights")
async def get_weights():
    """Return current MPC weights for all known workers."""
    return {
        "weights": state.weights,
        "queue_depths": state.queue_depths,
        "arrival_rate": state.arrival_rate,
        "last_update": state.last_update,
        "enabled": state.enabled,
    }


@app.post("/update")
async def update_state(data: dict):
    """
    Update controller state with current metrics.
    
    Expected payload:
    {
        "queue_depths": {"worker_url": queue_depth, ...},
        "service_rates": {"worker_url": rate, ...},  # optional
        "arrival_rate": float  # optional
    }
    """
    if "queue_depths" in data:
        state.queue_depths = data["queue_depths"]
    
    if "service_rates" in data:
        state.service_rates = data["service_rates"]
    
    if "arrival_rate" in data:
        state.arrival_rate = data["arrival_rate"]
    
    # Recompute weights
    if state.enabled:
        state.weights = compute_weights_mpc(
            state.queue_depths,
            state.service_rates,
            state.arrival_rate,
            state.weights,
            state.params,
        )
        state.last_update = time.time()
    
    return {"status": "ok", "weights": state.weights}


@app.post("/config")
async def update_config(params: MpcParams):
    """Update MPC parameters."""
    state.params = params
    return {"status": "ok", "params": state.params}


@app.post("/enable")
async def enable_mpc():
    """Enable MPC weight computation."""
    state.enabled = True
    return {"status": "ok", "enabled": state.enabled}


@app.post("/disable")
async def disable_mpc():
    """Disable MPC, reset weights to 1.0."""
    state.enabled = False
    state.weights = {w: 1.0 for w in state.weights}
    return {"status": "ok", "enabled": state.enabled}


# =============================================================================
# Background Task: Poll Router Metrics
# =============================================================================

async def poll_router_metrics(router_url: str, interval: float = 0.1):
    """Background task to poll router metrics and update controller state."""
    
    async with httpx.AsyncClient(timeout=5.0) as client:
        while True:
            try:
                resp = await client.get(router_url)
                if resp.status_code == 200:
                    data = resp.json()
                    
                    # Extract queue depths from metrics
                    # This depends on how vLLM router exposes metrics
                    if "decode_inflight" in data:
                        state.queue_depths = data["decode_inflight"]
                    
                    if "arrival_rate" in data:
                        state.arrival_rate = data["arrival_rate"]
                    
                    if "service_rates" in data:
                        state.service_rates = data["service_rates"]
                    
                    # Recompute weights
                    if state.enabled and state.queue_depths:
                        state.weights = compute_weights_mpc(
                            state.queue_depths,
                            state.service_rates,
                            state.arrival_rate,
                            state.weights,
                            state.params,
                        )
                        state.last_update = time.time()
                        logger.debug(f"Updated weights: {state.weights}")
                        
            except Exception as e:
                logger.warning(f"Failed to poll router metrics: {e}")
            
            await asyncio.sleep(interval)


# =============================================================================
# Main
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="MPC Controller Sidecar")
    parser.add_argument("--port", type=int, default=8090, help="Controller port")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Controller host")
    parser.add_argument("--router-metrics-url", type=str, default=None,
                        help="URL to poll router metrics (e.g., http://localhost:8000/metrics)")
    parser.add_argument("--poll-interval", type=float, default=0.1,
                        help="Interval to poll router metrics (seconds)")
    args = parser.parse_args()
    
    import uvicorn
    
    # Start background polling if router URL provided
    if args.router_metrics_url:
        @app.on_event("startup")
        async def start_polling():
            asyncio.create_task(
                poll_router_metrics(args.router_metrics_url, args.poll_interval)
            )
    
    logger.info(f"Starting MPC Controller on {args.host}:{args.port}")
    logger.info(f"CVXPY available: {HAS_CVXPY}")
    
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
