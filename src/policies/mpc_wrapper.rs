//! MPC-Augmented Load Balancing Policy Wrapper
//!
//! This module provides an MPC (Model Predictive Control) wrapper that enhances
//! any existing load balancing policy with adaptive weight adjustment.
//! 
//! The MPC controller runs as a separate process (Python sidecar) that computes
//! optimal weights based on queue dynamics and service rates. This wrapper
//! periodically fetches weights and applies them to routing decisions.

use super::{get_healthy_worker_indices, LoadBalancingPolicy, RequestHeaders};
use crate::core::Worker;
use crate::metrics::RouterMetrics;
use rand::Rng;
use std::collections::HashMap;
use std::sync::{Arc, RwLock};
use std::time::{Duration, Instant};
use tracing::{debug, info, warn};

/// Configuration for MPC wrapper
#[derive(Debug, Clone)]
pub struct MpcConfig {
    /// Whether MPC is enabled
    pub enabled: bool,
    /// URL of the MPC controller sidecar (e.g., "http://localhost:8090")
    pub controller_url: Option<String>,
    /// How often to refresh weights from controller (milliseconds)
    pub weight_refresh_interval_ms: u64,
    /// Default weight when MPC is disabled or unavailable
    pub default_weight: f64,
    /// Minimum allowed weight
    pub min_weight: f64,
    /// Maximum allowed weight
    pub max_weight: f64,
}

impl Default for MpcConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            controller_url: None,
            weight_refresh_interval_ms: 100,
            default_weight: 1.0,
            min_weight: 0.1,
            max_weight: 3.0,
        }
    }
}

/// Internal state for MPC wrapper
struct MpcState {
    /// Worker URL -> MPC weight mapping
    weights: HashMap<String, f64>,
    /// Last time weights were refreshed
    last_refresh: Instant,
    /// Whether the MPC controller is available
    controller_available: bool,
}

impl Default for MpcState {
    fn default() -> Self {
        Self {
            weights: HashMap::new(),
            last_refresh: Instant::now() - Duration::from_secs(3600), // Force immediate refresh
            controller_available: false,
        }
    }
}

/// MPC-Augmented Power-of-Two-Choices Policy
/// 
/// This policy wraps Power-of-Two-Choices with MPC weight adjustment.
/// When comparing two workers, it divides queue depth by MPC weight,
/// so workers with higher weights (MPC predicts can handle more load)
/// are more likely to be selected.
#[derive(Debug)]
pub struct MpcPowerOfTwoPolicy {
    config: MpcConfig,
    state: RwLock<MpcState>,
    /// Cached load information (same as base PO2)
    cached_loads: RwLock<HashMap<String, isize>>,
}

impl MpcPowerOfTwoPolicy {
    pub fn new(config: MpcConfig) -> Self {
        info!("Creating MPC-augmented Power-of-Two policy, enabled={}", config.enabled);
        Self {
            config,
            state: RwLock::new(MpcState::default()),
            cached_loads: RwLock::new(HashMap::new()),
        }
    }

    /// Get the MPC weight for a worker
    fn get_weight(&self, worker_url: &str) -> f64 {
        if !self.config.enabled {
            return self.config.default_weight;
        }

        // Try to get from cached weights
        if let Ok(state) = self.state.read() {
            if let Some(&weight) = state.weights.get(worker_url) {
                return weight.clamp(self.config.min_weight, self.config.max_weight);
            }
        }

        self.config.default_weight
    }

    /// Get the load for a worker (same as base PO2)
    fn get_worker_load(&self, worker: &dyn Worker) -> isize {
        if let Ok(loads) = self.cached_loads.read() {
            if let Some(&load) = loads.get(worker.url()) {
                return load;
            }
        }
        worker.load() as isize
    }

    /// Compute weighted score: load / weight
    /// Lower score = more likely to be selected
    fn get_weighted_score(&self, worker: &dyn Worker) -> f64 {
        let load = self.get_worker_load(worker) as f64;
        let weight = self.get_weight(worker.url());
        load / weight.max(0.001) // Avoid division by zero
    }

    /// Update weights from MPC controller (called periodically)
    pub fn refresh_weights_from_controller(&self) {
        // Check if refresh is needed
        let should_refresh = if let Ok(state) = self.state.read() {
            state.last_refresh.elapsed().as_millis() as u64 
                >= self.config.weight_refresh_interval_ms
        } else {
            true
        };

        if !should_refresh {
            return;
        }

        // In production, this would make an HTTP request to the MPC sidecar
        // For now, we just log that we would refresh
        debug!("MPC weight refresh would occur here");

        // Update last refresh time
        if let Ok(mut state) = self.state.write() {
            state.last_refresh = Instant::now();
        }
    }

    /// Set weights directly (used by external controller)
    pub fn set_weights(&self, weights: HashMap<String, f64>) {
        if let Ok(mut state) = self.state.write() {
            state.weights = weights;
            state.last_refresh = Instant::now();
            state.controller_available = true;
        }
    }
}

impl LoadBalancingPolicy for MpcPowerOfTwoPolicy {
    fn select_worker_with_headers(
        &self,
        workers: &[Arc<dyn Worker>],
        _request_text: Option<&str>,
        _headers: Option<&RequestHeaders>,
    ) -> Option<usize> {
        // Trigger weight refresh if needed
        if self.config.enabled {
            self.refresh_weights_from_controller();
        }

        let healthy_indices = get_healthy_worker_indices(workers);

        if healthy_indices.is_empty() {
            return None;
        }

        if healthy_indices.len() == 1 {
            return Some(healthy_indices[0]);
        }

        // Select two random workers
        let mut rng = rand::rng();
        let idx1 = rng.random_range(0..healthy_indices.len());
        let mut idx2 = rng.random_range(0..healthy_indices.len());

        while idx2 == idx1 {
            idx2 = rng.random_range(0..healthy_indices.len());
        }

        let worker_idx1 = healthy_indices[idx1];
        let worker_idx2 = healthy_indices[idx2];

        // Compare WEIGHTED scores (load / weight)
        let score1 = self.get_weighted_score(workers[worker_idx1].as_ref());
        let score2 = self.get_weighted_score(workers[worker_idx2].as_ref());

        let selected_idx = if score1 <= score2 {
            worker_idx1
        } else {
            worker_idx2
        };

        if self.config.enabled {
            let w1 = self.get_weight(workers[worker_idx1].url());
            let w2 = self.get_weight(workers[worker_idx2].url());
            info!(
                "MPC-PO2 selection: {}(load={:.0}, w={:.2}, score={:.1}) vs {}(load={:.0}, w={:.2}, score={:.1}) -> {}",
                workers[worker_idx1].url(),
                self.get_worker_load(workers[worker_idx1].as_ref()),
                w1, score1,
                workers[worker_idx2].url(),
                self.get_worker_load(workers[worker_idx2].as_ref()),
                w2, score2,
                workers[selected_idx].url()
            );
        }

        workers[selected_idx].increment_processed();
        RouterMetrics::record_processed_request(workers[selected_idx].url());
        RouterMetrics::record_policy_decision(self.name(), workers[selected_idx].url());

        Some(selected_idx)
    }

    fn name(&self) -> &'static str {
        if self.config.enabled {
            "mpc_power_of_two"
        } else {
            "power_of_two"
        }
    }

    fn update_loads(&self, loads: &HashMap<String, isize>) {
        if let Ok(mut cached) = self.cached_loads.write() {
            *cached = loads.clone();
        }
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::{BasicWorker, WorkerType};

    #[test]
    fn test_mpc_disabled_behaves_like_vanilla_po2() {
        let config = MpcConfig {
            enabled: false,
            ..Default::default()
        };
        let policy = MpcPowerOfTwoPolicy::new(config);
        
        let workers: Vec<Arc<dyn Worker>> = vec![
            Arc::new(BasicWorker::new("http://w1:8000".to_string(), WorkerType::Regular)),
            Arc::new(BasicWorker::new("http://w2:8000".to_string(), WorkerType::Regular)),
        ];

        // Should work like normal PO2 when disabled
        let result = policy.select_worker(&workers, None);
        assert!(result.is_some());
    }

    #[test]
    fn test_mpc_weights_affect_selection() {
        let config = MpcConfig {
            enabled: true,
            ..Default::default()
        };
        let policy = MpcPowerOfTwoPolicy::new(config);
        
        let workers: Vec<Arc<dyn Worker>> = vec![
            Arc::new(BasicWorker::new("http://w1:8000".to_string(), WorkerType::Regular)),
            Arc::new(BasicWorker::new("http://w2:8000".to_string(), WorkerType::Regular)),
        ];

        // Set equal loads
        let mut loads = HashMap::new();
        loads.insert("http://w1:8000".to_string(), 10);
        loads.insert("http://w2:8000".to_string(), 10);
        policy.update_loads(&loads);

        // Set different MPC weights - w2 should be preferred with higher weight
        let mut weights = HashMap::new();
        weights.insert("http://w1:8000".to_string(), 1.0);
        weights.insert("http://w2:8000".to_string(), 2.0); // Higher weight = lower effective load
        policy.set_weights(weights);

        // Run many selections and check distribution
        let mut w2_selected = 0;
        for _ in 0..100 {
            if let Some(idx) = policy.select_worker(&workers, None) {
                if idx == 1 {
                    w2_selected += 1;
                }
            }
        }

        // With 2x higher weight, w2 should be selected significantly more often
        assert!(w2_selected > 60, "Expected w2 to be selected >60 times, got {}", w2_selected);
    }
}
