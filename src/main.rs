mod crd;
use crd::{MLScaler, MLScalerStatus, CustomCondition};

use futures::StreamExt;
use kube::{
    api::{Api, Patch, PatchParams, ResourceExt},
    client::Client,
    runtime::{
        controller::{Action, Controller},
        finalizer::{finalizer, Event as Finalizer},
        watcher::Config,
    },
};
use k8s_openapi::api::apps::v1::Deployment;
use serde_json::json;
use std::sync::Arc;
use std::time::Duration;
use thiserror::Error;
use tracing::{error, info, warn};
use tch::{Device, Kind, Tensor};

const FINALIZER_NAME: &str = "mlscaler.example.com/finalizer";

#[derive(Debug, Error)]
enum Error {
    #[error("Kubernetes API error: {0}")]
    Kube(#[from] kube::Error),
    #[error("ML computation error: {0}")]
    Ml(String),
    #[error("Finalizer error: {0}")]
    Finalizer(#[from] kube::runtime::finalizer::Error<Box<Error>>),
    #[error("Serialization error: {0}")]
    Serialization(#[from] serde_json::Error),
}

async fn reconcile(obj: Arc<MLScaler>, _ctx: Arc<()>) -> Result<Action, Error> {
    let client = Client::try_default().await?;
    let ns = obj.namespace().ok_or(Error::Ml("No namespace".to_string()))?;
    let name = obj.name_any();
    info!("Reconciling MLScaler '{}' in '{}'", name, ns);

    let mlscalers: Api<MLScaler> = Api::namespaced(client.clone(), &ns);

    finalizer(&mlscalers, FINALIZER_NAME, obj, |event| async {
        match event {
            Finalizer::Apply(mlscaler) => apply(&client, &ns, mlscaler).await.map_err(Box::new),
            Finalizer::Cleanup(mlscaler) => cleanup(&client, &ns, mlscaler).await.map_err(Box::new),
        }
    })
    .await
    .map_err(Error::Finalizer)
}

async fn apply(client: &Client, ns: &str, mlscaler: Arc<MLScaler>) -> Result<Action, Error> {
    // Simulate historical metrics (replace with real metrics fetch in production)
    let history_size = mlscaler.spec.history_size;
    let historical_times: Vec<f64> = (0..history_size).map(|i| i as f64).collect();
    let historical_metrics: Vec<f64> = vec![0.1, 0.2, 0.3, 0.4, 0.5]; // Simulated CPU values

    if historical_metrics.len() != history_size {
        return Ok(Action::requeue(Duration::from_secs(10)));
    }

    // ML: Linear regression using tch-rs (simplified for compatibility)
    let device = if tch::Cuda::is_available() { Device::Cuda(0) } else { Device::Cpu };
    let times = Tensor::f_from_slice(&historical_times).unwrap().to_device(device);
    let metrics = Tensor::f_from_slice(&historical_metrics).unwrap().to_device(device);
    
    // Simple linear regression: y = ax + b
    // Using least squares: slope = covariance(x,y) / variance(x)
    let times_mean = times.mean(Kind::Float);
    let metrics_mean = metrics.mean(Kind::Float);
    let times_centered = &times - &times_mean;
    let metrics_centered = &metrics - &metrics_mean;
    let covariance = (&times_centered * &metrics_centered).mean(Kind::Float);
    let variance = (&times_centered * &times_centered).mean(Kind::Float);
    let slope = covariance / variance;
    let intercept = &metrics_mean - &slope * &times_mean;

    // Predict next load
    let next_time = Tensor::f_from_slice(&[(history_size as f64)]).unwrap().to_device(device);
    let predicted_tensor = &slope * &next_time + &intercept;
    let predicted_load: f64 = predicted_tensor.double_value(&[]);

    // Compute desired replicas
    let factor = 10.0; // Arbitrary scaling factor
    let desired = ((predicted_load * factor) as i32).clamp(mlscaler.spec.min_replicas, mlscaler.spec.max_replicas);

    // Scale target Deployment
    let deps: Api<Deployment> = Api::namespaced(client.clone(), ns);
    let target = &mlscaler.spec.target_deployment;
    let dep = deps.get(target).await?;
    let current = dep.spec.as_ref().and_then(|s| s.replicas).unwrap_or(1);
    if desired != current {
        let patch = json!({"spec": {"replicas": desired}});
        deps.patch(target, &PatchParams::default(), &Patch::Merge(patch)).await?;
        info!("Scaled '{}' to {} replicas based on prediction {}", target, desired, predicted_load);
    }

    // Update status with conditions
    let condition = CustomCondition {
        type_: "Scaled".to_string(),
        status: "True".to_string(),
        reason: "PredictionBased".to_string(),
        message: format!("Predicted load: {:.2}", predicted_load),
        last_transition_time: chrono::Utc::now().to_rfc3339(),
    };
    let status = MLScalerStatus {
        current_replicas: desired,
        predicted_replicas: desired,
        conditions: vec![condition],
    };
    let status_patch = json!({"status": status});
    let mlscalers: Api<MLScaler> = Api::namespaced(client.clone(), ns);
    mlscalers.patch_status(&mlscaler.name_any(), &PatchParams::default(), &Patch::Merge(status_patch)).await?;

    Ok(Action::requeue(Duration::from_secs(30)))
}

async fn cleanup(client: &Client, ns: &str, mlscaler: Arc<MLScaler>) -> Result<Action, Error> {
    // Reset replicas to min on deletion
    let deps: Api<Deployment> = Api::namespaced(client.clone(), ns);
    let target = &mlscaler.spec.target_deployment;
    let patch = json!({"spec": {"replicas": mlscaler.spec.min_replicas}});
    deps.patch(target, &PatchParams::default(), &Patch::Merge(patch)).await?;
    info!("Cleaned up '{}' for MLScaler deletion", target);
    Ok(Action::await_change())
}

fn error_policy(_obj: Arc<MLScaler>, err: &Error, _ctx: Arc<()>) -> Action {
    warn!("Reconciliation error: {:?}", err);
    Action::requeue(Duration::from_secs(5))
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    tracing_subscriber::fmt::init();
    let client = Client::try_default().await?;
    let mlscalers: Api<MLScaler> = Api::all(client.clone());
    let deps: Api<Deployment> = Api::all(client.clone()); // Watch Deployments for ownership
    Controller::new(mlscalers, Config::default())
        .owns(deps, Config::default())
        .run(reconcile, error_policy, Arc::new(()))
        .for_each(|res| async move {
            match res {
                Ok(_) => info!("Reconciled successfully"),
                Err(e) => error!("Reconciliation failed: {:?}", e),
            }
        })
        .await;
    Ok(())
}
