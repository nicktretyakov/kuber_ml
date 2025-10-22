use kube::CustomResource;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

#[derive(Deserialize, Serialize, Clone, Debug, JsonSchema)]
pub struct CustomCondition {
    #[serde(rename = "type")]
    pub type_: String,
    pub status: String,
    pub reason: String,
    pub message: String,
    #[serde(rename = "lastTransitionTime")]
    pub last_transition_time: String,
}

#[derive(CustomResource, Deserialize, Serialize, Clone, Debug, JsonSchema)]
#[kube(
    group = "example.com",
    version = "v1",
    kind = "MLScaler",
    plural = "mlscalers"
)]
#[kube(namespaced)]
#[kube(status = "MLScalerStatus")]
#[kube(schema = "disabled")]
pub struct MLScalerSpec {
    pub target_deployment: String,
    pub min_replicas: i32,
    pub max_replicas: i32,
    pub metric: String,
    pub history_size: usize,
}

#[derive(Deserialize, Serialize, Clone, Debug, JsonSchema, Default)]
pub struct MLScalerStatus {
    pub current_replicas: i32,
    pub predicted_replicas: i32,
    pub conditions: Vec<CustomCondition>,
}
