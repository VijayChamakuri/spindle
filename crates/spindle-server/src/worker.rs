//! Typed client for the loopback model protocol.

use std::time::Duration;

use reqwest::{Client, StatusCode, Url};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use spindle_core::allocator::RequestId;
use spindle_core::scheduler::{Decode, Extend, TokenId};

#[derive(Clone)]
pub(crate) struct Worker {
    client: Client,
    base: Url,
}

#[derive(Deserialize)]
pub(crate) struct WorkerHealth {
    pub status: String,
    pub mode: String,
    pub model: String,
    pub model_revision: Option<String>,
    pub dtype: String,
    pub device: String,
    pub block_size: usize,
    pub num_blocks: usize,
    #[serde(default)]
    pub weights: String,
    #[serde(default)]
    pub weight_bytes: u64,
    #[serde(default)]
    pub speculative: String,
}

#[derive(Deserialize)]
pub(crate) struct Prepared {
    pub prompt: Vec<TokenId>,
    pub max_new_tokens: usize,
    pub stop: Vec<String>,
    #[serde(default)]
    pub json_schema: Option<Value>,
}

pub(crate) enum PrepareError {
    Rejected(StatusCode, Value),
    Unavailable,
}

#[derive(Serialize)]
pub(crate) struct ExtendEntry {
    #[serde(flatten)]
    pub input: Extend,
    pub stop: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub json_schema: Option<Value>,
}

#[derive(Serialize)]
pub(crate) struct WorkerStep<'a> {
    pub session: &'a str,
    pub extend: &'a [ExtendEntry],
    pub decode: &'a [Decode],
    pub drop: &'a [RequestId],
}

#[derive(Deserialize)]
pub(crate) struct WorkerToken {
    pub id: RequestId,
    pub token: TokenId,
    pub delta: String,
    pub stop: bool,
    pub eos: bool,
}

#[derive(Deserialize)]
pub(crate) struct StepOutput {
    pub tokens: Vec<WorkerToken>,
    pub compute_ns: u64,
    #[serde(default)]
    pub spec_drafted: u64,
    #[serde(default)]
    pub spec_accepted: u64,
}

impl Worker {
    pub fn new(base: Url) -> Result<Self, reqwest::Error> {
        Ok(Self {
            client: Client::builder()
                .no_proxy()
                .redirect(reqwest::redirect::Policy::none())
                .connect_timeout(Duration::from_secs(2))
                .timeout(Duration::from_secs(60))
                .build()?,
            base,
        })
    }

    fn url(&self, path: &str) -> Url {
        self.base.join(path).expect("validated HTTP base URL")
    }

    pub async fn health(&self) -> Result<WorkerHealth, reqwest::Error> {
        self.client
            .get(self.url("/healthz"))
            .send()
            .await?
            .error_for_status()?
            .json()
            .await
    }

    pub async fn prepare(&self, chat: &Value) -> Result<Prepared, PrepareError> {
        let response = self
            .client
            .post(self.url("/prepare"))
            .json(chat)
            .send()
            .await
            .map_err(|_| PrepareError::Unavailable)?;
        let status = response.status();
        if status.is_client_error() {
            let error: Value = response
                .json()
                .await
                .map_err(|_| PrepareError::Unavailable)?;
            if error.get("error").and_then(Value::as_object).is_some() {
                return Err(PrepareError::Rejected(status, error));
            }
        } else if status.is_success() {
            return response.json().await.map_err(|_| PrepareError::Unavailable);
        }
        Err(PrepareError::Unavailable)
    }

    pub async fn step(&self, step: &WorkerStep<'_>) -> Result<StepOutput, reqwest::Error> {
        self.client
            .post(self.url("/step"))
            .json(step)
            .send()
            .await?
            .error_for_status()?
            .json()
            .await
    }
}
