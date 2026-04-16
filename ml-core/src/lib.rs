//! Depth inference abstraction layer with a practical CPU fallback and optional ONNX Runtime + DirectML support.

use anyhow::{Context, Result, anyhow, bail};
use image::{
    DynamicImage, GrayImage, ImageBuffer, Luma, RgbaImage,
    imageops::{FilterType, resize},
};
use serde::{Deserialize, Serialize};
use std::{
    env,
    path::{Path, PathBuf},
};
use thiserror::Error;
use tracing::warn;

#[cfg(feature = "onnx")]
use ort::{
    ep::{self, directml::PerformancePreference},
    session::{Session, builder::GraphOptimizationLevel},
    value::TensorRef,
};

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub enum DepthBackendKind {
    Cpu,
    DirectMl,
    Hybrid,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub enum CachePolicy {
    PreferCache,
    Refresh,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct DepthModelSpec {
    pub model_id: String,
    pub model_path: Option<PathBuf>,
    pub provider_preference: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct DepthInferenceRequest {
    pub asset_id: String,
    pub source_hash: String,
    pub frame_identity: Option<String>,
    pub model_id: String,
    pub settings_json: String,
    pub cache_policy: CachePolicy,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DepthArtifact {
    pub cache_key: String,
    pub backend_kind: DepthBackendKind,
    pub frame_identity: Option<String>,
    pub width: u32,
    pub height: u32,
    pub values: Vec<f32>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct DepthRunInfo {
    pub backend_kind: DepthBackendKind,
    pub cache_key: String,
    pub frame_identity: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DepthRuntimeSummary {
    pub preferred_backend: DepthBackendKind,
    pub model_id: String,
    pub model_path: Option<PathBuf>,
    pub runtime_dylib_path: Option<PathBuf>,
    pub last_error: Option<String>,
}

impl DepthRuntimeSummary {
    pub fn short_label(&self) -> String {
        match self.preferred_backend {
            DepthBackendKind::Cpu => "CPU heuristic depth".to_owned(),
            DepthBackendKind::DirectMl => {
                if let Some(error) = &self.last_error {
                    format!("CPU fallback ({})", compact_error(error))
                } else if let Some(runtime) = &self.runtime_dylib_path {
                    format!(
                        "DirectML via {}",
                        runtime
                            .file_name()
                            .and_then(|name| name.to_str())
                            .unwrap_or("onnxruntime.dll")
                    )
                } else if self.model_path.is_some() {
                    "DirectML ready".to_owned()
                } else {
                    "CPU fallback (missing ONNX model)".to_owned()
                }
            }
            DepthBackendKind::Hybrid => "Hybrid".to_owned(),
        }
    }
}

#[derive(Debug, Error, Clone, Copy, PartialEq, Eq)]
pub enum DepthError {
    #[error("depth inference backend is not configured")]
    BackendUnavailable,
    #[error("depth inference model is unavailable")]
    ModelUnavailable,
    #[error("depth input image must not be empty")]
    EmptyImage,
}

pub trait DepthProvider {
    fn backend_kind(&self) -> DepthBackendKind;
    fn infer_depth(
        &mut self,
        request: &DepthInferenceRequest,
        image: &RgbaImage,
    ) -> Result<DepthArtifact>;
}

#[derive(Debug, Clone)]
pub struct CpuDepthProvider {
    pub edge_emphasis: f32,
}

impl Default for CpuDepthProvider {
    fn default() -> Self {
        Self {
            edge_emphasis: 0.35,
        }
    }
}

impl DepthProvider for CpuDepthProvider {
    fn backend_kind(&self) -> DepthBackendKind {
        DepthBackendKind::Cpu
    }

    fn infer_depth(
        &mut self,
        request: &DepthInferenceRequest,
        image: &RgbaImage,
    ) -> Result<DepthArtifact> {
        if image.width() == 0 || image.height() == 0 {
            return Err(DepthError::EmptyImage.into());
        }

        let edge_emphasis = extract_setting(&request.settings_json, "depth_smoothing")
            .map(|value| 1.0 - value.clamp(0.0, 0.95))
            .unwrap_or(self.edge_emphasis);
        let luma = to_luma(image);
        let edges = sobel_edges(&luma);
        let mut values = Vec::with_capacity((image.width() * image.height()) as usize);
        for (luma_pixel, edge_pixel) in luma.pixels().zip(edges.pixels()) {
            let luminance = luma_pixel[0] as f32 / 255.0;
            let edge = edge_pixel[0] as f32 / 255.0;
            let depth =
                ((1.0 - luminance) * (1.0 - edge * edge_emphasis) + edge * 0.15).clamp(0.0, 1.0);
            values.push(depth);
        }

        Ok(DepthArtifact {
            cache_key: cache_key_for_request(request),
            backend_kind: DepthBackendKind::Cpu,
            frame_identity: request.frame_identity.clone(),
            width: image.width(),
            height: image.height(),
            values,
        })
    }
}

#[derive(Debug)]
pub struct DirectMlDepthProvider {
    pub model: DepthModelSpec,
    #[cfg(feature = "onnx")]
    state: DirectMlProviderState,
}

#[cfg(feature = "onnx")]
#[derive(Debug)]
enum DirectMlProviderState {
    Uninitialized,
    Ready(OnnxDepthSession),
    Failed { message: String, kind: DepthError },
}

#[cfg(feature = "onnx")]
#[derive(Debug)]
struct OnnxDepthSession {
    session: Session,
    model_path: PathBuf,
    runtime_dylib_path: Option<PathBuf>,
    input_shape: Vec<usize>,
    input_layout: TensorLayout,
    input_width: usize,
    input_height: usize,
}

#[cfg(feature = "onnx")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TensorLayout {
    Nchw,
    Nhwc,
}

#[cfg(feature = "onnx")]
#[derive(Debug, Clone, Copy)]
struct PreprocessProfile {
    mean: [f32; 3],
    std: [f32; 3],
}

impl DirectMlDepthProvider {
    pub fn new(model: DepthModelSpec) -> Self {
        Self {
            model,
            #[cfg(feature = "onnx")]
            state: DirectMlProviderState::Uninitialized,
        }
    }

    pub fn runtime_summary(&self) -> DepthRuntimeSummary {
        #[cfg(feature = "onnx")]
        {
            match &self.state {
                DirectMlProviderState::Ready(runtime) => DepthRuntimeSummary {
                    preferred_backend: DepthBackendKind::DirectMl,
                    model_id: self.model.model_id.clone(),
                    model_path: Some(runtime.model_path.clone()),
                    runtime_dylib_path: runtime.runtime_dylib_path.clone(),
                    last_error: None,
                },
                DirectMlProviderState::Failed { message, .. } => DepthRuntimeSummary {
                    preferred_backend: DepthBackendKind::DirectMl,
                    model_id: self.model.model_id.clone(),
                    model_path: discover_model_path(&self.model),
                    runtime_dylib_path: discover_ort_dylib_path(),
                    last_error: Some(message.clone()),
                },
                DirectMlProviderState::Uninitialized => DepthRuntimeSummary {
                    preferred_backend: DepthBackendKind::DirectMl,
                    model_id: self.model.model_id.clone(),
                    model_path: discover_model_path(&self.model),
                    runtime_dylib_path: discover_ort_dylib_path(),
                    last_error: None,
                },
            }
        }
        #[cfg(not(feature = "onnx"))]
        {
            DepthRuntimeSummary {
                preferred_backend: DepthBackendKind::DirectMl,
                model_id: self.model.model_id.clone(),
                model_path: discover_model_path(&self.model),
                runtime_dylib_path: discover_ort_dylib_path(),
                last_error: Some("onnx feature is disabled".to_owned()),
            }
        }
    }

    #[cfg(feature = "onnx")]
    fn ensure_session(&mut self) -> Result<&mut OnnxDepthSession> {
        if matches!(self.state, DirectMlProviderState::Uninitialized) {
            self.state = match build_onnx_session(&self.model) {
                Ok(runtime) => DirectMlProviderState::Ready(runtime),
                Err(error) => {
                    let kind = error
                        .chain()
                        .find_map(|entry| entry.downcast_ref::<DepthError>())
                        .copied()
                        .unwrap_or(DepthError::BackendUnavailable);
                    DirectMlProviderState::Failed {
                        message: format!("{error:#}"),
                        kind,
                    }
                }
            };
        }

        match &mut self.state {
            DirectMlProviderState::Ready(runtime) => Ok(runtime),
            DirectMlProviderState::Failed { message, kind } => {
                Err(anyhow!(*kind)).with_context(|| message.clone())
            }
            DirectMlProviderState::Uninitialized => unreachable!(),
        }
    }
}

impl DepthProvider for DirectMlDepthProvider {
    fn backend_kind(&self) -> DepthBackendKind {
        DepthBackendKind::DirectMl
    }

    fn infer_depth(
        &mut self,
        request: &DepthInferenceRequest,
        image: &RgbaImage,
    ) -> Result<DepthArtifact> {
        if image.width() == 0 || image.height() == 0 {
            return Err(DepthError::EmptyImage.into());
        }

        #[cfg(feature = "onnx")]
        {
            let model_id = self.model.model_id.clone();
            let runtime = self.ensure_session()?;
            let profile = preprocess_profile_for_model(&model_id);
            let input_tensor = prepare_input_tensor(
                image,
                runtime.input_width,
                runtime.input_height,
                runtime.input_layout,
                runtime.input_shape.as_slice(),
                profile,
            )?;
            let input =
                TensorRef::<f32>::from_array_view((runtime.input_shape.clone(), &input_tensor[..]))
                    .context("failed to build ONNX input tensor")?;
            let outputs = runtime
                .session
                .run(ort::inputs![input])
                .context("DirectML session execution failed")?;
            if outputs.len() == 0 {
                bail!("depth model returned no outputs");
            }
            let output = &outputs[0];
            let (shape, data) = output
                .try_extract_tensor::<f32>()
                .context("failed to extract DirectML depth tensor")?;
            let depth_image =
                depth_tensor_to_image(shape.as_ref(), data, image.width(), image.height())?;

            return Ok(DepthArtifact {
                cache_key: cache_key_for_request(request),
                backend_kind: DepthBackendKind::DirectMl,
                frame_identity: request.frame_identity.clone(),
                width: depth_image.width(),
                height: depth_image.height(),
                values: depth_image
                    .pixels()
                    .map(|pixel| pixel[0] as f32 / 255.0)
                    .collect(),
            });
        }

        #[cfg(not(feature = "onnx"))]
        {
            let _ = &self.model;
            Err(DepthError::BackendUnavailable.into())
        }
    }
}

#[derive(Debug)]
pub struct HybridDepthProvider {
    directml: Option<DirectMlDepthProvider>,
    cpu: CpuDepthProvider,
    last_backend: DepthBackendKind,
}

impl HybridDepthProvider {
    pub fn new(model: DepthModelSpec) -> Self {
        Self {
            directml: Some(DirectMlDepthProvider::new(model)),
            cpu: CpuDepthProvider::default(),
            last_backend: DepthBackendKind::Cpu,
        }
    }

    pub fn cpu_only() -> Self {
        Self {
            directml: None,
            cpu: CpuDepthProvider::default(),
            last_backend: DepthBackendKind::Cpu,
        }
    }

    pub fn last_backend(&self) -> DepthBackendKind {
        self.last_backend
    }

    pub fn runtime_summary(&self) -> DepthRuntimeSummary {
        if let Some(directml) = &self.directml {
            directml.runtime_summary()
        } else {
            DepthRuntimeSummary {
                preferred_backend: DepthBackendKind::Cpu,
                model_id: "cpu-fallback".to_owned(),
                model_path: None,
                runtime_dylib_path: None,
                last_error: None,
            }
        }
    }
}

impl DepthProvider for HybridDepthProvider {
    fn backend_kind(&self) -> DepthBackendKind {
        DepthBackendKind::Hybrid
    }

    fn infer_depth(
        &mut self,
        request: &DepthInferenceRequest,
        image: &RgbaImage,
    ) -> Result<DepthArtifact> {
        if let Some(directml) = self.directml.as_mut() {
            match directml.infer_depth(request, image) {
                Ok(mut artifact) => {
                    artifact.backend_kind = DepthBackendKind::DirectMl;
                    self.last_backend = DepthBackendKind::DirectMl;
                    return Ok(artifact);
                }
                Err(error) => {
                    warn!("DirectML depth provider unavailable, falling back to CPU: {error:#}");
                }
            }
        }

        let mut artifact = self.cpu.infer_depth(request, image)?;
        artifact.backend_kind = DepthBackendKind::Cpu;
        self.last_backend = DepthBackendKind::Cpu;
        Ok(artifact)
    }
}

pub fn cache_key_for_request(request: &DepthInferenceRequest) -> String {
    let payload = format!(
        "{}:{}:{}:{}:{}:{:?}",
        request.asset_id,
        request.source_hash,
        request.frame_identity.as_deref().unwrap_or("still"),
        request.model_id,
        request.settings_json,
        request.cache_policy
    );
    blake3::hash(payload.as_bytes()).to_hex().to_string()
}

pub fn artifact_to_image(artifact: &DepthArtifact) -> GrayImage {
    let mut image =
        ImageBuffer::from_pixel(artifact.width.max(1), artifact.height.max(1), Luma([0]));
    for (index, pixel) in image.pixels_mut().enumerate() {
        let value = artifact.values.get(index).copied().unwrap_or_default();
        pixel[0] = (value.clamp(0.0, 1.0) * 255.0).round() as u8;
    }
    image
}

pub fn image_to_artifact(
    request: &DepthInferenceRequest,
    backend_kind: DepthBackendKind,
    image: &GrayImage,
) -> DepthArtifact {
    let values = image
        .pixels()
        .map(|pixel| pixel[0] as f32 / 255.0)
        .collect::<Vec<_>>();
    DepthArtifact {
        cache_key: cache_key_for_request(request),
        backend_kind,
        frame_identity: request.frame_identity.clone(),
        width: image.width(),
        height: image.height(),
        values,
    }
}

pub fn default_model_candidates(model_id: &str) -> Vec<PathBuf> {
    let mut candidates = Vec::new();
    let model_names = candidate_model_names(model_id);

    if let Ok(current_dir) = env::current_dir() {
        append_model_search_roots(&mut candidates, &current_dir, &model_names);
    }
    if let Some(exe_dir) = current_exe_dir() {
        append_model_search_roots(&mut candidates, &exe_dir, &model_names);
    }
    if let Some(workspace_root) = workspace_root() {
        append_model_search_roots(&mut candidates, &workspace_root, &model_names);
    }

    dedupe_paths(candidates)
}

pub fn discover_model_path(spec: &DepthModelSpec) -> Option<PathBuf> {
    let mut candidates = Vec::new();
    if let Some(path) = spec.model_path.clone() {
        candidates.push(path);
    }
    if let Some(path) = env_var_path("ASCII_DEPTH_MODEL_PATH") {
        candidates.push(path);
    }
    if let Some(path) = env_var_path(&format!(
        "ASCII_DEPTH_MODEL_{}",
        normalize_env_key(&spec.model_id)
    )) {
        candidates.push(path);
    }
    candidates.extend(default_model_candidates(&spec.model_id));
    dedupe_paths(candidates)
        .into_iter()
        .find(|path| path.is_file())
}

pub fn discover_ort_dylib_path() -> Option<PathBuf> {
    let mut candidates = Vec::new();
    if let Some(path) = env_var_path("ORT_DYLIB_PATH") {
        candidates.push(path);
    }
    if let Ok(current_dir) = env::current_dir() {
        append_runtime_candidates(&mut candidates, &current_dir);
    }
    if let Some(exe_dir) = current_exe_dir() {
        append_runtime_candidates(&mut candidates, &exe_dir);
    }
    if let Some(workspace_root) = workspace_root() {
        append_runtime_candidates(&mut candidates, &workspace_root);
    }
    dedupe_paths(candidates)
        .into_iter()
        .find(|path| path.is_file())
}

fn extract_setting(settings_json: &str, key: &str) -> Option<f32> {
    let value = serde_json::from_str::<serde_json::Value>(settings_json).ok()?;
    value.get(key)?.as_f64().map(|raw| raw as f32)
}

fn to_luma(image: &RgbaImage) -> GrayImage {
    ImageBuffer::from_fn(image.width(), image.height(), |x, y| {
        let pixel = image.get_pixel(x, y);
        let luminance =
            (0.2126 * pixel[0] as f32 + 0.7152 * pixel[1] as f32 + 0.0722 * pixel[2] as f32)
                .round()
                .clamp(0.0, 255.0) as u8;
        Luma([luminance])
    })
}

fn sobel_edges(image: &GrayImage) -> GrayImage {
    let kernel_x = [[-1_i32, 0, 1], [-2, 0, 2], [-1, 0, 1]];
    let kernel_y = [[1_i32, 2, 1], [0, 0, 0], [-1, -2, -1]];
    ImageBuffer::from_fn(image.width(), image.height(), |x, y| {
        let mut gx = 0_i32;
        let mut gy = 0_i32;
        for kernel_y_index in 0..3 {
            for kernel_x_index in 0..3 {
                let sample_x = x as i32 + kernel_x_index as i32 - 1;
                let sample_y = y as i32 + kernel_y_index as i32 - 1;
                let pixel = sample_gray(image, sample_x, sample_y)[0] as i32;
                gx += pixel * kernel_x[kernel_y_index][kernel_x_index];
                gy += pixel * kernel_y[kernel_y_index][kernel_x_index];
            }
        }
        let magnitude = ((gx.pow(2) + gy.pow(2)) as f32).sqrt().clamp(0.0, 1024.0);
        Luma([((magnitude / 1024.0) * 255.0).round() as u8])
    })
}

fn sample_gray(image: &GrayImage, x: i32, y: i32) -> Luma<u8> {
    let clamped_x = x.clamp(0, image.width() as i32 - 1) as u32;
    let clamped_y = y.clamp(0, image.height() as i32 - 1) as u32;
    *image.get_pixel(clamped_x, clamped_y)
}

fn candidate_model_names(model_id: &str) -> Vec<String> {
    let canonical = model_id.trim().trim_end_matches(".onnx");
    let mut names = vec![format!("{canonical}.onnx")];
    if canonical.eq_ignore_ascii_case("depth-small") {
        names.push("depth_small.onnx".to_owned());
        names.push("midas-small.onnx".to_owned());
        names.push("midas_small.onnx".to_owned());
    }
    names
}

fn append_model_search_roots(target: &mut Vec<PathBuf>, root: &Path, model_names: &[String]) {
    for name in model_names {
        target.push(root.join("models").join(name));
        target.push(root.join("assets").join("models").join(name));
        target.push(root.join(name));
        let base = name.trim_end_matches(".onnx");
        target.push(root.join("models").join(base).join("model.onnx"));
        target.push(
            root.join("assets")
                .join("models")
                .join(base)
                .join("model.onnx"),
        );
    }
}

fn append_runtime_candidates(target: &mut Vec<PathBuf>, root: &Path) {
    target.push(root.join("onnxruntime.dll"));
    target.push(root.join("lib").join("onnxruntime.dll"));
    target.push(root.join("bin").join("onnxruntime.dll"));
}

fn dedupe_paths(paths: Vec<PathBuf>) -> Vec<PathBuf> {
    let mut unique = Vec::new();
    for path in paths {
        if !unique.iter().any(|existing| existing == &path) {
            unique.push(path);
        }
    }
    unique
}

fn env_var_path(key: &str) -> Option<PathBuf> {
    let value = env::var_os(key)?;
    if value.is_empty() {
        return None;
    }
    Some(PathBuf::from(value))
}

fn normalize_env_key(value: &str) -> String {
    value
        .chars()
        .map(|ch| {
            if ch.is_ascii_alphanumeric() {
                ch.to_ascii_uppercase()
            } else {
                '_'
            }
        })
        .collect()
}

fn current_exe_dir() -> Option<PathBuf> {
    env::current_exe().ok()?.parent().map(Path::to_path_buf)
}

fn workspace_root() -> Option<PathBuf> {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .map(Path::to_path_buf)
}

fn compact_error(value: &str) -> &str {
    value.lines().next().unwrap_or(value)
}

#[cfg(feature = "onnx")]
fn build_onnx_session(model: &DepthModelSpec) -> Result<OnnxDepthSession> {
    let model_path = discover_model_path(model).ok_or(DepthError::ModelUnavailable)?;
    let runtime_dylib_path = discover_ort_dylib_path();

    if let Some(runtime_dylib_path) = runtime_dylib_path.as_ref() {
        let _ = ort::init_from(runtime_dylib_path)
            .with_context(|| format!("failed to load {}", runtime_dylib_path.display()))?
            .commit();
    } else {
        let _ = ort::init().commit();
    }

    let builder = Session::builder().context("failed to create ONNX session builder")?;
    let builder = builder
        .with_execution_providers([ep::DirectML::default()
            .with_performance_preference(PerformancePreference::HighPerformance)
            .build()
            .error_on_failure()])
        .map_err(|error| anyhow!("failed to register DirectML execution provider: {error}"))?;
    let builder = builder
        .with_optimization_level(GraphOptimizationLevel::Level3)
        .map_err(|error| anyhow!("failed to configure ONNX optimization level: {error}"))?;
    let builder = builder
        .with_parallel_execution(true)
        .map_err(|error| anyhow!("failed to enable parallel ONNX execution: {error}"))?;
    let mut builder = builder
        .with_intra_threads(1)
        .map_err(|error| anyhow!("failed to configure ONNX intra-op threads: {error}"))?;
    let session = builder
        .commit_from_file(&model_path)
        .with_context(|| format!("failed to load depth model {}", model_path.display()))?;

    let input = session
        .inputs()
        .first()
        .ok_or_else(|| anyhow!("depth model exposes no inputs"))?;
    let input_shape = input
        .dtype()
        .tensor_shape()
        .ok_or_else(|| anyhow!("depth model input is not a tensor"))?;
    let (input_layout, normalized_shape, input_width, input_height) =
        resolve_input_tensor(input_shape.as_ref(), &model.model_id)?;

    Ok(OnnxDepthSession {
        session,
        model_path,
        runtime_dylib_path,
        input_shape: normalized_shape,
        input_layout,
        input_width,
        input_height,
    })
}

#[cfg(feature = "onnx")]
fn preprocess_profile_for_model(model_id: &str) -> PreprocessProfile {
    let canonical = model_id.to_ascii_lowercase();
    if canonical.contains("midas") || canonical.contains("depth-small") {
        PreprocessProfile {
            mean: [0.485, 0.456, 0.406],
            std: [0.229, 0.224, 0.225],
        }
    } else {
        PreprocessProfile {
            mean: [0.5, 0.5, 0.5],
            std: [0.5, 0.5, 0.5],
        }
    }
}

#[cfg(feature = "onnx")]
fn resolve_input_tensor(
    shape: &[i64],
    model_id: &str,
) -> Result<(TensorLayout, Vec<usize>, usize, usize)> {
    let default_edge = if model_id.to_ascii_lowercase().contains("small") {
        256
    } else {
        384
    };

    match shape.len() {
        4 => {
            let channels_first = if shape[1] == 3 || shape[1] == -1 {
                shape[3] != 3
            } else {
                shape[3] != 3
            };
            if channels_first {
                let height = resolve_dim(shape[2], default_edge);
                let width = resolve_dim(shape[3], default_edge);
                Ok((
                    TensorLayout::Nchw,
                    vec![resolve_dim(shape[0], 1), 3, height, width],
                    width,
                    height,
                ))
            } else {
                let height = resolve_dim(shape[1], default_edge);
                let width = resolve_dim(shape[2], default_edge);
                Ok((
                    TensorLayout::Nhwc,
                    vec![resolve_dim(shape[0], 1), height, width, 3],
                    width,
                    height,
                ))
            }
        }
        3 => {
            let channels_first = shape[0] == 3 || shape[0] == -1;
            if channels_first {
                let height = resolve_dim(shape[1], default_edge);
                let width = resolve_dim(shape[2], default_edge);
                Ok((TensorLayout::Nchw, vec![3, height, width], width, height))
            } else {
                let height = resolve_dim(shape[0], default_edge);
                let width = resolve_dim(shape[1], default_edge);
                Ok((TensorLayout::Nhwc, vec![height, width, 3], width, height))
            }
        }
        rank => bail!("unsupported depth model input rank {rank}; expected 3D or 4D tensor"),
    }
}

#[cfg(feature = "onnx")]
fn prepare_input_tensor(
    image: &RgbaImage,
    target_width: usize,
    target_height: usize,
    layout: TensorLayout,
    input_shape: &[usize],
    profile: PreprocessProfile,
) -> Result<Vec<f32>> {
    let resized = DynamicImage::ImageRgba8(image.clone())
        .resize_exact(
            target_width as u32,
            target_height as u32,
            FilterType::Triangle,
        )
        .to_rgb8();
    let plane = target_width * target_height;
    let mut data = vec![0.0_f32; input_shape.iter().product()];

    for (index, pixel) in resized.pixels().enumerate() {
        let channels = [
            ((pixel[0] as f32 / 255.0) - profile.mean[0]) / profile.std[0],
            ((pixel[1] as f32 / 255.0) - profile.mean[1]) / profile.std[1],
            ((pixel[2] as f32 / 255.0) - profile.mean[2]) / profile.std[2],
        ];

        match (layout, input_shape.len()) {
            (TensorLayout::Nchw, 4) | (TensorLayout::Nchw, 3) => {
                data[index] = channels[0];
                data[plane + index] = channels[1];
                data[2 * plane + index] = channels[2];
            }
            (TensorLayout::Nhwc, 4) | (TensorLayout::Nhwc, 3) => {
                let base = index * 3;
                data[base] = channels[0];
                data[base + 1] = channels[1];
                data[base + 2] = channels[2];
            }
            _ => bail!(
                "unsupported depth model input tensor shape: {:?}",
                input_shape
            ),
        }
    }

    Ok(data)
}

#[cfg(feature = "onnx")]
fn depth_tensor_to_image(
    shape: &[i64],
    data: &[f32],
    target_width: u32,
    target_height: u32,
) -> Result<GrayImage> {
    let (width, height, plane) = first_depth_plane(shape, data)?;
    let normalized = normalize_plane(&plane);
    let image = ImageBuffer::from_fn(width as u32, height as u32, |x, y| {
        let index = y as usize * width + x as usize;
        Luma([(normalized[index] * 255.0).round() as u8])
    });

    if image.width() == target_width && image.height() == target_height {
        Ok(image)
    } else {
        Ok(resize(
            &image,
            target_width,
            target_height,
            FilterType::Triangle,
        ))
    }
}

#[cfg(feature = "onnx")]
fn first_depth_plane(shape: &[i64], data: &[f32]) -> Result<(usize, usize, Vec<f32>)> {
    match shape.len() {
        4 => {
            if shape[1] == 1 || (shape[1] > 0 && shape[3] != 1) {
                let height = resolve_dim(shape[2], 1);
                let width = resolve_dim(shape[3], 1);
                let plane = width * height;
                Ok((width, height, data.iter().take(plane).copied().collect()))
            } else if shape[3] == 1 {
                let height = resolve_dim(shape[1], 1);
                let width = resolve_dim(shape[2], 1);
                let plane = extract_interleaved_plane(data, width, height, 1);
                Ok((width, height, plane))
            } else {
                bail!("unsupported 4D depth output shape: {:?}", shape);
            }
        }
        3 => {
            if shape[0] == 1 {
                let height = resolve_dim(shape[1], 1);
                let width = resolve_dim(shape[2], 1);
                let plane = width * height;
                Ok((width, height, data.iter().take(plane).copied().collect()))
            } else if shape[2] == 1 {
                let height = resolve_dim(shape[0], 1);
                let width = resolve_dim(shape[1], 1);
                let plane = extract_interleaved_plane(data, width, height, 1);
                Ok((width, height, plane))
            } else {
                let height = resolve_dim(shape[1], 1);
                let width = resolve_dim(shape[2], 1);
                let plane = width * height;
                Ok((width, height, data.iter().take(plane).copied().collect()))
            }
        }
        2 => {
            let height = resolve_dim(shape[0], 1);
            let width = resolve_dim(shape[1], 1);
            Ok((width, height, data.to_vec()))
        }
        rank => bail!("unsupported depth output rank {rank}; expected 2D, 3D, or 4D tensor"),
    }
}

#[cfg(feature = "onnx")]
fn extract_interleaved_plane(
    data: &[f32],
    width: usize,
    height: usize,
    channels: usize,
) -> Vec<f32> {
    let mut plane = Vec::with_capacity(width * height);
    for index in 0..(width * height) {
        plane.push(*data.get(index * channels).unwrap_or(&0.0));
    }
    plane
}

#[cfg(feature = "onnx")]
fn normalize_plane(data: &[f32]) -> Vec<f32> {
    let mut min_value = f32::INFINITY;
    let mut max_value = f32::NEG_INFINITY;
    for value in data.iter().copied().filter(|value| value.is_finite()) {
        min_value = min_value.min(value);
        max_value = max_value.max(value);
    }

    if !min_value.is_finite() || !max_value.is_finite() || (max_value - min_value).abs() < 1e-6 {
        return vec![0.0; data.len()];
    }

    data.iter()
        .map(|value| {
            if !value.is_finite() {
                0.0
            } else {
                ((value - min_value) / (max_value - min_value)).clamp(0.0, 1.0)
            }
        })
        .collect()
}

#[cfg(feature = "onnx")]
fn resolve_dim(dim: i64, fallback: usize) -> usize {
    if dim > 0 { dim as usize } else { fallback }
}

#[cfg(feature = "onnx")]
pub mod onnx {
    pub fn provider_name() -> &'static str {
        "onnx-runtime-directml"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgba;

    fn sample_image() -> RgbaImage {
        ImageBuffer::from_fn(16, 12, |x, y| {
            let depthish = ((x + y) as f32 / 27.0 * 255.0).round() as u8;
            Rgba([depthish, 255_u8.saturating_sub(depthish), 96, 255])
        })
    }

    #[test]
    fn cache_keys_are_deterministic() {
        let request = DepthInferenceRequest {
            asset_id: "asset".to_owned(),
            source_hash: "hash".to_owned(),
            frame_identity: Some("frame:12".to_owned()),
            model_id: "depth-small".to_owned(),
            settings_json: "{\"quality\":\"preview\"}".to_owned(),
            cache_policy: CachePolicy::PreferCache,
        };

        let first = cache_key_for_request(&request);
        let second = cache_key_for_request(&request);

        assert_eq!(first, second);
    }

    #[test]
    fn cpu_depth_provider_returns_image_sized_depth() {
        let mut provider = CpuDepthProvider::default();
        let request = DepthInferenceRequest {
            asset_id: "asset".to_owned(),
            source_hash: "hash".to_owned(),
            frame_identity: None,
            model_id: "depth-small".to_owned(),
            settings_json: "{\"depth_smoothing\":0.25}".to_owned(),
            cache_policy: CachePolicy::PreferCache,
        };
        let image = sample_image();

        let artifact = provider.infer_depth(&request, &image).unwrap();

        assert_eq!(artifact.width, image.width());
        assert_eq!(artifact.height, image.height());
        assert_eq!(
            artifact.values.len(),
            (image.width() * image.height()) as usize
        );
        assert!(
            artifact
                .values
                .iter()
                .all(|value| (0.0..=1.0).contains(value))
        );
    }

    #[test]
    fn hybrid_provider_falls_back_to_cpu() {
        let mut provider = HybridDepthProvider::new(DepthModelSpec {
            model_id: "depth-small".to_owned(),
            model_path: None,
            provider_preference: Some("directml".to_owned()),
        });
        let request = DepthInferenceRequest {
            asset_id: "asset".to_owned(),
            source_hash: "hash".to_owned(),
            frame_identity: Some("still".to_owned()),
            model_id: "depth-small".to_owned(),
            settings_json: "{}".to_owned(),
            cache_policy: CachePolicy::PreferCache,
        };

        let artifact = provider.infer_depth(&request, &sample_image()).unwrap();

        assert_eq!(artifact.backend_kind, DepthBackendKind::Cpu);
        assert_eq!(provider.last_backend(), DepthBackendKind::Cpu);
    }

    #[test]
    fn artifact_images_round_trip() {
        let request = DepthInferenceRequest {
            asset_id: "asset".to_owned(),
            source_hash: "hash".to_owned(),
            frame_identity: Some("frame:0".to_owned()),
            model_id: "depth-small".to_owned(),
            settings_json: "{}".to_owned(),
            cache_policy: CachePolicy::PreferCache,
        };
        let artifact = DepthArtifact {
            cache_key: cache_key_for_request(&request),
            backend_kind: DepthBackendKind::Cpu,
            frame_identity: request.frame_identity.clone(),
            width: 4,
            height: 1,
            values: vec![0.0, 0.25, 0.5, 1.0],
        };

        let image = artifact_to_image(&artifact);
        let rebuilt = image_to_artifact(&request, DepthBackendKind::Cpu, &image);

        assert_eq!(rebuilt.width, 4);
        assert_eq!(rebuilt.height, 1);
        assert_eq!(rebuilt.values.len(), 4);
    }

    #[test]
    fn default_model_candidates_include_expected_filenames() {
        let candidates = default_model_candidates("depth-small");
        assert!(candidates.iter().any(|path| {
            path.file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| name.eq_ignore_ascii_case("depth-small.onnx"))
        }));
    }

    #[test]
    fn runtime_summary_reports_missing_model_before_init() {
        let provider = DirectMlDepthProvider::new(DepthModelSpec {
            model_id: "depth-small".to_owned(),
            model_path: None,
            provider_preference: Some("directml".to_owned()),
        });

        let summary = provider.runtime_summary();

        assert_eq!(summary.preferred_backend, DepthBackendKind::DirectMl);
        assert_eq!(summary.model_id, "depth-small");
    }

    #[cfg(feature = "onnx")]
    #[test]
    fn directml_provider_reports_missing_model_when_explicit_path_does_not_exist() {
        let mut provider = DirectMlDepthProvider::new(DepthModelSpec {
            model_id: "depth-small".to_owned(),
            model_path: Some(PathBuf::from("Z:/definitely/missing/depth-small.onnx")),
            provider_preference: Some("directml".to_owned()),
        });
        let request = DepthInferenceRequest {
            asset_id: "asset".to_owned(),
            source_hash: "hash".to_owned(),
            frame_identity: Some("still".to_owned()),
            model_id: "depth-small".to_owned(),
            settings_json: "{}".to_owned(),
            cache_policy: CachePolicy::PreferCache,
        };

        let error = provider.infer_depth(&request, &sample_image()).unwrap_err();
        let depth_error = error
            .chain()
            .find_map(|entry| entry.downcast_ref::<DepthError>())
            .copied();

        assert_eq!(depth_error, Some(DepthError::ModelUnavailable));
    }
}
