mod cpu;
mod gpu;

use anyhow::{Result, anyhow};
use image::RgbaImage;
use media_core::{AssetKind, MediaMetadata};
use ml_core::DepthBackendKind;
use project_core::{
    Camera3DState, CompositionRecord, GraphDocument, NodeKind, NodeSpec, RenderTarget,
    SequenceRecord, ThreeDSettings,
};
use std::{
    collections::{HashMap, HashSet, VecDeque},
    path::{Path, PathBuf},
    time::Instant,
};
use thiserror::Error;
use tracing::warn;

pub use cpu::CpuRenderer;
pub use gpu::{GpuRenderBridge, GpuRenderer, create_headless_bridge_for_tests};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RenderQuality {
    Draft,
    Preview,
    Final,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RenderSourceKind {
    Still,
    Temporal,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RenderInteractionMode {
    Interactive,
    Settled,
    Export,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RenderTimeContext {
    pub time_seconds: f32,
    pub frame_index: u64,
    pub source_kind: RenderSourceKind,
    pub interaction_mode: RenderInteractionMode,
}

impl Default for RenderTimeContext {
    fn default() -> Self {
        Self {
            time_seconds: 0.0,
            frame_index: 0,
            source_kind: RenderSourceKind::Still,
            interaction_mode: RenderInteractionMode::Settled,
        }
    }
}

#[derive(Debug, Clone)]
pub struct ThreeDRenderContext {
    pub camera: Camera3DState,
    pub settings: ThreeDSettings,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RenderOutputs {
    pub preview_surface: bool,
    pub image_readback: bool,
    pub ascii_data: bool,
}

impl RenderOutputs {
    pub fn preview() -> Self {
        Self {
            preview_surface: true,
            image_readback: false,
            ascii_data: false,
        }
    }

    pub fn export_image() -> Self {
        Self {
            preview_surface: false,
            image_readback: true,
            ascii_data: false,
        }
    }

    pub fn export_ascii() -> Self {
        Self {
            preview_surface: false,
            image_readback: false,
            ascii_data: true,
        }
    }
}

impl Default for RenderOutputs {
    fn default() -> Self {
        Self::preview()
    }
}

#[derive(Debug, Clone)]
pub struct RenderAsset {
    pub asset_id: String,
    pub kind: AssetKind,
    pub source_path: PathBuf,
    pub preview_path: Option<PathBuf>,
    pub content_hash: String,
    pub metadata: MediaMetadata,
}

impl RenderAsset {
    pub fn path_for_interaction(&self, interaction_mode: RenderInteractionMode) -> &Path {
        match interaction_mode {
            RenderInteractionMode::Interactive
            | RenderInteractionMode::Settled
            | RenderInteractionMode::Export => self.source_path.as_path(),
        }
    }

    pub fn preview_source_label(&self, interaction_mode: RenderInteractionMode) -> &'static str {
        match interaction_mode {
            RenderInteractionMode::Interactive
            | RenderInteractionMode::Settled
            | RenderInteractionMode::Export => "source",
        }
    }
}

#[derive(Debug, Clone)]
pub struct RenderRequest {
    pub composition: CompositionRecord,
    pub sequence: Option<SequenceRecord>,
    pub assets: Vec<RenderAsset>,
    pub target: RenderTarget,
    pub time: RenderTimeContext,
    pub quality: RenderQuality,
    pub output_size: Option<(u32, u32)>,
    pub outputs: RenderOutputs,
    pub cache_root: Option<PathBuf>,
    pub three_d: ThreeDRenderContext,
}

#[derive(Debug, Clone)]
pub struct CompiledGraph {
    pub target: RenderTarget,
    pub output_node_id: String,
    pub ordered_nodes: Vec<NodeSpec>,
}

#[derive(Debug)]
pub struct GpuPreviewTexture {
    pub texture: wgpu::Texture,
    pub view: wgpu::TextureView,
    pub size: [u32; 2],
}

#[derive(Debug)]
pub enum RenderPreview {
    CpuImage(RgbaImage),
    GpuTexture(GpuPreviewTexture),
}

#[derive(Debug)]
pub struct RenderResult {
    pub preview: Option<RenderPreview>,
    pub image: Option<RgbaImage>,
    pub ascii_text: Option<String>,
    pub ascii_html: Option<String>,
    pub size: [u32; 2],
    pub diagnostics: RenderDiagnostics,
    pub artifacts: Vec<GeneratedArtifact>,
}

#[derive(Debug, Clone)]
pub struct RenderDiagnostics {
    pub backend_name: String,
    pub interaction_mode: RenderInteractionMode,
    pub preview_source: Option<String>,
    pub depth_backend: Option<DepthBackendKind>,
    pub depth_runtime: Option<String>,
    pub depth_model_path: Option<String>,
    pub depth_cache_key: Option<String>,
    pub depth_cache_hit: bool,
    pub frame_identity: Option<String>,
    pub depth_frame_identity: Option<String>,
    pub decode_ms: Option<f32>,
    pub render_ms: Option<f32>,
    pub present_ms: Option<f32>,
    pub depth_prep_frame_ms: Option<f32>,
    pub depth_prep_total_ms: Option<f32>,
    pub frame_cache_hit_rate: Option<f32>,
    pub frame_cache_hit: Option<bool>,
    pub cpu_diagnostic_mode: bool,
}

impl Default for RenderDiagnostics {
    fn default() -> Self {
        Self {
            backend_name: "unknown".to_owned(),
            interaction_mode: RenderInteractionMode::Settled,
            preview_source: None,
            depth_backend: None,
            depth_runtime: None,
            depth_model_path: None,
            depth_cache_key: None,
            depth_cache_hit: false,
            frame_identity: None,
            depth_frame_identity: None,
            decode_ms: None,
            render_ms: None,
            present_ms: None,
            depth_prep_frame_ms: None,
            depth_prep_total_ms: None,
            frame_cache_hit_rate: None,
            frame_cache_hit: None,
            cpu_diagnostic_mode: false,
        }
    }
}

#[derive(Debug, Clone)]
pub struct GeneratedArtifact {
    pub artifact_kind: String,
    pub storage_name: String,
    pub cache_key: String,
    pub frame_identity: Option<String>,
}

#[derive(Debug, Clone)]
pub struct DepthPrepResult {
    pub frame_index: u64,
    pub frame_identity: Option<String>,
    pub cache_hit: bool,
    pub depth_backend: Option<DepthBackendKind>,
    pub frame_ms: f32,
}

#[derive(Debug, Error)]
pub enum RenderError {
    #[error("composition does not contain an output node for {0:?}")]
    MissingOutput(RenderTarget),
    #[error("graph contains a cycle")]
    CyclicGraph,
    #[error("asset {0} is not available in the render request")]
    MissingAsset(String),
    #[error("render target {0:?} is not supported by the GPU backend yet")]
    UnsupportedTarget(RenderTarget),
    #[error("GPU preview requested without an initialized GPU backend")]
    GpuBackendUnavailable,
    #[error("failed to map a GPU readback buffer")]
    ReadbackFailed,
}

pub trait RendererBackend {
    fn backend_name(&self) -> &'static str;
    fn compile_graph(&self, request: &RenderRequest) -> Result<CompiledGraph>;
    fn render(&mut self, request: &RenderRequest) -> Result<RenderResult>;
}

#[derive(Debug)]
pub struct RenderEngine {
    cpu: CpuRenderer,
    gpu: Option<GpuRenderer>,
    allow_cpu_fallback: bool,
}

impl Default for RenderEngine {
    fn default() -> Self {
        Self {
            cpu: CpuRenderer::default(),
            gpu: None,
            allow_cpu_fallback: cfg!(debug_assertions),
        }
    }
}

impl RenderEngine {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn attach_gpu_bridge(&mut self, bridge: GpuRenderBridge) -> Result<()> {
        self.gpu = Some(GpuRenderer::new(bridge)?);
        Ok(())
    }

    pub fn backend_name(&self) -> &'static str {
        if self.gpu.is_some() {
            "wgpu"
        } else {
            self.cpu.backend_name()
        }
    }

    pub fn is_gpu_active(&self) -> bool {
        self.gpu.is_some()
    }

    pub fn set_allow_cpu_fallback(&mut self, allow_cpu_fallback: bool) {
        self.allow_cpu_fallback = allow_cpu_fallback;
    }

    pub fn prepare_depth_frame(
        &mut self,
        request: &RenderRequest,
        frame_index: u64,
    ) -> Result<DepthPrepResult> {
        if let Some(gpu) = self.gpu.as_mut() {
            match gpu.prepare_depth_frame(request, frame_index) {
                Ok(result) => return Ok(result),
                Err(error) => {
                    if !self.allow_cpu_fallback {
                        return Err(error);
                    }
                    warn!(
                        "GPU depth prep failed for frame {}, falling back to CPU: {error:#}",
                        frame_index
                    );
                }
            }
        }
        if !self.allow_cpu_fallback {
            return Err(RenderError::GpuBackendUnavailable.into());
        }
        self.cpu.prepare_depth_frame(request, frame_index)
    }

    pub fn render(&mut self, request: &RenderRequest) -> Result<RenderResult> {
        let render_started = Instant::now();
        if let Some(gpu) = self.gpu.as_mut() {
            match gpu.render(request) {
                Ok(mut result) => {
                    result.diagnostics.render_ms =
                        Some(render_started.elapsed().as_secs_f32() * 1000.0);
                    result.diagnostics.cpu_diagnostic_mode = false;
                    return Ok(result);
                }
                Err(error) => {
                    if !self.allow_cpu_fallback {
                        return Err(error);
                    }
                    warn!(
                        "GPU renderer failed for {:?}, falling back to CPU: {error:#}",
                        request.target
                    );
                }
            }
        }
        if !self.allow_cpu_fallback {
            return Err(RenderError::GpuBackendUnavailable.into());
        }

        let mut result = self.cpu.render(request)?;
        result.diagnostics.render_ms = Some(render_started.elapsed().as_secs_f32() * 1000.0);
        result.diagnostics.cpu_diagnostic_mode = true;
        Ok(result)
    }
}

pub fn compile_graph(graph: &GraphDocument, target: RenderTarget) -> Result<CompiledGraph> {
    let output_kind = target_output_kind(target);
    let output_node = graph
        .nodes
        .iter()
        .find(|node| node.kind == output_kind)
        .ok_or(RenderError::MissingOutput(target))?;

    let mut required = HashSet::new();
    collect_upstream_nodes(graph, &output_node.id, &mut required);

    let nodes_by_id = graph
        .nodes
        .iter()
        .map(|node| (node.id.clone(), node.clone()))
        .collect::<HashMap<_, _>>();

    let mut indegree = HashMap::<String, usize>::new();
    let mut adjacency = HashMap::<String, Vec<String>>::new();

    for node_id in &required {
        indegree.insert(node_id.clone(), 0);
        adjacency.insert(node_id.clone(), Vec::new());
    }

    for edge in graph
        .edges
        .iter()
        .filter(|edge| required.contains(&edge.from_node) && required.contains(&edge.to_node))
    {
        adjacency
            .entry(edge.from_node.clone())
            .or_default()
            .push(edge.to_node.clone());
        *indegree.entry(edge.to_node.clone()).or_default() += 1;
    }

    let mut queue = indegree
        .iter()
        .filter_map(|(node_id, degree)| (*degree == 0).then_some(node_id.clone()))
        .collect::<VecDeque<_>>();
    let mut ordered_ids = Vec::new();

    while let Some(node_id) = queue.pop_front() {
        ordered_ids.push(node_id.clone());
        if let Some(children) = adjacency.get(&node_id) {
            for child in children {
                if let Some(degree) = indegree.get_mut(child) {
                    *degree -= 1;
                    if *degree == 0 {
                        queue.push_back(child.clone());
                    }
                }
            }
        }
    }

    if ordered_ids.len() != required.len() {
        return Err(RenderError::CyclicGraph.into());
    }

    let ordered_nodes = ordered_ids
        .into_iter()
        .filter_map(|node_id| nodes_by_id.get(&node_id).cloned())
        .collect();

    Ok(CompiledGraph {
        target,
        output_node_id: output_node.id.clone(),
        ordered_nodes,
    })
}

pub(crate) fn collect_upstream_nodes(
    graph: &GraphDocument,
    node_id: &str,
    required: &mut HashSet<String>,
) {
    if !required.insert(node_id.to_owned()) {
        return;
    }

    for edge in graph.edges.iter().filter(|edge| edge.to_node == node_id) {
        collect_upstream_nodes(graph, &edge.from_node, required);
    }
}

pub(crate) fn target_output_kind(target: RenderTarget) -> NodeKind {
    match target {
        RenderTarget::Preview2D => NodeKind::PreviewOutput,
        RenderTarget::Preview3DExtrude => NodeKind::DepthOutput,
        RenderTarget::Preview3DParallax => NodeKind::ThreeDOutput,
    }
}

pub(crate) fn effective_output_size(
    request: &RenderRequest,
    defaults: &project_core::OutputDefaults,
) -> (u32, u32) {
    if let Some(size) = request.output_size {
        return (size.0.max(1), size.1.max(1));
    }

    match (request.quality, request.time.interaction_mode) {
        (_, RenderInteractionMode::Interactive) => {
            let width = defaults.width.max(1) as f32;
            let height = defaults.height.max(1) as f32;
            let scale = (640.0 / width).min(360.0 / height).min(0.5);
            (
                (width * scale.max(0.25)).round().max(1.0) as u32,
                (height * scale.max(0.25)).round().max(1.0) as u32,
            )
        }
        (RenderQuality::Preview, _) => {
            let width = defaults.width.max(1) as f32;
            let height = defaults.height.max(1) as f32;
            let scale = (960.0 / width).min(540.0 / height).min(1.0);
            (
                (width * scale).round().max(1.0) as u32,
                (height * scale).round().max(1.0) as u32,
            )
        }
        _ => (defaults.width.max(1), defaults.height.max(1)),
    }
}

pub(crate) fn primary_input_node_id(graph: &GraphDocument, node_id: &str) -> Result<String> {
    let edge = graph
        .edges
        .iter()
        .find(|edge| edge.to_node == node_id)
        .ok_or_else(|| anyhow!("node {node_id} has no upstream input"))?;
    Ok(edge.from_node.clone())
}
