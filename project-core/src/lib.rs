use anyhow::{Context, Result, anyhow};
use media_core::{
    AssetImportPlan, AssetKind, MediaMetadata, generate_thumbnail, generate_video_proxy,
    generate_waveform_summary, prepare_import_plan,
};
use rusqlite::{Connection, OptionalExtension, params};
use serde::{Deserialize, Serialize};
use std::{
    env, fs,
    path::{Path, PathBuf},
};
use thiserror::Error;
use time::{OffsetDateTime, format_description::well_known::Rfc3339};
use uuid::Uuid;

pub const SCHEMA_VERSION: i64 = 3;
const PROJECT_DOCUMENT_KEY: &str = "project_document";

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ProjectSettings {
    pub active_composition_id: String,
    pub active_sequence_id: String,
    pub active_render_target: RenderTarget,
    pub autosave_enabled: bool,
    #[serde(default)]
    pub camera_3d: Camera3DState,
}

impl Default for ProjectSettings {
    fn default() -> Self {
        Self {
            active_composition_id: String::new(),
            active_sequence_id: String::new(),
            active_render_target: RenderTarget::Preview2D,
            autosave_enabled: true,
            camera_3d: Camera3DState::default(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ProjectDocument {
    pub name: String,
    pub schema_version: i64,
    pub created_at: String,
    pub updated_at: String,
    pub settings: ProjectSettings,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct OutputDefaults {
    pub width: u32,
    pub height: u32,
    pub fps: u32,
    pub render_target: RenderTarget,
}

impl Default for OutputDefaults {
    fn default() -> Self {
        Self {
            width: 1280,
            height: 720,
            fps: 30,
            render_target: RenderTarget::Preview2D,
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub enum RenderTarget {
    Preview2D,
    Preview3DExtrude,
    Preview3DParallax,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub enum ExportTarget {
    Png,
    Mp4,
    AsciiText,
    AsciiHtml,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub enum ExportStatus {
    Pending,
    Running,
    Complete,
    Failed,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub enum ProxyState {
    Missing,
    Queued,
    Ready,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct AssetRecord {
    pub id: String,
    pub kind: AssetKind,
    pub source_file_name: String,
    pub storage_name: String,
    pub content_hash: String,
    pub metadata: MediaMetadata,
    pub thumbnail_name: Option<String>,
    pub proxy_state: ProxyState,
    pub imported_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CompositionRecord {
    pub id: String,
    pub name: String,
    pub graph: GraphDocument,
    pub output_defaults: OutputDefaults,
    #[serde(default)]
    pub three_d: ThreeDSettings,
    pub created_at: String,
    pub updated_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SequenceRecord {
    pub id: String,
    pub name: String,
    pub timeline: TimelineDocument,
    pub frame_rate: u32,
    pub duration_seconds: f32,
    pub created_at: String,
    pub updated_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ExportJobRecord {
    pub id: String,
    pub source_ref: String,
    pub target: ExportTarget,
    pub status: ExportStatus,
    pub output_path: Option<String>,
    pub progress: f32,
    pub failure_detail: Option<String>,
    pub created_at: String,
    pub updated_at: String,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub enum BodyModelJobStatus {
    Pending,
    Running,
    Complete,
    Failed,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct BodyModelJobRecord {
    pub id: String,
    pub source_asset_id: String,
    pub backend_name: Option<String>,
    pub status: BodyModelJobStatus,
    pub output_dir: Option<String>,
    pub manifest_path: Option<String>,
    pub progress: f32,
    pub failure_detail: Option<String>,
    pub created_at: String,
    pub updated_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DerivedArtifactRecord {
    pub id: String,
    pub source_asset_id: String,
    pub artifact_kind: String,
    pub storage_name: String,
    pub cache_key: String,
    #[serde(default)]
    pub frame_identity: Option<String>,
    pub created_at: String,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct Camera3DState {
    pub yaw: f32,
    pub pitch: f32,
    pub distance: f32,
    pub pan_x: f32,
    pub pan_y: f32,
    pub fov_degrees: f32,
}

impl Default for Camera3DState {
    fn default() -> Self {
        Self {
            yaw: 0.0,
            pitch: 0.0,
            distance: 1.8,
            pan_x: 0.0,
            pan_y: 0.0,
            fov_degrees: 48.0,
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct ViewTransform {
    pub pan_x: f32,
    pub pan_y: f32,
    pub zoom: f32,
}

impl Default for ViewTransform {
    fn default() -> Self {
        Self {
            pan_x: 0.0,
            pan_y: 0.0,
            zoom: 1.0,
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct Direction2D {
    pub angle_degrees: f32,
}

impl Direction2D {
    pub fn from_angle(angle_degrees: f32) -> Self {
        Self { angle_degrees }
    }

    pub fn unit_vector(self) -> (f32, f32) {
        let radians = self.angle_degrees.to_radians();
        (radians.cos(), radians.sin())
    }
}

impl Default for Direction2D {
    fn default() -> Self {
        Self { angle_degrees: 0.0 }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub enum NodeKind {
    AssetInput,
    PixelSort,
    Ascii,
    ChromaticShift,
    Streak,
    Glitch,
    PreviewOutput,
    DepthOutput,
    ThreeDOutput,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub enum PixelSortSortMetric {
    Luma,
    Hue,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub enum PixelSortGateMetric {
    Brightness,
    Saturation,
    Edges,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
pub enum PixelSortSegmentation {
    #[default]
    Threshold,
    EdgeAware,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub enum AsciiCharset {
    Blocks,
    Classic,
    Dense,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub enum AsciiColorMode {
    Monochrome,
    SourceColor,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
pub enum AsciiPaletteMode {
    #[default]
    FullColor,
    Quantized16,
    Monochrome,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
pub enum AsciiBackgroundMode {
    #[default]
    Dark,
    Transparent,
    SourceAverage,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
pub enum DepthQuality {
    Draft,
    #[default]
    Balanced,
    Final,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
pub enum ThreeDPreviewMode {
    #[default]
    Extrude,
    Parallax,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
pub enum VideoDepthSampling {
    #[default]
    EveryFrame,
    Every2Frames,
    Every4Frames,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct AssetInputParams {
    pub asset_id: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct PixelSortParams {
    pub threshold: f32,
    #[serde(alias = "span")]
    pub max_span: u32,
    pub direction: Direction2D,
    #[serde(alias = "mode")]
    pub sort_metric: PixelSortSortMetric,
    #[serde(alias = "key")]
    pub gate_metric: PixelSortGateMetric,
    pub segmentation: PixelSortSegmentation,
    pub edge_weight: f32,
    pub randomness: f32,
    pub seed: u64,
}

impl Default for PixelSortParams {
    fn default() -> Self {
        Self {
            threshold: 0.4,
            max_span: 32,
            direction: Direction2D::from_angle(0.0),
            sort_metric: PixelSortSortMetric::Luma,
            gate_metric: PixelSortGateMetric::Brightness,
            segmentation: PixelSortSegmentation::Threshold,
            edge_weight: 0.0,
            randomness: 0.0,
            seed: 1337,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct AsciiParams {
    pub glyph_width: u32,
    pub glyph_height: u32,
    pub charset: AsciiCharset,
    pub color_mode: AsciiColorMode,
    pub invert: bool,
    pub contrast: f32,
    pub brightness_bias: f32,
    pub edge_emphasis: f32,
    pub palette_mode: AsciiPaletteMode,
    pub background_mode: AsciiBackgroundMode,
}

impl Default for AsciiParams {
    fn default() -> Self {
        Self {
            glyph_width: 8,
            glyph_height: 8,
            charset: AsciiCharset::Classic,
            color_mode: AsciiColorMode::SourceColor,
            invert: false,
            contrast: 1.0,
            brightness_bias: 0.0,
            edge_emphasis: 0.0,
            palette_mode: AsciiPaletteMode::FullColor,
            background_mode: AsciiBackgroundMode::Dark,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ChromaticShiftParams {
    pub amount: f32,
    pub angle: Direction2D,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct StreakParams {
    pub length: u32,
    pub attenuation: f32,
    pub direction: Direction2D,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct GlitchParams {
    pub intensity: f32,
    pub scanline_jitter: f32,
    pub seed: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct ThreeDSettings {
    pub depth_model_id: String,
    pub depth_quality: DepthQuality,
    pub depth_strength: f32,
    pub depth_smoothing: f32,
    pub parallax_layers: u32,
    pub extrude_scale: f32,
    pub mode: ThreeDPreviewMode,
    pub video_sampling: VideoDepthSampling,
    pub temporal_smoothing: f32,
}

impl Default for ThreeDSettings {
    fn default() -> Self {
        Self {
            depth_model_id: "depth-small".to_owned(),
            depth_quality: DepthQuality::Balanced,
            depth_strength: 0.75,
            depth_smoothing: 0.2,
            parallax_layers: 6,
            extrude_scale: 32.0,
            mode: ThreeDPreviewMode::Extrude,
            video_sampling: VideoDepthSampling::EveryFrame,
            temporal_smoothing: 0.15,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "kind", content = "value")]
pub enum NodeParams {
    AssetInput(AssetInputParams),
    PixelSort(PixelSortParams),
    Ascii(AsciiParams),
    ChromaticShift(ChromaticShiftParams),
    Streak(StreakParams),
    Glitch(GlitchParams),
    Output,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct NodeSpec {
    pub id: String,
    pub kind: NodeKind,
    pub params: NodeParams,
    pub enabled: bool,
    pub position: [f32; 2],
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct EdgeSpec {
    pub from_node: String,
    pub from_socket: String,
    pub to_node: String,
    pub to_socket: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct GraphDocument {
    pub version: u32,
    pub view: ViewTransform,
    pub nodes: Vec<NodeSpec>,
    pub edges: Vec<EdgeSpec>,
}

impl GraphDocument {
    pub fn default_composition() -> Self {
        Self {
            version: 1,
            view: ViewTransform::default(),
            nodes: vec![
                NodeSpec {
                    id: generate_id("node"),
                    kind: NodeKind::PreviewOutput,
                    params: NodeParams::Output,
                    enabled: true,
                    position: [760.0, 180.0],
                },
                NodeSpec {
                    id: generate_id("node"),
                    kind: NodeKind::DepthOutput,
                    params: NodeParams::Output,
                    enabled: true,
                    position: [760.0, 360.0],
                },
                NodeSpec {
                    id: generate_id("node"),
                    kind: NodeKind::ThreeDOutput,
                    params: NodeParams::Output,
                    enabled: true,
                    position: [760.0, 540.0],
                },
            ],
            edges: Vec::new(),
        }
    }

    pub fn node_by_id(&self, node_id: &str) -> Option<&NodeSpec> {
        self.nodes.iter().find(|node| node.id == node_id)
    }

    pub fn node_by_id_mut(&mut self, node_id: &str) -> Option<&mut NodeSpec> {
        self.nodes.iter_mut().find(|node| node.id == node_id)
    }

    pub fn add_node(&mut self, node: NodeSpec) {
        self.nodes.push(node);
    }

    pub fn connect(
        &mut self,
        from_node: impl Into<String>,
        from_socket: impl Into<String>,
        to_node: impl Into<String>,
        to_socket: impl Into<String>,
    ) {
        self.edges.push(EdgeSpec {
            from_node: from_node.into(),
            from_socket: from_socket.into(),
            to_node: to_node.into(),
            to_socket: to_socket.into(),
        });
    }

    pub fn first_preview_node(&self) -> Option<&NodeSpec> {
        self.nodes
            .iter()
            .find(|node| matches!(node.kind, NodeKind::PreviewOutput))
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub enum TimelineSourceRef {
    Asset(String),
    Composition(String),
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TimelineClip {
    pub id: String,
    pub source: TimelineSourceRef,
    pub track_id: String,
    pub start_seconds: f32,
    pub duration_seconds: f32,
    pub trim_in_seconds: f32,
    pub trim_out_seconds: f32,
    pub label: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TimelineTrack {
    pub id: String,
    pub name: String,
    pub clips: Vec<TimelineClip>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TimelineDocument {
    pub version: u32,
    pub view: ViewTransform,
    pub playhead_seconds: f32,
    pub tracks: Vec<TimelineTrack>,
}

impl TimelineDocument {
    pub fn default_sequence() -> Self {
        Self {
            version: 1,
            view: ViewTransform::default(),
            playhead_seconds: 0.0,
            tracks: vec![TimelineTrack {
                id: generate_id("track"),
                name: "Video 1".to_owned(),
                clips: Vec::new(),
            }],
        }
    }

    pub fn append_clip(
        &mut self,
        source: TimelineSourceRef,
        label: impl Into<String>,
        duration: f32,
    ) {
        if self.tracks.is_empty() {
            self.tracks.push(TimelineTrack {
                id: generate_id("track"),
                name: "Video 1".to_owned(),
                clips: Vec::new(),
            });
        }

        let track = &mut self.tracks[0];
        let start_seconds = track
            .clips
            .iter()
            .map(|clip| clip.start_seconds + clip.duration_seconds)
            .fold(0.0_f32, f32::max);

        track.clips.push(TimelineClip {
            id: generate_id("clip"),
            source,
            track_id: track.id.clone(),
            start_seconds,
            duration_seconds: duration.max(1.0 / 30.0),
            trim_in_seconds: 0.0,
            trim_out_seconds: 0.0,
            label: label.into(),
        });
    }
}

#[derive(Debug, Clone)]
pub struct ProjectDirectories {
    pub root: PathBuf,
    pub database: PathBuf,
    pub assets: PathBuf,
    pub cache: PathBuf,
    pub proxies: PathBuf,
    pub exports: PathBuf,
    pub thumbnails: PathBuf,
}

impl ProjectDirectories {
    pub fn new(root: impl Into<PathBuf>) -> Self {
        let root = root.into();
        Self {
            database: root.join("project.sqlite"),
            assets: root.join("assets"),
            cache: root.join("cache"),
            proxies: root.join("proxies"),
            exports: root.join("exports"),
            thumbnails: root.join("thumbnails"),
            root,
        }
    }

    pub fn ensure(&self) -> Result<()> {
        fs::create_dir_all(&self.root)
            .with_context(|| format!("failed to create project root {}", self.root.display()))?;
        fs::create_dir_all(&self.assets)
            .with_context(|| format!("failed to create {}", self.assets.display()))?;
        fs::create_dir_all(&self.cache)
            .with_context(|| format!("failed to create {}", self.cache.display()))?;
        fs::create_dir_all(&self.proxies)
            .with_context(|| format!("failed to create {}", self.proxies.display()))?;
        fs::create_dir_all(&self.exports)
            .with_context(|| format!("failed to create {}", self.exports.display()))?;
        fs::create_dir_all(&self.thumbnails)
            .with_context(|| format!("failed to create {}", self.thumbnails.display()))?;
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WorkspaceMode {
    Persistent,
    Temporary { session_id: String },
}

impl WorkspaceMode {
    pub fn is_temporary(&self) -> bool {
        matches!(self, Self::Temporary { .. })
    }
}

#[derive(Debug, Error)]
pub enum ProjectError {
    #[error("project document missing from database")]
    MissingProjectDocument,
}

pub struct ProjectHandle {
    pub root_dir: PathBuf,
    pub directories: ProjectDirectories,
    pub workspace_mode: WorkspaceMode,
    conn: Connection,
    pub document: ProjectDocument,
}

impl ProjectHandle {
    pub fn create_new(root_dir: impl AsRef<Path>, name: impl Into<String>) -> Result<Self> {
        let directories = ProjectDirectories::new(root_dir.as_ref().to_path_buf());
        directories.ensure()?;

        let conn = Connection::open(&directories.database)
            .with_context(|| format!("failed to open {}", directories.database.display()))?;
        run_migrations(&conn)?;

        let created_at = now_rfc3339()?;
        let composition = CompositionRecord {
            id: generate_id("composition"),
            name: "Main Composition".to_owned(),
            graph: GraphDocument::default_composition(),
            output_defaults: OutputDefaults::default(),
            three_d: ThreeDSettings::default(),
            created_at: created_at.clone(),
            updated_at: created_at.clone(),
        };
        let sequence = SequenceRecord {
            id: generate_id("sequence"),
            name: "Main Sequence".to_owned(),
            timeline: TimelineDocument::default_sequence(),
            frame_rate: 30,
            duration_seconds: 0.0,
            created_at: created_at.clone(),
            updated_at: created_at.clone(),
        };
        let document = ProjectDocument {
            name: name.into(),
            schema_version: SCHEMA_VERSION,
            created_at: created_at.clone(),
            updated_at: created_at,
            settings: ProjectSettings {
                active_composition_id: composition.id.clone(),
                active_sequence_id: sequence.id.clone(),
                active_render_target: RenderTarget::Preview2D,
                autosave_enabled: true,
                camera_3d: Camera3DState::default(),
            },
        };

        write_project_document(&conn, &document)?;
        upsert_composition(&conn, &composition)?;
        upsert_sequence(&conn, &sequence)?;

        let mut handle = Self {
            root_dir: directories.root.clone(),
            directories,
            workspace_mode: WorkspaceMode::Persistent,
            conn,
            document,
        };
        handle.ensure_active_composition_inputs(None)?;
        Ok(handle)
    }

    pub fn open(root_dir: impl AsRef<Path>) -> Result<Self> {
        let directories = ProjectDirectories::new(root_dir.as_ref().to_path_buf());
        directories.ensure()?;

        let conn = Connection::open(&directories.database)
            .with_context(|| format!("failed to open {}", directories.database.display()))?;
        run_migrations(&conn)?;
        let mut document = read_project_document(&conn)?;
        if document.schema_version < SCHEMA_VERSION {
            document.schema_version = SCHEMA_VERSION;
            write_project_document(&conn, &document)?;
        }

        let mut handle = Self {
            root_dir: directories.root.clone(),
            directories,
            workspace_mode: WorkspaceMode::Persistent,
            conn,
            document,
        };
        handle.ensure_active_composition_inputs(None)?;
        Ok(handle)
    }

    pub fn create_temp_session(name: impl Into<String>) -> Result<Self> {
        let session_id = generate_id("session");
        let root = temp_sessions_root().join(&session_id);
        let mut handle = Self::create_new(&root, name)?;
        handle.workspace_mode = WorkspaceMode::Temporary { session_id };
        prune_temp_sessions(&temp_sessions_root(), 5)?;
        Ok(handle)
    }

    pub fn create_temp_session_for_file(source: &Path) -> Result<(Self, AssetRecord)> {
        let name = source
            .file_stem()
            .and_then(|stem| stem.to_str())
            .filter(|stem| !stem.trim().is_empty())
            .map(|stem| format!("{stem} Session"))
            .unwrap_or_else(|| "Untitled Session".to_owned());
        let mut handle = Self::create_temp_session(name)?;
        let asset = handle.import_asset(source)?;
        Ok((handle, asset))
    }

    pub fn open_latest_temp_session() -> Result<Option<Self>> {
        let root = temp_sessions_root();
        if !root.exists() {
            return Ok(None);
        }

        let mut candidates = fs::read_dir(&root)?
            .filter_map(|entry| entry.ok())
            .filter(|entry| entry.path().join("project.sqlite").is_file())
            .filter_map(|entry| {
                let modified = entry.metadata().ok()?.modified().ok()?;
                Some((modified, entry.path()))
            })
            .collect::<Vec<_>>();
        candidates.sort_by(|left, right| right.0.cmp(&left.0));

        let Some((_, path)) = candidates.into_iter().next() else {
            return Ok(None);
        };

        let session_id = path
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or("session")
            .to_owned();
        let mut handle = Self::open(&path)?;
        handle.workspace_mode = WorkspaceMode::Temporary { session_id };
        Ok(Some(handle))
    }

    pub fn is_temporary(&self) -> bool {
        self.workspace_mode.is_temporary()
    }

    pub fn save_as(&mut self, destination_root: impl AsRef<Path>) -> Result<Self> {
        let destination_root = destination_root.as_ref();
        if destination_root.exists() && destination_root.read_dir()?.next().transpose()?.is_some() {
            return Err(anyhow!(
                "destination folder {} is not empty",
                destination_root.display()
            ));
        }

        copy_workspace_tree(&self.root_dir, destination_root)?;
        let mut reopened = Self::open(destination_root)?;
        reopened.document.name = destination_root
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or(&self.document.name)
            .to_owned();
        reopened.workspace_mode = WorkspaceMode::Persistent;
        reopened.save()?;
        Ok(reopened)
    }

    pub fn save(&mut self) -> Result<()> {
        self.document.updated_at = now_rfc3339()?;
        write_project_document(&self.conn, &self.document)
    }

    pub fn autosave(&mut self) -> Result<()> {
        if self.document.settings.autosave_enabled {
            self.save()
        } else {
            Ok(())
        }
    }

    pub fn close(mut self) -> Result<()> {
        self.save()
    }

    pub fn duplicate_active_context_for_asset(
        &mut self,
        asset: &AssetRecord,
        name_suffix: &str,
    ) -> Result<()> {
        let mut composition =
            self.load_composition(&self.document.settings.active_composition_id)?;
        let mut sequence = self.load_sequence(&self.document.settings.active_sequence_id)?;
        let now = now_rfc3339()?;

        composition.id = generate_id("composition");
        composition.name = format!("{} {name_suffix}", composition.name);
        composition.updated_at = now.clone();
        composition.created_at = now.clone();

        let mut rewired_asset_input = false;
        for node in &mut composition.graph.nodes {
            if let NodeParams::AssetInput(params) = &mut node.params {
                params.asset_id = Some(asset.id.clone());
                rewired_asset_input = true;
            }
        }
        if !rewired_asset_input {
            let asset_node = NodeSpec {
                id: generate_id("node"),
                kind: NodeKind::AssetInput,
                params: NodeParams::AssetInput(AssetInputParams {
                    asset_id: Some(asset.id.clone()),
                }),
                enabled: true,
                position: [120.0, 180.0],
            };
            let asset_node_id = asset_node.id.clone();
            composition.graph.add_node(asset_node);
            for output_kind in [
                NodeKind::PreviewOutput,
                NodeKind::DepthOutput,
                NodeKind::ThreeDOutput,
            ] {
                if let Some(output_id) = composition
                    .graph
                    .nodes
                    .iter()
                    .find(|node| node.kind == output_kind)
                    .map(|node| node.id.clone())
                {
                    composition
                        .graph
                        .connect(asset_node_id.clone(), "image", output_id, "image");
                }
            }
        }

        sequence.id = generate_id("sequence");
        sequence.name = format!("{} {name_suffix}", sequence.name);
        sequence.created_at = now.clone();
        sequence.updated_at = now.clone();
        sequence.timeline.playhead_seconds = 0.0;

        let mut rewired_clip = false;
        for track in &mut sequence.timeline.tracks {
            for clip in &mut track.clips {
                if matches!(clip.source, TimelineSourceRef::Asset(_)) {
                    clip.source = TimelineSourceRef::Asset(asset.id.clone());
                    clip.label = asset.source_file_name.clone();
                    clip.duration_seconds = asset
                        .metadata
                        .duration_seconds
                        .unwrap_or(clip.duration_seconds)
                        .max(1.0 / sequence.frame_rate.max(1) as f32);
                    clip.trim_in_seconds = 0.0;
                    clip.trim_out_seconds = 0.0;
                    rewired_clip = true;
                }
            }
        }
        if !rewired_clip {
            sequence.timeline.tracks.clear();
            sequence.timeline.append_clip(
                TimelineSourceRef::Asset(asset.id.clone()),
                asset.source_file_name.clone(),
                asset.metadata.duration_seconds.unwrap_or(5.0),
            );
        }
        sequence.duration_seconds = sequence
            .timeline
            .tracks
            .iter()
            .flat_map(|track| track.clips.iter())
            .map(|clip| clip.start_seconds + clip.duration_seconds)
            .fold(0.0_f32, f32::max);

        self.save_composition(&composition)?;
        self.save_sequence(&sequence)?;
        self.document.settings.active_composition_id = composition.id.clone();
        self.document.settings.active_sequence_id = sequence.id.clone();
        self.document.updated_at = now;
        self.ensure_active_composition_inputs(Some(&asset.id))?;
        self.save()
    }

    pub fn import_asset(&mut self, source: &Path) -> Result<AssetRecord> {
        self.import_asset_internal(source, true)
    }

    pub fn import_asset_detached(&mut self, source: &Path) -> Result<AssetRecord> {
        self.import_asset_internal(source, false)
    }

    fn import_asset_internal(&mut self, source: &Path, auto_wire: bool) -> Result<AssetRecord> {
        let plan = prepare_import_plan(source)?;
        let mut asset = self.copy_imported_asset(&plan)?;
        let derived_artifacts = self.generate_import_artifacts(&mut asset)?;
        insert_asset(&self.conn, &asset)?;
        for artifact in derived_artifacts {
            upsert_derived_artifact(&self.conn, &artifact)?;
        }
        if auto_wire {
            self.auto_wire_import(&asset)?;
            self.ensure_active_composition_inputs(Some(&asset.id))?;
        }
        self.autosave()?;
        Ok(asset)
    }

    pub fn list_assets(&self) -> Result<Vec<AssetRecord>> {
        let mut statement = self.conn.prepare(
            "SELECT id, kind, source_file_name, storage_name, content_hash, metadata_json, \
             thumbnail_name, proxy_state, imported_at FROM assets ORDER BY imported_at ASC",
        )?;
        let rows = statement.query_map([], decode_asset_row)?;
        rows.collect::<std::result::Result<Vec<_>, _>>()
            .map_err(Into::into)
    }

    pub fn get_asset(&self, asset_id: &str) -> Result<Option<AssetRecord>> {
        self.conn
            .query_row(
                "SELECT id, kind, source_file_name, storage_name, content_hash, metadata_json, \
                 thumbnail_name, proxy_state, imported_at FROM assets WHERE id = ?1",
                [asset_id],
                decode_asset_row,
            )
            .optional()
            .map_err(Into::into)
    }

    pub fn asset_full_path(&self, asset: &AssetRecord) -> PathBuf {
        self.directories.assets.join(&asset.storage_name)
    }

    pub fn preview_path_for_asset(&self, asset: &AssetRecord) -> PathBuf {
        if asset.proxy_state == ProxyState::Ready
            && let Ok(Some(proxy)) = self.find_latest_derived_artifact(&asset.id, "video_proxy")
        {
            return self.derived_artifact_full_path(&proxy);
        }
        self.asset_full_path(asset)
    }

    pub fn load_composition(&self, composition_id: &str) -> Result<CompositionRecord> {
        self.conn
            .query_row(
                "SELECT id, name, graph_json, output_defaults_json, three_d_json, created_at, updated_at \
                 FROM compositions WHERE id = ?1",
                [composition_id],
                decode_composition_row,
            )
            .map_err(Into::into)
    }

    pub fn list_compositions(&self) -> Result<Vec<CompositionRecord>> {
        let mut statement = self.conn.prepare(
            "SELECT id, name, graph_json, output_defaults_json, three_d_json, created_at, updated_at \
             FROM compositions ORDER BY created_at ASC",
        )?;
        let rows = statement.query_map([], decode_composition_row)?;
        rows.collect::<std::result::Result<Vec<_>, _>>()
            .map_err(Into::into)
    }

    pub fn save_composition(&mut self, composition: &CompositionRecord) -> Result<()> {
        upsert_composition(&self.conn, composition)?;
        if self.document.settings.active_composition_id == composition.id {
            self.document.updated_at = now_rfc3339()?;
        }
        Ok(())
    }

    pub fn load_sequence(&self, sequence_id: &str) -> Result<SequenceRecord> {
        self.conn
            .query_row(
                "SELECT id, name, timeline_json, frame_rate, duration_seconds, created_at, updated_at \
                 FROM sequences WHERE id = ?1",
                [sequence_id],
                decode_sequence_row,
            )
            .map_err(Into::into)
    }

    pub fn list_sequences(&self) -> Result<Vec<SequenceRecord>> {
        let mut statement = self.conn.prepare(
            "SELECT id, name, timeline_json, frame_rate, duration_seconds, created_at, updated_at \
             FROM sequences ORDER BY created_at ASC",
        )?;
        let rows = statement.query_map([], decode_sequence_row)?;
        rows.collect::<std::result::Result<Vec<_>, _>>()
            .map_err(Into::into)
    }

    pub fn save_sequence(&mut self, sequence: &SequenceRecord) -> Result<()> {
        upsert_sequence(&self.conn, sequence)?;
        if self.document.settings.active_sequence_id == sequence.id {
            self.document.updated_at = now_rfc3339()?;
        }
        Ok(())
    }

    pub fn create_export_job(
        &self,
        source_ref: impl Into<String>,
        target: ExportTarget,
    ) -> Result<ExportJobRecord> {
        let now = now_rfc3339()?;
        let record = ExportJobRecord {
            id: generate_id("export"),
            source_ref: source_ref.into(),
            target,
            status: ExportStatus::Pending,
            output_path: None,
            progress: 0.0,
            failure_detail: None,
            created_at: now.clone(),
            updated_at: now,
        };
        upsert_export(&self.conn, &record)?;
        Ok(record)
    }

    pub fn create_body_model_job(
        &self,
        source_asset_id: impl Into<String>,
    ) -> Result<BodyModelJobRecord> {
        let now = now_rfc3339()?;
        let record = BodyModelJobRecord {
            id: generate_id("body_model"),
            source_asset_id: source_asset_id.into(),
            backend_name: None,
            status: BodyModelJobStatus::Pending,
            output_dir: None,
            manifest_path: None,
            progress: 0.0,
            failure_detail: None,
            created_at: now.clone(),
            updated_at: now,
        };
        upsert_body_model_job(&self.conn, &record)?;
        Ok(record)
    }

    pub fn update_export_job(&self, record: &ExportJobRecord) -> Result<()> {
        upsert_export(&self.conn, record)
    }

    pub fn update_body_model_job(&self, record: &BodyModelJobRecord) -> Result<()> {
        upsert_body_model_job(&self.conn, record)
    }

    pub fn list_export_jobs(&self) -> Result<Vec<ExportJobRecord>> {
        let mut statement = self.conn.prepare(
            "SELECT id, source_ref, target, status, output_path, progress, failure_detail, created_at, updated_at \
             FROM exports ORDER BY created_at DESC",
        )?;
        let rows = statement.query_map([], decode_export_row)?;
        rows.collect::<std::result::Result<Vec<_>, _>>()
            .map_err(Into::into)
    }

    pub fn list_body_model_jobs(&self) -> Result<Vec<BodyModelJobRecord>> {
        let mut statement = self.conn.prepare(
            "SELECT id, source_asset_id, backend_name, status, output_dir, manifest_path, progress, failure_detail, created_at, updated_at \
             FROM body_model_jobs ORDER BY created_at DESC",
        )?;
        let rows = statement.query_map([], decode_body_model_job_row)?;
        rows.collect::<std::result::Result<Vec<_>, _>>()
            .map_err(Into::into)
    }

    pub fn list_derived_artifacts(&self) -> Result<Vec<DerivedArtifactRecord>> {
        let mut statement = self.conn.prepare(
            "SELECT id, source_asset_id, artifact_kind, storage_name, cache_key, frame_identity, created_at \
             FROM derived_artifacts ORDER BY created_at DESC",
        )?;
        let rows = statement.query_map([], decode_derived_artifact_row)?;
        rows.collect::<std::result::Result<Vec<_>, _>>()
            .map_err(Into::into)
    }

    pub fn find_derived_artifact_by_cache_key(
        &self,
        artifact_kind: &str,
        cache_key: &str,
    ) -> Result<Option<DerivedArtifactRecord>> {
        self.conn
            .query_row(
                "SELECT id, source_asset_id, artifact_kind, storage_name, cache_key, frame_identity, created_at \
                 FROM derived_artifacts WHERE artifact_kind = ?1 AND cache_key = ?2",
                params![artifact_kind, cache_key],
                decode_derived_artifact_row,
            )
            .optional()
            .map_err(Into::into)
    }

    pub fn find_latest_derived_artifact(
        &self,
        source_asset_id: &str,
        artifact_kind: &str,
    ) -> Result<Option<DerivedArtifactRecord>> {
        self.conn
            .query_row(
                "SELECT id, source_asset_id, artifact_kind, storage_name, cache_key, frame_identity, created_at \
                 FROM derived_artifacts WHERE source_asset_id = ?1 AND artifact_kind = ?2 \
                 ORDER BY created_at DESC LIMIT 1",
                params![source_asset_id, artifact_kind],
                decode_derived_artifact_row,
            )
            .optional()
            .map_err(Into::into)
    }

    pub fn list_derived_artifacts_for_asset(
        &self,
        source_asset_id: &str,
    ) -> Result<Vec<DerivedArtifactRecord>> {
        let mut statement = self.conn.prepare(
            "SELECT id, source_asset_id, artifact_kind, storage_name, cache_key, frame_identity, created_at \
             FROM derived_artifacts WHERE source_asset_id = ?1 ORDER BY created_at DESC",
        )?;
        let rows = statement.query_map([source_asset_id], decode_derived_artifact_row)?;
        rows.collect::<std::result::Result<Vec<_>, _>>()
            .map_err(Into::into)
    }

    pub fn derived_artifact_full_path(&self, artifact: &DerivedArtifactRecord) -> PathBuf {
        self.root_dir.join(&artifact.storage_name)
    }

    pub fn body_model_job_root(&self, job_id: &str) -> PathBuf {
        self.directories.cache.join("body_models").join(job_id)
    }

    pub fn upsert_derived_artifact(&self, record: &DerivedArtifactRecord) -> Result<()> {
        upsert_derived_artifact(&self.conn, record)
    }

    fn copy_imported_asset(&self, plan: &AssetImportPlan) -> Result<AssetRecord> {
        let destination = self.directories.assets.join(&plan.suggested_target_name);
        if !destination.exists() {
            fs::copy(&plan.source_path, &destination).with_context(|| {
                format!(
                    "failed to copy {} to {}",
                    plan.source_path.display(),
                    destination.display()
                )
            })?;
        }

        let thumbnail_name = match plan.kind {
            AssetKind::Image | AssetKind::Video => {
                let thumbnail_name = format!("{}.png", plan.content_hash);
                let thumbnail_path = self.directories.thumbnails.join(&thumbnail_name);
                if !thumbnail_path.exists() {
                    generate_thumbnail(&destination, &plan.kind, &thumbnail_path).with_context(
                        || format!("failed to generate thumbnail {}", thumbnail_path.display()),
                    )?;
                }
                Some(thumbnail_name)
            }
            _ => None,
        };

        Ok(AssetRecord {
            id: generate_id("asset"),
            kind: plan.kind.clone(),
            source_file_name: plan.original_file_name.clone(),
            storage_name: plan.suggested_target_name.clone(),
            content_hash: plan.content_hash.clone(),
            metadata: plan.metadata.clone(),
            thumbnail_name,
            proxy_state: ProxyState::Missing,
            imported_at: now_rfc3339()?,
        })
    }

    fn generate_import_artifacts(
        &self,
        asset: &mut AssetRecord,
    ) -> Result<Vec<DerivedArtifactRecord>> {
        let mut artifacts = Vec::new();
        if asset.kind != AssetKind::Video {
            return Ok(artifacts);
        }

        let source_path = self.asset_full_path(asset);
        let now = now_rfc3339()?;

        let proxy_name = format!("proxy_{}.mp4", asset.content_hash);
        let proxy_relative = PathBuf::from("proxies").join(&proxy_name);
        let proxy_path = self.root_dir.join(&proxy_relative);
        if !proxy_path.exists() {
            let _ = generate_video_proxy(&source_path, &proxy_path);
        }
        if proxy_path.exists() {
            asset.proxy_state = ProxyState::Ready;
            artifacts.push(DerivedArtifactRecord {
                id: generate_id("artifact"),
                source_asset_id: asset.id.clone(),
                artifact_kind: "video_proxy".to_owned(),
                storage_name: proxy_relative.to_string_lossy().replace('\\', "/"),
                cache_key: format!("video_proxy:{}", asset.content_hash),
                frame_identity: None,
                created_at: now.clone(),
            });
        }

        if asset.metadata.has_audio {
            let waveform_name = format!("waveform_{}.json", asset.content_hash);
            let waveform_relative = PathBuf::from("cache")
                .join("waveforms")
                .join(&waveform_name);
            let waveform_path = self.root_dir.join(&waveform_relative);
            if !waveform_path.exists() {
                let _ = generate_waveform_summary(&source_path, &waveform_path, 256);
            }
            if waveform_path.exists() {
                artifacts.push(DerivedArtifactRecord {
                    id: generate_id("artifact"),
                    source_asset_id: asset.id.clone(),
                    artifact_kind: "waveform_summary".to_owned(),
                    storage_name: waveform_relative.to_string_lossy().replace('\\', "/"),
                    cache_key: format!("waveform:{}", asset.content_hash),
                    frame_identity: None,
                    created_at: now.clone(),
                });
            }
        }

        Ok(artifacts)
    }

    fn auto_wire_import(&mut self, asset: &AssetRecord) -> Result<()> {
        let mut composition =
            self.load_composition(&self.document.settings.active_composition_id)?;
        let asset_node = NodeSpec {
            id: generate_id("node"),
            kind: NodeKind::AssetInput,
            params: NodeParams::AssetInput(AssetInputParams {
                asset_id: Some(asset.id.clone()),
            }),
            enabled: true,
            position: [120.0 + composition.nodes_len() as f32 * 40.0, 180.0],
        };
        let asset_node_id = asset_node.id.clone();
        composition.graph.add_node(asset_node);
        for output_kind in [
            NodeKind::PreviewOutput,
            NodeKind::DepthOutput,
            NodeKind::ThreeDOutput,
        ] {
            let output_node_id = composition
                .graph
                .nodes
                .iter()
                .find(|node| node.kind == output_kind)
                .map(|node| node.id.clone());
            if let Some(output_node_id) = output_node_id {
                let has_input = composition
                    .graph
                    .edges
                    .iter()
                    .any(|edge| edge.to_node == output_node_id);
                if !has_input {
                    composition.graph.connect(
                        asset_node_id.clone(),
                        "image",
                        output_node_id,
                        "image",
                    );
                }
            }
        }
        composition.updated_at = now_rfc3339()?;
        self.save_composition(&composition)?;

        let mut sequence = self.load_sequence(&self.document.settings.active_sequence_id)?;
        let duration = asset.metadata.duration_seconds.unwrap_or(5.0);
        sequence.timeline.append_clip(
            TimelineSourceRef::Asset(asset.id.clone()),
            asset.source_file_name.clone(),
            duration,
        );
        sequence.duration_seconds = sequence
            .timeline
            .tracks
            .iter()
            .flat_map(|track| track.clips.iter())
            .map(|clip| clip.start_seconds + clip.duration_seconds)
            .fold(0.0_f32, f32::max);
        sequence.updated_at = now_rfc3339()?;
        self.save_sequence(&sequence)?;
        Ok(())
    }

    fn ensure_active_composition_inputs(&mut self, preferred_asset_id: Option<&str>) -> Result<()> {
        let mut composition =
            self.load_composition(&self.document.settings.active_composition_id)?;

        let candidate_asset_id = preferred_asset_id
            .map(ToOwned::to_owned)
            .or_else(|| {
                composition
                    .graph
                    .nodes
                    .iter()
                    .find_map(|node| match &node.params {
                        NodeParams::AssetInput(params) => params.asset_id.clone(),
                        _ => None,
                    })
            })
            .or_else(|| {
                self.list_assets()
                    .ok()?
                    .into_iter()
                    .next()
                    .map(|asset| asset.id)
            });

        let Some(candidate_asset_id) = candidate_asset_id else {
            return Ok(());
        };

        let asset_node_id = if let Some(existing_node_id) =
            composition
                .graph
                .nodes
                .iter()
                .find_map(|node| match &node.params {
                    NodeParams::AssetInput(params)
                        if params.asset_id.as_deref() == Some(candidate_asset_id.as_str()) =>
                    {
                        Some(node.id.clone())
                    }
                    _ => None,
                }) {
            existing_node_id
        } else {
            let node = NodeSpec {
                id: generate_id("node"),
                kind: NodeKind::AssetInput,
                params: NodeParams::AssetInput(AssetInputParams {
                    asset_id: Some(candidate_asset_id.clone()),
                }),
                enabled: true,
                position: [120.0 + composition.nodes_len() as f32 * 40.0, 180.0],
            };
            let node_id = node.id.clone();
            composition.graph.add_node(node);
            node_id
        };

        let mut changed = false;
        for output_kind in [
            NodeKind::PreviewOutput,
            NodeKind::DepthOutput,
            NodeKind::ThreeDOutput,
        ] {
            let Some(output_node_id) = composition
                .graph
                .nodes
                .iter()
                .find(|node| node.kind == output_kind)
                .map(|node| node.id.clone())
            else {
                continue;
            };

            if !graph_has_valid_asset_upstream(&composition.graph, &output_node_id) {
                composition
                    .graph
                    .edges
                    .retain(|edge| edge.to_node != output_node_id);
                composition
                    .graph
                    .connect(asset_node_id.clone(), "image", output_node_id, "image");
                changed = true;
            }
        }

        if changed {
            composition.updated_at = now_rfc3339()?;
            self.save_composition(&composition)?;
        }

        Ok(())
    }
}

impl CompositionRecord {
    fn nodes_len(&self) -> usize {
        self.graph.nodes.len()
    }
}

fn graph_has_valid_asset_upstream(graph: &GraphDocument, node_id: &str) -> bool {
    let mut visited = std::collections::HashSet::new();
    graph_has_valid_asset_upstream_inner(graph, node_id, &mut visited)
}

pub fn temp_sessions_root() -> PathBuf {
    env::var_os("LOCALAPPDATA")
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir)
        .join("ascii-project-test-v2")
        .join("sessions")
}

fn prune_temp_sessions(root: &Path, keep_latest: usize) -> Result<()> {
    fs::create_dir_all(root).with_context(|| format!("failed to create {}", root.display()))?;
    let mut sessions = fs::read_dir(root)?
        .filter_map(|entry| entry.ok())
        .filter(|entry| entry.path().join("project.sqlite").is_file())
        .filter_map(|entry| {
            let modified = entry.metadata().ok()?.modified().ok()?;
            Some((modified, entry.path()))
        })
        .collect::<Vec<_>>();
    sessions.sort_by(|left, right| right.0.cmp(&left.0));
    for (_, path) in sessions.into_iter().skip(keep_latest) {
        let _ = fs::remove_dir_all(path);
    }
    Ok(())
}

fn copy_workspace_tree(source: &Path, destination: &Path) -> Result<()> {
    fs::create_dir_all(destination)
        .with_context(|| format!("failed to create {}", destination.display()))?;
    for entry in fs::read_dir(source)? {
        let entry = entry?;
        let source_path = entry.path();
        let destination_path = destination.join(entry.file_name());
        let file_type = entry.file_type()?;
        if file_type.is_dir() {
            copy_workspace_tree(&source_path, &destination_path)?;
        } else if file_type.is_file() {
            if let Some(parent) = destination_path.parent() {
                fs::create_dir_all(parent)
                    .with_context(|| format!("failed to create {}", parent.display()))?;
            }
            fs::copy(&source_path, &destination_path).with_context(|| {
                format!(
                    "failed to copy {} to {}",
                    source_path.display(),
                    destination_path.display()
                )
            })?;
        }
    }
    Ok(())
}

fn graph_has_valid_asset_upstream_inner(
    graph: &GraphDocument,
    node_id: &str,
    visited: &mut std::collections::HashSet<String>,
) -> bool {
    if !visited.insert(node_id.to_owned()) {
        return false;
    }

    let Some(node) = graph.node_by_id(node_id) else {
        return false;
    };

    match &node.params {
        NodeParams::AssetInput(params) => params.asset_id.is_some(),
        _ => graph
            .edges
            .iter()
            .filter(|edge| edge.to_node == node_id)
            .any(|edge| graph_has_valid_asset_upstream_inner(graph, &edge.from_node, visited)),
    }
}

pub fn default_params_for_kind(kind: NodeKind) -> NodeParams {
    match kind {
        NodeKind::AssetInput => NodeParams::AssetInput(AssetInputParams { asset_id: None }),
        NodeKind::PixelSort => NodeParams::PixelSort(PixelSortParams::default()),
        NodeKind::Ascii => NodeParams::Ascii(AsciiParams::default()),
        NodeKind::ChromaticShift => NodeParams::ChromaticShift(ChromaticShiftParams {
            amount: 6.0,
            angle: Direction2D::from_angle(0.0),
        }),
        NodeKind::Streak => NodeParams::Streak(StreakParams {
            length: 24,
            attenuation: 0.7,
            direction: Direction2D::from_angle(0.0),
        }),
        NodeKind::Glitch => NodeParams::Glitch(GlitchParams {
            intensity: 0.35,
            scanline_jitter: 0.5,
            seed: 1337,
        }),
        NodeKind::PreviewOutput | NodeKind::DepthOutput | NodeKind::ThreeDOutput => {
            NodeParams::Output
        }
    }
}

fn run_migrations(conn: &Connection) -> Result<()> {
    conn.execute_batch(
        "
        BEGIN;
        CREATE TABLE IF NOT EXISTS app_state (
            key TEXT PRIMARY KEY,
            value_json TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS assets (
            id TEXT PRIMARY KEY,
            kind TEXT NOT NULL,
            source_file_name TEXT NOT NULL,
            storage_name TEXT NOT NULL,
            content_hash TEXT NOT NULL,
            metadata_json TEXT NOT NULL,
            thumbnail_name TEXT,
            proxy_state TEXT NOT NULL,
            imported_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS compositions (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            graph_json TEXT NOT NULL,
            output_defaults_json TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS sequences (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            timeline_json TEXT NOT NULL,
            frame_rate INTEGER NOT NULL,
            duration_seconds REAL NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS exports (
            id TEXT PRIMARY KEY,
            source_ref TEXT NOT NULL,
            target TEXT NOT NULL,
            status TEXT NOT NULL,
            output_path TEXT,
            progress REAL NOT NULL,
            failure_detail TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS body_model_jobs (
            id TEXT PRIMARY KEY,
            source_asset_id TEXT NOT NULL,
            backend_name TEXT,
            status TEXT NOT NULL,
            output_dir TEXT,
            manifest_path TEXT,
            progress REAL NOT NULL,
            failure_detail TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS derived_artifacts (
            id TEXT PRIMARY KEY,
            source_asset_id TEXT NOT NULL,
            artifact_kind TEXT NOT NULL,
            storage_name TEXT NOT NULL,
            cache_key TEXT NOT NULL,
            created_at TEXT NOT NULL
        );
        COMMIT;
        ",
    )?;

    if !column_exists(conn, "compositions", "three_d_json")? {
        conn.execute(
            "ALTER TABLE compositions ADD COLUMN three_d_json TEXT NOT NULL DEFAULT '{}'",
            [],
        )?;
    }

    if !column_exists(conn, "derived_artifacts", "frame_identity")? {
        conn.execute(
            "ALTER TABLE derived_artifacts ADD COLUMN frame_identity TEXT",
            [],
        )?;
    }

    conn.pragma_update(None, "user_version", SCHEMA_VERSION)?;
    Ok(())
}

fn read_project_document(conn: &Connection) -> Result<ProjectDocument> {
    let value = conn
        .query_row(
            "SELECT value_json FROM app_state WHERE key = ?1",
            [PROJECT_DOCUMENT_KEY],
            |row| row.get::<_, String>(0),
        )
        .optional()?
        .ok_or(ProjectError::MissingProjectDocument)?;
    serde_json::from_str(&value).map_err(Into::into)
}

fn write_project_document(conn: &Connection, document: &ProjectDocument) -> Result<()> {
    let json = serde_json::to_string_pretty(document)?;
    conn.execute(
        "INSERT INTO app_state (key, value_json) VALUES (?1, ?2)
         ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json",
        params![PROJECT_DOCUMENT_KEY, json],
    )?;
    Ok(())
}

fn insert_asset(conn: &Connection, asset: &AssetRecord) -> Result<()> {
    conn.execute(
        "INSERT INTO assets (
            id, kind, source_file_name, storage_name, content_hash, metadata_json,
            thumbnail_name, proxy_state, imported_at
        ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
        params![
            asset.id,
            asset_kind_to_str(&asset.kind),
            asset.source_file_name,
            asset.storage_name,
            asset.content_hash,
            serde_json::to_string(&asset.metadata)?,
            asset.thumbnail_name,
            proxy_state_to_str(asset.proxy_state),
            asset.imported_at,
        ],
    )?;
    Ok(())
}

fn upsert_composition(conn: &Connection, composition: &CompositionRecord) -> Result<()> {
    conn.execute(
        "INSERT INTO compositions (
            id, name, graph_json, output_defaults_json, three_d_json, created_at, updated_at
        ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)
        ON CONFLICT(id) DO UPDATE SET
            name = excluded.name,
            graph_json = excluded.graph_json,
            output_defaults_json = excluded.output_defaults_json,
            three_d_json = excluded.three_d_json,
            updated_at = excluded.updated_at",
        params![
            composition.id,
            composition.name,
            serde_json::to_string_pretty(&composition.graph)?,
            serde_json::to_string_pretty(&composition.output_defaults)?,
            serde_json::to_string_pretty(&composition.three_d)?,
            composition.created_at,
            composition.updated_at,
        ],
    )?;
    Ok(())
}

fn upsert_sequence(conn: &Connection, sequence: &SequenceRecord) -> Result<()> {
    conn.execute(
        "INSERT INTO sequences (
            id, name, timeline_json, frame_rate, duration_seconds, created_at, updated_at
        ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)
        ON CONFLICT(id) DO UPDATE SET
            name = excluded.name,
            timeline_json = excluded.timeline_json,
            frame_rate = excluded.frame_rate,
            duration_seconds = excluded.duration_seconds,
            updated_at = excluded.updated_at",
        params![
            sequence.id,
            sequence.name,
            serde_json::to_string_pretty(&sequence.timeline)?,
            sequence.frame_rate,
            sequence.duration_seconds,
            sequence.created_at,
            sequence.updated_at,
        ],
    )?;
    Ok(())
}

fn upsert_export(conn: &Connection, record: &ExportJobRecord) -> Result<()> {
    conn.execute(
        "INSERT INTO exports (
            id, source_ref, target, status, output_path, progress, failure_detail, created_at, updated_at
        ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)
        ON CONFLICT(id) DO UPDATE SET
            source_ref = excluded.source_ref,
            target = excluded.target,
            status = excluded.status,
            output_path = excluded.output_path,
            progress = excluded.progress,
            failure_detail = excluded.failure_detail,
            updated_at = excluded.updated_at",
        params![
            record.id,
            record.source_ref,
            export_target_to_str(record.target),
            export_status_to_str(record.status),
            record.output_path,
            record.progress,
            record.failure_detail,
            record.created_at,
            record.updated_at,
        ],
    )?;
    Ok(())
}

fn upsert_body_model_job(conn: &Connection, record: &BodyModelJobRecord) -> Result<()> {
    conn.execute(
        "INSERT INTO body_model_jobs (
            id, source_asset_id, backend_name, status, output_dir, manifest_path, progress, failure_detail, created_at, updated_at
        ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)
        ON CONFLICT(id) DO UPDATE SET
            source_asset_id = excluded.source_asset_id,
            backend_name = excluded.backend_name,
            status = excluded.status,
            output_dir = excluded.output_dir,
            manifest_path = excluded.manifest_path,
            progress = excluded.progress,
            failure_detail = excluded.failure_detail,
            updated_at = excluded.updated_at",
        params![
            record.id,
            record.source_asset_id,
            record.backend_name,
            body_model_job_status_to_str(record.status),
            record.output_dir,
            record.manifest_path,
            record.progress,
            record.failure_detail,
            record.created_at,
            record.updated_at,
        ],
    )?;
    Ok(())
}

fn upsert_derived_artifact(conn: &Connection, record: &DerivedArtifactRecord) -> Result<()> {
    conn.execute(
        "INSERT INTO derived_artifacts (
            id, source_asset_id, artifact_kind, storage_name, cache_key, frame_identity, created_at
        ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)
        ON CONFLICT(id) DO UPDATE SET
            source_asset_id = excluded.source_asset_id,
            artifact_kind = excluded.artifact_kind,
            storage_name = excluded.storage_name,
            cache_key = excluded.cache_key,
            frame_identity = excluded.frame_identity,
            created_at = excluded.created_at",
        params![
            record.id,
            record.source_asset_id,
            record.artifact_kind,
            record.storage_name,
            record.cache_key,
            record.frame_identity,
            record.created_at,
        ],
    )?;
    Ok(())
}

fn decode_asset_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<AssetRecord> {
    Ok(AssetRecord {
        id: row.get(0)?,
        kind: parse_asset_kind(&row.get::<_, String>(1)?)?,
        source_file_name: row.get(2)?,
        storage_name: row.get(3)?,
        content_hash: row.get(4)?,
        metadata: from_json(&row.get::<_, String>(5)?)?,
        thumbnail_name: row.get(6)?,
        proxy_state: parse_proxy_state(&row.get::<_, String>(7)?)?,
        imported_at: row.get(8)?,
    })
}

fn decode_composition_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<CompositionRecord> {
    Ok(CompositionRecord {
        id: row.get(0)?,
        name: row.get(1)?,
        graph: from_json(&row.get::<_, String>(2)?)?,
        output_defaults: from_json(&row.get::<_, String>(3)?)?,
        three_d: from_json(&row.get::<_, String>(4)?)?,
        created_at: row.get(5)?,
        updated_at: row.get(6)?,
    })
}

fn decode_sequence_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<SequenceRecord> {
    Ok(SequenceRecord {
        id: row.get(0)?,
        name: row.get(1)?,
        timeline: from_json(&row.get::<_, String>(2)?)?,
        frame_rate: row.get(3)?,
        duration_seconds: row.get(4)?,
        created_at: row.get(5)?,
        updated_at: row.get(6)?,
    })
}

fn decode_export_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<ExportJobRecord> {
    Ok(ExportJobRecord {
        id: row.get(0)?,
        source_ref: row.get(1)?,
        target: parse_export_target(&row.get::<_, String>(2)?)?,
        status: parse_export_status(&row.get::<_, String>(3)?)?,
        output_path: row.get(4)?,
        progress: row.get(5)?,
        failure_detail: row.get(6)?,
        created_at: row.get(7)?,
        updated_at: row.get(8)?,
    })
}

fn decode_body_model_job_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<BodyModelJobRecord> {
    Ok(BodyModelJobRecord {
        id: row.get(0)?,
        source_asset_id: row.get(1)?,
        backend_name: row.get(2)?,
        status: parse_body_model_job_status(&row.get::<_, String>(3)?)?,
        output_dir: row.get(4)?,
        manifest_path: row.get(5)?,
        progress: row.get(6)?,
        failure_detail: row.get(7)?,
        created_at: row.get(8)?,
        updated_at: row.get(9)?,
    })
}

fn decode_derived_artifact_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<DerivedArtifactRecord> {
    Ok(DerivedArtifactRecord {
        id: row.get(0)?,
        source_asset_id: row.get(1)?,
        artifact_kind: row.get(2)?,
        storage_name: row.get(3)?,
        cache_key: row.get(4)?,
        frame_identity: row.get(5)?,
        created_at: row.get(6)?,
    })
}

fn asset_kind_to_str(kind: &AssetKind) -> &'static str {
    match kind {
        AssetKind::Image => "image",
        AssetKind::Video => "video",
        AssetKind::Audio => "audio",
        AssetKind::Unknown => "unknown",
    }
}

fn parse_asset_kind(raw: &str) -> rusqlite::Result<AssetKind> {
    match raw {
        "image" => Ok(AssetKind::Image),
        "video" => Ok(AssetKind::Video),
        "audio" => Ok(AssetKind::Audio),
        "unknown" => Ok(AssetKind::Unknown),
        other => Err(to_sql_error(anyhow!("unknown asset kind {other}"))),
    }
}

fn proxy_state_to_str(state: ProxyState) -> &'static str {
    match state {
        ProxyState::Missing => "missing",
        ProxyState::Queued => "queued",
        ProxyState::Ready => "ready",
    }
}

fn parse_proxy_state(raw: &str) -> rusqlite::Result<ProxyState> {
    match raw {
        "missing" => Ok(ProxyState::Missing),
        "queued" => Ok(ProxyState::Queued),
        "ready" => Ok(ProxyState::Ready),
        other => Err(to_sql_error(anyhow!("unknown proxy state {other}"))),
    }
}

fn export_target_to_str(target: ExportTarget) -> &'static str {
    match target {
        ExportTarget::Png => "png",
        ExportTarget::Mp4 => "mp4",
        ExportTarget::AsciiText => "ascii_text",
        ExportTarget::AsciiHtml => "ascii_html",
    }
}

fn parse_export_target(raw: &str) -> rusqlite::Result<ExportTarget> {
    match raw {
        "png" => Ok(ExportTarget::Png),
        "mp4" => Ok(ExportTarget::Mp4),
        "ascii_text" => Ok(ExportTarget::AsciiText),
        "ascii_html" => Ok(ExportTarget::AsciiHtml),
        other => Err(to_sql_error(anyhow!("unknown export target {other}"))),
    }
}

fn export_status_to_str(status: ExportStatus) -> &'static str {
    match status {
        ExportStatus::Pending => "pending",
        ExportStatus::Running => "running",
        ExportStatus::Complete => "complete",
        ExportStatus::Failed => "failed",
    }
}

fn parse_export_status(raw: &str) -> rusqlite::Result<ExportStatus> {
    match raw {
        "pending" => Ok(ExportStatus::Pending),
        "running" => Ok(ExportStatus::Running),
        "complete" => Ok(ExportStatus::Complete),
        "failed" => Ok(ExportStatus::Failed),
        other => Err(to_sql_error(anyhow!("unknown export status {other}"))),
    }
}

fn body_model_job_status_to_str(status: BodyModelJobStatus) -> &'static str {
    match status {
        BodyModelJobStatus::Pending => "pending",
        BodyModelJobStatus::Running => "running",
        BodyModelJobStatus::Complete => "complete",
        BodyModelJobStatus::Failed => "failed",
    }
}

fn parse_body_model_job_status(raw: &str) -> rusqlite::Result<BodyModelJobStatus> {
    match raw {
        "pending" => Ok(BodyModelJobStatus::Pending),
        "running" => Ok(BodyModelJobStatus::Running),
        "complete" => Ok(BodyModelJobStatus::Complete),
        "failed" => Ok(BodyModelJobStatus::Failed),
        other => Err(to_sql_error(anyhow!(
            "unknown body model job status {other}"
        ))),
    }
}

fn column_exists(conn: &Connection, table_name: &str, column_name: &str) -> Result<bool> {
    let mut statement = conn.prepare(&format!("PRAGMA table_info({table_name})"))?;
    let rows = statement.query_map([], |row| row.get::<_, String>(1))?;
    for column in rows {
        if column? == column_name {
            return Ok(true);
        }
    }
    Ok(false)
}

fn from_json<T: serde::de::DeserializeOwned>(json: &str) -> rusqlite::Result<T> {
    serde_json::from_str(json).map_err(to_sql_error)
}

fn to_sql_error(error: impl Into<anyhow::Error>) -> rusqlite::Error {
    let error = error.into();
    rusqlite::Error::FromSqlConversionFailure(
        0,
        rusqlite::types::Type::Text,
        Box::new(std::io::Error::other(error.to_string())),
    )
}

fn now_rfc3339() -> Result<String> {
    OffsetDateTime::now_utc()
        .format(&Rfc3339)
        .map_err(Into::into)
}

fn generate_id(prefix: &str) -> String {
    format!("{prefix}_{}", Uuid::new_v4().simple())
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{ImageBuffer, Rgba};
    use tempfile::tempdir;

    #[test]
    fn graph_documents_round_trip() {
        let graph = GraphDocument::default_composition();
        let json = serde_json::to_string(&graph).unwrap();
        let decoded: GraphDocument = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded, graph);
    }

    #[test]
    fn timeline_documents_round_trip() {
        let mut timeline = TimelineDocument::default_sequence();
        timeline.append_clip(TimelineSourceRef::Asset("asset_1".to_owned()), "Clip", 2.0);
        let json = serde_json::to_string(&timeline).unwrap();
        let decoded: TimelineDocument = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded, timeline);
    }

    #[test]
    fn migrations_create_expected_schema_version() {
        let temp = tempdir().unwrap();
        let handle = ProjectHandle::create_new(temp.path(), "Test Project").unwrap();
        let version: i64 = handle
            .conn
            .query_row("PRAGMA user_version", [], |row| row.get(0))
            .unwrap();
        assert_eq!(version, SCHEMA_VERSION);
    }

    #[test]
    fn importing_assets_persists_records() {
        let temp = tempdir().unwrap();
        let project_root = temp.path().join("project");
        let import_root = temp.path().join("imports");
        fs::create_dir_all(&project_root).unwrap();
        fs::create_dir_all(&import_root).unwrap();

        let image_path = import_root.join("sample.png");
        let image = ImageBuffer::<Rgba<u8>, _>::from_pixel(48, 24, Rgba([20, 40, 60, 255]));
        image.save(&image_path).unwrap();

        let mut handle = ProjectHandle::create_new(&project_root, "Test Project").unwrap();
        let asset = handle.import_asset(&image_path).unwrap();

        let persisted = handle.get_asset(&asset.id).unwrap().unwrap();
        assert_eq!(persisted.content_hash, asset.content_hash);
        assert!(handle.asset_full_path(&asset).exists());
        assert_eq!(handle.list_assets().unwrap().len(), 1);

        let sequence = handle
            .load_sequence(&handle.document.settings.active_sequence_id)
            .unwrap();
        assert_eq!(sequence.timeline.tracks[0].clips.len(), 1);

        let composition = handle
            .load_composition(&handle.document.settings.active_composition_id)
            .unwrap();
        assert!(
            composition
                .graph
                .nodes
                .iter()
                .any(|node| matches!(node.kind, NodeKind::AssetInput))
        );
    }
}
