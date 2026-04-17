use anyhow::{Context, Result, anyhow};
use egui::{
    Align2, CollapsingHeader, Color32, ComboBox, Direction, FontId, Layout, Pos2, Rect, Sense,
    Shape, Stroke, TextureHandle, TextureOptions, Ui, Vec2,
};
use egui_wgpu::RenderState;
use media_core::{
    AssetKind, WaveformSummary, encode_png_sequence_to_mp4, frame_index_at_time,
    load_waveform_summary,
};
use model_core::{
    BodyModelManifest, BodyModelRuntime, BodyModelWorkerStatus, read_manifest, read_worker_status,
    relative_to, spawn_body_model_worker,
};
use platform_win::{
    DevRuntimeStatus, pick_export_destination, pick_import_media, pick_open_file,
    pick_project_root, pick_save_project_root,
};
use project_core::{
    AsciiBackgroundMode, AsciiCharset, AsciiColorMode, AsciiPaletteMode, AssetRecord,
    BodyModelJobRecord, BodyModelJobStatus, Camera3DState, CompositionRecord,
    DerivedArtifactRecord, EdgeSpec, ExportJobRecord, ExportStatus, ExportTarget, GraphDocument,
    NodeKind, NodeParams, NodeSpec, PixelSortGateMetric, PixelSortSegmentation,
    PixelSortSortMetric, ProjectHandle, RenderTarget, SequenceRecord, ThreeDPreviewMode,
    TimelineSourceRef, VideoDepthSampling, default_params_for_kind,
};
use render_core::{
    GeneratedArtifact, GpuRenderBridge, RenderAsset, RenderDiagnostics, RenderEngine,
    RenderInteractionMode, RenderOutputs, RenderPreview, RenderQuality, RenderRequest,
    RenderResult, RenderSourceKind, RenderTimeContext, ThreeDRenderContext,
};
use std::{
    collections::{HashMap, HashSet, VecDeque},
    fs,
    path::Path,
    process::Child,
    time::{Duration, Instant},
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CenterTab {
    Viewport,
    Graph,
    ThreeD,
    Model,
}

enum PreviewSurface {
    Cpu(TextureHandle),
    Gpu { id: egui::TextureId, size: Vec2 },
}

#[derive(Debug, Clone)]
struct GpuPerformanceProfile {
    name: String,
    interactive_2d_max: (u32, u32),
    interactive_3d_max: (u32, u32),
    playback_2d_max: (u32, u32),
    playback_3d_max: (u32, u32),
    preferred_video_sampling: VideoDepthSampling,
    depth_prep_frames_per_tick: usize,
}

impl GpuPerformanceProfile {
    fn from_adapter_info(info: &egui_wgpu::wgpu::AdapterInfo) -> Self {
        let name_lower = info.name.to_ascii_lowercase();
        let legacy_nvidia = name_lower.contains("gtx 9")
            || name_lower.contains("gtx 980")
            || name_lower.contains("gtx 970")
            || name_lower.contains("gtx 960")
            || name_lower.contains("gtx 950")
            || name_lower.contains("gtx 780")
            || name_lower.contains("gtx 760");
        let legacy_discrete = legacy_nvidia
            || matches!(info.device_type, egui_wgpu::wgpu::DeviceType::DiscreteGpu)
                && (name_lower.contains("gtx") || name_lower.contains("radeon r9"));

        if matches!(
            info.device_type,
            egui_wgpu::wgpu::DeviceType::IntegratedGpu | egui_wgpu::wgpu::DeviceType::Cpu
        ) {
            Self {
                name: format!("Integrated Smoothness ({})", info.name),
                interactive_2d_max: (854, 480),
                interactive_3d_max: (512, 288),
                playback_2d_max: (640, 360),
                playback_3d_max: (426, 240),
                preferred_video_sampling: VideoDepthSampling::Every4Frames,
                depth_prep_frames_per_tick: 1,
            }
        } else if legacy_discrete {
            Self {
                name: format!("Legacy Discrete Smoothness ({})", info.name),
                interactive_2d_max: (1280, 720),
                interactive_3d_max: (960, 540),
                playback_2d_max: (1280, 720),
                playback_3d_max: (854, 480),
                preferred_video_sampling: VideoDepthSampling::Every2Frames,
                depth_prep_frames_per_tick: 1,
            }
        } else {
            Self {
                name: format!("High Performance ({})", info.name),
                interactive_2d_max: (1280, 720),
                interactive_3d_max: (960, 540),
                playback_2d_max: (960, 540),
                playback_3d_max: (640, 360),
                preferred_video_sampling: VideoDepthSampling::EveryFrame,
                depth_prep_frames_per_tick: 2,
            }
        }
    }
}

#[derive(Debug)]
struct DepthPrepJob {
    key: String,
    frame_queue: VecDeque<u64>,
    prepared_frames: HashSet<u64>,
    total_frames: usize,
    completed_frames: usize,
    cache_hits: usize,
    started_at: Instant,
    last_frame_ms: Option<f32>,
    depth_backend_label: Option<String>,
}

impl DepthPrepJob {
    fn progress_ratio(&self) -> f32 {
        if self.total_frames == 0 {
            1.0
        } else {
            self.completed_frames as f32 / self.total_frames as f32
        }
    }

    fn is_complete(&self) -> bool {
        self.frame_queue.is_empty()
    }

    fn is_frame_ready(&self, frame_index: u64) -> bool {
        self.prepared_frames.contains(&frame_index)
    }
}

struct BodyModelTask {
    job_id: String,
    source_asset_id: String,
    output_dir: std::path::PathBuf,
    status_path: std::path::PathBuf,
    manifest_path: std::path::PathBuf,
    _log_path: std::path::PathBuf,
    child: Child,
}

pub struct StudioState {
    renderer: RenderEngine,
    runtime_status: DevRuntimeStatus,
    gpu_profile: Option<GpuPerformanceProfile>,
    pub project: Option<ProjectHandle>,
    assets: Vec<AssetRecord>,
    compositions: Vec<CompositionRecord>,
    sequences: Vec<SequenceRecord>,
    export_jobs: Vec<ExportJobRecord>,
    body_model_jobs: Vec<BodyModelJobRecord>,
    derived_artifacts: Vec<DerivedArtifactRecord>,
    waveforms: HashMap<String, WaveformSummary>,
    preview_surface: Option<PreviewSurface>,
    preview_dirty: bool,
    selected_tab: CenterTab,
    selected_node_ids: HashSet<String>,
    selected_clip_id: Option<String>,
    pending_edge_from: Option<String>,
    graph_marquee_start: Option<Pos2>,
    timeline_zoom: f32,
    timeline_scroll_seconds: f32,
    is_playing: bool,
    last_playback_tick: Option<Instant>,
    transport_playhead_seconds: Option<f32>,
    export_target: ExportTarget,
    last_preview_edit: Option<Instant>,
    latest_diagnostics: Option<RenderDiagnostics>,
    depth_prep: Option<DepthPrepJob>,
    body_model_runtime: BodyModelRuntime,
    body_model_task: Option<BodyModelTask>,
    latest_body_status: Option<BodyModelWorkerStatus>,
    selected_body_job_id: Option<String>,
    selected_body_track_id: Option<i64>,
    loaded_body_manifest: Option<BodyModelManifest>,
    status: String,
}

impl Default for StudioState {
    fn default() -> Self {
        Self::new(DevRuntimeStatus::default())
    }
}

impl StudioState {
    pub fn new(runtime_status: DevRuntimeStatus) -> Self {
        let mut state = Self {
            renderer: RenderEngine::new(),
            runtime_status: runtime_status.clone(),
            gpu_profile: None,
            project: None,
            assets: Vec::new(),
            compositions: Vec::new(),
            sequences: Vec::new(),
            export_jobs: Vec::new(),
            body_model_jobs: Vec::new(),
            derived_artifacts: Vec::new(),
            waveforms: HashMap::new(),
            preview_surface: None,
            preview_dirty: false,
            selected_tab: CenterTab::Viewport,
            selected_node_ids: HashSet::new(),
            selected_clip_id: None,
            pending_edge_from: None,
            graph_marquee_start: None,
            timeline_zoom: 1.0,
            timeline_scroll_seconds: 0.0,
            is_playing: false,
            last_playback_tick: None,
            transport_playhead_seconds: None,
            export_target: ExportTarget::Png,
            last_preview_edit: None,
            latest_diagnostics: None,
            depth_prep: None,
            body_model_runtime: BodyModelRuntime::discover(runtime_status.workspace_root.clone()),
            body_model_task: None,
            latest_body_status: None,
            selected_body_job_id: None,
            selected_body_track_id: None,
            loaded_body_manifest: None,
            status: if runtime_status.is_complete() {
                "Open a file to start a temp session, or open an existing project.".to_owned()
            } else {
                runtime_status.summary()
            },
        };
        if let Ok(Some(project)) = ProjectHandle::open_latest_temp_session() {
            let root = project.root_dir.display().to_string();
            state.project = Some(project);
            let _ = state.sync_from_project();
            state.reset_transport();
            state.status = format!("Recovered temp session from {root}");
        }
        state
    }
}

impl StudioState {
    pub fn ui(&mut self, root_ui: &mut Ui, render_state: Option<&RenderState>) {
        let ctx = root_ui.ctx().clone();
        self.handle_shortcuts(&ctx);
        self.tick_playback();
        self.ensure_gpu_bridge(render_state);
        self.ensure_depth_prep();
        self.process_depth_prep();
        self.poll_body_model_task();
        if self.preview_dirty {
            let _ = self.refresh_preview(&ctx, render_state).map_err(|error| {
                self.status = format!("Preview error: {error:#}");
            });
        }

        egui::Panel::top("top_bar").show_inside(root_ui, |ui| {
            self.top_bar(ui, render_state);
        });

        egui::Panel::left("asset_browser")
            .resizable(true)
            .default_size(250.0)
            .show_inside(root_ui, |ui| {
                self.asset_browser(ui);
            });

        egui::Panel::right("inspector")
            .resizable(true)
            .default_size(280.0)
            .show_inside(root_ui, |ui| {
                self.inspector(ui);
            });

        egui::Panel::bottom("timeline_panel")
            .resizable(true)
            .default_size(220.0)
            .show_inside(root_ui, |ui| {
                self.timeline_panel(ui);
            });

        egui::CentralPanel::default().show_inside(root_ui, |ui| {
            self.center_panel(ui);
        });
    }

    fn handle_shortcuts(&mut self, ctx: &egui::Context) {
        if ctx.input(|input| input.key_pressed(egui::Key::Space)) {
            self.toggle_playback();
        }
    }

    fn tick_playback(&mut self) {
        if !self.is_playing {
            self.last_playback_tick = None;
            return;
        }
        let now = Instant::now();
        let previous = self.last_playback_tick.replace(now).unwrap_or(now);
        let delta_seconds = now.duration_since(previous).as_secs_f32();
        if delta_seconds <= f32::EPSILON {
            return;
        }

        let Some(sequence) = self.active_sequence() else {
            self.is_playing = false;
            return;
        };
        let current = self
            .transport_playhead_seconds
            .unwrap_or(sequence.timeline.playhead_seconds);
        let duration = sequence
            .duration_seconds
            .max(1.0 / sequence.frame_rate.max(1) as f32);
        let next = (current + delta_seconds).min(duration);
        self.transport_playhead_seconds = Some(next);
        self.preview_dirty = true;
        self.last_preview_edit = Some(now);
        if next >= duration - f32::EPSILON {
            self.is_playing = false;
        }
    }

    fn toggle_playback(&mut self) {
        if self.is_playing {
            self.is_playing = false;
            self.last_playback_tick = None;
            return;
        }

        if self.should_block_for_depth_prep() {
            self.status = "Preparing temporal depth cache for 3D playback...".to_owned();
            return;
        }

        let Some(sequence) = self.active_sequence() else {
            return;
        };
        if self.transport_playhead_seconds.is_none() {
            self.transport_playhead_seconds = Some(sequence.timeline.playhead_seconds);
        }
        self.is_playing = true;
        self.last_playback_tick = Some(Instant::now());
        self.preview_dirty = true;
    }

    pub fn should_request_redraw(&self) -> bool {
        self.is_playing || self.preview_dirty || self.depth_prep_needs_immediate_tick()
    }

    pub fn next_redraw_deadline(&self) -> Option<Instant> {
        if self.is_playing || self.preview_dirty || self.depth_prep_needs_immediate_tick() {
            return Some(Instant::now());
        }
        if self.body_model_task.is_some() {
            return Some(Instant::now() + Duration::from_millis(120));
        }
        if self
            .depth_prep
            .as_ref()
            .is_some_and(|job| !job.is_complete())
        {
            return Some(Instant::now() + Duration::from_millis(24));
        }
        let settle_at = self
            .last_preview_edit
            .map(|instant| instant + Duration::from_millis(200))?;
        (settle_at > Instant::now()).then_some(settle_at)
    }

    pub fn note_present_timing(&mut self, present_ms: f32) {
        if let Some(diagnostics) = self.latest_diagnostics.as_mut() {
            diagnostics.present_ms = Some(present_ms);
        }
    }

    fn should_block_for_depth_prep(&self) -> bool {
        if self.selected_tab != CenterTab::ThreeD
            || self
                .active_render_target()
                .is_none_or(|target| target == RenderTarget::Preview2D)
            || self.active_source_kind() != Some(RenderSourceKind::Temporal)
        {
            return false;
        }

        let Some(job) = self.depth_prep.as_ref() else {
            return false;
        };
        if job.is_complete() {
            return false;
        }
        if self.is_playing {
            return true;
        }

        let Some(current_frame_index) = self.current_temporal_frame_index() else {
            return true;
        };
        !job.is_frame_ready(current_frame_index)
    }

    fn depth_prep_needs_immediate_tick(&self) -> bool {
        if self.is_playing {
            return self
                .depth_prep
                .as_ref()
                .is_some_and(|job| !job.is_complete());
        }

        self.current_temporal_frame_index()
            .is_some_and(|frame_index| {
                self.depth_prep
                    .as_ref()
                    .is_some_and(|job| !job.is_complete() && !job.is_frame_ready(frame_index))
            })
    }

    fn ensure_depth_prep(&mut self) {
        if self.selected_tab != CenterTab::ThreeD {
            return;
        }
        if !self.renderer.is_gpu_active() {
            return;
        }
        if self.active_source_kind() != Some(RenderSourceKind::Temporal) {
            self.depth_prep = None;
            return;
        }
        let Some((prep_key, frame_indices)) = self.current_depth_prep_plan() else {
            return;
        };

        let should_reset = self
            .depth_prep
            .as_ref()
            .map(|job| job.key != prep_key)
            .unwrap_or(true);
        if should_reset {
            self.is_playing = false;
            self.last_playback_tick = None;
            self.depth_prep = Some(DepthPrepJob {
                key: prep_key,
                total_frames: frame_indices.len(),
                frame_queue: frame_indices.into_iter().collect(),
                prepared_frames: HashSet::new(),
                completed_frames: 0,
                cache_hits: 0,
                started_at: Instant::now(),
                last_frame_ms: None,
                depth_backend_label: None,
            });
            self.preview_dirty = true;
        }
    }

    fn process_depth_prep(&mut self) {
        let has_incomplete_job = self
            .depth_prep
            .as_ref()
            .is_some_and(|job| !job.is_complete());
        if !has_incomplete_job {
            return;
        }

        let Some(request) = self.build_depth_prep_request().ok() else {
            return;
        };
        let frames_per_tick = self
            .gpu_profile
            .as_ref()
            .map(|profile| profile.depth_prep_frames_per_tick)
            .unwrap_or(1)
            .max(1);
        let urgent_frame_unprepared =
            self.current_temporal_frame_index()
                .is_some_and(|frame_index| {
                    self.depth_prep
                        .as_ref()
                        .is_some_and(|job| !job.is_frame_ready(frame_index))
                });
        let work_budget = if urgent_frame_unprepared {
            frames_per_tick.saturating_mul(2).max(2)
        } else {
            frames_per_tick
        };
        for _ in 0..work_budget {
            let Some(frame_index) = self
                .depth_prep
                .as_mut()
                .and_then(|job| job.frame_queue.pop_front())
            else {
                break;
            };
            match self.renderer.prepare_depth_frame(&request, frame_index) {
                Ok(result) => {
                    let Some(job) = self.depth_prep.as_mut() else {
                        return;
                    };
                    job.completed_frames += 1;
                    job.prepared_frames.insert(frame_index);
                    if result.cache_hit {
                        job.cache_hits += 1;
                    }
                    job.last_frame_ms = Some(result.frame_ms);
                    job.depth_backend_label =
                        result.depth_backend.map(|backend| format!("{backend:?}"));
                    if let Some(diagnostics) = self.latest_diagnostics.as_mut() {
                        diagnostics.depth_prep_frame_ms = Some(result.frame_ms);
                        diagnostics.depth_prep_total_ms =
                            Some(job.started_at.elapsed().as_secs_f32() * 1000.0);
                    }
                }
                Err(error) => {
                    self.status = format!("Depth prep failed: {error:#}");
                    self.depth_prep = None;
                    return;
                }
            }
        }

        if self
            .depth_prep
            .as_ref()
            .is_some_and(|job| job.is_complete())
        {
            let job = self
                .depth_prep
                .as_ref()
                .expect("job existence already checked");
            self.status = format!(
                "3D depth prep complete: {} frames in {:.0} ms",
                job.total_frames,
                job.started_at.elapsed().as_secs_f32() * 1000.0
            );
            self.preview_dirty = true;
        } else if let Some(job) = self.depth_prep.as_ref() {
            self.status = format!(
                "Preparing 3D depth cache: {}/{} frames",
                job.completed_frames, job.total_frames
            );
        }
    }

    fn poll_body_model_task(&mut self) {
        let Some(mut task) = self.body_model_task.take() else {
            return;
        };

        if let Ok(Some(status)) = read_worker_status(&task.status_path) {
            self.latest_body_status = Some(status.clone());
            if let Some(project) = self.project.as_ref() {
                if let Some(mut job) = self
                    .body_model_jobs
                    .iter()
                    .find(|job| job.id == task.job_id)
                    .cloned()
                {
                    job.backend_name = status.backend.clone();
                    job.progress = status.progress;
                    job.status = if status.error.is_some() {
                        BodyModelJobStatus::Failed
                    } else if status.progress >= 1.0 && status.manifest_path.is_some() {
                        BodyModelJobStatus::Complete
                    } else {
                        BodyModelJobStatus::Running
                    };
                    job.failure_detail = status.error.clone();
                    job.updated_at = timestamp_now().unwrap_or_else(|_| job.updated_at.clone());
                    let _ = project.update_body_model_job(&job);
                }
            }
        }

        match task.child.try_wait() {
            Ok(Some(exit_status)) => {
                if exit_status.success() {
                    if let Err(error) = self.finalize_body_model_success(&task) {
                        let _ = self.finalize_body_model_failure(
                            &task.job_id,
                            format!("Body model finalize failed: {error:#}"),
                        );
                    }
                } else {
                    let detail = self
                        .latest_body_status
                        .as_ref()
                        .and_then(|status| status.error.clone())
                        .unwrap_or_else(|| format!("Worker exited with {exit_status}"));
                    let _ = self.finalize_body_model_failure(&task.job_id, detail);
                }
            }
            Ok(None) => {
                self.body_model_task = Some(task);
            }
            Err(error) => {
                let _ = self.finalize_body_model_failure(
                    &task.job_id,
                    format!("Failed to poll body model worker: {error:#}"),
                );
            }
        }
    }

    fn finalize_body_model_success(&mut self, task: &BodyModelTask) -> Result<()> {
        let manifest = read_manifest(&task.manifest_path)?;
        let now = timestamp_now()?;
        if let Some(project) = self.project.as_ref() {
            if let Some(mut job) = self
                .body_model_jobs
                .iter()
                .find(|job| job.id == task.job_id)
                .cloned()
            {
                job.backend_name = Some(manifest.backend.clone());
                job.status = BodyModelJobStatus::Complete;
                job.output_dir = Some(relative_to(&project.root_dir, &task.output_dir));
                job.manifest_path = Some(relative_to(&project.root_dir, &task.manifest_path));
                job.progress = 1.0;
                job.failure_detail = None;
                job.updated_at = now;
                project.update_body_model_job(&job)?;
            }
            self.persist_body_model_artifacts(
                &task.source_asset_id,
                &task.output_dir,
                &task.manifest_path,
                &manifest,
            )?;
        }
        self.loaded_body_manifest = Some(manifest.clone());
        self.selected_body_job_id = Some(task.job_id.clone());
        self.selected_body_track_id = manifest.selected_track_id;
        self.selected_tab = CenterTab::Model;
        self.sync_from_project()?;
        self.status = format!(
            "Generated body model data for {} track(s)",
            manifest.tracks.len()
        );
        Ok(())
    }

    fn finalize_body_model_failure(&mut self, job_id: &str, detail: String) -> Result<()> {
        if let Some(project) = self.project.as_ref() {
            if let Some(mut job) = self
                .body_model_jobs
                .iter()
                .find(|job| job.id == job_id)
                .cloned()
            {
                job.status = BodyModelJobStatus::Failed;
                job.failure_detail = Some(detail.clone());
                job.updated_at = timestamp_now()?;
                project.update_body_model_job(&job)?;
            }
        }
        self.sync_from_project()?;
        self.status = detail;
        Ok(())
    }

    fn persist_body_model_artifacts(
        &self,
        source_asset_id: &str,
        output_dir: &Path,
        manifest_path: &Path,
        manifest: &BodyModelManifest,
    ) -> Result<()> {
        let Some(project) = self.project.as_ref() else {
            return Ok(());
        };
        let base_records = [
            (
                "body_model_manifest",
                relative_to(&project.root_dir, manifest_path),
                format!("manifest:{}", source_asset_id),
            ),
            (
                "body_model_render_video",
                manifest
                    .render_video
                    .clone()
                    .map(|path| relative_to(&project.root_dir, &output_dir.join(path)))
                    .unwrap_or_default(),
                format!("render:{}", source_asset_id),
            ),
            (
                "body_model_tracklet",
                manifest
                    .raw_tracklet_pkl
                    .clone()
                    .map(|path| relative_to(&project.root_dir, &output_dir.join(path)))
                    .unwrap_or_default(),
                format!("tracklet:{}", source_asset_id),
            ),
        ];
        for (kind, storage_name, cache_key) in base_records {
            if storage_name.is_empty() {
                continue;
            }
            project.upsert_derived_artifact(&DerivedArtifactRecord {
                id: stable_body_artifact_id(source_asset_id, kind, None),
                source_asset_id: source_asset_id.to_owned(),
                artifact_kind: kind.to_owned(),
                storage_name,
                cache_key,
                frame_identity: None,
                created_at: timestamp_now()?,
            })?;
        }

        for track in &manifest.tracks {
            for (kind, relative_path) in [
                ("body_model_joints", track.joints_json.as_ref()),
                ("body_model_smpl_sequence", track.smpl_npz.as_ref()),
                ("body_model_preview_mesh", track.preview_mesh_obj.as_ref()),
            ] {
                let Some(relative_path) = relative_path else {
                    continue;
                };
                project.upsert_derived_artifact(&DerivedArtifactRecord {
                    id: stable_body_artifact_id(source_asset_id, kind, Some(track.track_id)),
                    source_asset_id: source_asset_id.to_owned(),
                    artifact_kind: kind.to_owned(),
                    storage_name: relative_to(&project.root_dir, &output_dir.join(relative_path)),
                    cache_key: format!("{kind}:{}:{}", source_asset_id, track.track_id),
                    frame_identity: Some(format!("track:{}", track.track_id)),
                    created_at: timestamp_now()?,
                })?;
            }
        }
        Ok(())
    }

    fn top_bar(&mut self, ui: &mut Ui, render_state: Option<&RenderState>) {
        ui.horizontal_wrapped(|ui| {
            if ui
                .button("Open File")
                .on_hover_text("Start with a single image or video. The app creates a temp session for you automatically.")
                .clicked()
            {
                if let Err(error) = self.open_file() {
                    self.status = format!("Open file failed: {error:#}");
                } else {
                    self.clear_preview_surface(render_state);
                    self.preview_dirty = true;
                }
            }

            if ui
                .button("Open Project")
                .on_hover_text("Open an existing saved project folder with its cached media and exports.")
                .clicked()
            {
                if let Err(error) = self.open_project() {
                    self.status = format!("Open failed: {error:#}");
                } else {
                    self.clear_preview_surface(render_state);
                    self.preview_dirty = true;
                }
            }

            if ui
                .add_enabled(self.project.is_some(), egui::Button::new("Save Project As"))
                .on_hover_text("Keep the current temp session by saving it as a normal project folder.")
                .clicked()
            {
                if let Err(error) = self.save_project_as() {
                    self.status = format!("Save Project As failed: {error:#}");
                } else {
                    self.clear_preview_surface(render_state);
                    self.preview_dirty = true;
                }
            }

            if ui
                .add_enabled(
                    self.project.is_some(),
                    egui::Button::new("Reimport Last Export"),
                )
                .on_hover_text("Pull the latest finished export back in as a fresh source pass without overwriting the current setup.")
                .clicked()
            {
                if let Err(error) = self.reimport_last_export() {
                    self.status = format!("Reimport failed: {error:#}");
                } else {
                    self.preview_dirty = true;
                }
            }

            if ui
                .add_enabled(self.project.is_some(), egui::Button::new("Add Media"))
                .on_hover_text("Import another source file into the current session.")
                .clicked()
            {
                if let Err(error) = self.import_media() {
                    self.status = format!("Import failed: {error:#}");
                } else {
                    self.preview_dirty = true;
                }
            }

            if ui
                .add_enabled(
                    self.active_video_asset().is_some() && self.body_model_task.is_none(),
                    egui::Button::new("Generate Body Model"),
                )
                .on_hover_text("Run the body-model pipeline on the active video and send the results to the Model tab.")
                .clicked()
            {
                if let Err(error) = self.generate_body_model() {
                    self.status = format!("Body model generation failed: {error:#}");
                }
            }

            ui.separator();
            if ui
                .button(if self.is_playing { "Pause" } else { "Play" })
                .on_hover_text("Play or pause the active sequence. Spacebar toggles this too.")
                .clicked()
            {
                self.toggle_playback();
            }
            if let Some(sequence) = self.active_sequence() {
                let fps = sequence.frame_rate.max(1) as f32;
                let playhead = self
                    .transport_playhead_seconds
                    .unwrap_or(sequence.timeline.playhead_seconds);
                ui.label(format!(
                    "{playhead:.2}s • frame {}",
                    frame_index_at_time(playhead, Some(fps))
                ));
            }

            ComboBox::from_label("Export")
                .selected_text(export_target_label(self.export_target))
                .show_ui(ui, |ui| {
                    ui.selectable_value(&mut self.export_target, ExportTarget::Png, "PNG");
                    ui.selectable_value(
                        &mut self.export_target,
                        ExportTarget::AsciiText,
                        "ASCII Text",
                    );
                    ui.selectable_value(
                        &mut self.export_target,
                        ExportTarget::AsciiHtml,
                        "ASCII HTML",
                    );
                    ui.selectable_value(&mut self.export_target, ExportTarget::Mp4, "MP4");
                });

            if ui
                .button("Export")
                .on_hover_text("Export the current result using the selected target format.")
                .clicked()
            {
                if let Err(error) = self.export_current() {
                    self.status = format!("Export failed: {error:#}");
                }
            }

            ui.separator();
            ui.label(format!("Renderer: {}", self.renderer.backend_name()));
            if let Some(project) = &self.project {
                ui.small(if project.is_temporary() {
                    "Temp Session"
                } else {
                    "Saved Project"
                });
            }
        });

        ui.add_space(4.0);
        ui.colored_label(Color32::from_rgb(190, 210, 255), &self.status);
        if !self.runtime_status.is_complete() {
            ui.small(self.runtime_status.summary());
        }
    }

    fn asset_browser(&mut self, ui: &mut Ui) {
        ui.heading("Assets");
        ui.label(format!("{} imported", self.assets.len()));
        ui.small("Source files available to the graph, timeline, and model generator.");
        ui.separator();

        egui::ScrollArea::vertical().show(ui, |ui| {
            for asset in &self.assets {
                let kind = match asset.kind {
                    AssetKind::Image => "Image",
                    AssetKind::Video => "Video",
                    AssetKind::Audio => "Audio",
                    AssetKind::Unknown => "Unknown",
                };
                ui.group(|ui| {
                    ui.label(&asset.source_file_name);
                    ui.small(format!(
                        "{kind} • {}",
                        asset.content_hash.chars().take(10).collect::<String>()
                    ));
                    if let Some(width) = asset.metadata.width {
                        ui.small(format!(
                            "{}x{}",
                            width,
                            asset.metadata.height.unwrap_or_default()
                        ));
                    }
                    if let Some(duration) = asset.metadata.duration_seconds {
                        ui.small(format!("{duration:.2}s"));
                    }
                });
                ui.add_space(6.0);
            }
        });
    }

    fn inspector(&mut self, ui: &mut Ui) {
        ui.heading("Inspector");
        ui.separator();

        let Some(project) = self.project.as_mut() else {
            ui.label("No project loaded.");
            return;
        };

        ui.label(format!("Project: {}", project.document.name));
        ui.small(format!(
            "Schema v{} • {} assets",
            project.document.schema_version,
            self.assets.len()
        ));
        ui.small("Open File to start quickly, tweak nodes in Graph, then save later if the session is worth keeping.");

        ui.add_space(8.0);

        ComboBox::from_label("Composition")
            .selected_text(
                self.compositions
                    .iter()
                    .find(|composition| {
                        composition.id == project.document.settings.active_composition_id
                    })
                    .map(|composition| composition.name.clone())
                    .unwrap_or_else(|| "Select".to_owned()),
            )
            .show_ui(ui, |ui| {
                for composition in &self.compositions {
                    if ui
                        .selectable_label(
                            composition.id == project.document.settings.active_composition_id,
                            &composition.name,
                        )
                        .clicked()
                    {
                        project.document.settings.active_composition_id = composition.id.clone();
                        let _ = project.save().map_err(|error| {
                            self.status =
                                format!("Failed to save composition selection: {error:#}");
                        });
                        self.preview_dirty = true;
                    }
                }
            });

        ComboBox::from_label("Sequence")
            .selected_text(
                self.sequences
                    .iter()
                    .find(|sequence| sequence.id == project.document.settings.active_sequence_id)
                    .map(|sequence| sequence.name.clone())
                    .unwrap_or_else(|| "Select".to_owned()),
            )
            .show_ui(ui, |ui| {
                for sequence in &self.sequences {
                    if ui
                        .selectable_label(
                            sequence.id == project.document.settings.active_sequence_id,
                            &sequence.name,
                        )
                        .clicked()
                    {
                        project.document.settings.active_sequence_id = sequence.id.clone();
                        let _ = project.save().map_err(|error| {
                            self.status = format!("Failed to save sequence selection: {error:#}");
                        });
                    }
                }
            });

        ComboBox::from_label("Render Target")
            .selected_text(render_target_label(
                project.document.settings.active_render_target,
            ))
            .show_ui(ui, |ui| {
                for target in [
                    RenderTarget::Preview2D,
                    RenderTarget::Preview3DExtrude,
                    RenderTarget::Preview3DParallax,
                ] {
                    if ui
                        .selectable_label(
                            project.document.settings.active_render_target == target,
                            render_target_label(target),
                        )
                        .clicked()
                    {
                        project.document.settings.active_render_target = target;
                        let _ = project.save().map_err(|error| {
                            self.status = format!("Failed to save render target: {error:#}");
                        });
                        self.preview_dirty = true;
                    }
                }
            });

        ui.separator();
        let mut camera_changed = false;
        CollapsingHeader::new("3D Camera (Advanced)")
            .default_open(false)
            .show(ui, |ui| {
                ui.small("Usually you can orbit directly in the 3D tab. These are the manual camera overrides.");
                camera_changed |= ui
                    .add(
                        egui::Slider::new(
                            &mut project.document.settings.camera_3d.yaw,
                            -180.0..=180.0,
                        )
                        .text("Yaw"),
                    )
                    .on_hover_text("Rotate left or right around the subject.")
                    .changed();
                camera_changed |= ui
                    .add(
                        egui::Slider::new(
                            &mut project.document.settings.camera_3d.pitch,
                            -89.0..=89.0,
                        )
                        .text("Pitch"),
                    )
                    .on_hover_text("Tilt the camera up or down.")
                    .changed();
                camera_changed |= ui
                    .add(
                        egui::Slider::new(
                            &mut project.document.settings.camera_3d.distance,
                            0.5..=6.0,
                        )
                        .text("Distance"),
                    )
                    .on_hover_text("Move the camera closer or farther.")
                    .changed();
                camera_changed |= ui
                    .add(
                        egui::Slider::new(
                            &mut project.document.settings.camera_3d.pan_x,
                            -2.0..=2.0,
                        )
                        .text("Pan X"),
                    )
                    .on_hover_text("Shift the camera target left or right.")
                    .changed();
                camera_changed |= ui
                    .add(
                        egui::Slider::new(
                            &mut project.document.settings.camera_3d.pan_y,
                            -2.0..=2.0,
                        )
                        .text("Pan Y"),
                    )
                    .on_hover_text("Shift the camera target up or down.")
                    .changed();
                camera_changed |= ui
                    .add(
                        egui::Slider::new(
                            &mut project.document.settings.camera_3d.fov_degrees,
                            20.0..=90.0,
                        )
                        .text("FOV"),
                    )
                    .on_hover_text("Wider values feel more dramatic; lower values feel more telephoto.")
                    .changed();
                if ui
                    .button("Reset Camera")
                    .on_hover_text("Restore the default 3D camera.")
                    .clicked()
                {
                    project.document.settings.camera_3d = Camera3DState::default();
                    camera_changed = true;
                }
            });
        if camera_changed {
            let _ = project.save().map_err(|error| {
                self.status = format!("Failed to save camera state: {error:#}");
            });
            self.preview_dirty = true;
            self.last_preview_edit = Some(Instant::now());
        }

        ui.separator();
        CollapsingHeader::new("Runtime Diagnostics (Advanced)")
            .default_open(false)
            .show(ui, |ui| {
                ui.small(self.runtime_status.summary());
                ui.small(self.runtime_status.body_model_summary());
                if let Some(profile) = &self.gpu_profile {
                    ui.small(format!("GPU Profile: {}", profile.name));
                    ui.small(format!(
                        "Playback 2D: {}x{} | Playback 3D: {}x{}",
                        profile.playback_2d_max.0,
                        profile.playback_2d_max.1,
                        profile.playback_3d_max.0,
                        profile.playback_3d_max.1
                    ));
                }
                if let Some(job) = &self.depth_prep {
                    ui.small(format!(
                        "Depth Prep: {}/{} ({:.0}%)",
                        job.completed_frames,
                        job.total_frames,
                        job.progress_ratio() * 100.0
                    ));
                }
                if let Some(diagnostics) = &self.latest_diagnostics {
                    ui.small(format!("Backend: {}", diagnostics.backend_name));
                    ui.small(format!("Mode: {:?}", diagnostics.interaction_mode));
                    if diagnostics.cpu_diagnostic_mode {
                        ui.colored_label(
                            Color32::from_rgb(255, 180, 120),
                            "CPU diagnostic path active",
                        );
                    }
                    if let Some(preview_source) = &diagnostics.preview_source {
                        ui.small(format!("Preview Source: {preview_source}"));
                    }
                    if let Some(decode_ms) = diagnostics.decode_ms {
                        ui.small(format!("Decode: {decode_ms:.1} ms"));
                    }
                    if let Some(render_ms) = diagnostics.render_ms {
                        ui.small(format!("Render: {render_ms:.1} ms"));
                    }
                    if let Some(present_ms) = diagnostics.present_ms {
                        ui.small(format!("Present: {present_ms:.1} ms"));
                    }
                    if let Some(hit_rate) = diagnostics.frame_cache_hit_rate {
                        ui.small(format!("Frame Cache Hit Rate: {:.0}%", hit_rate * 100.0));
                    }
                    if let Some(hit) = diagnostics.frame_cache_hit {
                        ui.small(format!("Frame Cache: {}", if hit { "hit" } else { "miss" }));
                    }
                    if let Some(depth_backend) = diagnostics.depth_backend {
                        ui.small(format!("Depth: {:?}", depth_backend));
                    }
                    if let Some(depth_runtime) = &diagnostics.depth_runtime {
                        ui.small(format!("Depth Runtime: {depth_runtime}"));
                    }
                    if let Some(depth_model_path) = &diagnostics.depth_model_path {
                        ui.small(format!("Depth Model: {depth_model_path}"));
                    }
                    if let Some(frame_identity) = &diagnostics.frame_identity {
                        ui.small(format!("Frame: {frame_identity}"));
                    }
                    if let Some(depth_frame_identity) = &diagnostics.depth_frame_identity {
                        ui.small(format!("Depth Sample: {depth_frame_identity}"));
                    }
                    if let Some(cache_key) = &diagnostics.depth_cache_key {
                        ui.small(format!(
                            "Depth cache: {}{}",
                            if diagnostics.depth_cache_hit {
                                "hit "
                            } else {
                                "miss "
                            },
                            &cache_key[..cache_key.len().min(12)]
                        ));
                    }
                } else {
                    ui.small("No render diagnostics yet.");
                }
            });

        ui.separator();
        ui.heading("Selection");
        if self.selected_node_ids.is_empty() {
            ui.small("No node selected. Open the Graph tab and click a node to edit it here.");
        } else if let Some(mut composition) = self.active_composition() {
            if let Some(node) = composition
                .graph
                .nodes
                .iter_mut()
                .find(|node| self.selected_node_ids.contains(&node.id))
            {
                ui.label(format!("{:?}", node.kind));
                ui.small(&node.id);
                ui.small(node_kind_help(node.kind));
                if self.node_inspector(ui, node) {
                    if let Err(error) = self.save_composition(composition) {
                        self.status = format!("Failed to save node edits: {error:#}");
                    }
                }
            }
        }

        ui.separator();
        ui.heading("Body Model");
        if let Some(asset) = self.active_video_asset() {
            ui.small(format!("Source Video: {}", asset.source_file_name));
        } else {
            ui.small("Source Video: open a video to generate a body model");
        }
        ui.small(self.body_model_runtime.summary());
        if let Some(status) = &self.latest_body_status {
            ui.small(format!("Phase: {}", status.phase));
            ui.small(format!("Progress: {:.0}%", status.progress * 100.0));
            ui.small(&status.message);
            if let Some(error) = &status.error {
                ui.colored_label(Color32::from_rgb(255, 160, 140), error);
            }
        }
        let mut selected_job = None;
        for job in self.body_model_jobs.iter().take(3) {
            let selected = self
                .selected_body_job_id
                .as_ref()
                .is_some_and(|selected| selected == &job.id);
            if ui
                .selectable_label(
                    selected,
                    format!(
                        "{} | {:?} | {:.0}%",
                        job.id,
                        job.status,
                        job.progress * 100.0
                    ),
                )
                .clicked()
            {
                selected_job = Some(job.id.clone());
            }
        }
        if let Some(job_id) = selected_job {
            self.selected_body_job_id = Some(job_id);
            let _ = self.load_selected_body_manifest();
        }

        ui.separator();
        ui.heading("Exports");
        egui::ScrollArea::vertical()
            .max_height(200.0)
            .show(ui, |ui| {
                for job in &self.export_jobs {
                    ui.group(|ui| {
                        ui.label(format!(
                            "{} • {}",
                            export_target_label(job.target),
                            job.source_ref
                        ));
                        ui.small(format!("{:?} • {:.0}%", job.status, job.progress * 100.0));
                        if let Some(path) = &job.output_path {
                            ui.small(path);
                        }
                        if let Some(failure) = &job.failure_detail {
                            ui.colored_label(Color32::LIGHT_RED, failure);
                        }
                    });
                    ui.add_space(4.0);
                }
            });
    }

    fn node_inspector(&mut self, ui: &mut Ui, node: &mut NodeSpec) -> bool {
        let mut changed = false;
        ui.checkbox(&mut node.enabled, "Enabled")
            .on_hover_text("Toggle this node without deleting it from the graph.")
            .changed()
            .then(|| changed = true);
        ui.horizontal(|ui| {
            ui.label("X")
                .on_hover_text("Horizontal position in the graph editor.");
            changed |= ui
                .add(egui::DragValue::new(&mut node.position[0]).speed(1.0))
                .on_hover_text("Horizontal position in the graph editor.")
                .changed();
            ui.label("Y")
                .on_hover_text("Vertical position in the graph editor.");
            changed |= ui
                .add(egui::DragValue::new(&mut node.position[1]).speed(1.0))
                .on_hover_text("Vertical position in the graph editor.")
                .changed();
        });

        match &mut node.params {
            NodeParams::AssetInput(params) => {
                ui.small("This node is the source media feeding the graph.");
                ui.label(format!(
                    "Asset: {}",
                    params.asset_id.clone().unwrap_or_else(|| "None".to_owned())
                ));
            }
            NodeParams::PixelSort(params) => {
                ui.small("Threshold, angle, and sort metric are the main controls. Open Advanced for the rest.");
                changed |= ui
                    .add(egui::Slider::new(&mut params.threshold, 0.0..=1.0).text("Threshold"))
                    .on_hover_text("How aggressively pixels get picked up by the sort.")
                    .changed();
                changed |= ui
                    .add(
                        egui::Slider::new(&mut params.direction.angle_degrees, 0.0..=359.0)
                            .text("Angle"),
                    )
                    .on_hover_text("Sorting direction in degrees.")
                    .changed();
                ComboBox::from_label("Sort Metric")
                    .selected_text(format!("{:?}", params.sort_metric))
                    .show_ui(ui, |ui| {
                        changed |= ui
                            .selectable_value(
                                &mut params.sort_metric,
                                PixelSortSortMetric::Luma,
                                "Luma",
                            )
                            .changed();
                        changed |= ui
                            .selectable_value(
                                &mut params.sort_metric,
                                PixelSortSortMetric::Hue,
                                "Hue",
                            )
                            .changed();
                    });
                CollapsingHeader::new("Advanced Pixel Sort")
                    .default_open(false)
                    .show(ui, |ui| {
                        changed |= ui
                            .add(egui::Slider::new(&mut params.max_span, 2..=256).text("Max Span"))
                            .on_hover_text("Upper bound for how long each sorted run can grow.")
                            .changed();
                        changed |= ui
                            .add(
                                egui::Slider::new(&mut params.edge_weight, 0.0..=1.0)
                                    .text("Edge Weight"),
                            )
                            .on_hover_text("Bias the effect toward visible edges and contours.")
                            .changed();
                        changed |= ui
                            .add(
                                egui::Slider::new(&mut params.randomness, 0.0..=1.0)
                                    .text("Randomness"),
                            )
                            .on_hover_text(
                                "Adds controlled variation instead of perfectly uniform sorting.",
                            )
                            .changed();
                        ComboBox::from_label("Gate Metric")
                            .selected_text(format!("{:?}", params.gate_metric))
                            .show_ui(ui, |ui| {
                                changed |= ui
                                    .selectable_value(
                                        &mut params.gate_metric,
                                        PixelSortGateMetric::Brightness,
                                        "Brightness",
                                    )
                                    .changed();
                                changed |= ui
                                    .selectable_value(
                                        &mut params.gate_metric,
                                        PixelSortGateMetric::Saturation,
                                        "Saturation",
                                    )
                                    .changed();
                                changed |= ui
                                    .selectable_value(
                                        &mut params.gate_metric,
                                        PixelSortGateMetric::Edges,
                                        "Edges",
                                    )
                                    .changed();
                            });
                        ComboBox::from_label("Segmentation")
                            .selected_text(format!("{:?}", params.segmentation))
                            .show_ui(ui, |ui| {
                                changed |= ui
                                    .selectable_value(
                                        &mut params.segmentation,
                                        PixelSortSegmentation::Threshold,
                                        "Threshold",
                                    )
                                    .changed();
                                changed |= ui
                                    .selectable_value(
                                        &mut params.segmentation,
                                        PixelSortSegmentation::EdgeAware,
                                        "Edge Aware",
                                    )
                                    .changed();
                            });
                    });
            }
            NodeParams::Ascii(params) => {
                ui.small("Glyph size, charset, and color mode cover the basics.");
                changed |= ui
                    .add(egui::Slider::new(&mut params.glyph_width, 4..=24).text("Glyph Width"))
                    .on_hover_text("Horizontal character cell size.")
                    .changed();
                changed |= ui
                    .add(egui::Slider::new(&mut params.glyph_height, 4..=24).text("Glyph Height"))
                    .on_hover_text("Vertical character cell size.")
                    .changed();
                changed |= ui
                    .checkbox(&mut params.invert, "Invert")
                    .on_hover_text("Flip light and dark glyph mapping.")
                    .changed();
                changed |= ui
                    .add(egui::Slider::new(&mut params.contrast, 0.2..=2.5).text("Contrast"))
                    .on_hover_text("Boost or soften the character contrast.")
                    .changed();
                ComboBox::from_label("Charset")
                    .selected_text(format!("{:?}", params.charset))
                    .show_ui(ui, |ui| {
                        changed |= ui
                            .selectable_value(&mut params.charset, AsciiCharset::Classic, "Classic")
                            .changed();
                        changed |= ui
                            .selectable_value(&mut params.charset, AsciiCharset::Blocks, "Blocks")
                            .changed();
                        changed |= ui
                            .selectable_value(&mut params.charset, AsciiCharset::Dense, "Dense")
                            .changed();
                    });
                ComboBox::from_label("Color")
                    .selected_text(format!("{:?}", params.color_mode))
                    .show_ui(ui, |ui| {
                        changed |= ui
                            .selectable_value(
                                &mut params.color_mode,
                                AsciiColorMode::SourceColor,
                                "Source",
                            )
                            .changed();
                        changed |= ui
                            .selectable_value(
                                &mut params.color_mode,
                                AsciiColorMode::Monochrome,
                                "Mono",
                            )
                            .changed();
                    });
                CollapsingHeader::new("Advanced ASCII")
                    .default_open(false)
                    .show(ui, |ui| {
                        changed |= ui
                            .add(
                                egui::Slider::new(&mut params.brightness_bias, -1.0..=1.0)
                                    .text("Bias"),
                            )
                            .on_hover_text(
                                "Push the mapping brighter or darker before glyph selection.",
                            )
                            .changed();
                        changed |= ui
                            .add(
                                egui::Slider::new(&mut params.edge_emphasis, 0.0..=1.0)
                                    .text("Edge"),
                            )
                            .on_hover_text("Favor stronger edge definition in the glyph choice.")
                            .changed();
                        ComboBox::from_label("Palette")
                            .selected_text(format!("{:?}", params.palette_mode))
                            .show_ui(ui, |ui| {
                                changed |= ui
                                    .selectable_value(
                                        &mut params.palette_mode,
                                        AsciiPaletteMode::FullColor,
                                        "Full",
                                    )
                                    .changed();
                                changed |= ui
                                    .selectable_value(
                                        &mut params.palette_mode,
                                        AsciiPaletteMode::Quantized16,
                                        "Quantized16",
                                    )
                                    .changed();
                                changed |= ui
                                    .selectable_value(
                                        &mut params.palette_mode,
                                        AsciiPaletteMode::Monochrome,
                                        "Monochrome",
                                    )
                                    .changed();
                            });
                        ComboBox::from_label("Background")
                            .selected_text(format!("{:?}", params.background_mode))
                            .show_ui(ui, |ui| {
                                changed |= ui
                                    .selectable_value(
                                        &mut params.background_mode,
                                        AsciiBackgroundMode::Dark,
                                        "Dark",
                                    )
                                    .changed();
                                changed |= ui
                                    .selectable_value(
                                        &mut params.background_mode,
                                        AsciiBackgroundMode::Transparent,
                                        "Transparent",
                                    )
                                    .changed();
                                changed |= ui
                                    .selectable_value(
                                        &mut params.background_mode,
                                        AsciiBackgroundMode::SourceAverage,
                                        "Source Avg",
                                    )
                                    .changed();
                            });
                    });
            }
            NodeParams::ChromaticShift(params) => {
                changed |= ui
                    .add(egui::Slider::new(&mut params.amount, 0.0..=24.0).text("Amount"))
                    .on_hover_text("Pushes the color channels apart for a split-RGB look.")
                    .changed();
            }
            NodeParams::Streak(params) => {
                changed |= ui
                    .add(egui::Slider::new(&mut params.length, 1..=96).text("Length"))
                    .on_hover_text("How long the streak trails are.")
                    .changed();
                changed |= ui
                    .add(egui::Slider::new(&mut params.attenuation, 0.1..=1.0).text("Attenuation"))
                    .on_hover_text("How quickly the streak fades out.")
                    .changed();
            }
            NodeParams::Glitch(params) => {
                changed |= ui
                    .add(egui::Slider::new(&mut params.intensity, 0.0..=1.0).text("Intensity"))
                    .on_hover_text("Overall strength of the glitch distortion.")
                    .changed();
                changed |= ui
                    .add(egui::Slider::new(&mut params.scanline_jitter, 0.0..=1.0).text("Scanline"))
                    .on_hover_text("Amount of scanline wobble and jitter.")
                    .changed();
            }
            NodeParams::Output => {
                ui.small("Whatever feeds this node becomes the final preview and export.");
            }
        }

        if changed {
            self.preview_dirty = true;
            self.last_preview_edit = Some(Instant::now());
        }
        changed
    }

    fn center_panel(&mut self, ui: &mut Ui) {
        ui.horizontal(|ui| {
            ui.selectable_value(&mut self.selected_tab, CenterTab::Viewport, "Viewport")
                .on_hover_text("Main image or video preview using the shared render pipeline.");
            ui.selectable_value(&mut self.selected_tab, CenterTab::Graph, "Graph")
                .on_hover_text("Build and tweak the effect stack as connected nodes.");
            ui.selectable_value(&mut self.selected_tab, CenterTab::ThreeD, "3D")
                .on_hover_text("Depth-based 3D preview and camera controls.");
            ui.selectable_value(&mut self.selected_tab, CenterTab::Model, "Model")
                .on_hover_text("Body-model generation jobs and recovered mesh artifacts.");
        });
        ui.separator();

        match self.selected_tab {
            CenterTab::Viewport => self.viewport_panel(ui),
            CenterTab::Graph => self.graph_panel(ui),
            CenterTab::ThreeD => self.three_d_panel(ui),
            CenterTab::Model => self.model_panel(ui),
        }
    }

    fn viewport_panel(&mut self, ui: &mut Ui) {
        ui.heading("Viewport");
        ui.small("Main preview. This follows the render/export pipeline and preserves the source aspect ratio.");
        ui.add_space(6.0);

        match &self.preview_surface {
            Some(PreviewSurface::Cpu(texture)) => {
                self.paint_preview_image(ui, texture.id(), texture.size_vec2());
            }
            Some(PreviewSurface::Gpu { id, size }) => {
                self.paint_preview_image(ui, *id, *size);
            }
            None => {
                ui.centered_and_justified(|ui| {
                    ui.label("Open a file to start a temp session and see a preview.");
                });
            }
        }
    }

    fn three_d_panel(&mut self, ui: &mut Ui) {
        ui.heading("3D Preview");
        ui.small("Orbit with drag, pan with middle-drag, dolly with scroll.");

        let Some(project) = self.project.as_ref() else {
            ui.label("Open a file or project to use the 3D viewport.");
            return;
        };
        let Some(mut composition) = self.active_composition() else {
            ui.label("No active composition.");
            return;
        };
        let mut camera = project.document.settings.camera_3d;
        let mut render_target = project.document.settings.active_render_target;

        ui.horizontal(|ui| {
            if ui
                .button("Extrude")
                .on_hover_text(
                    "Push the image forward and backward using depth, like a displaced surface.",
                )
                .clicked()
            {
                composition.three_d.mode = ThreeDPreviewMode::Extrude;
                render_target = RenderTarget::Preview3DExtrude;
            }
            if ui
                .button("Parallax")
                .on_hover_text(
                    "Split the scene into depth layers for a lighter, more card-like 3D look.",
                )
                .clicked()
            {
                composition.three_d.mode = ThreeDPreviewMode::Parallax;
                render_target = RenderTarget::Preview3DParallax;
            }
            if ui
                .button("Reset Camera")
                .on_hover_text("Restore the default orbit camera.")
                .clicked()
            {
                camera = Camera3DState::default();
            }
        });

        let mut changed = false;
        ui.small("Depth Strength is the main control. Open Advanced 3D for the rest.");
        changed |= ui
            .add(
                egui::Slider::new(&mut composition.three_d.depth_strength, 0.0..=2.0)
                    .text("Depth Strength"),
            )
            .on_hover_text("Overall strength of the depth effect in 3D.")
            .changed();
        CollapsingHeader::new("Advanced 3D")
            .default_open(false)
            .show(ui, |ui| {
                changed |= ui
                    .add(
                        egui::Slider::new(&mut composition.three_d.depth_smoothing, 0.0..=1.0)
                            .text("Depth Smoothing"),
                    )
                    .on_hover_text("Smooth noisy depth transitions.")
                    .changed();
                changed |= ui
                    .add(
                        egui::Slider::new(&mut composition.three_d.temporal_smoothing, 0.0..=1.0)
                            .text("Temporal Smooth"),
                    )
                    .on_hover_text("Reduce frame-to-frame flicker in temporal depth.")
                    .changed();
                changed |= ui
                    .add(
                        egui::Slider::new(&mut composition.three_d.extrude_scale, 1.0..=96.0)
                            .text("Extrude Scale"),
                    )
                    .on_hover_text("How much the extrude mode amplifies the depth field.")
                    .changed();
                changed |= ui
                    .add(
                        egui::Slider::new(&mut composition.three_d.parallax_layers, 1..=16)
                            .text("Parallax Layers"),
                    )
                    .on_hover_text("How many depth slices to use in parallax mode.")
                    .changed();
                ComboBox::from_label("Video Sampling")
                    .selected_text(format!("{:?}", composition.three_d.video_sampling))
                    .show_ui(ui, |ui| {
                        changed |= ui
                            .selectable_value(
                                &mut composition.three_d.video_sampling,
                                VideoDepthSampling::EveryFrame,
                                "Every Frame",
                            )
                            .changed();
                        changed |= ui
                            .selectable_value(
                                &mut composition.three_d.video_sampling,
                                VideoDepthSampling::Every2Frames,
                                "Every 2",
                            )
                            .changed();
                        changed |= ui
                            .selectable_value(
                                &mut composition.three_d.video_sampling,
                                VideoDepthSampling::Every4Frames,
                                "Every 4",
                            )
                            .changed();
                    });
            });

        if let Some(profile) = &self.gpu_profile {
            ui.small(format!("GPU Profile: {}", profile.name));
            ui.small(format!(
                "Playback 2D: {}x{} | Playback 3D: {}x{}",
                profile.playback_2d_max.0,
                profile.playback_2d_max.1,
                profile.playback_3d_max.0,
                profile.playback_3d_max.1
            ));
            ui.small(format!(
                "Interactive 2D: {}x{} • Interactive 3D: {}x{}",
                profile.interactive_2d_max.0,
                profile.interactive_2d_max.1,
                profile.interactive_3d_max.0,
                profile.interactive_3d_max.1
            ));
            ui.small(format!(
                "Runtime depth sampling: {:?}",
                self.effective_video_sampling(composition.three_d.video_sampling)
            ));
        }
        if let Some(job) = &self.depth_prep {
            ui.add(egui::ProgressBar::new(job.progress_ratio()).text(format!(
                "Depth Prep {}/{}",
                job.completed_frames, job.total_frames
            )));
            if let Some(last_ms) = job.last_frame_ms {
                ui.small(format!("Last prep frame: {last_ms:.1} ms"));
            }
            if let Some(depth_backend) = &job.depth_backend_label {
                ui.small(format!("Prep backend: {depth_backend}"));
            }
        }

        let available = ui.available_size();
        let (rect, response) = ui.allocate_exact_size(available, Sense::drag());
        let painter = ui.painter_at(rect);
        painter.rect_filled(rect, 10.0, Color32::from_rgb(18, 20, 26));
        painter.rect_stroke(
            rect,
            10.0,
            Stroke::new(1.0, Color32::from_rgb(50, 58, 72)),
            egui::StrokeKind::Outside,
        );

        if response.dragged_by(egui::PointerButton::Primary) {
            let delta = response.drag_delta();
            camera.yaw += delta.x * 0.3;
            camera.pitch = (camera.pitch - delta.y * 0.2).clamp(-89.0, 89.0);
            changed = true;
        }
        if response.dragged_by(egui::PointerButton::Middle) {
            let delta = response.drag_delta();
            camera.pan_x += delta.x / rect.width().max(1.0);
            camera.pan_y += delta.y / rect.height().max(1.0);
            changed = true;
        }
        if response.hovered() {
            let scroll = ui.input(|input| input.smooth_scroll_delta.y);
            if scroll.abs() > f32::EPSILON {
                camera.distance = (camera.distance - scroll * 0.002).clamp(0.5, 6.0);
                changed = true;
            }
        }

        if changed
            || camera != project.document.settings.camera_3d
            || render_target != project.document.settings.active_render_target
        {
            if let Some(project) = self.project.as_mut() {
                project.document.settings.camera_3d = camera;
                project.document.settings.active_render_target = render_target;
                let _ = project.save().map_err(|error| {
                    self.status = format!("Failed to save 3D viewport state: {error:#}");
                });
            }
            if let Err(error) = self.save_composition(composition.clone()) {
                self.status = format!("Failed to save 3D settings: {error:#}");
            }
            self.preview_dirty = true;
            self.last_preview_edit = Some(Instant::now());
        }

        self.viewport_panel(ui);
    }

    fn model_panel(&mut self, ui: &mut Ui) {
        ui.heading("Body Model Lab");
        ui.small("Generate tracked human body motion and inspect exported rig artifacts.");

        if self.loaded_body_manifest.is_none() {
            let _ = self.load_selected_body_manifest();
        }
        let Some(manifest) = self.loaded_body_manifest.clone() else {
            ui.add_space(8.0);
            ui.label("No generated body model loaded yet.");
            if self.body_model_task.is_none() && self.active_video_asset().is_none() {
                ui.small("Open a video file first.");
            } else if self.body_model_task.is_none() {
                ui.small("Use Generate Body Model to start extraction.");
            } else {
                ui.small("Generation is in progress.");
            }
            return;
        };

        ui.small(format!("Backend: {}", manifest.backend));
        ui.small(format!("Source: {}", manifest.source_video));
        ui.small(format!("Tracks: {}", manifest.tracks.len()));
        if let Some(render_video) = &manifest.render_video {
            ui.small(format!("Rendered Track Video: {render_video}"));
        }
        if let Some(raw_tracklet) = &manifest.raw_tracklet_pkl {
            ui.small(format!("Tracklet Data: {raw_tracklet}"));
        }

        ui.separator();
        ui.horizontal_wrapped(|ui| {
            for track in &manifest.tracks {
                let selected = self.selected_body_track_id == Some(track.track_id);
                if ui
                    .selectable_label(
                        selected,
                        format!(
                            "Track {} ({}, {}-{})",
                            track.track_id, track.frame_count, track.start_frame, track.end_frame
                        ),
                    )
                    .clicked()
                {
                    self.selected_body_track_id = Some(track.track_id);
                }
            }
        });

        let selected_track = self
            .selected_body_track_id
            .and_then(|track_id| {
                manifest
                    .tracks
                    .iter()
                    .find(|track| track.track_id == track_id)
            })
            .or_else(|| manifest.tracks.first());

        let Some(track) = selected_track else {
            ui.label("No track data available.");
            return;
        };
        ui.separator();
        ui.label(format!(
            "Selected Track {} | mean conf {:.2}",
            track.track_id, track.mean_confidence
        ));
        if let Some(path) = &track.smpl_npz {
            ui.small(format!("SMPL Sequence: {path}"));
        }
        if let Some(path) = &track.preview_mesh_obj {
            ui.small(format!("Preview Mesh OBJ: {path}"));
        }
        if let Some(path) = &track.joints_json {
            ui.small(format!("Joints JSON: {path}"));
            if let Some(sequence) = self.load_joint_sequence(path) {
                ui.add_space(8.0);
                let available = ui.available_size_before_wrap();
                let height = available.y.max(240.0).min(420.0);
                let (rect, _) = ui
                    .allocate_exact_size(Vec2::new(available.x.max(320.0), height), Sense::hover());
                let painter = ui.painter_at(rect);
                painter.rect_filled(rect, 10.0, Color32::from_rgb(14, 18, 18));
                if let Some(frame) = self.pick_joint_preview_frame(&sequence) {
                    self.paint_joint_preview(&painter, rect.shrink(16.0), frame);
                } else {
                    painter.text(
                        rect.center(),
                        Align2::CENTER_CENTER,
                        "Track has no previewable joints",
                        FontId::proportional(18.0),
                        Color32::from_rgb(150, 180, 150),
                    );
                }
            }
        }
    }

    fn graph_panel(&mut self, ui: &mut Ui) {
        let Some(mut composition) = self.active_composition() else {
            ui.centered_and_justified(|ui| {
                ui.label("Open a project to edit the graph.");
            });
            return;
        };

        let mut changed = false;
        ui.small("Click a node to edit it in the Inspector. Add only the effects you need; everything else can stay out of the way.");
        ui.horizontal(|ui| {
            for kind in [
                NodeKind::PixelSort,
                NodeKind::Ascii,
                NodeKind::ChromaticShift,
                NodeKind::Streak,
                NodeKind::Glitch,
            ] {
                if ui
                    .button(format!("Add {:?}", kind))
                    .on_hover_text(node_kind_help(kind))
                    .clicked()
                {
                    composition.graph.nodes.push(NodeSpec {
                        id: format!("node_{}", composition.graph.nodes.len() + 1),
                        kind,
                        params: default_params_for_kind(kind),
                        enabled: true,
                        position: [220.0 + composition.graph.nodes.len() as f32 * 24.0, 220.0],
                    });
                    changed = true;
                }
            }
        });
        ui.add_space(6.0);

        let (rect, response) = ui.allocate_exact_size(ui.available_size(), Sense::click_and_drag());
        let painter = ui.painter_at(rect);
        painter.rect_filled(rect, 8.0, Color32::from_rgb(18, 20, 26));
        painter.rect_stroke(
            rect,
            8.0,
            Stroke::new(1.0, Color32::from_rgb(45, 48, 60)),
            egui::StrokeKind::Outside,
        );

        let scroll = ui.input(|input| input.smooth_scroll_delta.y);
        if response.hovered() && scroll.abs() > f32::EPSILON {
            composition.graph.view.zoom =
                (composition.graph.view.zoom * (1.0 + scroll * 0.0015)).clamp(0.35, 2.5);
            changed = true;
        }

        if response.dragged_by(egui::PointerButton::Middle) {
            let delta = response.drag_delta();
            composition.graph.view.pan_x += delta.x;
            composition.graph.view.pan_y += delta.y;
            changed = true;
        }

        let to_screen = |point: [f32; 2], graph: &GraphDocument| -> Pos2 {
            Pos2::new(
                rect.left() + graph.view.pan_x + point[0] * graph.view.zoom,
                rect.top() + graph.view.pan_y + point[1] * graph.view.zoom,
            )
        };

        for edge in &composition.graph.edges {
            if let (Some(from), Some(to)) = (
                composition
                    .graph
                    .nodes
                    .iter()
                    .find(|node| node.id == edge.from_node),
                composition
                    .graph
                    .nodes
                    .iter()
                    .find(|node| node.id == edge.to_node),
            ) {
                let from_pos =
                    to_screen(from.position, &composition.graph) + Vec2::new(140.0, 28.0);
                let to_pos = to_screen(to.position, &composition.graph) + Vec2::new(0.0, 28.0);
                painter.add(Shape::line_segment(
                    [from_pos, to_pos],
                    Stroke::new(2.0, Color32::from_rgb(120, 190, 255)),
                ));
            }
        }

        let mut marquee_rect = None;
        if response.drag_started_by(egui::PointerButton::Primary) {
            self.graph_marquee_start = ui.input(|input| input.pointer.interact_pos());
        }
        if let Some(start) = self.graph_marquee_start {
            if let Some(current) = ui.input(|input| input.pointer.interact_pos()) {
                marquee_rect = Some(Rect::from_two_pos(start, current));
                painter.rect_stroke(
                    marquee_rect.unwrap(),
                    4.0,
                    Stroke::new(1.0, Color32::from_rgb(120, 190, 255)),
                    egui::StrokeKind::Outside,
                );
            }
            if response.drag_stopped() {
                if let Some(selection_rect) = marquee_rect {
                    self.selected_node_ids = composition
                        .graph
                        .nodes
                        .iter()
                        .filter(|node| {
                            let node_rect = Rect::from_min_size(
                                to_screen(node.position, &composition.graph),
                                Vec2::new(140.0, 56.0),
                            );
                            selection_rect.intersects(node_rect)
                        })
                        .map(|node| node.id.clone())
                        .collect();
                }
                self.graph_marquee_start = None;
            }
        }

        let graph_view = composition.graph.view;
        for node in &mut composition.graph.nodes {
            let node_rect = Rect::from_min_size(
                Pos2::new(
                    rect.left() + graph_view.pan_x + node.position[0] * graph_view.zoom,
                    rect.top() + graph_view.pan_y + node.position[1] * graph_view.zoom,
                ),
                Vec2::new(140.0, 56.0),
            );
            let id = ui.make_persistent_id(("node", node.id.clone()));
            let node_response = ui.interact(node_rect, id, Sense::click_and_drag());

            if node_response.clicked() {
                self.selected_node_ids.clear();
                self.selected_node_ids.insert(node.id.clone());
            }

            if node_response.dragged() {
                let delta = node_response.drag_delta() / composition.graph.view.zoom;
                node.position[0] += delta.x;
                node.position[1] += delta.y;
                changed = true;
            }

            let fill = if self.selected_node_ids.contains(&node.id) {
                Color32::from_rgb(56, 82, 122)
            } else {
                Color32::from_rgb(36, 40, 52)
            };
            painter.rect_filled(node_rect, 8.0, fill);
            painter.rect_stroke(
                node_rect,
                8.0,
                Stroke::new(1.0, Color32::from_rgb(120, 130, 150)),
                egui::StrokeKind::Outside,
            );
            painter.text(
                node_rect.left_top() + Vec2::new(10.0, 10.0),
                Align2::LEFT_TOP,
                format!("{:?}", node.kind),
                FontId::proportional(16.0),
                Color32::WHITE,
            );
            painter.text(
                node_rect.left_bottom() + Vec2::new(10.0, -10.0),
                Align2::LEFT_BOTTOM,
                &node.id,
                FontId::monospace(11.0),
                Color32::from_rgb(190, 200, 220),
            );

            let input_anchor = Rect::from_center_size(
                node_rect.left_center() + Vec2::new(0.0, 0.0),
                Vec2::splat(12.0),
            );
            let output_anchor = Rect::from_center_size(node_rect.right_center(), Vec2::splat(12.0));
            painter.circle_filled(input_anchor.center(), 5.0, Color32::from_rgb(255, 211, 94));
            painter.circle_filled(
                output_anchor.center(),
                5.0,
                Color32::from_rgb(120, 190, 255),
            );

            if ui
                .interact(
                    input_anchor,
                    ui.make_persistent_id(("node-input", node.id.clone())),
                    Sense::click(),
                )
                .clicked()
            {
                if let Some(from_node) = self.pending_edge_from.take() {
                    if from_node != node.id {
                        composition.graph.edges.push(EdgeSpec {
                            from_node,
                            from_socket: "image".to_owned(),
                            to_node: node.id.clone(),
                            to_socket: "image".to_owned(),
                        });
                        changed = true;
                    }
                }
            }

            if ui
                .interact(
                    output_anchor,
                    ui.make_persistent_id(("node-output", node.id.clone())),
                    Sense::click(),
                )
                .clicked()
            {
                self.pending_edge_from = Some(node.id.clone());
            }
        }

        if changed {
            if let Err(error) = self.save_composition(composition) {
                self.status = format!("Failed to save graph edits: {error:#}");
            }
        }
    }

    fn timeline_panel(&mut self, ui: &mut Ui) {
        let Some(mut sequence) = self.active_sequence() else {
            ui.centered_and_justified(|ui| {
                ui.label("Open a file to create a temp session and see the timeline.");
            });
            return;
        };
        let current_playhead = self
            .transport_playhead_seconds
            .unwrap_or(sequence.timeline.playhead_seconds);

        let px_per_second = 96.0 * self.timeline_zoom;
        let header_width = 120.0;
        let track_height = 48.0;
        let total_height = (sequence.timeline.tracks.len().max(1) as f32 * track_height) + 40.0;
        let desired = Vec2::new(
            ui.available_width(),
            total_height.max(ui.available_height()),
        );
        let (rect, response) = ui.allocate_exact_size(desired, Sense::click_and_drag());
        let painter = ui.painter_at(rect);
        painter.rect_filled(rect, 8.0, Color32::from_rgb(15, 17, 23));

        if response.hovered() {
            let scroll = ui.input(|input| input.smooth_scroll_delta);
            if scroll.y.abs() > f32::EPSILON {
                self.timeline_zoom =
                    (self.timeline_zoom * (1.0 + scroll.y * 0.0015)).clamp(0.5, 4.0);
            }
            if scroll.x.abs() > f32::EPSILON {
                self.timeline_scroll_seconds =
                    (self.timeline_scroll_seconds - scroll.x / px_per_second).max(0.0);
            }
        }

        let mut changed = false;
        for (track_index, track) in sequence.timeline.tracks.iter_mut().enumerate() {
            let row_top = rect.top() + 12.0 + track_index as f32 * track_height;
            let row_rect = Rect::from_min_size(
                Pos2::new(rect.left() + 8.0, row_top),
                Vec2::new(rect.width() - 16.0, track_height - 8.0),
            );
            painter.rect_filled(row_rect, 6.0, Color32::from_rgb(25, 28, 36));
            painter.text(
                row_rect.left_center() + Vec2::new(10.0, 0.0),
                Align2::LEFT_CENTER,
                &track.name,
                FontId::proportional(14.0),
                Color32::WHITE,
            );

            for clip in &mut track.clips {
                let x = row_rect.left()
                    + header_width
                    + (clip.start_seconds - self.timeline_scroll_seconds) * px_per_second;
                let width = clip.duration_seconds.max(0.1) * px_per_second;
                let clip_rect = Rect::from_min_size(
                    Pos2::new(x, row_rect.top() + 6.0),
                    Vec2::new(width.max(20.0), row_rect.height() - 12.0),
                );
                let id = ui.make_persistent_id(("clip", clip.id.clone()));
                let clip_response = ui.interact(clip_rect, id, Sense::click_and_drag());
                if clip_response.clicked() {
                    self.selected_clip_id = Some(clip.id.clone());
                }
                if clip_response.dragged() {
                    clip.start_seconds = (clip.start_seconds
                        + clip_response.drag_delta().x / px_per_second)
                        .max(0.0);
                    changed = true;
                }
                let fill = if self.selected_clip_id.as_deref() == Some(&clip.id) {
                    Color32::from_rgb(140, 108, 56)
                } else {
                    Color32::from_rgb(74, 91, 130)
                };
                painter.rect_filled(clip_rect, 6.0, fill);
                if let TimelineSourceRef::Asset(asset_id) = &clip.source
                    && let Some(waveform) = self.waveforms.get(asset_id)
                {
                    let bucket_len = waveform.buckets.len().max(1);
                    let bar_width = (clip_rect.width() / bucket_len as f32).max(1.0);
                    for (index, amplitude) in waveform.buckets.iter().enumerate() {
                        let x = clip_rect.left() + index as f32 * bar_width;
                        if x > clip_rect.right() {
                            break;
                        }
                        let height = amplitude.clamp(0.0, 1.0) * (clip_rect.height() * 0.45);
                        let center_y = clip_rect.center().y;
                        painter.line_segment(
                            [
                                Pos2::new(x, center_y - height),
                                Pos2::new(x, center_y + height),
                            ],
                            Stroke::new(1.0, Color32::from_rgb(235, 221, 160)),
                        );
                    }
                }
                painter.text(
                    clip_rect.left_center() + Vec2::new(8.0, 0.0),
                    Align2::LEFT_CENTER,
                    &clip.label,
                    FontId::proportional(13.0),
                    Color32::WHITE,
                );
            }
        }

        if response.clicked() {
            if let Some(pointer) = response.interact_pointer_pos() {
                let seconds = ((pointer.x - rect.left() - header_width) / px_per_second)
                    + self.timeline_scroll_seconds;
                sequence.timeline.playhead_seconds = seconds.max(0.0);
                self.transport_playhead_seconds = Some(sequence.timeline.playhead_seconds);
                self.is_playing = false;
                self.last_playback_tick = None;
                changed = true;
                self.preview_dirty = true;
            }
        }

        let playhead_x = rect.left()
            + header_width
            + (current_playhead - self.timeline_scroll_seconds) * px_per_second;
        painter.line_segment(
            [
                Pos2::new(playhead_x, rect.top()),
                Pos2::new(playhead_x, rect.bottom()),
            ],
            Stroke::new(2.0, Color32::from_rgb(255, 110, 110)),
        );

        if changed {
            sequence.timeline.playhead_seconds = self
                .transport_playhead_seconds
                .unwrap_or(sequence.timeline.playhead_seconds);
            sequence.duration_seconds = sequence
                .timeline
                .tracks
                .iter()
                .flat_map(|track| track.clips.iter())
                .map(|clip| clip.start_seconds + clip.duration_seconds)
                .fold(0.0_f32, f32::max);
            if let Err(error) = self.save_sequence(sequence) {
                self.status = format!("Failed to save timeline edits: {error:#}");
            }
        }
    }

    fn open_project(&mut self) -> Result<()> {
        let root =
            pick_project_root().ok_or_else(|| anyhow!("project folder selection cancelled"))?;
        let project = ProjectHandle::open(&root)?;
        self.load_project(project, format!("Opened {}", root.display()))
    }

    fn open_file(&mut self) -> Result<()> {
        let source = pick_open_file().ok_or_else(|| anyhow!("file selection cancelled"))?;
        let (project, asset) = ProjectHandle::create_temp_session_for_file(&source)?;
        self.load_project(
            project,
            format!("Opened {} in a temp session", asset.source_file_name),
        )
    }

    fn save_project_as(&mut self) -> Result<()> {
        let mut destination =
            pick_save_project_root().ok_or_else(|| anyhow!("save location selection cancelled"))?;
        let project = self
            .project
            .as_mut()
            .ok_or_else(|| anyhow!("no project is open"))?;
        if destination.read_dir()?.next().transpose()?.is_some() {
            destination = destination.join(project.document.name.replace(['\\', '/', ':'], "_"));
        }
        let saved = project.save_as(&destination)?;
        self.load_project(saved, format!("Saved project to {}", destination.display()))
    }

    fn import_media(&mut self) -> Result<()> {
        let source = pick_import_media().ok_or_else(|| anyhow!("import cancelled"))?;
        let project = self
            .project
            .as_mut()
            .ok_or_else(|| anyhow!("no project is open"))?;
        let asset = project.import_asset(&source)?;
        self.sync_from_project()?;
        self.selected_node_ids.clear();
        self.status = format!("Imported {}", asset.source_file_name);
        Ok(())
    }

    fn reimport_last_export(&mut self) -> Result<()> {
        let latest_export = self
            .export_jobs
            .iter()
            .find(|job| job.status == ExportStatus::Complete)
            .cloned()
            .ok_or_else(|| anyhow!("no completed export is available yet"))?;
        let output_path = latest_export
            .output_path
            .clone()
            .ok_or_else(|| anyhow!("latest export does not have a file path"))?;
        let asset = {
            let project = self
                .project
                .as_mut()
                .ok_or_else(|| anyhow!("no project is open"))?;
            let asset = project.import_asset_detached(std::path::Path::new(&output_path))?;
            project.duplicate_active_context_for_asset(&asset, "Reimport")?;
            asset
        };
        self.sync_from_project()?;
        self.reset_transport();
        self.status = format!("Reimported {}", asset.source_file_name);
        Ok(())
    }

    fn export_current(&mut self) -> Result<()> {
        let request = match self.export_target {
            ExportTarget::Png => self.build_render_request(
                RenderQuality::Final,
                RenderOutputs::export_image(),
                RenderInteractionMode::Export,
            )?,
            ExportTarget::AsciiText | ExportTarget::AsciiHtml => self.build_render_request(
                RenderQuality::Final,
                RenderOutputs::export_ascii(),
                RenderInteractionMode::Export,
            )?,
            ExportTarget::Mp4 => self.build_render_request(
                RenderQuality::Final,
                RenderOutputs::export_image(),
                RenderInteractionMode::Export,
            )?,
        };
        let default_name = match self.export_target {
            ExportTarget::Png => "export.png",
            ExportTarget::AsciiText => "export.txt",
            ExportTarget::AsciiHtml => "export.html",
            ExportTarget::Mp4 => "export.mp4",
        };
        let extension = match self.export_target {
            ExportTarget::Png => "png",
            ExportTarget::AsciiText => "txt",
            ExportTarget::AsciiHtml => "html",
            ExportTarget::Mp4 => "mp4",
        };
        let destination = pick_export_destination(default_name, extension)
            .ok_or_else(|| anyhow!("export cancelled"))?;

        let composition_id = request.composition.id.clone();
        let mut job = {
            let project = self
                .project
                .as_mut()
                .ok_or_else(|| anyhow!("no project is open"))?;
            let mut job = project
                .create_export_job(format!("composition:{composition_id}"), self.export_target)?;
            job.status = ExportStatus::Running;
            job.progress = 0.1;
            project.update_export_job(&job)?;
            job
        };

        match self.export_target {
            ExportTarget::Png => {
                let result = self.renderer.render(&request)?;
                let image = result.image.ok_or_else(|| {
                    anyhow!("renderer did not return an RGBA image for PNG export")
                })?;
                image.save(&destination)?;
            }
            ExportTarget::AsciiText => {
                let result = self.renderer.render(&request)?;
                fs::write(
                    &destination,
                    result
                        .ascii_text
                        .ok_or_else(|| anyhow!("renderer did not return ASCII text"))?,
                )
                .with_context(|| format!("failed to write {}", destination.display()))?;
            }
            ExportTarget::AsciiHtml => {
                let result = self.renderer.render(&request)?;
                fs::write(
                    &destination,
                    result
                        .ascii_html
                        .ok_or_else(|| anyhow!("renderer did not return ASCII HTML"))?,
                )
                .with_context(|| format!("failed to write {}", destination.display()))?;
            }
            ExportTarget::Mp4 => {
                self.export_mp4(&request, &destination)?;
            }
        }

        job.status = ExportStatus::Complete;
        job.progress = 1.0;
        job.output_path = Some(destination.display().to_string());
        job.updated_at = timestamp_now()?;
        let project = self
            .project
            .as_mut()
            .ok_or_else(|| anyhow!("no project is open"))?;
        project.update_export_job(&job)?;
        self.sync_from_project()?;
        self.status = format!("Exported {}", destination.display());
        Ok(())
    }

    fn sync_from_project(&mut self) -> Result<()> {
        if let Some(project) = &self.project {
            self.assets = project.list_assets()?;
            self.compositions = project.list_compositions()?;
            self.sequences = project.list_sequences()?;
            self.export_jobs = project.list_export_jobs()?;
            self.body_model_jobs = project.list_body_model_jobs()?;
            self.derived_artifacts = project.list_derived_artifacts()?;
            self.waveforms = self
                .derived_artifacts
                .iter()
                .filter(|artifact| artifact.artifact_kind == "waveform_summary")
                .filter_map(|artifact| {
                    load_waveform_summary(&project.derived_artifact_full_path(artifact))
                        .ok()
                        .map(|summary| (artifact.source_asset_id.clone(), summary))
                })
                .collect();
        } else {
            self.assets.clear();
            self.compositions.clear();
            self.sequences.clear();
            self.export_jobs.clear();
            self.body_model_jobs.clear();
            self.derived_artifacts.clear();
            self.waveforms.clear();
        }
        self.preview_dirty = true;
        Ok(())
    }

    fn load_project(&mut self, project: ProjectHandle, status: String) -> Result<()> {
        self.project = Some(project);
        self.sync_from_project()?;
        self.reset_transport();
        self.depth_prep = None;
        self.body_model_task = None;
        self.latest_body_status = None;
        self.loaded_body_manifest = None;
        self.selected_body_job_id = self.body_model_jobs.first().map(|job| job.id.clone());
        self.selected_body_track_id = None;
        self.selected_node_ids.clear();
        self.selected_clip_id = None;
        self.pending_edge_from = None;
        self.status = status;
        Ok(())
    }

    fn generate_body_model(&mut self) -> Result<()> {
        let project = self
            .project
            .as_ref()
            .ok_or_else(|| anyhow!("no project is open"))?;
        let asset = self
            .active_video_asset()
            .ok_or_else(|| anyhow!("open a video before generating a body model"))?;
        let mut job = project.create_body_model_job(asset.id.clone())?;
        let mut request = model_core::job_paths(&project.root_dir, &job.id)?;
        request.source_video = project.root_dir.join(&asset.storage_name);
        let child = spawn_body_model_worker(&self.body_model_runtime, &request)?;
        job.status = BodyModelJobStatus::Running;
        job.backend_name = self
            .body_model_runtime
            .available_backend()
            .map(|backend| backend.label().to_owned());
        job.output_dir = Some(relative_to(&project.root_dir, &request.output_dir));
        job.manifest_path = Some(relative_to(&project.root_dir, &request.manifest_path));
        job.progress = 0.0;
        job.updated_at = timestamp_now()?;
        project.update_body_model_job(&job)?;
        self.body_model_task = Some(BodyModelTask {
            job_id: job.id.clone(),
            source_asset_id: asset.id.clone(),
            output_dir: request.output_dir.clone(),
            status_path: request.status_path.clone(),
            manifest_path: request.manifest_path.clone(),
            _log_path: request.log_path.clone(),
            child,
        });
        self.latest_body_status = Some(BodyModelWorkerStatus {
            phase: "starting".to_owned(),
            message: format!(
                "Starting body model generation for {}",
                asset.source_file_name
            ),
            progress: 0.0,
            backend: job.backend_name.clone(),
            updated_at: timestamp_now()?,
            manifest_path: None,
            error: None,
        });
        self.selected_body_job_id = Some(job.id);
        self.selected_body_track_id = None;
        self.selected_tab = CenterTab::Model;
        self.sync_from_project()?;
        self.status = format!("Generating body model for {}", asset.source_file_name);
        Ok(())
    }

    fn load_selected_body_manifest(&mut self) -> Result<()> {
        let project = self
            .project
            .as_ref()
            .ok_or_else(|| anyhow!("no project is open"))?;
        let selected_job = self
            .selected_body_job_id
            .as_ref()
            .and_then(|job_id| self.body_model_jobs.iter().find(|job| &job.id == job_id))
            .cloned()
            .or_else(|| {
                self.body_model_jobs
                    .iter()
                    .find(|job| job.status == BodyModelJobStatus::Complete)
                    .cloned()
            })
            .ok_or_else(|| anyhow!("no completed body model job available"))?;
        let manifest_relative = selected_job
            .manifest_path
            .clone()
            .ok_or_else(|| anyhow!("selected job has no manifest path"))?;
        let manifest = read_manifest(&project.root_dir.join(manifest_relative))?;
        self.selected_body_job_id = Some(selected_job.id);
        self.selected_body_track_id = manifest.selected_track_id;
        self.loaded_body_manifest = Some(manifest);
        Ok(())
    }

    fn active_render_target(&self) -> Option<RenderTarget> {
        self.project
            .as_ref()
            .map(|project| project.document.settings.active_render_target)
    }

    fn active_video_asset(&self) -> Option<AssetRecord> {
        let project = self.project.as_ref()?;
        let composition = self
            .compositions
            .iter()
            .find(|composition| composition.id == project.document.settings.active_composition_id);
        if let Some(composition) = composition {
            let referenced_asset_ids = composition
                .graph
                .nodes
                .iter()
                .filter_map(|node| match &node.params {
                    NodeParams::AssetInput(params) => params.asset_id.as_deref(),
                    _ => None,
                })
                .collect::<HashSet<_>>();
            if let Some(asset) = self.assets.iter().find(|asset| {
                referenced_asset_ids.contains(asset.id.as_str()) && asset.kind == AssetKind::Video
            }) {
                return Some(asset.clone());
            }
        }
        self.assets
            .iter()
            .find(|asset| asset.kind == AssetKind::Video)
            .cloned()
    }

    fn active_source_kind(&self) -> Option<RenderSourceKind> {
        let project = self.project.as_ref()?;
        let composition = self.compositions.iter().find(|composition| {
            composition.id == project.document.settings.active_composition_id
        })?;
        let referenced_asset_ids = composition
            .graph
            .nodes
            .iter()
            .filter_map(|node| match &node.params {
                NodeParams::AssetInput(params) => params.asset_id.as_deref(),
                _ => None,
            })
            .collect::<HashSet<_>>();
        Some(
            self.assets
                .iter()
                .filter(|asset| referenced_asset_ids.contains(asset.id.as_str()))
                .any(|asset| asset.kind == AssetKind::Video)
                .then_some(RenderSourceKind::Temporal)
                .unwrap_or(RenderSourceKind::Still),
        )
    }

    fn effective_video_sampling(&self, configured: VideoDepthSampling) -> VideoDepthSampling {
        match (
            configured,
            self.gpu_profile
                .as_ref()
                .map(|profile| profile.preferred_video_sampling),
        ) {
            (VideoDepthSampling::EveryFrame, Some(VideoDepthSampling::Every2Frames))
            | (VideoDepthSampling::EveryFrame, Some(VideoDepthSampling::Every4Frames)) => self
                .gpu_profile
                .as_ref()
                .map(|profile| profile.preferred_video_sampling)
                .unwrap_or(configured),
            (VideoDepthSampling::Every2Frames, Some(VideoDepthSampling::Every4Frames)) => {
                VideoDepthSampling::Every4Frames
            }
            _ => configured,
        }
    }

    fn current_depth_prep_plan(&self) -> Option<(String, Vec<u64>)> {
        let project = self.project.as_ref()?;
        let composition = self.compositions.iter().find(|composition| {
            composition.id == project.document.settings.active_composition_id
        })?;
        let sequence = self
            .sequences
            .iter()
            .find(|sequence| sequence.id == project.document.settings.active_sequence_id)?;
        let asset = self.assets.iter().find(|asset| {
            composition.graph.nodes.iter().any(|node| {
                matches!(
                    &node.params,
                    NodeParams::AssetInput(params)
                        if params.asset_id.as_deref() == Some(asset.id.as_str())
                )
            }) && asset.kind == AssetKind::Video
        })?;
        let fps = asset
            .metadata
            .frame_rate
            .unwrap_or(sequence.frame_rate as f32)
            .max(1.0);
        let frame_count = (sequence.duration_seconds.max(1.0 / fps) * fps)
            .ceil()
            .max(1.0) as u64;
        let sampling = self.effective_video_sampling(composition.three_d.video_sampling);
        let stride = match sampling {
            VideoDepthSampling::EveryFrame => 1,
            VideoDepthSampling::Every2Frames => 2,
            VideoDepthSampling::Every4Frames => 4,
        };
        let current_frame = self
            .transport_playhead_seconds
            .unwrap_or(sequence.timeline.playhead_seconds);
        let current_frame_index = frame_index_at_time(current_frame, Some(fps));
        let mut frame_indices = prioritize_frame_indices(frame_count, stride, current_frame_index);
        if frame_indices.last().copied() != Some(frame_count.saturating_sub(1)) {
            frame_indices.push(frame_count.saturating_sub(1));
        }
        let prep_key = format!(
            "{}|{}|{}|{}|{}|{}|{}|{}",
            composition.id,
            sequence.id,
            asset.id,
            asset.content_hash,
            composition.three_d.depth_model_id,
            composition.three_d.depth_smoothing,
            composition.three_d.temporal_smoothing,
            stride
        );
        Some((prep_key, frame_indices))
    }

    fn current_temporal_frame_index(&self) -> Option<u64> {
        let project = self.project.as_ref()?;
        let sequence = self
            .sequences
            .iter()
            .find(|sequence| sequence.id == project.document.settings.active_sequence_id)?;
        let composition = self.compositions.iter().find(|composition| {
            composition.id == project.document.settings.active_composition_id
        })?;
        let asset = self.assets.iter().find(|asset| {
            composition.graph.nodes.iter().any(|node| {
                matches!(
                    &node.params,
                    NodeParams::AssetInput(params)
                        if params.asset_id.as_deref() == Some(asset.id.as_str())
                )
            }) && asset.kind == AssetKind::Video
        })?;
        let playhead = self
            .transport_playhead_seconds
            .unwrap_or(sequence.timeline.playhead_seconds);
        let fps = asset
            .metadata
            .frame_rate
            .unwrap_or(sequence.frame_rate as f32)
            .max(1.0);
        Some(frame_index_at_time(playhead, Some(fps)))
    }

    fn build_depth_prep_request(&self) -> Result<RenderRequest> {
        let mut request = self.build_render_request(
            RenderQuality::Final,
            RenderOutputs::export_image(),
            RenderInteractionMode::Export,
        )?;
        request.output_size = Some((
            request.composition.output_defaults.width.max(1),
            request.composition.output_defaults.height.max(1),
        ));
        request.three_d.settings.video_sampling =
            self.effective_video_sampling(request.three_d.settings.video_sampling);
        Ok(request)
    }

    fn profile_output_size(
        &self,
        defaults: (u32, u32),
        source_dimensions: Option<(u32, u32)>,
        interaction_mode: RenderInteractionMode,
        target: RenderTarget,
    ) -> Option<(u32, u32)> {
        let source_dimensions = source_dimensions.unwrap_or(defaults);
        let max_size = match (interaction_mode, target) {
            (RenderInteractionMode::Interactive, RenderTarget::Preview2D) => {
                if let Some(profile) = self.gpu_profile.as_ref() {
                    if self.is_playing {
                        profile.playback_2d_max
                    } else {
                        profile.interactive_2d_max
                    }
                } else {
                    defaults
                }
            }
            (RenderInteractionMode::Interactive, _) => {
                if let Some(profile) = self.gpu_profile.as_ref() {
                    if self.is_playing {
                        profile.playback_3d_max
                    } else {
                        profile.interactive_3d_max
                    }
                } else {
                    defaults
                }
            }
            (RenderInteractionMode::Settled, _) => defaults,
            (RenderInteractionMode::Export, _) => return None,
        };
        Some(scale_to_fit(source_dimensions, max_size))
    }

    fn reset_transport(&mut self) {
        self.is_playing = false;
        self.last_playback_tick = None;
        self.transport_playhead_seconds = self
            .active_sequence()
            .map(|sequence| sequence.timeline.playhead_seconds);
    }

    fn export_mp4(&mut self, request: &RenderRequest, destination: &std::path::Path) -> Result<()> {
        if request.time.source_kind != RenderSourceKind::Temporal {
            return Err(anyhow!(
                "MP4 export currently requires a temporal/video source"
            ));
        }

        let project = self
            .project
            .as_ref()
            .ok_or_else(|| anyhow!("no project is open"))?;
        let fps = request
            .sequence
            .as_ref()
            .map(|sequence| sequence.frame_rate)
            .unwrap_or(request.composition.output_defaults.fps)
            .max(1);
        let duration_seconds = request
            .sequence
            .as_ref()
            .map(|sequence| sequence.duration_seconds.max(1.0 / fps as f32))
            .unwrap_or_else(|| {
                self.assets
                    .iter()
                    .find(|asset| asset.kind == AssetKind::Video)
                    .and_then(|asset| asset.metadata.duration_seconds)
                    .unwrap_or(1.0)
            });
        let frame_count = (duration_seconds * fps as f32).ceil().max(1.0) as u32;
        let frame_dir = project.directories.cache.join("mp4_frames");
        fs::create_dir_all(&frame_dir)
            .with_context(|| format!("failed to create {}", frame_dir.display()))?;
        for existing in fs::read_dir(&frame_dir)? {
            let existing = existing?;
            if existing
                .path()
                .extension()
                .and_then(|ext| ext.to_str())
                .is_some_and(|ext| ext.eq_ignore_ascii_case("png"))
            {
                let _ = fs::remove_file(existing.path());
            }
        }

        for frame_index in 0..frame_count {
            let mut frame_request = request.clone();
            frame_request.time.frame_index = frame_index as u64;
            frame_request.time.time_seconds = frame_index as f32 / fps as f32;
            frame_request.outputs = RenderOutputs::export_image();
            let result = self.renderer.render(&frame_request)?;
            let image = result.image.ok_or_else(|| {
                anyhow!("renderer did not produce an image for frame {frame_index}")
            })?;
            let frame_path = frame_dir.join(format!("frame_{frame_index:06}.png"));
            image
                .save(&frame_path)
                .with_context(|| format!("failed to save {}", frame_path.display()))?;
            self.persist_generated_artifacts(&frame_request.composition, &result.artifacts)?;
        }

        let audio_source = self.primary_video_asset_path();
        encode_png_sequence_to_mp4(
            &frame_dir.join("frame_%06d.png"),
            fps,
            destination,
            audio_source.as_deref(),
        )?;
        Ok(())
    }

    fn persist_generated_artifacts(
        &mut self,
        composition: &CompositionRecord,
        artifacts: &[GeneratedArtifact],
    ) -> Result<()> {
        if artifacts.is_empty() {
            return Ok(());
        }
        let Some(project) = self.project.as_ref() else {
            return Ok(());
        };
        let source_asset_id = composition
            .graph
            .nodes
            .iter()
            .find_map(|node| match &node.params {
                NodeParams::AssetInput(params) => params.asset_id.clone(),
                _ => None,
            })
            .unwrap_or_else(|| "composition".to_owned());
        for artifact in artifacts {
            project.upsert_derived_artifact(&DerivedArtifactRecord {
                id: format!("artifact_{}", artifact.cache_key),
                source_asset_id: source_asset_id.clone(),
                artifact_kind: artifact.artifact_kind.clone(),
                storage_name: artifact.storage_name.clone(),
                cache_key: artifact.cache_key.clone(),
                frame_identity: artifact.frame_identity.clone(),
                created_at: timestamp_now()?,
            })?;
        }
        Ok(())
    }

    fn primary_video_asset_path(&self) -> Option<std::path::PathBuf> {
        let project = self.project.as_ref()?;
        self.assets
            .iter()
            .find(|asset| asset.kind == AssetKind::Video)
            .map(|asset| project.asset_full_path(asset))
    }

    fn active_composition(&self) -> Option<CompositionRecord> {
        let project = self.project.as_ref()?;
        project
            .load_composition(&project.document.settings.active_composition_id)
            .ok()
    }

    fn active_sequence(&self) -> Option<SequenceRecord> {
        let project = self.project.as_ref()?;
        project
            .load_sequence(&project.document.settings.active_sequence_id)
            .ok()
    }

    fn save_composition(&mut self, composition: CompositionRecord) -> Result<()> {
        let project = self
            .project
            .as_mut()
            .ok_or_else(|| anyhow!("no project is open"))?;
        project.save_composition(&composition)?;
        self.sync_from_project()?;
        self.preview_dirty = true;
        Ok(())
    }

    fn save_sequence(&mut self, sequence: SequenceRecord) -> Result<()> {
        let project = self
            .project
            .as_mut()
            .ok_or_else(|| anyhow!("no project is open"))?;
        project.save_sequence(&sequence)?;
        self.sync_from_project()?;
        Ok(())
    }

    fn build_render_request(
        &self,
        quality: RenderQuality,
        outputs: RenderOutputs,
        interaction_mode: RenderInteractionMode,
    ) -> Result<RenderRequest> {
        let project = self
            .project
            .as_ref()
            .ok_or_else(|| anyhow!("no project is open"))?;
        let composition =
            project.load_composition(&project.document.settings.active_composition_id)?;
        let mut sequence = self.active_sequence();
        let fps = sequence
            .as_ref()
            .map(|sequence| sequence.frame_rate as f32)
            .unwrap_or(composition.output_defaults.fps as f32);
        let time_seconds = self
            .transport_playhead_seconds
            .or_else(|| {
                sequence
                    .as_ref()
                    .map(|sequence| sequence.timeline.playhead_seconds)
            })
            .unwrap_or_default();
        if let Some(sequence) = sequence.as_mut() {
            sequence.timeline.playhead_seconds = time_seconds;
        }
        let frame_index = frame_index_at_time(time_seconds, Some(fps));
        let referenced_asset_ids = composition
            .graph
            .nodes
            .iter()
            .filter_map(|node| match &node.params {
                NodeParams::AssetInput(params) => params.asset_id.clone(),
                _ => None,
            })
            .collect::<HashSet<_>>();
        let source_kind = self
            .assets
            .iter()
            .filter(|asset| referenced_asset_ids.contains(&asset.id))
            .any(|asset| asset.kind == AssetKind::Video)
            .then_some(RenderSourceKind::Temporal)
            .unwrap_or(RenderSourceKind::Still);
        let assets = self
            .assets
            .iter()
            .map(|asset| {
                let source_path = project.asset_full_path(asset);
                let preview_path = project.preview_path_for_asset(asset);
                RenderAsset {
                    asset_id: asset.id.clone(),
                    kind: asset.kind.clone(),
                    source_path: source_path.clone(),
                    preview_path: (preview_path != source_path).then_some(preview_path),
                    content_hash: asset.content_hash.clone(),
                    metadata: asset.metadata.clone(),
                }
            })
            .collect::<Vec<_>>();
        let source_dimensions = self.preview_source_dimensions(&composition);
        let output_size = self.profile_output_size(
            (
                composition.output_defaults.width,
                composition.output_defaults.height,
            ),
            source_dimensions,
            interaction_mode,
            project.document.settings.active_render_target,
        );
        let mut three_d_settings = composition.three_d.clone();
        three_d_settings.video_sampling =
            self.effective_video_sampling(three_d_settings.video_sampling);
        Ok(RenderRequest {
            composition,
            sequence,
            assets,
            target: project.document.settings.active_render_target,
            time: RenderTimeContext {
                time_seconds,
                frame_index,
                source_kind,
                interaction_mode,
            },
            quality,
            output_size,
            outputs,
            cache_root: Some(project.directories.cache.clone()),
            three_d: ThreeDRenderContext {
                camera: project.document.settings.camera_3d,
                settings: three_d_settings,
            },
        })
    }

    fn refresh_preview(
        &mut self,
        ctx: &egui::Context,
        render_state: Option<&RenderState>,
    ) -> Result<()> {
        if self.should_block_for_depth_prep() {
            self.preview_dirty = self.depth_prep.is_some();
            return Ok(());
        }
        let interaction_mode = if self.is_playing
            || self
                .last_preview_edit
                .is_some_and(|instant| instant.elapsed() < Duration::from_millis(200))
        {
            RenderInteractionMode::Interactive
        } else {
            RenderInteractionMode::Settled
        };
        let quality = if interaction_mode == RenderInteractionMode::Interactive {
            RenderQuality::Preview
        } else {
            RenderQuality::Final
        };
        let request =
            match self.build_render_request(quality, RenderOutputs::preview(), interaction_mode) {
                Ok(request) => request,
                Err(_) => {
                    self.clear_preview_surface(render_state);
                    self.preview_dirty = false;
                    return Ok(());
                }
            };
        let result = self.renderer.render(&request)?;
        self.update_preview_surface(ctx, render_state, result)?;
        self.preview_dirty = false;
        Ok(())
    }

    fn preview_source_dimensions(&self, composition: &CompositionRecord) -> Option<(u32, u32)> {
        let referenced_asset_ids = composition
            .graph
            .nodes
            .iter()
            .filter_map(|node| match &node.params {
                NodeParams::AssetInput(params) => params.asset_id.as_deref(),
                _ => None,
            })
            .collect::<HashSet<_>>();

        let preferred_kind = self
            .assets
            .iter()
            .filter(|asset| referenced_asset_ids.contains(asset.id.as_str()))
            .any(|asset| asset.kind == AssetKind::Video)
            .then_some(AssetKind::Video);

        if let Some(kind) = preferred_kind {
            if let Some(size) = self
                .assets
                .iter()
                .filter(|asset| {
                    referenced_asset_ids.contains(asset.id.as_str()) && asset.kind == kind
                })
                .find_map(asset_dimensions)
            {
                return Some(size);
            }
        }

        self.assets
            .iter()
            .filter(|asset| referenced_asset_ids.contains(asset.id.as_str()))
            .find_map(asset_dimensions)
    }

    fn paint_preview_image(&self, ui: &mut Ui, texture_id: egui::TextureId, texture_size: Vec2) {
        let available = ui.available_size();
        let desired = fit_preview_size(texture_size, available);
        ui.allocate_ui_with_layout(
            available,
            Layout::centered_and_justified(Direction::LeftToRight),
            |ui| {
                ui.image((texture_id, desired));
            },
        );
    }

    fn ensure_gpu_bridge(&mut self, render_state: Option<&RenderState>) {
        if self.renderer.is_gpu_active() {
            if self.gpu_profile.is_none() {
                if let Some(render_state) = render_state {
                    self.gpu_profile = Some(GpuPerformanceProfile::from_adapter_info(
                        &render_state.adapter.get_info(),
                    ));
                }
            }
            return;
        }

        let Some(render_state) = render_state else {
            return;
        };

        if let Err(error) = self.renderer.attach_gpu_bridge(GpuRenderBridge {
            device: render_state.device.clone(),
            queue: render_state.queue.clone(),
            target_format: render_state.target_format,
        }) {
            self.status = format!("GPU renderer unavailable: {error:#}");
        } else {
            self.renderer.set_allow_cpu_fallback(cfg!(debug_assertions));
            self.gpu_profile = Some(GpuPerformanceProfile::from_adapter_info(
                &render_state.adapter.get_info(),
            ));
            self.preview_dirty = true;
        }
    }

    fn clear_preview_surface(&mut self, render_state: Option<&RenderState>) {
        if let Some(PreviewSurface::Gpu { id, .. }) = self.preview_surface.take() {
            if let Some(render_state) = render_state {
                render_state.renderer.write().free_texture(&id);
            }
        }
    }

    fn update_preview_surface(
        &mut self,
        ctx: &egui::Context,
        render_state: Option<&RenderState>,
        result: RenderResult,
    ) -> Result<()> {
        self.latest_diagnostics = Some(result.diagnostics.clone());
        if let Some(composition) = self.active_composition() {
            self.persist_generated_artifacts(&composition, &result.artifacts)?;
        }
        match result.preview {
            Some(RenderPreview::CpuImage(image)) => {
                self.clear_preview_surface(render_state);
                let color = egui::ColorImage::from_rgba_unmultiplied(
                    [image.width() as usize, image.height() as usize],
                    image.as_raw(),
                );
                match self.preview_surface.as_mut() {
                    Some(PreviewSurface::Cpu(texture)) => {
                        texture.set(color, TextureOptions::LINEAR);
                    }
                    _ => {
                        self.preview_surface = Some(PreviewSurface::Cpu(ctx.load_texture(
                            "studio_preview",
                            color,
                            TextureOptions::LINEAR,
                        )));
                    }
                }
            }
            Some(RenderPreview::GpuTexture(texture)) => {
                let render_state = render_state.ok_or_else(|| {
                    anyhow!("GPU preview returned without egui-wgpu render state")
                })?;
                let size = Vec2::new(texture.size[0] as f32, texture.size[1] as f32);
                let id = match self.preview_surface.take() {
                    Some(PreviewSurface::Gpu { id, .. }) => {
                        render_state
                            .renderer
                            .write()
                            .update_egui_texture_from_wgpu_texture(
                                &render_state.device,
                                &texture.view,
                                egui_wgpu::wgpu::FilterMode::Linear,
                                id,
                            );
                        id
                    }
                    Some(PreviewSurface::Cpu(_)) | None => {
                        render_state.renderer.write().register_native_texture(
                            &render_state.device,
                            &texture.view,
                            egui_wgpu::wgpu::FilterMode::Linear,
                        )
                    }
                };
                self.preview_surface = Some(PreviewSurface::Gpu { id, size });
            }
            None => self.clear_preview_surface(render_state),
        }

        Ok(())
    }

    fn load_joint_sequence(&self, relative_path: &str) -> Option<JointSequenceFile> {
        let project = self.project.as_ref()?;
        let job = self
            .selected_body_job_id
            .as_ref()
            .and_then(|job_id| self.body_model_jobs.iter().find(|job| &job.id == job_id))
            .or_else(|| self.body_model_jobs.first())?;
        let output_dir = job
            .output_dir
            .as_ref()
            .map(|path| project.root_dir.join(path))
            .unwrap_or_else(|| project.body_model_job_root(&job.id));
        let full_path = output_dir.join(relative_path);
        let bytes = fs::read(full_path).ok()?;
        serde_json::from_slice(&bytes).ok()
    }

    fn pick_joint_preview_frame<'a>(
        &self,
        sequence: &'a JointSequenceFile,
    ) -> Option<&'a JointSequenceFrame> {
        if sequence.frames.is_empty() {
            return None;
        }
        let desired_frame = self
            .transport_playhead_seconds
            .map(|seconds| frame_index_at_time(seconds, None) as i64);
        desired_frame
            .and_then(|target| {
                sequence
                    .frames
                    .iter()
                    .min_by_key(|frame| frame.frame_index.unwrap_or_default().abs_diff(target))
            })
            .or_else(|| sequence.frames.first())
    }

    fn paint_joint_preview(&self, painter: &egui::Painter, rect: Rect, frame: &JointSequenceFrame) {
        let Some(joints) = &frame.joints3d else {
            return;
        };
        let points = joints
            .iter()
            .filter_map(|joint| (joint.len() >= 3).then_some((joint[0], joint[1], joint[2])))
            .collect::<Vec<_>>();
        if points.is_empty() {
            return;
        }

        let min_x = points
            .iter()
            .map(|point| point.0)
            .fold(f32::INFINITY, f32::min);
        let max_x = points
            .iter()
            .map(|point| point.0)
            .fold(f32::NEG_INFINITY, f32::max);
        let min_y = points
            .iter()
            .map(|point| point.1)
            .fold(f32::INFINITY, f32::min);
        let max_y = points
            .iter()
            .map(|point| point.1)
            .fold(f32::NEG_INFINITY, f32::max);
        let span_x = (max_x - min_x).max(1e-3);
        let span_y = (max_y - min_y).max(1e-3);
        let scale = (rect.width() / span_x).min(rect.height() / span_y) * 0.8;
        let offset = rect.center();

        for (x, y, z) in points {
            let screen = Pos2::new(
                offset.x + ((x - (min_x + max_x) * 0.5) * scale),
                offset.y - ((y - (min_y + max_y) * 0.5) * scale),
            );
            let shade = (0.45 + (z * 0.1)).clamp(0.25, 1.0);
            let color = Color32::from_rgb(
                (40.0 * shade) as u8,
                (220.0 * shade) as u8,
                (110.0 * shade) as u8,
            );
            painter.circle_filled(screen, 3.2, color);
        }

        painter.text(
            rect.left_top() + Vec2::new(0.0, -6.0),
            Align2::LEFT_BOTTOM,
            format!(
                "Frame {} | conf {:.2}",
                frame.frame_index.unwrap_or_default(),
                frame.confidence
            ),
            FontId::proportional(14.0),
            Color32::from_rgb(180, 220, 180),
        );
    }
}

#[derive(Debug, serde::Deserialize)]
struct JointSequenceFile {
    frames: Vec<JointSequenceFrame>,
}

#[derive(Debug, serde::Deserialize)]
struct JointSequenceFrame {
    frame_index: Option<i64>,
    confidence: f32,
    joints3d: Option<Vec<Vec<f32>>>,
}

fn export_target_label(target: ExportTarget) -> &'static str {
    match target {
        ExportTarget::Png => "PNG",
        ExportTarget::Mp4 => "MP4",
        ExportTarget::AsciiText => "ASCII Text",
        ExportTarget::AsciiHtml => "ASCII HTML",
    }
}

fn node_kind_help(kind: NodeKind) -> &'static str {
    match kind {
        NodeKind::AssetInput => "Start of the graph. This points at the source image or video.",
        NodeKind::PixelSort => {
            "Reorders pixels into directional streaks based on brightness, hue, or edges."
        }
        NodeKind::Ascii => {
            "Turns the image into character cells using a chosen charset and color mode."
        }
        NodeKind::ChromaticShift => "Offsets RGB channels for a split-color look.",
        NodeKind::Streak => "Smears bright detail into directional trails.",
        NodeKind::Glitch => "Adds jitter, tearing, and scanline-style distortion.",
        NodeKind::PreviewOutput => "Final 2D preview and export destination.",
        NodeKind::DepthOutput => "Depth-specific output path used by the 3D pipeline.",
        NodeKind::ThreeDOutput => "Final 3D output destination for extrude or parallax rendering.",
    }
}

fn render_target_label(target: RenderTarget) -> &'static str {
    match target {
        RenderTarget::Preview2D => "2D Preview",
        RenderTarget::Preview3DExtrude => "3D Extrude",
        RenderTarget::Preview3DParallax => "3D Parallax",
    }
}

fn timestamp_now() -> Result<String> {
    Ok(time::OffsetDateTime::now_utc().format(&time::format_description::well_known::Rfc3339)?)
}

fn asset_dimensions(asset: &AssetRecord) -> Option<(u32, u32)> {
    Some((asset.metadata.width?, asset.metadata.height?))
}

fn fit_preview_size(source: Vec2, bounds: Vec2) -> Vec2 {
    let source = Vec2::new(source.x.max(1.0), source.y.max(1.0));
    let bounds = Vec2::new(bounds.x.max(1.0), bounds.y.max(1.0));
    let scale = (bounds.x / source.x).min(bounds.y / source.y);
    Vec2::new((source.x * scale).max(1.0), (source.y * scale).max(1.0))
}

fn scale_to_fit(source: (u32, u32), bounds: (u32, u32)) -> (u32, u32) {
    let source_width = source.0.max(1) as f32;
    let source_height = source.1.max(1) as f32;
    let scale = (bounds.0.max(1) as f32 / source_width)
        .min(bounds.1.max(1) as f32 / source_height)
        .min(1.0);
    (
        (source_width * scale).round().max(1.0) as u32,
        (source_height * scale).round().max(1.0) as u32,
    )
}

fn prioritize_frame_indices(frame_count: u64, stride: u64, pivot: u64) -> Vec<u64> {
    if frame_count == 0 {
        return Vec::new();
    }
    let stride = stride.max(1);
    let max_frame = frame_count.saturating_sub(1);
    let aligned_pivot = (pivot.min(max_frame) / stride) * stride;
    let total_steps = max_frame / stride;
    let pivot_step = aligned_pivot / stride;
    let mut ordered = Vec::with_capacity((total_steps + 1) as usize);
    ordered.push(aligned_pivot);

    for delta in 1..=total_steps {
        let lower_step = pivot_step.saturating_sub(delta);
        if pivot_step >= delta {
            ordered.push(lower_step * stride);
        }

        let upper_step = pivot_step.saturating_add(delta);
        if upper_step <= total_steps {
            ordered.push(upper_step * stride);
        }
    }

    ordered
}

fn stable_body_artifact_id(source_asset_id: &str, kind: &str, track_id: Option<i64>) -> String {
    match track_id {
        Some(track_id) => format!("body_artifact_{source_asset_id}_{kind}_{track_id}"),
        None => format!("body_artifact_{source_asset_id}_{kind}"),
    }
}
