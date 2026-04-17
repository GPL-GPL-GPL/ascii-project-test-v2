use crate::cpu::{
    ascii_ramp, direction_pixels, direction_step, is_vertical, normalize_output_size,
};
use crate::{
    CompiledGraph, DepthPrepResult, GpuPreviewTexture, RenderError, RenderPreview, RenderRequest,
    RenderResult, RendererBackend, compile_graph, effective_output_size, primary_input_node_id,
};
use anyhow::{Context, Result, anyhow};
use font8x8::{BASIC_FONTS, UnicodeFonts};
use image::{DynamicImage, GrayImage, Rgba, RgbaImage, imageops::blur};
use media_core::{AssetKind, resolve_video_frame_cached};
use ml_core::{
    CachePolicy, DepthArtifact, DepthInferenceRequest, DepthModelSpec, DepthProvider,
    HybridDepthProvider, artifact_to_image,
};
use project_core::{
    AsciiColorMode, AsciiParams, GlitchParams, NodeKind, NodeParams, PixelSortGateMetric,
    PixelSortParams, PixelSortSortMetric, RenderTarget,
};
use std::{
    collections::{HashMap, VecDeque},
    fs,
    sync::mpsc,
};

const IMAGE_EFFECTS_WGSL: &str = include_str!("shaders/image_effects.wgsl");
const ASCII_EFFECTS_WGSL: &str = include_str!("shaders/ascii_effects.wgsl");
const DEPTH_3D_WGSL: &str = include_str!("shaders/depth_3d.wgsl");
const GPU_TEXTURE_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
const PARAM_WORDS: usize = 16;
const MAX_PIXEL_SORT_SPAN: u32 = 256;
const DEPTH_TEXTURE_CACHE_LIMIT: usize = 8;

#[derive(Debug, Clone)]
pub struct GpuRenderBridge {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub target_format: wgpu::TextureFormat,
}

#[derive(Debug)]
struct GpuImage {
    texture: wgpu::Texture,
    view: wgpu::TextureView,
    width: u32,
    height: u32,
}

impl GpuImage {
    fn size(&self) -> [u32; 2] {
        [self.width, self.height]
    }
}

#[derive(Debug, Default)]
struct TexturePool {
    free: HashMap<(u32, u32), Vec<GpuImage>>,
}

impl TexturePool {
    fn acquire(&mut self, device: &wgpu::Device, size: (u32, u32), label: &str) -> GpuImage {
        if let Some(texture) = self.free.get_mut(&size).and_then(|textures| textures.pop()) {
            return texture;
        }

        create_storage_texture(device, label, size.0, size.1)
    }

    fn release(&mut self, image: GpuImage) {
        self.free
            .entry((image.width, image.height))
            .or_default()
            .push(image);
    }
}

#[derive(Debug)]
struct ImagePipelines {
    chromatic: wgpu::ComputePipeline,
    streak: wgpu::ComputePipeline,
    glitch: wgpu::ComputePipeline,
    pixel_sort: wgpu::ComputePipeline,
}

impl ImagePipelines {
    fn new(device: &wgpu::Device) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("render_core_image_effects"),
            source: wgpu::ShaderSource::Wgsl(IMAGE_EFFECTS_WGSL.into()),
        });

        Self {
            chromatic: create_compute_pipeline(device, &module, "chromatic_main"),
            streak: create_compute_pipeline(device, &module, "streak_main"),
            glitch: create_compute_pipeline(device, &module, "glitch_main"),
            pixel_sort: create_compute_pipeline(device, &module, "pixel_sort_main"),
        }
    }
}

#[derive(Debug)]
struct AsciiPipelines {
    cells: wgpu::ComputePipeline,
    raster: wgpu::ComputePipeline,
}

impl AsciiPipelines {
    fn new(device: &wgpu::Device) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("render_core_ascii_effects"),
            source: wgpu::ShaderSource::Wgsl(ASCII_EFFECTS_WGSL.into()),
        });

        Self {
            cells: create_compute_pipeline(device, &module, "ascii_cells_main"),
            raster: create_compute_pipeline(device, &module, "ascii_raster_main"),
        }
    }
}

#[derive(Debug)]
struct AsciiCapture {
    buffer: wgpu::Buffer,
    cols: u32,
    rows: u32,
}

#[derive(Debug)]
struct Depth3dPipelines {
    extrude: wgpu::ComputePipeline,
    parallax: wgpu::ComputePipeline,
}

impl Depth3dPipelines {
    fn new(device: &wgpu::Device) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("render_core_depth_3d_effects"),
            source: wgpu::ShaderSource::Wgsl(DEPTH_3D_WGSL.into()),
        });

        Self {
            extrude: create_compute_pipeline(device, &module, "depth_extrude_main"),
            parallax: create_compute_pipeline(device, &module, "depth_parallax_main"),
        }
    }
}

#[derive(Debug)]
pub struct GpuRenderer {
    device: wgpu::Device,
    queue: wgpu::Queue,
    _target_format: wgpu::TextureFormat,
    image_pipelines: ImagePipelines,
    ascii_pipelines: AsciiPipelines,
    depth_3d_pipelines: Depth3dPipelines,
    glyph_rows_buffer: wgpu::Buffer,
    texture_pool: TexturePool,
    depth_cache: HashMap<String, DepthArtifact>,
    depth_texture_cache: HashMap<String, GpuImage>,
    depth_texture_order: VecDeque<String>,
    depth_provider: HybridDepthProvider,
}

impl GpuRenderer {
    pub fn new(bridge: GpuRenderBridge) -> Result<Self> {
        let image_pipelines = ImagePipelines::new(&bridge.device);
        let ascii_pipelines = AsciiPipelines::new(&bridge.device);
        let depth_3d_pipelines = Depth3dPipelines::new(&bridge.device);
        let glyph_rows = build_glyph_rows();
        let glyph_rows_buffer = create_buffer_with_words(
            &bridge.device,
            "render_core_glyph_rows",
            &glyph_rows,
            wgpu::BufferUsages::STORAGE,
        );

        Ok(Self {
            device: bridge.device,
            queue: bridge.queue,
            _target_format: bridge.target_format,
            image_pipelines,
            ascii_pipelines,
            depth_3d_pipelines,
            glyph_rows_buffer,
            texture_pool: TexturePool::default(),
            depth_cache: HashMap::new(),
            depth_texture_cache: HashMap::new(),
            depth_texture_order: VecDeque::new(),
            depth_provider: HybridDepthProvider::new(DepthModelSpec {
                model_id: "depth-small".to_owned(),
                model_path: None,
                provider_preference: Some("directml".to_owned()),
            }),
        })
    }

    fn touch_depth_texture(&mut self, cache_key: &str) {
        if let Some(index) = self
            .depth_texture_order
            .iter()
            .position(|existing| existing == cache_key)
        {
            self.depth_texture_order.remove(index);
        }
        self.depth_texture_order.push_back(cache_key.to_owned());
    }

    fn ensure_depth_texture_cached(
        &mut self,
        artifact: &DepthArtifact,
        smoothing: f32,
    ) -> Result<String> {
        let smoothing_bucket = (smoothing.clamp(0.0, 1.0) * 1000.0).round() as u32;
        let texture_key = format!("{}:{smoothing_bucket}", artifact.cache_key);
        if self.depth_texture_cache.contains_key(&texture_key) {
            self.touch_depth_texture(&texture_key);
            return Ok(texture_key);
        }

        let depth_image = if smoothing <= f32::EPSILON {
            artifact_to_image(artifact)
        } else {
            blur(&artifact_to_image(artifact), smoothing * 6.0)
        };
        let depth_texture = upload_gray_texture(
            &self.device,
            &self.queue,
            &depth_image,
            "render_core_depth_cached",
        );
        self.depth_texture_cache
            .insert(texture_key.clone(), depth_texture);
        self.touch_depth_texture(&texture_key);

        while self.depth_texture_cache.len() > DEPTH_TEXTURE_CACHE_LIMIT {
            let Some(oldest_key) = self.depth_texture_order.pop_front() else {
                break;
            };
            if oldest_key != texture_key {
                self.depth_texture_cache.remove(&oldest_key);
                continue;
            }
            self.depth_texture_order.push_back(oldest_key);
            break;
        }

        Ok(texture_key)
    }

    fn render_image_effect(
        &self,
        pipeline: &wgpu::ComputePipeline,
        input: &GpuImage,
        output: &GpuImage,
        words: [u32; PARAM_WORDS],
        dispatch: [u32; 3],
        label: &str,
    ) {
        let params = create_buffer_with_words(
            &self.device,
            &format!("{label}_params"),
            &words,
            wgpu::BufferUsages::UNIFORM,
        );
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(label),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&input.view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&output.view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: params.as_entire_binding(),
                },
            ],
        });

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some(label) });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(label),
                timestamp_writes: None,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(dispatch[0], dispatch[1], dispatch[2]);
        }
        self.queue.submit(Some(encoder.finish()));
    }

    fn render_ascii_effect(
        &self,
        input: &GpuImage,
        params: &AsciiParams,
        include_capture: bool,
    ) -> Result<(GpuImage, Option<AsciiCapture>)> {
        let cols = (input.width / params.glyph_width.max(4)).max(1);
        let rows = (input.height / params.glyph_height.max(4)).max(1);
        let output_width = cols * 8;
        let output_height = rows * 8;
        let output = create_storage_texture(
            &self.device,
            "render_core_ascii_output",
            output_width,
            output_height,
        );
        let ramp = ascii_ramp(params.charset);
        let ramp_words = ramp.iter().map(|ch| *ch as u32).collect::<Vec<_>>();
        let ramp_buffer = create_buffer_with_words(
            &self.device,
            "render_core_ascii_ramp",
            &ramp_words,
            wgpu::BufferUsages::STORAGE,
        );
        let cell_count = (cols * rows) as u64;
        let cells_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("render_core_ascii_cells"),
            size: (cell_count * 16).max(16),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let cell_params = create_buffer_with_words(
            &self.device,
            "render_core_ascii_cell_params",
            &[
                input.width,
                input.height,
                cols,
                rows,
                params.glyph_width.max(4),
                params.glyph_height.max(4),
                params.invert as u32,
                ascii_color_mode_code(params.color_mode),
                ramp_words.len().max(1) as u32,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
            ],
            wgpu::BufferUsages::UNIFORM,
        );
        let raster_params = create_buffer_with_words(
            &self.device,
            "render_core_ascii_raster_params",
            &[
                output_width,
                output_height,
                cols,
                rows,
                params.invert as u32,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
            ],
            wgpu::BufferUsages::UNIFORM,
        );

        let cells_bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("render_core_ascii_cells_bind_group"),
            layout: &self.ascii_pipelines.cells.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&input.view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: ramp_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: cells_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: cell_params.as_entire_binding(),
                },
            ],
        });
        let raster_bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("render_core_ascii_raster_bind_group"),
            layout: &self.ascii_pipelines.raster.get_bind_group_layout(1),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: cells_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.glyph_rows_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&output.view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: raster_params.as_entire_binding(),
                },
            ],
        });

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("render_core_ascii_encoder"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("render_core_ascii_cells_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.ascii_pipelines.cells);
            pass.set_bind_group(0, &cells_bind_group, &[]);
            pass.dispatch_workgroups(div_ceil(cols, 8), div_ceil(rows, 8), 1);
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("render_core_ascii_raster_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.ascii_pipelines.raster);
            pass.set_bind_group(1, &raster_bind_group, &[]);
            pass.dispatch_workgroups(div_ceil(output_width, 8), div_ceil(output_height, 8), 1);
        }
        self.queue.submit(Some(encoder.finish()));

        let capture = include_capture.then_some(AsciiCapture {
            buffer: cells_buffer,
            cols,
            rows,
        });

        Ok((output, capture))
    }

    fn render_depth_effect(
        &self,
        pipeline: &wgpu::ComputePipeline,
        color: &GpuImage,
        depth: &GpuImage,
        output: &GpuImage,
        words: [u32; PARAM_WORDS],
        label: &str,
    ) {
        let params = create_buffer_with_words(
            &self.device,
            &format!("{label}_params"),
            &words,
            wgpu::BufferUsages::UNIFORM,
        );
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(label),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&color.view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&depth.view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&output.view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: params.as_entire_binding(),
                },
            ],
        });

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some(label) });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(label),
                timestamp_writes: None,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(div_ceil(output.width, 8), div_ceil(output.height, 8), 1);
        }
        self.queue.submit(Some(encoder.finish()));
    }

    pub fn prepare_depth_frame(
        &mut self,
        request: &RenderRequest,
        frame_index: u64,
    ) -> Result<DepthPrepResult> {
        let prep_started = std::time::Instant::now();
        let asset = primary_temporal_asset(request)
            .ok_or_else(|| anyhow!("depth prep requires a referenced video asset"))?;
        let fps = asset
            .metadata
            .frame_rate
            .or_else(|| {
                request
                    .sequence
                    .as_ref()
                    .map(|sequence| sequence.frame_rate as f32)
            })
            .unwrap_or(request.composition.output_defaults.fps as f32)
            .max(1.0);
        let mut prep_request = request.clone();
        prep_request.time.frame_index = frame_index;
        prep_request.time.time_seconds = frame_index as f32 / fps;
        prep_request.time.interaction_mode = crate::RenderInteractionMode::Export;
        prep_request.quality = crate::RenderQuality::Final;
        prep_request.output_size = Some((
            prep_request.composition.output_defaults.width.max(1),
            prep_request.composition.output_defaults.height.max(1),
        ));

        let resolved = resolve_asset_frame(
            asset,
            &prep_request,
            (
                prep_request.composition.output_defaults.width,
                prep_request.composition.output_defaults.height,
            ),
        )?;
        let (artifact, cache_hit, _) = resolve_depth_artifact_gpu(
            self,
            &prep_request,
            &resolved.image,
            Some(asset.content_hash.clone()),
            Some(resolved.frame_identity.clone()),
        )?;
        let _ = self.ensure_depth_texture_cached(
            &artifact,
            prep_request.three_d.settings.depth_smoothing,
        )?;
        Ok(DepthPrepResult {
            frame_index,
            frame_identity: Some(resolved.frame_identity),
            cache_hit,
            depth_backend: Some(artifact.backend_kind),
            frame_ms: prep_started.elapsed().as_secs_f32() * 1000.0,
        })
    }
}

impl RendererBackend for GpuRenderer {
    fn backend_name(&self) -> &'static str {
        "wgpu"
    }

    fn compile_graph(&self, request: &RenderRequest) -> Result<CompiledGraph> {
        compile_graph(&request.composition.graph, request.target)
    }

    fn render(&mut self, request: &RenderRequest) -> Result<RenderResult> {
        let compiled = self.compile_graph(request)?;
        let asset_map = request
            .assets
            .iter()
            .map(|asset| (asset.asset_id.as_str(), asset))
            .collect::<HashMap<_, _>>();
        let mut images = HashMap::<String, GpuImage>::new();
        let mut output_size = effective_output_size(request, &request.composition.output_defaults);
        let mut latest_ascii_capture = None;
        let mut resolved_frame_identity = None;
        let mut resolved_preview_source = None;
        let mut resolved_source_hash = None;
        let mut resolved_depth_source_image = None;
        let mut resolved_decode_ms = None;
        let mut resolved_frame_cache_hit_rate = None;
        let mut resolved_frame_cache_hit = None;
        let mut artifacts = Vec::new();

        for node in &compiled.ordered_nodes {
            match (&node.kind, &node.params) {
                (NodeKind::AssetInput, NodeParams::AssetInput(params)) => {
                    let asset_id = params.asset_id.as_deref().ok_or_else(|| {
                        anyhow!("asset input node {} is missing an asset id", node.id)
                    })?;
                    let asset = asset_map
                        .get(asset_id)
                        .ok_or_else(|| RenderError::MissingAsset(asset_id.to_owned()))?;
                    let resolved = resolve_asset_frame(asset, request, output_size)?;
                    resolved_frame_identity = Some(resolved.frame_identity.clone());
                    resolved_source_hash = Some(resolved.source_hash.clone());
                    resolved_depth_source_image = Some(resolved.image.clone());
                    resolved_decode_ms = resolved.decode_ms;
                    resolved_frame_cache_hit_rate = resolved.frame_cache_hit_rate;
                    resolved_frame_cache_hit = resolved.frame_cache_hit;
                    resolved_preview_source = Some(
                        asset
                            .preview_source_label(request.time.interaction_mode)
                            .to_owned(),
                    );
                    if let Some(artifact) = resolved.artifact_hint {
                        artifacts.push(artifact);
                    }
                    let normalized = resolved.image;
                    output_size = (normalized.width(), normalized.height());
                    images.insert(
                        node.id.clone(),
                        upload_image_texture(
                            &self.device,
                            &self.queue,
                            &normalized,
                            "render_core_asset_upload",
                        ),
                    );
                }
                (NodeKind::PreviewOutput | NodeKind::DepthOutput | NodeKind::ThreeDOutput, _) => {
                    if let Ok(upstream) =
                        primary_input_node_id(&request.composition.graph, &node.id)
                    {
                        let input = images
                            .get(&upstream)
                            .ok_or_else(|| anyhow!("upstream node {upstream} has no GPU image"))?;
                        let copy = self.texture_pool.acquire(
                            &self.device,
                            (input.width, input.height),
                            "render_core_output_copy",
                        );
                        copy_texture(&self.device, &self.queue, input, &copy);
                        output_size = (copy.width, copy.height);
                        images.insert(node.id.clone(), copy);
                    } else {
                        let blank = upload_image_texture(
                            &self.device,
                            &self.queue,
                            &blank_canvas_image(output_size),
                            "render_core_blank_output",
                        );
                        images.insert(node.id.clone(), blank);
                    }
                }
                (NodeKind::ChromaticShift, NodeParams::ChromaticShift(params)) => {
                    let upstream = primary_input_node_id(&request.composition.graph, &node.id)?;
                    let input = images
                        .get(&upstream)
                        .ok_or_else(|| anyhow!("upstream node {upstream} has no GPU image"))?;
                    let output = self.texture_pool.acquire(
                        &self.device,
                        (input.width, input.height),
                        "render_core_chromatic_output",
                    );
                    let (dx, dy) = direction_pixels(params.angle, params.amount);
                    let mut words = base_param_words(input.width, input.height);
                    words[2] = dx as u32;
                    words[3] = dy as u32;
                    self.render_image_effect(
                        &self.image_pipelines.chromatic,
                        input,
                        &output,
                        words,
                        [div_ceil(input.width, 8), div_ceil(input.height, 8), 1],
                        "render_core_chromatic",
                    );
                    output_size = (output.width, output.height);
                    images.insert(node.id.clone(), output);
                }
                (NodeKind::Streak, NodeParams::Streak(params)) => {
                    let upstream = primary_input_node_id(&request.composition.graph, &node.id)?;
                    let input = images
                        .get(&upstream)
                        .ok_or_else(|| anyhow!("upstream node {upstream} has no GPU image"))?;
                    let output = self.texture_pool.acquire(
                        &self.device,
                        (input.width, input.height),
                        "render_core_streak_output",
                    );
                    let (dx, dy) = direction_step(params.direction);
                    let mut words = base_param_words(input.width, input.height);
                    words[2] = dx as u32;
                    words[3] = dy as u32;
                    words[4] = params.length.max(1);
                    words[9] = params.attenuation.to_bits();
                    self.render_image_effect(
                        &self.image_pipelines.streak,
                        input,
                        &output,
                        words,
                        [div_ceil(input.width, 8), div_ceil(input.height, 8), 1],
                        "render_core_streak",
                    );
                    output_size = (output.width, output.height);
                    images.insert(node.id.clone(), output);
                }
                (NodeKind::Glitch, NodeParams::Glitch(params)) => {
                    let upstream = primary_input_node_id(&request.composition.graph, &node.id)?;
                    let input = images
                        .get(&upstream)
                        .ok_or_else(|| anyhow!("upstream node {upstream} has no GPU image"))?;
                    let output = self.texture_pool.acquire(
                        &self.device,
                        (input.width, input.height),
                        "render_core_glitch_output",
                    );
                    let words = glitch_param_words(input.width, input.height, params);
                    self.render_image_effect(
                        &self.image_pipelines.glitch,
                        input,
                        &output,
                        words,
                        [div_ceil(input.width, 8), div_ceil(input.height, 8), 1],
                        "render_core_glitch",
                    );
                    output_size = (output.width, output.height);
                    images.insert(node.id.clone(), output);
                }
                (NodeKind::PixelSort, NodeParams::PixelSort(params)) => {
                    let upstream = primary_input_node_id(&request.composition.graph, &node.id)?;
                    let input = images
                        .get(&upstream)
                        .ok_or_else(|| anyhow!("upstream node {upstream} has no GPU image"))?;
                    let output = self.texture_pool.acquire(
                        &self.device,
                        (input.width, input.height),
                        "render_core_pixel_sort_output",
                    );
                    let words = pixel_sort_param_words(input.width, input.height, params);
                    let line_count = if is_vertical(params.direction) {
                        input.width
                    } else {
                        input.height
                    };
                    self.render_image_effect(
                        &self.image_pipelines.pixel_sort,
                        input,
                        &output,
                        words,
                        [div_ceil(line_count, 64), 1, 1],
                        "render_core_pixel_sort",
                    );
                    output_size = (output.width, output.height);
                    images.insert(node.id.clone(), output);
                }
                (NodeKind::Ascii, NodeParams::Ascii(params)) => {
                    let upstream = primary_input_node_id(&request.composition.graph, &node.id)?;
                    let input = images
                        .get(&upstream)
                        .ok_or_else(|| anyhow!("upstream node {upstream} has no GPU image"))?;
                    let (output, capture) =
                        self.render_ascii_effect(input, params, request.outputs.ascii_data)?;
                    output_size = (output.width, output.height);
                    latest_ascii_capture = capture;
                    images.insert(node.id.clone(), output);
                }
                _ => {
                    return Err(anyhow!(
                        "node {:?} has params incompatible with kind {:?}",
                        node.params,
                        node.kind
                    ));
                }
            }
        }

        let final_image = images.remove(&compiled.output_node_id).ok_or_else(|| {
            anyhow!(
                "compiled output node {} produced no GPU image",
                compiled.output_node_id
            )
        })?;
        for image in images.into_values() {
            self.texture_pool.release(image);
        }

        let mut final_image = final_image;
        let mut final_size = final_image.size();
        let mut diagnostics = crate::RenderDiagnostics {
            backend_name: "wgpu".to_owned(),
            interaction_mode: request.time.interaction_mode,
            preview_source: resolved_preview_source,
            frame_identity: resolved_frame_identity.clone(),
            decode_ms: resolved_decode_ms,
            frame_cache_hit_rate: resolved_frame_cache_hit_rate,
            frame_cache_hit: resolved_frame_cache_hit,
            ..crate::RenderDiagnostics::default()
        };

        if request.target != RenderTarget::Preview2D {
            let runtime_summary = self.depth_provider.runtime_summary();
            diagnostics.depth_runtime = Some(runtime_summary.short_label());
            diagnostics.depth_model_path = runtime_summary
                .model_path
                .as_ref()
                .map(|path| path.display().to_string());

            let depth_source_image = resolved_depth_source_image
                .as_ref()
                .ok_or_else(|| anyhow!("3D preview requires a resolved source frame"))?;
            let (depth_artifact, cache_hit, storage_name) = resolve_depth_artifact_gpu(
                self,
                request,
                depth_source_image,
                resolved_source_hash.clone(),
                resolved_frame_identity.clone(),
            )?;
            diagnostics.depth_backend = Some(depth_artifact.backend_kind);
            diagnostics.depth_cache_key = Some(depth_artifact.cache_key.clone());
            diagnostics.depth_cache_hit = cache_hit;
            diagnostics.depth_frame_identity = resolved_frame_identity.clone();

            let depth_texture_key = self.ensure_depth_texture_cached(
                &depth_artifact,
                request.three_d.settings.depth_smoothing,
            )?;
            let output = self.texture_pool.acquire(
                &self.device,
                (final_image.width, final_image.height),
                "render_core_3d_output",
            );
            let depth_texture = self
                .depth_texture_cache
                .get(&depth_texture_key)
                .ok_or_else(|| anyhow!("cached depth texture {depth_texture_key} is missing"))?;
            let words = depth_3d_param_words(final_image.width, final_image.height, request);
            let pipeline = match request.target {
                RenderTarget::Preview3DExtrude => &self.depth_3d_pipelines.extrude,
                RenderTarget::Preview3DParallax => &self.depth_3d_pipelines.parallax,
                RenderTarget::Preview2D => unreachable!(),
            };
            self.render_depth_effect(
                pipeline,
                &final_image,
                &depth_texture,
                &output,
                words,
                "render_core_depth_3d",
            );
            self.texture_pool.release(final_image);
            final_size = output.size();
            final_image = output;
            artifacts.push(crate::GeneratedArtifact {
                artifact_kind: if request.time.source_kind == crate::RenderSourceKind::Temporal {
                    "depth_sequence".to_owned()
                } else {
                    "depth_map".to_owned()
                },
                storage_name,
                cache_key: depth_artifact.cache_key,
                frame_identity: resolved_frame_identity.clone(),
            });
        }

        let image = request
            .outputs
            .image_readback
            .then(|| download_image(&self.device, &self.queue, &final_image))
            .transpose()?;
        let (ascii_text, ascii_html) = if request.outputs.ascii_data {
            if let Some(capture) = latest_ascii_capture {
                readback_ascii_capture(&self.device, &self.queue, &capture)?
            } else {
                (None, None)
            }
        } else {
            (None, None)
        };
        let preview = if request.outputs.preview_surface {
            Some(RenderPreview::GpuTexture(GpuPreviewTexture {
                texture: final_image.texture,
                view: final_image.view,
                size: final_size,
            }))
        } else {
            self.texture_pool.release(final_image);
            None
        };

        Ok(RenderResult {
            preview,
            image,
            ascii_text,
            ascii_html,
            size: final_size,
            diagnostics,
            artifacts,
        })
    }
}

#[derive(Debug, Clone)]
struct ResolvedGpuAssetFrame {
    image: RgbaImage,
    frame_identity: String,
    artifact_hint: Option<crate::GeneratedArtifact>,
    source_hash: String,
    decode_ms: Option<f32>,
    frame_cache_hit_rate: Option<f32>,
    frame_cache_hit: Option<bool>,
}

fn resolve_asset_frame(
    asset: &crate::RenderAsset,
    request: &RenderRequest,
    output_size: (u32, u32),
) -> Result<ResolvedGpuAssetFrame> {
    match asset.kind {
        AssetKind::Image => {
            let image = image::open(&asset.source_path).with_context(|| {
                format!(
                    "failed to open render asset {}",
                    asset.source_path.display()
                )
            })?;
            Ok(ResolvedGpuAssetFrame {
                image: normalize_output_size(image, output_size.0, output_size.1),
                frame_identity: "still:0".to_owned(),
                artifact_hint: None,
                source_hash: asset.content_hash.clone(),
                decode_ms: None,
                frame_cache_hit_rate: None,
                frame_cache_hit: None,
            })
        }
        AssetKind::Video => {
            let cache_root = request.cache_root.clone().unwrap_or_else(|| {
                std::env::temp_dir()
                    .join("ascii-project-test-v2")
                    .join("frames")
            });
            let resolved = resolve_video_frame_cached(
                asset.path_for_interaction(request.time.interaction_mode),
                asset.preview_source_label(request.time.interaction_mode),
                &asset.content_hash,
                request.time.time_seconds,
                asset.metadata.frame_rate,
                asset.metadata.width.zip(asset.metadata.height),
                &cache_root,
            )?;
            Ok(ResolvedGpuAssetFrame {
                image: normalize_output_size(
                    DynamicImage::ImageRgba8(resolved.image.clone()),
                    output_size.0,
                    output_size.1,
                ),
                frame_identity: resolved.frame_identity.clone(),
                artifact_hint: None,
                source_hash: asset.content_hash.clone(),
                decode_ms: Some(resolved.decode_ms),
                frame_cache_hit_rate: Some(resolved.cache_hit_rate),
                frame_cache_hit: Some(resolved.cache_hit),
            })
        }
        _ => Ok(ResolvedGpuAssetFrame {
            image: RgbaImage::from_pixel(
                output_size.0.max(1),
                output_size.1.max(1),
                Rgba([15, 15, 20, 255]),
            ),
            frame_identity: "still:0".to_owned(),
            artifact_hint: None,
            source_hash: asset.content_hash.clone(),
            decode_ms: None,
            frame_cache_hit_rate: None,
            frame_cache_hit: None,
        }),
    }
}

fn resolve_depth_artifact_gpu(
    renderer: &mut GpuRenderer,
    request: &RenderRequest,
    image: &RgbaImage,
    source_hash: Option<String>,
    frame_identity: Option<String>,
) -> Result<(DepthArtifact, bool, String)> {
    let runtime_summary = renderer.depth_provider.runtime_summary();
    let source_hash =
        source_hash.unwrap_or_else(|| blake3::hash(image.as_raw()).to_hex().to_string());
    let depth_request = DepthInferenceRequest {
        asset_id: request
            .assets
            .first()
            .map(|asset| asset.asset_id.clone())
            .unwrap_or_else(|| "composition".to_owned()),
        source_hash,
        frame_identity,
        model_id: request.three_d.settings.depth_model_id.clone(),
        settings_json: serde_json::json!({
            "depth_strength": request.three_d.settings.depth_strength,
            "depth_smoothing": request.three_d.settings.depth_smoothing,
            "temporal_smoothing": request.three_d.settings.temporal_smoothing,
            "runtime_model": runtime_summary.model_id,
        })
        .to_string(),
        cache_policy: CachePolicy::PreferCache,
    };
    let cache_key = ml_core::cache_key_for_request(&depth_request);
    if let Some(cached) = renderer.depth_cache.get(&cache_key).cloned() {
        return Ok((cached, true, format!("cache/depth/depth_{}.png", cache_key)));
    }

    let cache_root = request.cache_root.clone().unwrap_or_else(|| {
        std::env::temp_dir()
            .join("ascii-project-test-v2")
            .join("depth")
    });
    let storage_name = format!("depth/depth_{}.png", cache_key);
    let storage_path = cache_root.join(&storage_name);
    if let Some(parent) = storage_path.parent() {
        fs::create_dir_all(parent)
            .with_context(|| format!("failed to create {}", parent.display()))?;
    }

    if depth_request.cache_policy == CachePolicy::PreferCache && storage_path.exists() {
        let depth_image = image::open(&storage_path)
            .with_context(|| format!("failed to open depth cache {}", storage_path.display()))?
            .to_luma8();
        let artifact = DepthArtifact {
            cache_key: cache_key.clone(),
            backend_kind: renderer.depth_provider.last_backend(),
            frame_identity: depth_request.frame_identity.clone(),
            width: depth_image.width(),
            height: depth_image.height(),
            values: depth_image
                .pixels()
                .map(|pixel| pixel[0] as f32 / 255.0)
                .collect(),
        };
        renderer
            .depth_cache
            .insert(cache_key.clone(), artifact.clone());
        return Ok((artifact, true, format!("cache/{storage_name}")));
    }

    let artifact = renderer.depth_provider.infer_depth(&depth_request, image)?;
    let depth_image = artifact_to_image(&artifact);
    depth_image
        .save(&storage_path)
        .with_context(|| format!("failed to save depth cache {}", storage_path.display()))?;
    renderer.depth_cache.insert(cache_key, artifact.clone());
    Ok((artifact, false, format!("cache/{storage_name}")))
}

fn primary_temporal_asset<'a>(request: &'a RenderRequest) -> Option<&'a crate::RenderAsset> {
    let referenced_asset_ids = request
        .composition
        .graph
        .nodes
        .iter()
        .filter_map(|node| match &node.params {
            NodeParams::AssetInput(params) => params.asset_id.as_deref(),
            _ => None,
        })
        .collect::<std::collections::HashSet<_>>();
    request.assets.iter().find(|asset| {
        referenced_asset_ids.contains(asset.asset_id.as_str()) && asset.kind == AssetKind::Video
    })
}

fn blank_canvas_image(size: (u32, u32)) -> RgbaImage {
    RgbaImage::from_pixel(size.0.max(1), size.1.max(1), Rgba([15, 15, 20, 255]))
}

fn create_compute_pipeline(
    device: &wgpu::Device,
    module: &wgpu::ShaderModule,
    entry_point: &'static str,
) -> wgpu::ComputePipeline {
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(entry_point),
        layout: None,
        module,
        entry_point: Some(entry_point),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    })
}

fn create_storage_texture(device: &wgpu::Device, label: &str, width: u32, height: u32) -> GpuImage {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: width.max(1),
            height: height.max(1),
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: GPU_TEXTURE_FORMAT,
        usage: wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::STORAGE_BINDING
            | wgpu::TextureUsages::COPY_DST
            | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());

    GpuImage {
        texture,
        view,
        width: width.max(1),
        height: height.max(1),
    }
}

fn upload_image_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    image: &RgbaImage,
    label: &str,
) -> GpuImage {
    let gpu_image = create_storage_texture(device, label, image.width(), image.height());
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &gpu_image.texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        image.as_raw(),
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(image.width() * 4),
            rows_per_image: Some(image.height()),
        },
        wgpu::Extent3d {
            width: image.width(),
            height: image.height(),
            depth_or_array_layers: 1,
        },
    );
    gpu_image
}

fn upload_gray_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    image: &GrayImage,
    label: &str,
) -> GpuImage {
    let rgba = RgbaImage::from_fn(image.width(), image.height(), |x, y| {
        let value = image.get_pixel(x, y)[0];
        Rgba([value, value, value, 255])
    });
    upload_image_texture(device, queue, &rgba, label)
}

fn copy_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    source: &GpuImage,
    destination: &GpuImage,
) {
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("render_core_copy_texture"),
    });
    encoder.copy_texture_to_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &source.texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyTextureInfo {
            texture: &destination.texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::Extent3d {
            width: source.width,
            height: source.height,
            depth_or_array_layers: 1,
        },
    );
    queue.submit(Some(encoder.finish()));
}

fn create_buffer_with_words(
    device: &wgpu::Device,
    label: &str,
    words: &[u32],
    usage: wgpu::BufferUsages,
) -> wgpu::Buffer {
    create_buffer_with_bytes(device, label, &u32s_to_bytes(words), usage)
}

fn create_buffer_with_bytes(
    device: &wgpu::Device,
    label: &str,
    bytes: &[u8],
    usage: wgpu::BufferUsages,
) -> wgpu::Buffer {
    let size = align_to(bytes.len().max(4) as u64, 4);
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage,
        mapped_at_creation: true,
    });
    {
        let mut mapped = buffer.slice(..bytes.len() as u64).get_mapped_range_mut();
        mapped.copy_from_slice(bytes);
    }
    buffer.unmap();
    buffer
}

fn download_image(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    image: &GpuImage,
) -> Result<RgbaImage> {
    let bytes_per_row = image.width * 4;
    let padded_bytes_per_row = align_to(
        bytes_per_row as u64,
        wgpu::COPY_BYTES_PER_ROW_ALIGNMENT as u64,
    ) as u32;
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("render_core_image_readback"),
        size: padded_bytes_per_row as u64 * image.height as u64,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("render_core_image_readback_encoder"),
    });
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: &image.texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded_bytes_per_row),
                rows_per_image: Some(image.height),
            },
        },
        wgpu::Extent3d {
            width: image.width,
            height: image.height,
            depth_or_array_layers: 1,
        },
    );
    queue.submit(Some(encoder.finish()));

    let bytes = read_mapped_buffer(device, &buffer)?;
    let mut packed = vec![0_u8; (image.width * image.height * 4) as usize];
    for row in 0..image.height as usize {
        let src = row * padded_bytes_per_row as usize;
        let dst = row * bytes_per_row as usize;
        packed[dst..dst + bytes_per_row as usize]
            .copy_from_slice(&bytes[src..src + bytes_per_row as usize]);
    }

    RgbaImage::from_raw(image.width, image.height, packed)
        .ok_or_else(|| anyhow!("failed to reconstruct RGBA image from GPU readback"))
}

fn readback_ascii_capture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    capture: &AsciiCapture,
) -> Result<(Option<String>, Option<String>)> {
    let cell_count = (capture.cols * capture.rows) as usize;
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("render_core_ascii_readback"),
        size: (cell_count * 16).max(16) as u64,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("render_core_ascii_readback_encoder"),
    });
    encoder.copy_buffer_to_buffer(
        &capture.buffer,
        0,
        &buffer,
        0,
        (cell_count * 16).max(16) as u64,
    );
    queue.submit(Some(encoder.finish()));

    let bytes = read_mapped_buffer(device, &buffer)?;
    let words = bytes_to_u32s(&bytes);
    let mut lines = Vec::with_capacity(capture.rows as usize);
    let mut html_lines = Vec::with_capacity(capture.rows as usize);

    for row in 0..capture.rows as usize {
        let mut line = String::with_capacity(capture.cols as usize);
        let mut html = String::new();
        for col in 0..capture.cols as usize {
            let base = (row * capture.cols as usize + col) * 4;
            let glyph = char::from_u32(words[base]).unwrap_or(' ');
            let packed = words[base + 1];
            let red = (packed & 0xff) as u8;
            let green = ((packed >> 8) & 0xff) as u8;
            let blue = ((packed >> 16) & 0xff) as u8;
            line.push(glyph);
            html.push_str(&format!(
                "<span style=\"color: rgb({},{},{});\">{}</span>",
                red, green, blue, glyph
            ));
        }
        lines.push(line);
        html_lines.push(html);
    }

    Ok((
        Some(lines.join("\n")),
        Some(format!(
            "<pre style=\"background:#08080a;color:#f0f0f0;padding:16px;line-height:1;\">{}</pre>",
            html_lines.join("<br/>")
        )),
    ))
}

fn read_mapped_buffer(device: &wgpu::Device, buffer: &wgpu::Buffer) -> Result<Vec<u8>> {
    let (sender, receiver) = mpsc::channel();
    buffer
        .slice(..)
        .map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
    device
        .poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        })
        .map_err(|_| RenderError::ReadbackFailed)?;
    receiver
        .recv()
        .map_err(|_| RenderError::ReadbackFailed)?
        .map_err(|_| RenderError::ReadbackFailed)?;
    let data = buffer.slice(..).get_mapped_range().to_vec();
    buffer.unmap();
    Ok(data)
}

fn build_glyph_rows() -> Vec<u32> {
    let mut rows = vec![0_u32; 256 * 8];
    for code in 0_u32..=255 {
        let character = char::from_u32(code).unwrap_or(' ');
        if let Some(bitmap) = BASIC_FONTS.get(character) {
            for (row_index, row_bits) in bitmap.iter().enumerate() {
                rows[(code as usize * 8) + row_index] = *row_bits as u32;
            }
        }
    }
    rows
}

fn base_param_words(width: u32, height: u32) -> [u32; PARAM_WORDS] {
    let mut words = [0_u32; PARAM_WORDS];
    words[0] = width;
    words[1] = height;
    words
}

fn glitch_param_words(width: u32, height: u32, params: &GlitchParams) -> [u32; PARAM_WORDS] {
    let mut words = base_param_words(width, height);
    words[10] = params.intensity.to_bits();
    words[11] = params.scanline_jitter.to_bits();
    words[13] = params.seed as u32;
    words[14] = (params.seed >> 32) as u32;
    words
}

fn depth_3d_param_words(width: u32, height: u32, request: &RenderRequest) -> [u32; PARAM_WORDS] {
    let camera = request.three_d.camera;
    let settings = &request.three_d.settings;
    let mut words = base_param_words(width, height);
    words[2] = camera.yaw.to_bits();
    words[3] = camera.pitch.to_bits();
    words[4] = camera.distance.to_bits();
    words[5] = camera.pan_x.to_bits();
    words[6] = camera.pan_y.to_bits();
    words[7] = settings.depth_strength.to_bits();
    words[8] = settings.extrude_scale.to_bits();
    words[9] = settings.parallax_layers.max(1);
    words[10] = settings.temporal_smoothing.to_bits();
    words[11] = settings.depth_smoothing.to_bits();
    words
}

fn pixel_sort_param_words(width: u32, height: u32, params: &PixelSortParams) -> [u32; PARAM_WORDS] {
    let mut words = base_param_words(width, height);
    words[4] = params.max_span.clamp(2, MAX_PIXEL_SORT_SPAN);
    words[5] = params_mode_code(params.sort_metric);
    words[6] = params_key_code(params.gate_metric);
    words[7] = is_vertical(params.direction) as u32;
    words[12] = params.threshold.to_bits();
    words
}

fn params_mode_code(mode: PixelSortSortMetric) -> u32 {
    match mode {
        PixelSortSortMetric::Luma => 0,
        PixelSortSortMetric::Hue => 1,
    }
}

fn params_key_code(key: PixelSortGateMetric) -> u32 {
    match key {
        PixelSortGateMetric::Brightness => 0,
        PixelSortGateMetric::Saturation => 1,
        PixelSortGateMetric::Edges => 0,
    }
}

fn ascii_color_mode_code(mode: AsciiColorMode) -> u32 {
    match mode {
        AsciiColorMode::Monochrome => 0,
        AsciiColorMode::SourceColor => 1,
    }
}

fn u32s_to_bytes(words: &[u32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for word in words {
        bytes.extend_from_slice(&word.to_le_bytes());
    }
    bytes
}

fn bytes_to_u32s(bytes: &[u8]) -> Vec<u32> {
    bytes
        .chunks_exact(4)
        .map(|chunk| u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect()
}

fn align_to(value: u64, alignment: u64) -> u64 {
    value.div_ceil(alignment) * alignment
}

fn div_ceil(value: u32, divisor: u32) -> u32 {
    value.div_ceil(divisor)
}

pub fn create_headless_bridge_for_tests() -> Result<Option<GpuRenderBridge>> {
    let instance = wgpu::Instance::default();
    let adapter = match pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::LowPower,
        compatible_surface: None,
        force_fallback_adapter: false,
    })) {
        Ok(adapter) => adapter,
        Err(_) => return Ok(None),
    };
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("render_core_test_device"),
        required_features: wgpu::Features::empty(),
        required_limits: wgpu::Limits::downlevel_defaults(),
        experimental_features: wgpu::ExperimentalFeatures::disabled(),
        memory_hints: wgpu::MemoryHints::Performance,
        trace: wgpu::Trace::Off,
    }))?;

    Ok(Some(GpuRenderBridge {
        device,
        queue,
        target_format: GPU_TEXTURE_FORMAT,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        CpuRenderer, RenderAsset, RenderInteractionMode, RenderOutputs, RenderQuality,
        RenderSourceKind, RenderTimeContext, ThreeDRenderContext,
    };
    use image::{ImageBuffer, Rgba};
    use media_core::AssetKind;
    use project_core::{
        AsciiCharset, AsciiColorMode, AssetInputParams, ChromaticShiftParams, CompositionRecord,
        Direction2D, EdgeSpec, GraphDocument, NodeSpec, OutputDefaults, PixelSortGateMetric,
        PixelSortSortMetric, StreakParams, ThreeDSettings, ViewTransform,
    };
    use tempfile::tempdir;

    #[test]
    fn graph_compilation_orders_dependencies_before_output() {
        let (composition, _) = mixed_chain_composition();
        let compiled = compile_graph(&composition.graph, RenderTarget::Preview2D).unwrap();
        let ordered_ids = compiled
            .ordered_nodes
            .iter()
            .map(|node| node.id.as_str())
            .collect::<Vec<_>>();

        assert_eq!(
            ordered_ids,
            vec![
                "node_asset",
                "node_chromatic",
                "node_glitch",
                "node_ascii",
                "node_preview"
            ]
        );
    }

    #[test]
    fn gpu_matches_cpu_for_each_effect() {
        for node in [
            effect_node_pixel_sort(),
            effect_node_ascii(),
            effect_node_chromatic(),
            effect_node_streak(),
            effect_node_glitch(),
        ] {
            let label = format!("{:?}", node.kind);
            let (composition, asset_id) = single_effect_composition(node);
            assert_gpu_matches_cpu(
                &label,
                composition,
                asset_id,
                RenderOutputs {
                    preview_surface: false,
                    image_readback: true,
                    ascii_data: true,
                },
            );
        }
    }

    #[test]
    fn gpu_matches_cpu_for_mixed_chain() {
        let (composition, asset_id) = mixed_chain_composition();
        assert_gpu_matches_cpu(
            "mixed_chain",
            composition,
            asset_id,
            RenderOutputs {
                preview_surface: false,
                image_readback: true,
                ascii_data: true,
            },
        );
    }

    fn assert_gpu_matches_cpu(
        label: &str,
        composition: CompositionRecord,
        asset_id: String,
        outputs: RenderOutputs,
    ) {
        let Some(bridge) = create_headless_bridge_for_tests().unwrap() else {
            return;
        };

        let temp = tempdir().unwrap();
        let path = temp.path().join("asset.png");
        sample_image().save(&path).unwrap();
        let request = RenderRequest {
            composition,
            sequence: None,
            assets: vec![RenderAsset {
                asset_id,
                kind: AssetKind::Image,
                source_path: path,
                preview_path: None,
                content_hash: "gpu_test_hash".to_owned(),
                metadata: Default::default(),
            }],
            target: RenderTarget::Preview2D,
            time: RenderTimeContext {
                time_seconds: 0.0,
                frame_index: 0,
                source_kind: RenderSourceKind::Still,
                interaction_mode: RenderInteractionMode::Settled,
            },
            quality: RenderQuality::Final,
            output_size: Some((96, 64)),
            outputs,
            cache_root: Some(temp.path().join("cache")),
            three_d: ThreeDRenderContext {
                camera: Default::default(),
                settings: ThreeDSettings::default(),
            },
        };

        let mut cpu = CpuRenderer::default();
        let mut gpu = GpuRenderer::new(bridge).unwrap();
        let cpu_result = cpu.render(&request).unwrap();
        let gpu_result = gpu.render(&request).unwrap();
        let max_delta = if label == "PixelSort" { 16 } else { 4 };

        match (&cpu_result.image, &gpu_result.image) {
            (Some(cpu_image), Some(gpu_image)) => {
                assert_images_close(label, cpu_image, gpu_image, max_delta)
            }
            (None, None) => {}
            _ => panic!("CPU/GPU image outputs disagreed on presence"),
        }
        assert_eq!(cpu_result.ascii_text, gpu_result.ascii_text, "{label}");
        assert_eq!(cpu_result.ascii_html, gpu_result.ascii_html, "{label}");
    }

    fn assert_images_close(label: &str, left: &RgbaImage, right: &RgbaImage, max_delta: u8) {
        assert_eq!(left.dimensions(), right.dimensions());
        for (left_pixel, right_pixel) in left.pixels().zip(right.pixels()) {
            for channel in 0..4 {
                let delta = left_pixel[channel].abs_diff(right_pixel[channel]);
                assert!(
                    delta <= max_delta,
                    "[{}] channel delta {} exceeded tolerance {} (left={}, right={})",
                    label,
                    delta,
                    max_delta,
                    left_pixel[channel],
                    right_pixel[channel]
                );
            }
        }
    }

    fn single_effect_composition(effect: NodeSpec) -> (CompositionRecord, String) {
        let asset_id = "asset_primary".to_owned();
        let asset_node_id = "node_asset".to_owned();
        let preview_node_id = "node_preview".to_owned();
        let graph = GraphDocument {
            version: 1,
            view: ViewTransform::default(),
            nodes: vec![
                NodeSpec {
                    id: preview_node_id.clone(),
                    kind: NodeKind::PreviewOutput,
                    params: NodeParams::Output,
                    enabled: true,
                    position: [600.0, 0.0],
                },
                effect.clone(),
                NodeSpec {
                    id: asset_node_id.clone(),
                    kind: NodeKind::AssetInput,
                    params: NodeParams::AssetInput(AssetInputParams {
                        asset_id: Some(asset_id.clone()),
                    }),
                    enabled: true,
                    position: [0.0, 0.0],
                },
            ],
            edges: vec![
                EdgeSpec {
                    from_node: asset_node_id,
                    from_socket: "image".to_owned(),
                    to_node: effect.id.clone(),
                    to_socket: "image".to_owned(),
                },
                EdgeSpec {
                    from_node: effect.id,
                    from_socket: "image".to_owned(),
                    to_node: preview_node_id,
                    to_socket: "image".to_owned(),
                },
            ],
        };
        (composition_record(graph), asset_id)
    }

    fn mixed_chain_composition() -> (CompositionRecord, String) {
        let asset_id = "asset_primary".to_owned();
        let graph = GraphDocument {
            version: 1,
            view: ViewTransform::default(),
            nodes: vec![
                NodeSpec {
                    id: "node_preview".to_owned(),
                    kind: NodeKind::PreviewOutput,
                    params: NodeParams::Output,
                    enabled: true,
                    position: [800.0, 0.0],
                },
                effect_node_ascii(),
                effect_node_glitch(),
                effect_node_chromatic(),
                NodeSpec {
                    id: "node_asset".to_owned(),
                    kind: NodeKind::AssetInput,
                    params: NodeParams::AssetInput(AssetInputParams {
                        asset_id: Some(asset_id.clone()),
                    }),
                    enabled: true,
                    position: [0.0, 0.0],
                },
            ],
            edges: vec![
                EdgeSpec {
                    from_node: "node_asset".to_owned(),
                    from_socket: "image".to_owned(),
                    to_node: "node_chromatic".to_owned(),
                    to_socket: "image".to_owned(),
                },
                EdgeSpec {
                    from_node: "node_chromatic".to_owned(),
                    from_socket: "image".to_owned(),
                    to_node: "node_glitch".to_owned(),
                    to_socket: "image".to_owned(),
                },
                EdgeSpec {
                    from_node: "node_glitch".to_owned(),
                    from_socket: "image".to_owned(),
                    to_node: "node_ascii".to_owned(),
                    to_socket: "image".to_owned(),
                },
                EdgeSpec {
                    from_node: "node_ascii".to_owned(),
                    from_socket: "image".to_owned(),
                    to_node: "node_preview".to_owned(),
                    to_socket: "image".to_owned(),
                },
            ],
        };
        (composition_record(graph), asset_id)
    }

    fn composition_record(graph: GraphDocument) -> CompositionRecord {
        CompositionRecord {
            id: "composition_main".to_owned(),
            name: "Comp".to_owned(),
            graph,
            output_defaults: OutputDefaults {
                width: 96,
                height: 64,
                fps: 30,
                render_target: RenderTarget::Preview2D,
            },
            three_d: ThreeDSettings::default(),
            created_at: "2026-04-15T00:00:00Z".to_owned(),
            updated_at: "2026-04-15T00:00:00Z".to_owned(),
        }
    }

    fn effect_node_pixel_sort() -> NodeSpec {
        NodeSpec {
            id: "node_pixel_sort".to_owned(),
            kind: NodeKind::PixelSort,
            params: NodeParams::PixelSort(PixelSortParams {
                threshold: 0.35,
                max_span: 24,
                direction: Direction2D::from_angle(90.0),
                sort_metric: PixelSortSortMetric::Luma,
                gate_metric: PixelSortGateMetric::Brightness,
                ..PixelSortParams::default()
            }),
            enabled: true,
            position: [200.0, 0.0],
        }
    }

    fn effect_node_ascii() -> NodeSpec {
        NodeSpec {
            id: "node_ascii".to_owned(),
            kind: NodeKind::Ascii,
            params: NodeParams::Ascii(AsciiParams {
                glyph_width: 8,
                glyph_height: 8,
                charset: AsciiCharset::Classic,
                color_mode: AsciiColorMode::SourceColor,
                invert: false,
                ..AsciiParams::default()
            }),
            enabled: true,
            position: [200.0, 0.0],
        }
    }

    fn effect_node_chromatic() -> NodeSpec {
        NodeSpec {
            id: "node_chromatic".to_owned(),
            kind: NodeKind::ChromaticShift,
            params: NodeParams::ChromaticShift(ChromaticShiftParams {
                amount: 4.0,
                angle: Direction2D::from_angle(30.0),
            }),
            enabled: true,
            position: [200.0, 0.0],
        }
    }

    fn effect_node_streak() -> NodeSpec {
        NodeSpec {
            id: "node_streak".to_owned(),
            kind: NodeKind::Streak,
            params: NodeParams::Streak(StreakParams {
                length: 12,
                attenuation: 0.82,
                direction: Direction2D::from_angle(180.0),
            }),
            enabled: true,
            position: [200.0, 0.0],
        }
    }

    fn effect_node_glitch() -> NodeSpec {
        NodeSpec {
            id: "node_glitch".to_owned(),
            kind: NodeKind::Glitch,
            params: NodeParams::Glitch(GlitchParams {
                intensity: 0.45,
                scanline_jitter: 0.5,
                seed: 1337,
            }),
            enabled: true,
            position: [200.0, 0.0],
        }
    }

    fn sample_image() -> RgbaImage {
        ImageBuffer::from_fn(96, 64, |x, y| {
            let r = ((x as f32 / 96.0) * 255.0) as u8;
            let g = ((y as f32 / 64.0) * 255.0) as u8;
            let b = (((x * 3 + y * 5) as f32 / 600.0) * 255.0) as u8;
            Rgba([r, g, b, 255])
        })
    }
}
