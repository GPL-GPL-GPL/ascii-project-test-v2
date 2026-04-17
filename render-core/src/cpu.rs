use crate::{
    CompiledGraph, DepthPrepResult, GeneratedArtifact, RenderDiagnostics, RenderPreview,
    RenderRequest, RenderResult, RenderSourceKind, RendererBackend, compile_graph,
    effective_output_size, primary_input_node_id,
};
use anyhow::{Context, Result, anyhow};
use font8x8::{BASIC_FONTS, UnicodeFonts};
use image::{
    DynamicImage, ImageBuffer, Pixel, Rgba, RgbaImage,
    imageops::{FilterType, blur, resize},
};
use media_core::{AssetKind, resolve_video_frame_cached};
use ml_core::{
    CachePolicy, DepthArtifact, DepthInferenceRequest, DepthModelSpec, DepthProvider,
    HybridDepthProvider, artifact_to_image, image_to_artifact,
};
use project_core::{
    AsciiBackgroundMode, AsciiCharset, AsciiColorMode, AsciiPaletteMode, AsciiParams,
    ChromaticShiftParams, Direction2D, GlitchParams, NodeKind, NodeParams, OutputDefaults,
    PixelSortGateMetric, PixelSortParams, PixelSortSegmentation, PixelSortSortMetric, RenderTarget,
    StreakParams,
};
use std::{collections::HashMap, fs};

#[derive(Debug, Clone)]
struct CachedNodeOutput {
    image: RgbaImage,
    ascii_text: Option<String>,
    ascii_html: Option<String>,
}

#[derive(Debug, Clone)]
struct ResolvedAssetFrame {
    image: RgbaImage,
    frame_identity: String,
    source_hash: String,
    artifact_hint: Option<GeneratedArtifact>,
    decode_ms: Option<f32>,
    frame_cache_hit_rate: Option<f32>,
    frame_cache_hit: Option<bool>,
}

#[derive(Debug)]
pub struct CpuRenderer {
    node_cache: HashMap<String, CachedNodeOutput>,
    depth_cache: HashMap<String, DepthArtifact>,
    depth_provider: HybridDepthProvider,
}

impl Default for CpuRenderer {
    fn default() -> Self {
        Self {
            node_cache: HashMap::new(),
            depth_cache: HashMap::new(),
            depth_provider: HybridDepthProvider::new(DepthModelSpec {
                model_id: "depth-small".to_owned(),
                model_path: None,
                provider_preference: Some("directml".to_owned()),
            }),
        }
    }
}

impl CpuRenderer {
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

        let resolved = resolve_render_asset(
            asset,
            &prep_request,
            (
                prep_request.composition.output_defaults.width,
                prep_request.composition.output_defaults.height,
            ),
        )?;
        let depth_request = DepthInferenceRequest {
            asset_id: asset.asset_id.clone(),
            source_hash: asset.content_hash.clone(),
            frame_identity: Some(resolved.frame_identity.clone()),
            model_id: prep_request.three_d.settings.depth_model_id.clone(),
            settings_json: serde_json::json!({
                "depth_strength": prep_request.three_d.settings.depth_strength,
                "depth_smoothing": prep_request.three_d.settings.depth_smoothing,
                "temporal_smoothing": prep_request.three_d.settings.temporal_smoothing,
            })
            .to_string(),
            cache_policy: CachePolicy::PreferCache,
        };
        let (artifact, cache_hit, _) =
            resolve_depth_artifact(self, &prep_request, &depth_request, &resolved.image)?;
        Ok(DepthPrepResult {
            frame_index,
            frame_identity: Some(resolved.frame_identity),
            cache_hit,
            depth_backend: Some(artifact.backend_kind),
            frame_ms: prep_started.elapsed().as_secs_f32() * 1000.0,
        })
    }
}

impl RendererBackend for CpuRenderer {
    fn backend_name(&self) -> &'static str {
        "cpu-runtime"
    }

    fn compile_graph(&self, request: &RenderRequest) -> Result<CompiledGraph> {
        compile_graph(&request.composition.graph, request.target)
    }

    fn render(&mut self, request: &RenderRequest) -> Result<RenderResult> {
        let compiled = self.compile_graph(request)?;
        execute_cpu_graph(self, request, &compiled)
    }
}

fn execute_cpu_graph(
    renderer: &mut CpuRenderer,
    request: &RenderRequest,
    compiled: &CompiledGraph,
) -> Result<RenderResult> {
    let asset_map = request
        .assets
        .iter()
        .map(|asset| (asset.asset_id.as_str(), asset))
        .collect::<HashMap<_, _>>();

    let mut outputs = HashMap::<String, CachedNodeOutput>::new();
    let mut output_size = effective_output_size(request, &request.composition.output_defaults);
    let mut resolved_frame_identity = None;
    let mut resolved_source_hash = None;
    let mut resolved_preview_source = None;
    let mut resolved_decode_ms = None;
    let mut resolved_frame_cache_hit_rate = None;
    let mut resolved_frame_cache_hit = None;
    let mut artifacts = Vec::<GeneratedArtifact>::new();

    for node in &compiled.ordered_nodes {
        if !node.enabled {
            continue;
        }

        match (&node.kind, &node.params) {
            (NodeKind::AssetInput, NodeParams::AssetInput(params)) => {
                let asset_id = params.asset_id.as_deref().ok_or_else(|| {
                    anyhow!("asset input node {} is missing an asset id", node.id)
                })?;
                let asset = asset_map
                    .get(asset_id)
                    .copied()
                    .ok_or_else(|| crate::RenderError::MissingAsset(asset_id.to_owned()))?;
                resolved_preview_source = Some(
                    asset
                        .preview_source_label(request.time.interaction_mode)
                        .to_owned(),
                );
                let cache_key = hash_payload(&[
                    "asset-input",
                    &node.id,
                    &asset.asset_id,
                    &asset.content_hash,
                    &request.time.frame_index.to_string(),
                    &format!("{:?}", request.time.interaction_mode),
                    &format!("{}x{}", output_size.0, output_size.1),
                ]);
                let resolved = if let Some(cached) = renderer.node_cache.get(&cache_key) {
                    CachedNodeOutput {
                        image: cached.image.clone(),
                        ascii_text: None,
                        ascii_html: None,
                    }
                } else {
                    let resolved = resolve_render_asset(asset, request, output_size)?;
                    resolved_frame_identity = Some(resolved.frame_identity.clone());
                    resolved_source_hash = Some(resolved.source_hash.clone());
                    resolved_decode_ms = resolved.decode_ms;
                    resolved_frame_cache_hit_rate = resolved.frame_cache_hit_rate;
                    resolved_frame_cache_hit = resolved.frame_cache_hit;
                    if let Some(artifact) = resolved.artifact_hint.clone() {
                        artifacts.push(artifact);
                    }
                    let cached = CachedNodeOutput {
                        image: resolved.image.clone(),
                        ascii_text: None,
                        ascii_html: None,
                    };
                    renderer
                        .node_cache
                        .insert(cache_key.clone(), cached.clone());
                    cached
                };
                output_size = (resolved.image.width(), resolved.image.height());
                outputs.insert(node.id.clone(), resolved);
            }
            (NodeKind::PixelSort, NodeParams::PixelSort(params)) => {
                let upstream = primary_input_node_id(&request.composition.graph, &node.id)?;
                let input = outputs
                    .get(&upstream)
                    .cloned()
                    .ok_or_else(|| anyhow!("upstream node {upstream} has no rendered image"))?;
                let cache_key = hash_payload(&[
                    "pixel-sort",
                    &node.id,
                    &upstream,
                    &format!("{params:?}"),
                    &request.time.frame_index.to_string(),
                ]);
                let output = renderer
                    .node_cache
                    .get(&cache_key)
                    .cloned()
                    .unwrap_or_else(|| {
                        let output = CachedNodeOutput {
                            image: apply_pixel_sort(&input.image, params),
                            ascii_text: None,
                            ascii_html: None,
                        };
                        renderer.node_cache.insert(cache_key, output.clone());
                        output
                    });
                output_size = (output.image.width(), output.image.height());
                outputs.insert(node.id.clone(), output);
            }
            (NodeKind::Ascii, NodeParams::Ascii(params)) => {
                let upstream = primary_input_node_id(&request.composition.graph, &node.id)?;
                let input = outputs
                    .get(&upstream)
                    .cloned()
                    .ok_or_else(|| anyhow!("upstream node {upstream} has no rendered image"))?;
                let cache_key = hash_payload(&[
                    "ascii",
                    &node.id,
                    &upstream,
                    &format!("{params:?}"),
                    &request.time.frame_index.to_string(),
                ]);
                let output = renderer
                    .node_cache
                    .get(&cache_key)
                    .cloned()
                    .unwrap_or_else(|| {
                        let ascii = apply_ascii(&input.image, params);
                        let output = CachedNodeOutput {
                            image: ascii.image,
                            ascii_text: Some(ascii.text),
                            ascii_html: Some(ascii.html),
                        };
                        renderer.node_cache.insert(cache_key, output.clone());
                        output
                    });
                output_size = (output.image.width(), output.image.height());
                outputs.insert(node.id.clone(), output);
            }
            (NodeKind::ChromaticShift, NodeParams::ChromaticShift(params)) => {
                let output = transform_image_node(renderer, request, node, &outputs, |image| {
                    apply_chromatic_shift(image, params)
                })?;
                output_size = (output.image.width(), output.image.height());
                outputs.insert(node.id.clone(), output);
            }
            (NodeKind::Streak, NodeParams::Streak(params)) => {
                let output = transform_image_node(renderer, request, node, &outputs, |image| {
                    apply_streak(image, params)
                })?;
                output_size = (output.image.width(), output.image.height());
                outputs.insert(node.id.clone(), output);
            }
            (NodeKind::Glitch, NodeParams::Glitch(params)) => {
                let output = transform_image_node(renderer, request, node, &outputs, |image| {
                    apply_glitch(image, params)
                })?;
                output_size = (output.image.width(), output.image.height());
                outputs.insert(node.id.clone(), output);
            }
            (NodeKind::PreviewOutput | NodeKind::DepthOutput | NodeKind::ThreeDOutput, _) => {
                if let Ok(upstream) = primary_input_node_id(&request.composition.graph, &node.id) {
                    let input = outputs
                        .get(&upstream)
                        .cloned()
                        .ok_or_else(|| anyhow!("upstream node {upstream} has no rendered image"))?;
                    output_size = (input.image.width(), input.image.height());
                    outputs.insert(node.id.clone(), input);
                } else {
                    outputs.insert(
                        node.id.clone(),
                        CachedNodeOutput {
                            image: blank_canvas(output_size, &request.composition.output_defaults),
                            ascii_text: None,
                            ascii_html: None,
                        },
                    );
                }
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

    let final_output = outputs
        .get(&compiled.output_node_id)
        .cloned()
        .unwrap_or_else(|| CachedNodeOutput {
            image: blank_canvas(output_size, &request.composition.output_defaults),
            ascii_text: None,
            ascii_html: None,
        });

    let (final_image, diagnostics, depth_artifact) = finalize_target(
        renderer,
        request,
        &final_output.image,
        resolved_source_hash,
        resolved_frame_identity,
        resolved_preview_source,
        resolved_decode_ms,
        resolved_frame_cache_hit_rate,
        resolved_frame_cache_hit,
    )?;
    if let Some(artifact) = depth_artifact {
        artifacts.push(artifact);
    }

    let preview = request
        .outputs
        .preview_surface
        .then(|| RenderPreview::CpuImage(final_image.clone()));
    let image = request.outputs.image_readback.then_some(final_image);

    Ok(RenderResult {
        preview,
        image,
        ascii_text: if request.outputs.ascii_data {
            final_output.ascii_text
        } else {
            None
        },
        ascii_html: if request.outputs.ascii_data {
            final_output.ascii_html
        } else {
            None
        },
        size: [output_size.0, output_size.1],
        diagnostics,
        artifacts,
    })
}

fn transform_image_node(
    renderer: &mut CpuRenderer,
    request: &RenderRequest,
    node: &project_core::NodeSpec,
    outputs: &HashMap<String, CachedNodeOutput>,
    transform: impl Fn(&RgbaImage) -> RgbaImage,
) -> Result<CachedNodeOutput> {
    let upstream = primary_input_node_id(&request.composition.graph, &node.id)?;
    let input = outputs
        .get(&upstream)
        .cloned()
        .ok_or_else(|| anyhow!("upstream node {upstream} has no rendered image"))?;
    let cache_key = hash_payload(&[
        "image-transform",
        &node.id,
        &upstream,
        &format!("{:?}", node.params),
        &request.time.frame_index.to_string(),
    ]);
    Ok(renderer
        .node_cache
        .get(&cache_key)
        .cloned()
        .unwrap_or_else(|| {
            let output = CachedNodeOutput {
                image: transform(&input.image),
                ascii_text: None,
                ascii_html: None,
            };
            renderer.node_cache.insert(cache_key, output.clone());
            output
        }))
}

fn resolve_render_asset(
    asset: &crate::RenderAsset,
    request: &RenderRequest,
    output_size: (u32, u32),
) -> Result<ResolvedAssetFrame> {
    match asset.kind {
        AssetKind::Image => {
            let image = image::open(&asset.source_path).with_context(|| {
                format!(
                    "failed to open render asset {}",
                    asset.source_path.display()
                )
            })?;
            let normalized = normalize_output_size(image, output_size.0, output_size.1);
            Ok(ResolvedAssetFrame {
                image: normalized,
                frame_identity: "still:0".to_owned(),
                source_hash: asset.content_hash.clone(),
                artifact_hint: None,
                decode_ms: None,
                frame_cache_hit_rate: None,
                frame_cache_hit: None,
            })
        }
        AssetKind::Video => {
            let selected_path = asset.path_for_interaction(request.time.interaction_mode);
            let cache_root = request.cache_root.clone().unwrap_or_else(|| {
                std::env::temp_dir()
                    .join("ascii-project-test-v2")
                    .join("frames")
            });
            let resolved = resolve_video_frame_cached(
                selected_path,
                asset.preview_source_label(request.time.interaction_mode),
                &asset.content_hash,
                request.time.time_seconds,
                asset.metadata.frame_rate,
                asset.metadata.width.zip(asset.metadata.height),
                &cache_root,
            )?;
            let normalized = normalize_output_size(
                DynamicImage::ImageRgba8(resolved.image.clone()),
                output_size.0,
                output_size.1,
            );
            Ok(ResolvedAssetFrame {
                image: normalized,
                frame_identity: resolved.frame_identity.clone(),
                source_hash: asset.content_hash.clone(),
                artifact_hint: None,
                decode_ms: Some(resolved.decode_ms),
                frame_cache_hit_rate: Some(resolved.cache_hit_rate),
                frame_cache_hit: Some(resolved.cache_hit),
            })
        }
        _ => Ok(ResolvedAssetFrame {
            image: blank_canvas(output_size, &request.composition.output_defaults),
            frame_identity: "still:0".to_owned(),
            source_hash: asset.content_hash.clone(),
            artifact_hint: None,
            decode_ms: None,
            frame_cache_hit_rate: None,
            frame_cache_hit: None,
        }),
    }
}

fn finalize_target(
    renderer: &mut CpuRenderer,
    request: &RenderRequest,
    image: &RgbaImage,
    source_hash: Option<String>,
    frame_identity: Option<String>,
    preview_source: Option<String>,
    decode_ms: Option<f32>,
    frame_cache_hit_rate: Option<f32>,
    frame_cache_hit: Option<bool>,
) -> Result<(RgbaImage, RenderDiagnostics, Option<GeneratedArtifact>)> {
    let mut diagnostics = RenderDiagnostics {
        backend_name: "cpu-runtime".to_owned(),
        interaction_mode: request.time.interaction_mode,
        frame_identity: frame_identity.clone(),
        preview_source,
        decode_ms,
        frame_cache_hit_rate,
        frame_cache_hit,
        ..RenderDiagnostics::default()
    };

    match request.target {
        RenderTarget::Preview2D => Ok((image.clone(), diagnostics, None)),
        RenderTarget::Preview3DExtrude | RenderTarget::Preview3DParallax => {
            let runtime_summary = renderer.depth_provider.runtime_summary();
            diagnostics.depth_runtime = Some(runtime_summary.short_label());
            diagnostics.depth_model_path = runtime_summary
                .model_path
                .as_ref()
                .map(|path| path.display().to_string());
            let source_hash = source_hash.unwrap_or_else(|| hash_image(image));
            let depth_request = DepthInferenceRequest {
                asset_id: request
                    .assets
                    .first()
                    .map(|asset| asset.asset_id.clone())
                    .unwrap_or_else(|| "composition".to_owned()),
                source_hash: source_hash.clone(),
                frame_identity: frame_identity.clone(),
                model_id: request.three_d.settings.depth_model_id.clone(),
                settings_json: serde_json::json!({
                    "depth_strength": request.three_d.settings.depth_strength,
                    "depth_smoothing": request.three_d.settings.depth_smoothing,
                    "temporal_smoothing": request.three_d.settings.temporal_smoothing,
                })
                .to_string(),
                cache_policy: CachePolicy::PreferCache,
            };

            let temporal_asset = request
                .assets
                .iter()
                .find(|asset| asset.content_hash == source_hash && asset.kind == AssetKind::Video);
            let (depth_artifact, cache_hit, storage_name, depth_frame_identity) =
                if request.time.source_kind == RenderSourceKind::Temporal {
                    if let Some(asset) = temporal_asset {
                        resolve_temporal_depth_artifact(
                            renderer,
                            request,
                            asset,
                            &depth_request,
                            image,
                        )?
                    } else {
                        let (artifact, hit, storage_name) =
                            resolve_depth_artifact(renderer, request, &depth_request, image)?;
                        (
                            artifact,
                            hit,
                            storage_name,
                            depth_request.frame_identity.clone(),
                        )
                    }
                } else {
                    let (artifact, hit, storage_name) =
                        resolve_depth_artifact(renderer, request, &depth_request, image)?;
                    (
                        artifact,
                        hit,
                        storage_name,
                        depth_request.frame_identity.clone(),
                    )
                };
            diagnostics.depth_backend = Some(depth_artifact.backend_kind);
            diagnostics.depth_cache_key = Some(depth_artifact.cache_key.clone());
            diagnostics.depth_cache_hit = cache_hit;
            diagnostics.depth_frame_identity = depth_frame_identity.clone();

            let transformed = match request.target {
                RenderTarget::Preview3DExtrude => apply_depth_extrude(
                    image,
                    &depth_artifact,
                    request.three_d.camera,
                    request.three_d.settings.clone(),
                ),
                RenderTarget::Preview3DParallax => apply_depth_parallax(
                    image,
                    &depth_artifact,
                    request.three_d.camera,
                    request.three_d.settings.clone(),
                ),
                RenderTarget::Preview2D => unreachable!(),
            };

            let artifact_kind = match request.time.source_kind {
                RenderSourceKind::Still => "depth_map",
                RenderSourceKind::Temporal => "depth_sequence",
            };

            Ok((
                transformed,
                diagnostics,
                Some(GeneratedArtifact {
                    artifact_kind: artifact_kind.to_owned(),
                    storage_name,
                    cache_key: depth_artifact.cache_key,
                    frame_identity,
                }),
            ))
        }
    }
}

fn resolve_depth_artifact(
    renderer: &mut CpuRenderer,
    request: &RenderRequest,
    depth_request: &DepthInferenceRequest,
    image: &RgbaImage,
) -> Result<(DepthArtifact, bool, String)> {
    if let Some(cached) = renderer
        .depth_cache
        .get(&ml_core::cache_key_for_request(depth_request))
        .cloned()
    {
        let storage_name = format!("cache/depth/depth_{}.png", cached.cache_key);
        return Ok((cached, true, storage_name));
    }

    let cache_root = request.cache_root.clone().unwrap_or_else(|| {
        std::env::temp_dir()
            .join("ascii-project-test-v2")
            .join("depth")
    });
    let storage_name = format!(
        "depth/depth_{}.png",
        ml_core::cache_key_for_request(depth_request)
    );
    let storage_path = cache_root.join(&storage_name);
    if let Some(parent) = storage_path.parent() {
        fs::create_dir_all(parent)
            .with_context(|| format!("failed to create {}", parent.display()))?;
    }

    if depth_request.cache_policy == CachePolicy::PreferCache && storage_path.exists() {
        let depth_image = image::open(&storage_path)
            .with_context(|| format!("failed to open depth cache {}", storage_path.display()))?
            .to_luma8();
        let artifact = image_to_artifact(
            depth_request,
            renderer.depth_provider.last_backend(),
            &depth_image,
        );
        renderer
            .depth_cache
            .insert(artifact.cache_key.clone(), artifact.clone());
        return Ok((artifact, true, format!("cache/{storage_name}")));
    }

    let artifact = renderer.depth_provider.infer_depth(depth_request, image)?;
    let depth_image = artifact_to_image(&artifact);
    depth_image
        .save(&storage_path)
        .with_context(|| format!("failed to save depth cache {}", storage_path.display()))?;
    renderer
        .depth_cache
        .insert(artifact.cache_key.clone(), artifact.clone());
    Ok((artifact, false, format!("cache/{storage_name}")))
}

fn resolve_temporal_depth_artifact(
    renderer: &mut CpuRenderer,
    request: &RenderRequest,
    asset: &crate::RenderAsset,
    depth_request: &DepthInferenceRequest,
    current_image: &RgbaImage,
) -> Result<(DepthArtifact, bool, String, Option<String>)> {
    let stride = video_sampling_stride(request.three_d.settings.video_sampling);
    if stride <= 1 {
        let (artifact, cache_hit, storage_name) =
            resolve_depth_artifact(renderer, request, depth_request, current_image)?;
        return Ok((
            artifact,
            cache_hit,
            storage_name,
            depth_request.frame_identity.clone(),
        ));
    }

    let fps = asset.metadata.frame_rate.unwrap_or(30.0).max(1.0);
    let max_frame_index = max_video_frame_index(asset);
    let current_frame_index =
        parse_frame_identity(depth_request.frame_identity.as_deref().unwrap_or_default())
            .unwrap_or(request.time.frame_index)
            .min(max_frame_index);
    let previous_sample = (current_frame_index / stride) * stride;
    let next_sample = previous_sample.saturating_add(stride).min(max_frame_index);
    let nearest_sample = if next_sample == previous_sample {
        previous_sample
    } else if current_frame_index - previous_sample <= next_sample - current_frame_index {
        previous_sample
    } else {
        next_sample
    };

    let (nearest_artifact, nearest_cache_hit, storage_name) = resolve_sampled_depth_artifact(
        renderer,
        request,
        asset,
        depth_request,
        nearest_sample,
        fps,
        if nearest_sample == current_frame_index {
            Some(current_image)
        } else {
            None
        },
    )?;

    let smoothing = request.three_d.settings.temporal_smoothing.clamp(0.0, 1.0);
    if smoothing <= f32::EPSILON || next_sample == previous_sample {
        return Ok((
            nearest_artifact,
            nearest_cache_hit,
            storage_name,
            Some(format!("frame:{nearest_sample}")),
        ));
    }

    let (previous_artifact, previous_cache_hit, _) = resolve_sampled_depth_artifact(
        renderer,
        request,
        asset,
        depth_request,
        previous_sample,
        fps,
        if previous_sample == current_frame_index {
            Some(current_image)
        } else {
            None
        },
    )?;
    let (next_artifact, next_cache_hit, _) = resolve_sampled_depth_artifact(
        renderer,
        request,
        asset,
        depth_request,
        next_sample,
        fps,
        if next_sample == current_frame_index {
            Some(current_image)
        } else {
            None
        },
    )?;
    let sample_span = (next_sample - previous_sample).max(1) as f32;
    let blend =
        (current_frame_index.saturating_sub(previous_sample) as f32 / sample_span).clamp(0.0, 1.0);
    let interpolated = blend_depth_artifacts(
        &previous_artifact,
        &next_artifact,
        blend,
        depth_request.frame_identity.clone(),
    );
    let smoothed = blend_depth_artifacts(
        &nearest_artifact,
        &interpolated,
        smoothing,
        depth_request.frame_identity.clone(),
    );

    Ok((
        smoothed,
        nearest_cache_hit && previous_cache_hit && next_cache_hit,
        storage_name,
        Some(format!("frame:{previous_sample}-{next_sample}")),
    ))
}

fn resolve_sampled_depth_artifact(
    renderer: &mut CpuRenderer,
    request: &RenderRequest,
    asset: &crate::RenderAsset,
    template_request: &DepthInferenceRequest,
    sample_frame_index: u64,
    fps: f32,
    current_image: Option<&RgbaImage>,
) -> Result<(DepthArtifact, bool, String)> {
    let sample_frame_identity = format!("frame:{sample_frame_index}");
    let sample_request = DepthInferenceRequest {
        frame_identity: Some(sample_frame_identity.clone()),
        ..template_request.clone()
    };

    if let Some(current_image) = current_image {
        return resolve_depth_artifact(renderer, request, &sample_request, current_image);
    }

    let cache_root = request.cache_root.clone().unwrap_or_else(|| {
        std::env::temp_dir()
            .join("ascii-project-test-v2")
            .join("frames")
    });
    let resolved = resolve_video_frame_cached(
        asset.path_for_interaction(request.time.interaction_mode),
        asset.preview_source_label(request.time.interaction_mode),
        &asset.content_hash,
        sample_frame_index as f32 / fps,
        asset.metadata.frame_rate,
        asset.metadata.width.zip(asset.metadata.height),
        &cache_root,
    )?;
    let normalized = normalize_output_size(
        DynamicImage::ImageRgba8(resolved.image),
        current_output_width(request),
        current_output_height(request),
    );
    resolve_depth_artifact(renderer, request, &sample_request, &normalized)
}

fn blend_depth_artifacts(
    left: &DepthArtifact,
    right: &DepthArtifact,
    factor: f32,
    frame_identity: Option<String>,
) -> DepthArtifact {
    let blend = factor.clamp(0.0, 1.0);
    let values = left
        .values
        .iter()
        .zip(right.values.iter())
        .map(|(left, right)| left * (1.0 - blend) + right * blend)
        .collect::<Vec<_>>();
    DepthArtifact {
        cache_key: hash_payload(&[
            "depth-blend",
            &left.cache_key,
            &right.cache_key,
            &blend.to_string(),
        ]),
        backend_kind: left.backend_kind,
        frame_identity,
        width: left.width.min(right.width),
        height: left.height.min(right.height),
        values,
    }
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

fn current_output_width(request: &RenderRequest) -> u32 {
    effective_output_size(request, &request.composition.output_defaults)
        .0
        .max(1)
}

fn current_output_height(request: &RenderRequest) -> u32 {
    effective_output_size(request, &request.composition.output_defaults)
        .1
        .max(1)
}

fn video_sampling_stride(video_sampling: project_core::VideoDepthSampling) -> u64 {
    match video_sampling {
        project_core::VideoDepthSampling::EveryFrame => 1,
        project_core::VideoDepthSampling::Every2Frames => 2,
        project_core::VideoDepthSampling::Every4Frames => 4,
    }
}

fn parse_frame_identity(frame_identity: &str) -> Option<u64> {
    frame_identity.strip_prefix("frame:")?.parse().ok()
}

fn max_video_frame_index(asset: &crate::RenderAsset) -> u64 {
    let fps = asset.metadata.frame_rate.unwrap_or(30.0).max(1.0);
    asset
        .metadata
        .duration_seconds
        .map(|duration| (duration.max(0.0) * fps).floor() as u64)
        .unwrap_or(u64::MAX / 4)
}

fn hash_payload(parts: &[&str]) -> String {
    let mut hasher = blake3::Hasher::new();
    for part in parts {
        hasher.update(part.as_bytes());
        hasher.update(&[0]);
    }
    hasher.finalize().to_hex().to_string()
}

fn hash_image(image: &RgbaImage) -> String {
    blake3::hash(image.as_raw()).to_hex().to_string()
}

fn blank_canvas(size: (u32, u32), _defaults: &OutputDefaults) -> RgbaImage {
    ImageBuffer::from_pixel(size.0.max(1), size.1.max(1), Rgba([15, 15, 20, 255]))
}

pub(crate) fn normalize_output_size(image: DynamicImage, width: u32, height: u32) -> RgbaImage {
    let rgba = image.to_rgba8();
    if rgba.width() == width && rgba.height() == height {
        rgba
    } else {
        resize(&rgba, width.max(1), height.max(1), FilterType::Triangle)
    }
}

pub(crate) fn apply_chromatic_shift(input: &RgbaImage, params: &ChromaticShiftParams) -> RgbaImage {
    let (dx, dy) = direction_pixels(params.angle, params.amount);
    let mut output = input.clone();

    for y in 0..input.height() {
        for x in 0..input.width() {
            let base = input.get_pixel(x, y).channels();
            let red = sample_pixel(input, x as i32 + dx, y as i32 + dy).channels()[0];
            let blue = sample_pixel(input, x as i32 - dx, y as i32 - dy).channels()[2];
            output.put_pixel(x, y, Rgba([red, base[1], blue, base[3]]));
        }
    }

    output
}

pub(crate) fn apply_streak(input: &RgbaImage, params: &StreakParams) -> RgbaImage {
    let (dx, dy) = direction_step(params.direction);
    let mut output = input.clone();
    let attenuation = params.attenuation.clamp(0.0, 1.0);

    for y in 0..input.height() {
        for x in 0..input.width() {
            let mut accum = [0.0_f32; 4];
            let mut total = 0.0_f32;
            for step in 0..params.length.max(1) {
                let weight = attenuation.powi(step as i32);
                let pixel = sample_pixel(
                    input,
                    x as i32 - dx * step as i32,
                    y as i32 - dy * step as i32,
                );
                for (channel, value) in pixel.channels().iter().enumerate() {
                    accum[channel] += *value as f32 * weight;
                }
                total += weight;
            }
            output.put_pixel(x, y, rgba_from_accum(accum, total));
        }
    }

    output
}

pub(crate) fn apply_glitch(input: &RgbaImage, params: &GlitchParams) -> RgbaImage {
    let mut output = input.clone();
    let jitter = (params.scanline_jitter * 12.0) as i32;

    for y in 0..input.height() {
        let row_hash = hash_u32_triplet(params.seed, y, 0);
        let row_value = (row_hash as f32 / u32::MAX as f32) - 0.5;
        let row_offset = (row_value * params.intensity * 24.0) as i32;
        for x in 0..input.width() {
            let jitter_hash = hash_u32_triplet(params.seed, y, x ^ 0x9E37_79B9);
            let noise_hash = hash_u32_triplet(params.seed ^ 0x85EB_CA6B_u64, y, x);
            let jitter_offset = map_hash_to_range(jitter_hash, -jitter, jitter);
            let source_x = x as i32 + row_offset + jitter_offset;
            let mut pixel = sample_pixel(input, source_x, y as i32);
            let noise = (((noise_hash as f32 / u32::MAX as f32) * params.intensity * 64.0) - 32.0)
                .round()
                .clamp(i8::MIN as f32, i8::MAX as f32) as i8;
            let channels = pixel.channels_mut();
            channels[1] = channels[1].saturating_add_signed(noise);
            channels[2] = channels[2].saturating_sub_signed(noise / 2);
            output.put_pixel(x, y, pixel);
        }
    }

    output
}

pub(crate) fn apply_pixel_sort(input: &RgbaImage, params: &PixelSortParams) -> RgbaImage {
    let mut output = input.clone();
    let threshold = params.threshold.clamp(0.0, 1.0);
    let max_span = params.max_span.max(2) as usize;

    if is_vertical(params.direction) {
        for x in 0..input.width() {
            let mut column = (0..input.height())
                .map(|y| *input.get_pixel(x, y))
                .collect::<Vec<_>>();
            let edge_field = build_edge_field_for_line(&column);
            sort_segments(
                &mut column,
                threshold,
                max_span,
                params.sort_metric,
                params.gate_metric,
                params.segmentation,
                params.edge_weight,
                params.randomness,
                params.seed ^ x as u64,
                Some(&edge_field),
            );
            for (y, pixel) in column.into_iter().enumerate() {
                output.put_pixel(x, y as u32, pixel);
            }
        }
    } else {
        for y in 0..input.height() {
            let mut row = (0..input.width())
                .map(|x| *input.get_pixel(x, y))
                .collect::<Vec<_>>();
            let edge_field = build_edge_field_for_line(&row);
            sort_segments(
                &mut row,
                threshold,
                max_span,
                params.sort_metric,
                params.gate_metric,
                params.segmentation,
                params.edge_weight,
                params.randomness,
                params.seed ^ y as u64,
                Some(&edge_field),
            );
            for (x, pixel) in row.into_iter().enumerate() {
                output.put_pixel(x as u32, y, pixel);
            }
        }
    }

    output
}

pub(crate) struct AsciiRender {
    pub image: RgbaImage,
    pub text: String,
    pub html: String,
}

pub(crate) fn apply_ascii(input: &RgbaImage, params: &AsciiParams) -> AsciiRender {
    let glyph_w = params.glyph_width.max(4);
    let glyph_h = params.glyph_height.max(4);
    let cols = (input.width() / glyph_w).max(1);
    let rows = (input.height() / glyph_h).max(1);
    let ramp = ascii_ramp(params.charset);
    let background = ascii_background(params.background_mode, input);
    let mut text_lines = Vec::new();
    let mut html_lines = Vec::new();
    let mut output = ImageBuffer::from_pixel(cols * 8, rows * 8, background);

    for row in 0..rows {
        let mut text_line = String::new();
        let mut html_line = String::new();
        for col in 0..cols {
            let analysis = cell_analysis(input, col * glyph_w, row * glyph_h, glyph_w, glyph_h);
            let brightness = ((analysis.brightness + params.brightness_bias)
                * params.contrast.max(0.1))
            .clamp(0.0, 1.0);
            let weighted = (brightness + analysis.edge * params.edge_emphasis).clamp(0.0, 1.0);
            let mapped = if params.invert {
                1.0 - weighted
            } else {
                weighted
            };
            let ramp_index = ((mapped * (ramp.len().saturating_sub(1) as f32)).round() as usize)
                .min(ramp.len().saturating_sub(1));
            let ch = ramp[ramp_index];
            text_line.push(ch);

            let draw_color = match params.palette_mode {
                AsciiPaletteMode::Monochrome => {
                    let value = (brightness * 255.0) as u8;
                    Rgba([value, value, value, 255])
                }
                AsciiPaletteMode::Quantized16 => quantize_16(analysis.color),
                AsciiPaletteMode::FullColor => match params.color_mode {
                    AsciiColorMode::Monochrome => {
                        let value = (brightness * 255.0) as u8;
                        Rgba([value, value, value, 255])
                    }
                    AsciiColorMode::SourceColor => analysis.color,
                },
            };

            draw_glyph(&mut output, col * 8, row * 8, ch, draw_color, params.invert);
            html_line.push_str(&format!(
                "<span style=\"color: rgb({},{},{});\">{}</span>",
                draw_color[0], draw_color[1], draw_color[2], ch
            ));
        }
        text_lines.push(text_line);
        html_lines.push(html_line);
    }

    AsciiRender {
        image: output,
        text: text_lines.join("\n"),
        html: format!(
            "<pre style=\"background:{};color:#f0f0f0;padding:16px;line-height:1;\">{}</pre>",
            background_css(params.background_mode, background),
            html_lines.join("<br/>")
        ),
    }
}

fn ascii_background(mode: AsciiBackgroundMode, input: &RgbaImage) -> Rgba<u8> {
    match mode {
        AsciiBackgroundMode::Dark => Rgba([8, 8, 10, 255]),
        AsciiBackgroundMode::Transparent => Rgba([0, 0, 0, 0]),
        AsciiBackgroundMode::SourceAverage => {
            let analysis = cell_analysis(input, 0, 0, input.width().max(1), input.height().max(1));
            analysis.color
        }
    }
}

fn background_css(mode: AsciiBackgroundMode, background: Rgba<u8>) -> String {
    match mode {
        AsciiBackgroundMode::Transparent => "transparent".to_owned(),
        AsciiBackgroundMode::Dark => "#08080a".to_owned(),
        _ => format!("rgb({},{},{})", background[0], background[1], background[2]),
    }
}

pub(crate) fn ascii_ramp(charset: AsciiCharset) -> Vec<char> {
    match charset {
        AsciiCharset::Blocks => " .:-=+*#%@".chars().collect(),
        AsciiCharset::Classic => {
            " .'`^\",:;Il!i~+_-?][}{1)(|/tfjrxnuvczXYUJCLQ0OZmwqpdbkhao*#MW&8%B@$"
                .chars()
                .collect()
        }
        AsciiCharset::Dense => " .,:;irsXA253hMHGS#9B&@".chars().collect(),
    }
}

pub(crate) fn direction_pixels(direction: Direction2D, amount: f32) -> (i32, i32) {
    let (x, y) = direction.unit_vector();
    ((x * amount).round() as i32, (y * amount).round() as i32)
}

pub(crate) fn direction_step(direction: Direction2D) -> (i32, i32) {
    let (x, y) = direction.unit_vector();
    let step_x = if x.abs() < 0.25 { 0 } else { x.signum() as i32 };
    let step_y = if y.abs() < 0.25 { 0 } else { y.signum() as i32 };
    (step_x, step_y)
}

pub(crate) fn is_vertical(direction: Direction2D) -> bool {
    let normalized = direction.angle_degrees.rem_euclid(180.0);
    (45.0..135.0).contains(&normalized)
}

pub(crate) fn sample_pixel(image: &RgbaImage, x: i32, y: i32) -> Rgba<u8> {
    let clamped_x = x.clamp(0, image.width() as i32 - 1) as u32;
    let clamped_y = y.clamp(0, image.height() as i32 - 1) as u32;
    *image.get_pixel(clamped_x, clamped_y)
}

pub(crate) fn rgba_from_accum(accum: [f32; 4], total: f32) -> Rgba<u8> {
    let safe_total = total.max(f32::EPSILON);
    Rgba([
        (accum[0] / safe_total).clamp(0.0, 255.0) as u8,
        (accum[1] / safe_total).clamp(0.0, 255.0) as u8,
        (accum[2] / safe_total).clamp(0.0, 255.0) as u8,
        (accum[3] / safe_total).clamp(0.0, 255.0) as u8,
    ])
}

pub(crate) fn brightness(pixel: Rgba<u8>) -> f32 {
    (0.2126 * pixel[0] as f32 + 0.7152 * pixel[1] as f32 + 0.0722 * pixel[2] as f32) / 255.0
}

pub(crate) fn saturation(pixel: Rgba<u8>) -> f32 {
    let max = pixel[0].max(pixel[1]).max(pixel[2]) as f32 / 255.0;
    let min = pixel[0].min(pixel[1]).min(pixel[2]) as f32 / 255.0;
    if max <= f32::EPSILON {
        0.0
    } else {
        (max - min) / max
    }
}

pub(crate) fn hue(pixel: Rgba<u8>) -> f32 {
    let r = pixel[0] as f32 / 255.0;
    let g = pixel[1] as f32 / 255.0;
    let b = pixel[2] as f32 / 255.0;
    let max = r.max(g.max(b));
    let min = r.min(g.min(b));
    let delta = max - min;
    if delta <= f32::EPSILON {
        return 0.0;
    }
    let hue = if (max - r).abs() < f32::EPSILON {
        ((g - b) / delta) % 6.0
    } else if (max - g).abs() < f32::EPSILON {
        ((b - r) / delta) + 2.0
    } else {
        ((r - g) / delta) + 4.0
    };
    (hue * 60.0).rem_euclid(360.0) / 360.0
}

fn build_edge_field_for_line(pixels: &[Rgba<u8>]) -> Vec<f32> {
    let mut edges = Vec::with_capacity(pixels.len());
    for index in 0..pixels.len() {
        let left = pixels[index.saturating_sub(1)];
        let right = pixels[(index + 1).min(pixels.len().saturating_sub(1))];
        edges.push((brightness(left) - brightness(right)).abs());
    }
    edges
}

fn sort_segments(
    pixels: &mut [Rgba<u8>],
    threshold: f32,
    max_span: usize,
    mode: PixelSortSortMetric,
    key: PixelSortGateMetric,
    segmentation: PixelSortSegmentation,
    edge_weight: f32,
    randomness: f32,
    seed: u64,
    edge_field: Option<&[f32]>,
) {
    let mut start = 0;
    while start < pixels.len() {
        while start < pixels.len()
            && gate_metric(
                pixels[start],
                key,
                edge_field
                    .and_then(|field| field.get(start))
                    .copied()
                    .unwrap_or_default(),
                edge_weight,
            ) < threshold
        {
            start += 1;
        }
        if start >= pixels.len() {
            break;
        }

        let mut end = start;
        while end < pixels.len()
            && gate_metric(
                pixels[end],
                key,
                edge_field
                    .and_then(|field| field.get(end))
                    .copied()
                    .unwrap_or_default(),
                edge_weight,
            ) >= threshold
            && end - start < max_span
        {
            if segmentation == PixelSortSegmentation::EdgeAware
                && end > start
                && edge_field
                    .and_then(|field| field.get(end))
                    .copied()
                    .unwrap_or_default()
                    > threshold.max(0.15)
            {
                break;
            }
            end += 1;
        }

        pixels[start..end].sort_by(|left, right| {
            let left_metric = sort_metric(*left, mode) + seeded_variation(*left, seed, randomness);
            let right_metric = sort_metric(*right, mode)
                + seeded_variation(*right, seed ^ 0x9E37_79B9_u64, randomness);
            left_metric
                .partial_cmp(&right_metric)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        start = end + 1;
    }
}

fn seeded_variation(pixel: Rgba<u8>, seed: u64, randomness: f32) -> f32 {
    if randomness <= f32::EPSILON {
        return 0.0;
    }
    let hash = hash_u32_triplet(
        seed,
        u32::from(pixel[0]) << 16 | u32::from(pixel[1]) << 8 | u32::from(pixel[2]),
        u32::from(pixel[3]),
    );
    (((hash as f32 / u32::MAX as f32) - 0.5) * randomness).clamp(-0.5, 0.5)
}

fn gate_metric(pixel: Rgba<u8>, key: PixelSortGateMetric, edge: f32, edge_weight: f32) -> f32 {
    match key {
        PixelSortGateMetric::Brightness => brightness(pixel),
        PixelSortGateMetric::Saturation => saturation(pixel),
        PixelSortGateMetric::Edges => (edge * edge_weight.max(0.1)).clamp(0.0, 1.0),
    }
}

fn sort_metric(pixel: Rgba<u8>, mode: PixelSortSortMetric) -> f32 {
    match mode {
        PixelSortSortMetric::Luma => brightness(pixel),
        PixelSortSortMetric::Hue => hue(pixel),
    }
}

struct CellAnalysis {
    brightness: f32,
    color: Rgba<u8>,
    edge: f32,
}

fn cell_analysis(
    input: &RgbaImage,
    start_x: u32,
    start_y: u32,
    width: u32,
    height: u32,
) -> CellAnalysis {
    let mut accum = [0.0_f32; 4];
    let mut count = 0.0_f32;
    let mut edge_accum = 0.0_f32;
    for y in start_y..(start_y + height).min(input.height()) {
        for x in start_x..(start_x + width).min(input.width()) {
            let pixel = input.get_pixel(x, y);
            let right = sample_pixel(input, x as i32 + 1, y as i32);
            let down = sample_pixel(input, x as i32, y as i32 + 1);
            edge_accum += (brightness(*pixel) - brightness(right)).abs();
            edge_accum += (brightness(*pixel) - brightness(down)).abs();
            for channel in 0..4 {
                accum[channel] += pixel[channel] as f32;
            }
            count += 1.0;
        }
    }
    let count = count.max(1.0);
    let color = Rgba([
        (accum[0] / count) as u8,
        (accum[1] / count) as u8,
        (accum[2] / count) as u8,
        255,
    ]);
    CellAnalysis {
        brightness: brightness(color),
        color,
        edge: (edge_accum / count).clamp(0.0, 1.0),
    }
}

fn quantize_16(color: Rgba<u8>) -> Rgba<u8> {
    let palette = [
        [0, 0, 0],
        [128, 0, 0],
        [0, 128, 0],
        [128, 128, 0],
        [0, 0, 128],
        [128, 0, 128],
        [0, 128, 128],
        [192, 192, 192],
        [128, 128, 128],
        [255, 0, 0],
        [0, 255, 0],
        [255, 255, 0],
        [0, 0, 255],
        [255, 0, 255],
        [0, 255, 255],
        [255, 255, 255],
    ];
    let mut best = palette[0];
    let mut best_distance = f32::MAX;
    for candidate in palette {
        let dr = color[0] as f32 - candidate[0] as f32;
        let dg = color[1] as f32 - candidate[1] as f32;
        let db = color[2] as f32 - candidate[2] as f32;
        let distance = dr * dr + dg * dg + db * db;
        if distance < best_distance {
            best_distance = distance;
            best = candidate;
        }
    }
    Rgba([best[0], best[1], best[2], 255])
}

fn draw_glyph(canvas: &mut RgbaImage, x: u32, y: u32, ch: char, color: Rgba<u8>, invert: bool) {
    if let Some(bitmap) = BASIC_FONTS.get(ch) {
        for (row_index, row_bits) in bitmap.iter().enumerate() {
            for col_index in 0..8 {
                let on = ((*row_bits >> col_index) & 1) == 1;
                let should_paint = if invert { !on } else { on };
                if should_paint {
                    let draw_x = x + col_index;
                    let draw_y = y + row_index as u32;
                    if draw_x < canvas.width() && draw_y < canvas.height() {
                        canvas.put_pixel(draw_x, draw_y, color);
                    }
                }
            }
        }
    }
}

fn apply_depth_extrude(
    image: &RgbaImage,
    depth: &DepthArtifact,
    camera: project_core::Camera3DState,
    settings: project_core::ThreeDSettings,
) -> RgbaImage {
    let depth_image = artifact_to_image(depth);
    let smoothed = blur(&depth_image, settings.depth_smoothing.max(0.0) * 6.0);
    let mut output = ImageBuffer::from_pixel(image.width(), image.height(), Rgba([0, 0, 0, 255]));
    let yaw_offset = camera.yaw.to_radians().sin() * settings.extrude_scale * 0.08;
    let pitch_offset = camera.pitch.to_radians().sin() * settings.extrude_scale * 0.08;
    let pan_x = camera.pan_x * 64.0;
    let pan_y = camera.pan_y * 64.0;
    let distance_scale = (1.0 / camera.distance.max(0.5)).clamp(0.3, 2.0);

    for y in 0..image.height() {
        for x in 0..image.width() {
            let depth_value = smoothed.get_pixel(x, y)[0] as f32 / 255.0;
            let shade = 0.75 + depth_value * settings.depth_strength * 0.4;
            let source_x = x as f32 - (yaw_offset * depth_value * distance_scale) - pan_x;
            let source_y = y as f32 - (pitch_offset * depth_value * distance_scale) - pan_y;
            let mut pixel = sample_pixel(image, source_x.round() as i32, source_y.round() as i32);
            pixel[0] = (pixel[0] as f32 * shade).clamp(0.0, 255.0) as u8;
            pixel[1] = (pixel[1] as f32 * shade).clamp(0.0, 255.0) as u8;
            pixel[2] = (pixel[2] as f32 * shade).clamp(0.0, 255.0) as u8;
            output.put_pixel(x, y, pixel);
        }
    }

    output
}

fn apply_depth_parallax(
    image: &RgbaImage,
    depth: &DepthArtifact,
    camera: project_core::Camera3DState,
    settings: project_core::ThreeDSettings,
) -> RgbaImage {
    let depth_image = artifact_to_image(depth);
    let mut output = ImageBuffer::from_pixel(image.width(), image.height(), Rgba([0, 0, 0, 255]));
    let layers = settings.parallax_layers.max(1);
    let base_x =
        camera.yaw.to_radians().sin() * settings.depth_strength * 18.0 + camera.pan_x * 48.0;
    let base_y =
        camera.pitch.to_radians().sin() * settings.depth_strength * 18.0 + camera.pan_y * 48.0;

    for layer in 0..layers {
        let near = layer as f32 / layers as f32;
        let far = (layer + 1) as f32 / layers as f32;
        let layer_factor = far;
        for y in 0..image.height() {
            for x in 0..image.width() {
                let depth_value = depth_image.get_pixel(x, y)[0] as f32 / 255.0;
                if depth_value < near || depth_value > far {
                    continue;
                }
                let shift_x = base_x * layer_factor;
                let shift_y = base_y * layer_factor;
                let source = sample_pixel(
                    image,
                    (x as f32 - shift_x).round() as i32,
                    (y as f32 - shift_y).round() as i32,
                );
                output.put_pixel(x, y, source);
            }
        }
    }

    output
}

pub(crate) fn hash_u32_triplet(seed: u64, a: u32, b: u32) -> u32 {
    let mut value = (seed as u32)
        ^ ((seed >> 32) as u32).rotate_left(13)
        ^ a.rotate_left(7)
        ^ b.rotate_left(17)
        ^ 0x9E37_79B9;
    value ^= value >> 16;
    value = value.wrapping_mul(0x7FEB_352D);
    value ^= value >> 15;
    value = value.wrapping_mul(0x846C_A68B);
    value ^= value >> 16;
    value
}

fn map_hash_to_range(hash: u32, min: i32, max: i32) -> i32 {
    if min >= max {
        return min;
    }
    let span = (max - min + 1) as u32;
    min + (hash % span) as i32
}

#[cfg(test)]
mod tests {
    use super::*;
    use ml_core::DepthBackendKind;

    #[test]
    fn video_sampling_stride_matches_settings() {
        assert_eq!(
            video_sampling_stride(project_core::VideoDepthSampling::EveryFrame),
            1
        );
        assert_eq!(
            video_sampling_stride(project_core::VideoDepthSampling::Every2Frames),
            2
        );
        assert_eq!(
            video_sampling_stride(project_core::VideoDepthSampling::Every4Frames),
            4
        );
    }

    #[test]
    fn parse_frame_identity_reads_frame_indices() {
        assert_eq!(parse_frame_identity("frame:12"), Some(12));
        assert_eq!(parse_frame_identity("still:0"), None);
    }

    #[test]
    fn blend_depth_artifacts_interpolates_values() {
        let left = DepthArtifact {
            cache_key: "left".to_owned(),
            backend_kind: DepthBackendKind::Cpu,
            frame_identity: Some("frame:0".to_owned()),
            width: 2,
            height: 1,
            values: vec![0.0, 1.0],
        };
        let right = DepthArtifact {
            cache_key: "right".to_owned(),
            backend_kind: DepthBackendKind::Cpu,
            frame_identity: Some("frame:4".to_owned()),
            width: 2,
            height: 1,
            values: vec![1.0, 0.0],
        };

        let blended = blend_depth_artifacts(&left, &right, 0.25, Some("frame:1".to_owned()));

        assert_eq!(blended.width, 2);
        assert_eq!(blended.height, 1);
        assert_eq!(blended.frame_identity.as_deref(), Some("frame:1"));
        assert!((blended.values[0] - 0.25).abs() < 0.0001);
        assert!((blended.values[1] - 0.75).abs() < 0.0001);
    }
}
