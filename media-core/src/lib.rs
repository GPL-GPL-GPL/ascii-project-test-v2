//! Media ingestion, probing, hashing, and thumbnail generation.

use anyhow::{Context, Result, anyhow, bail};
use image::GenericImageView;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{
    collections::{HashMap, VecDeque},
    fs,
    fs::File,
    io::Read,
    path::{Path, PathBuf},
    process::Command,
    sync::{Mutex, OnceLock},
    time::Instant,
};
use thiserror::Error;
use tracing::{info, warn};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub enum AssetKind {
    Image,
    Video,
    Audio,
    Unknown,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct MediaMetadata {
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub duration_seconds: Option<f32>,
    pub frame_rate: Option<f32>,
    pub has_audio: bool,
    pub mime: Option<String>,
    pub codec: Option<String>,
    pub file_size: u64,
}

impl Default for MediaMetadata {
    fn default() -> Self {
        Self {
            width: None,
            height: None,
            duration_seconds: None,
            frame_rate: None,
            has_audio: false,
            mime: None,
            codec: None,
            file_size: 0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct AssetImportPlan {
    pub kind: AssetKind,
    pub source_path: PathBuf,
    pub original_file_name: String,
    pub suggested_target_name: String,
    pub content_hash: String,
    pub metadata: MediaMetadata,
}

#[derive(Debug, Error)]
pub enum MediaError {
    #[error("unsupported file type for {0}")]
    UnsupportedFileType(String),
}

const IMAGE_EXTENSIONS: &[&str] = &["png", "jpg", "jpeg", "gif", "bmp", "webp"];
const VIDEO_EXTENSIONS: &[&str] = &["mp4", "avi", "mov", "webm", "mkv"];
const AUDIO_EXTENSIONS: &[&str] = &["wav", "mp3", "flac", "aac", "ogg", "m4a"];

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ExtractedFrame {
    pub frame_identity: String,
    pub path: PathBuf,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct WaveformSummary {
    pub duration_seconds: f32,
    pub sample_rate_hz: u32,
    pub buckets: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct DecodedVideoFrame {
    pub frame_identity: String,
    pub image: image::RgbaImage,
    pub cache_hit: bool,
    pub decode_ms: f32,
    pub cache_hit_rate: f32,
    pub storage_relative: String,
}

#[derive(Debug, Default)]
struct VideoFrameCache {
    entries: HashMap<String, image::RgbaImage>,
    order: VecDeque<String>,
    hits: u64,
    misses: u64,
    capacity: usize,
}

const VIDEO_FRAME_CACHE_CAPACITY: usize = 64;
const VIDEO_PREFETCH_BEFORE: u64 = 3;
const VIDEO_PREFETCH_AFTER: u64 = 12;
const VIDEO_PREFETCH_MEMORY_BUDGET_BYTES: usize = 96 * 1024 * 1024;
const VIDEO_PREFETCH_MIN_FRAMES: usize = 2;

impl VideoFrameCache {
    fn new(capacity: usize) -> Self {
        Self {
            capacity,
            ..Self::default()
        }
    }

    fn insert(&mut self, key: String, image: image::RgbaImage) {
        if self.entries.contains_key(&key) {
            self.touch(&key);
            self.entries.insert(key, image);
            return;
        }
        self.entries.insert(key.clone(), image);
        self.order.push_back(key);
        while self.order.len() > self.capacity.max(1) {
            if let Some(evicted) = self.order.pop_front() {
                self.entries.remove(&evicted);
            }
        }
    }

    fn get(&mut self, key: &str) -> Option<image::RgbaImage> {
        let image = self.entries.get(key).cloned()?;
        self.touch(key);
        Some(image)
    }

    fn touch(&mut self, key: &str) {
        if let Some(position) = self.order.iter().position(|existing| existing == key) {
            self.order.remove(position);
        }
        self.order.push_back(key.to_owned());
    }

    fn hit_rate(&self) -> f32 {
        let total = self.hits + self.misses;
        if total == 0 {
            1.0
        } else {
            self.hits as f32 / total as f32
        }
    }
}

fn global_video_frame_cache() -> &'static Mutex<VideoFrameCache> {
    static CACHE: OnceLock<Mutex<VideoFrameCache>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(VideoFrameCache::new(VIDEO_FRAME_CACHE_CAPACITY)))
}

pub fn prepare_import_plan(source: &Path) -> Result<AssetImportPlan> {
    let original_file_name = source
        .file_name()
        .and_then(|name| name.to_str())
        .map(ToOwned::to_owned)
        .ok_or_else(|| anyhow!("source path must reference a named file"))?;

    let kind = detect_kind(source);
    if kind == AssetKind::Unknown {
        return Err(MediaError::UnsupportedFileType(original_file_name).into());
    }

    let content_hash = compute_content_hash(source)?;
    let extension = source
        .extension()
        .and_then(|ext| ext.to_str())
        .map(|ext| ext.to_ascii_lowercase())
        .unwrap_or_default();

    let suggested_target_name = if extension.is_empty() {
        content_hash.clone()
    } else {
        format!("{content_hash}.{extension}")
    };

    let metadata = probe_path(source, &kind)?;

    info!(
        "Prepared import plan: {} kind={kind:?} hash={content_hash}",
        source.display()
    );

    Ok(AssetImportPlan {
        kind,
        source_path: source.to_path_buf(),
        original_file_name,
        suggested_target_name,
        content_hash,
        metadata,
    })
}

pub fn detect_kind(path: &Path) -> AssetKind {
    let extension = path
        .extension()
        .and_then(|ext| ext.to_str())
        .map(|ext| ext.to_ascii_lowercase())
        .unwrap_or_default();

    if IMAGE_EXTENSIONS.contains(&extension.as_str()) {
        AssetKind::Image
    } else if VIDEO_EXTENSIONS.contains(&extension.as_str()) {
        AssetKind::Video
    } else if AUDIO_EXTENSIONS.contains(&extension.as_str()) {
        AssetKind::Audio
    } else {
        AssetKind::Unknown
    }
}

pub fn compute_content_hash(source: &Path) -> Result<String> {
    let mut file = File::open(source)
        .with_context(|| format!("failed to open source file {}", source.display()))?;
    let mut hasher = blake3::Hasher::new();
    let mut buffer = [0_u8; 64 * 1024];

    loop {
        let read = file
            .read(&mut buffer)
            .with_context(|| format!("failed to read source file {}", source.display()))?;
        if read == 0 {
            break;
        }
        hasher.update(&buffer[..read]);
    }

    Ok(hasher.finalize().to_hex().to_string())
}

pub fn probe_path(source: &Path, kind: &AssetKind) -> Result<MediaMetadata> {
    let file_size = source
        .metadata()
        .with_context(|| format!("failed to stat {}", source.display()))?
        .len();

    match kind {
        AssetKind::Image => probe_image(source, file_size),
        AssetKind::Video | AssetKind::Audio => {
            probe_av_with_ffprobe(source, kind.clone(), file_size)
        }
        AssetKind::Unknown => {
            Err(MediaError::UnsupportedFileType(source.display().to_string()).into())
        }
    }
}

pub fn generate_thumbnail(source: &Path, kind: &AssetKind, destination: &Path) -> Result<()> {
    match kind {
        AssetKind::Image => {
            let image = image::open(source).with_context(|| {
                format!("failed to open image for thumbnail {}", source.display())
            })?;
            let thumb = image.thumbnail(512, 512);
            thumb
                .save(destination)
                .with_context(|| format!("failed to save thumbnail {}", destination.display()))?;
            Ok(())
        }
        AssetKind::Video => generate_video_thumbnail(source, destination),
        AssetKind::Audio => {
            warn!(
                "Audio thumbnail generation is not implemented yet for {}",
                source.display()
            );
            Ok(())
        }
        AssetKind::Unknown => Err(anyhow!("cannot thumbnail unknown media type")),
    }
}

pub fn frame_index_at_time(time_seconds: f32, fps_hint: Option<f32>) -> u64 {
    let fps = fps_hint.unwrap_or(30.0).max(1.0);
    (time_seconds.max(0.0) * fps).round() as u64
}

pub fn extract_video_frame(source: &Path, time_seconds: f32, destination: &Path) -> Result<()> {
    if let Some(parent) = destination.parent() {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("failed to create {}", parent.display()))?;
    }

    let timestamp = format!("{:.3}", time_seconds.max(0.0));
    let output = Command::new("ffmpeg")
        .args(["-y", "-ss", &timestamp, "-i"])
        .arg(source)
        .args(["-frames:v", "1", "-vf", "scale=iw:ih"])
        .arg(destination)
        .output();

    match output {
        Ok(output) if output.status.success() => Ok(()),
        Ok(output) => bail!(
            "ffmpeg frame extraction failed for {}: {}",
            source.display(),
            String::from_utf8_lossy(&output.stderr)
        ),
        Err(error) => Err(anyhow!(
            "ffmpeg is unavailable for frame extraction: {error}"
        )),
    }
}

pub fn extract_video_frame_cached(
    source: &Path,
    content_hash: &str,
    time_seconds: f32,
    fps_hint: Option<f32>,
    cache_dir: &Path,
) -> Result<ExtractedFrame> {
    std::fs::create_dir_all(cache_dir)
        .with_context(|| format!("failed to create {}", cache_dir.display()))?;
    let frame_index = frame_index_at_time(time_seconds, fps_hint);
    let frame_identity = format!("frame:{frame_index}");
    let output = cache_dir.join(format!("{content_hash}_{frame_index:08}.png"));
    if !output.exists() {
        extract_video_frame(source, time_seconds, &output)?;
    }
    Ok(ExtractedFrame {
        frame_identity,
        path: output,
    })
}

pub fn resolve_video_frame_cached(
    source: &Path,
    cache_namespace: &str,
    content_hash: &str,
    time_seconds: f32,
    fps_hint: Option<f32>,
    dimensions: Option<(u32, u32)>,
    cache_dir: &Path,
) -> Result<DecodedVideoFrame> {
    fs::create_dir_all(cache_dir)
        .with_context(|| format!("failed to create {}", cache_dir.display()))?;
    let frame_index = frame_index_at_time(time_seconds, fps_hint);
    let frame_identity = format!("frame:{frame_index}");
    let namespace_hash = blake3::hash(format!("{cache_namespace}|{}", source.display()).as_bytes())
        .to_hex()
        .to_string();
    let relative_dir = PathBuf::from("cache")
        .join("video_frames")
        .join(&namespace_hash);
    let cache_key = format!("{namespace_hash}:{content_hash}:{frame_index}");
    let storage_relative = relative_dir
        .join(format!("{content_hash}_{frame_index:08}.rgba"))
        .to_string_lossy()
        .replace('\\', "/");

    let decode_started = Instant::now();
    let mut cache = global_video_frame_cache()
        .lock()
        .map_err(|_| anyhow!("video frame cache lock poisoned"))?;
    if let Some(image) = cache.get(&cache_key) {
        cache.hits += 1;
        return Ok(DecodedVideoFrame {
            frame_identity,
            image,
            cache_hit: true,
            decode_ms: decode_started.elapsed().as_secs_f32() * 1000.0,
            cache_hit_rate: cache.hit_rate(),
            storage_relative: storage_relative.clone(),
        });
    }

    cache.misses += 1;
    drop(cache);

    if let Some((width, height)) = dimensions.filter(|(width, height)| *width > 0 && *height > 0) {
        decode_video_frame_batch_to_memory(
            source,
            &namespace_hash,
            content_hash,
            frame_index,
            fps_hint.unwrap_or(30.0).max(1.0),
            width,
            height,
        )
        .or_else(|memory_error| {
            warn!(
                "raw in-memory video decode failed for {}: {memory_error:#}; falling back to disk batch extraction",
                source.display()
            );
            let disk_dir = cache_dir.join("video_frames").join(&namespace_hash);
            fs::create_dir_all(&disk_dir)
                .with_context(|| format!("failed to create {}", disk_dir.display()))?;
            extract_video_frame_batch_to_disk(
                source,
                content_hash,
                frame_index,
                fps_hint.unwrap_or(30.0).max(1.0),
                &disk_dir,
            )?;
            let image = image::open(disk_dir.join(format!("{content_hash}_{frame_index:08}.png")))
                .with_context(|| {
                    format!(
                        "failed to open decoded fallback frame {}",
                        disk_dir.join(format!("{content_hash}_{frame_index:08}.png")).display()
                    )
                })?
                .to_rgba8();
            let mut cache = global_video_frame_cache()
                .lock()
                .map_err(|_| anyhow!("video frame cache lock poisoned"))?;
            cache.insert(cache_key.clone(), image);
            prime_memory_cache_from_disk(&mut cache, &disk_dir, content_hash, frame_index)?;
            Ok::<(), anyhow::Error>(())
        })?;
    } else {
        let disk_dir = cache_dir.join("video_frames").join(&namespace_hash);
        fs::create_dir_all(&disk_dir)
            .with_context(|| format!("failed to create {}", disk_dir.display()))?;
        extract_video_frame_batch_to_disk(
            source,
            content_hash,
            frame_index,
            fps_hint.unwrap_or(30.0).max(1.0),
            &disk_dir,
        )?;
        let image = image::open(disk_dir.join(format!("{content_hash}_{frame_index:08}.png")))
            .with_context(|| {
                format!(
                    "failed to open decoded fallback frame {}",
                    disk_dir
                        .join(format!("{content_hash}_{frame_index:08}.png"))
                        .display()
                )
            })?
            .to_rgba8();
        let mut cache = global_video_frame_cache()
            .lock()
            .map_err(|_| anyhow!("video frame cache lock poisoned"))?;
        cache.insert(cache_key.clone(), image);
        prime_memory_cache_from_disk(&mut cache, &disk_dir, content_hash, frame_index)?;
    }

    let mut cache = global_video_frame_cache()
        .lock()
        .map_err(|_| anyhow!("video frame cache lock poisoned"))?;
    let image = cache
        .get(&cache_key)
        .ok_or_else(|| anyhow!("decoded frame {frame_index} was not inserted into memory cache"))?;

    Ok(DecodedVideoFrame {
        frame_identity,
        image,
        cache_hit: false,
        decode_ms: decode_started.elapsed().as_secs_f32() * 1000.0,
        cache_hit_rate: cache.hit_rate(),
        storage_relative,
    })
}

pub fn encode_png_sequence_to_mp4(
    frames_pattern: &Path,
    fps: u32,
    destination: &Path,
    audio_source: Option<&Path>,
) -> Result<()> {
    let mut command = Command::new("ffmpeg");
    command
        .args(["-y", "-framerate", &fps.max(1).to_string(), "-i"])
        .arg(frames_pattern)
        .args(["-c:v", "libx264", "-pix_fmt", "yuv420p"]);

    if let Some(audio_source) = audio_source {
        command
            .arg("-i")
            .arg(audio_source)
            .args(["-c:a", "aac", "-shortest"]);
    }

    let output = command.arg(destination).output();
    match output {
        Ok(output) if output.status.success() => Ok(()),
        Ok(output) => bail!(
            "ffmpeg mp4 encoding failed for {}: {}",
            destination.display(),
            String::from_utf8_lossy(&output.stderr)
        ),
        Err(error) => Err(anyhow!("ffmpeg is unavailable for mp4 export: {error}")),
    }
}

pub fn generate_video_proxy(source: &Path, destination: &Path) -> Result<()> {
    if let Some(parent) = destination.parent() {
        fs::create_dir_all(parent)
            .with_context(|| format!("failed to create {}", parent.display()))?;
    }

    let output = Command::new("ffmpeg")
        .args(["-y", "-i"])
        .arg(source)
        .args([
            "-vf",
            "scale=960:540:force_original_aspect_ratio=decrease",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "28",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            "-c:a",
            "aac",
            "-b:a",
            "128k",
        ])
        .arg(destination)
        .output();

    match output {
        Ok(output) if output.status.success() => Ok(()),
        Ok(output) => bail!(
            "ffmpeg proxy generation failed for {}: {}",
            source.display(),
            String::from_utf8_lossy(&output.stderr)
        ),
        Err(error) => Err(anyhow!(
            "ffmpeg is unavailable for proxy generation: {error}"
        )),
    }
}

pub fn generate_waveform_summary(
    source: &Path,
    destination: &Path,
    bucket_count: usize,
) -> Result<WaveformSummary> {
    if let Some(parent) = destination.parent() {
        fs::create_dir_all(parent)
            .with_context(|| format!("failed to create {}", parent.display()))?;
    }

    let sample_rate_hz = 8_000_u32;
    let output = Command::new("ffmpeg")
        .args(["-v", "error", "-i"])
        .arg(source)
        .args([
            "-vn",
            "-ac",
            "1",
            "-ar",
            &sample_rate_hz.to_string(),
            "-f",
            "s16le",
            "-",
        ])
        .output();

    let output = match output {
        Ok(output) if output.status.success() => output,
        Ok(output) => {
            let stderr = String::from_utf8_lossy(&output.stderr);
            if stderr.contains("does not contain any stream") {
                let summary = WaveformSummary {
                    duration_seconds: 0.0,
                    sample_rate_hz,
                    buckets: vec![0.0; bucket_count.max(1)],
                };
                fs::write(destination, serde_json::to_vec_pretty(&summary)?)
                    .with_context(|| format!("failed to save {}", destination.display()))?;
                return Ok(summary);
            }
            bail!(
                "ffmpeg waveform extraction failed for {}: {}",
                source.display(),
                stderr
            );
        }
        Err(error) => {
            return Err(anyhow!(
                "ffmpeg is unavailable for waveform extraction: {error}"
            ));
        }
    };

    let samples = output
        .stdout
        .chunks_exact(2)
        .map(|chunk| i16::from_le_bytes([chunk[0], chunk[1]]))
        .collect::<Vec<_>>();
    let duration_seconds = samples.len() as f32 / sample_rate_hz as f32;
    let bucket_count = bucket_count.max(1);
    let stride = samples.len().div_ceil(bucket_count).max(1);
    let mut buckets = Vec::with_capacity(bucket_count);
    for bucket_index in 0..bucket_count {
        let start = bucket_index * stride;
        if start >= samples.len() {
            buckets.push(0.0);
            continue;
        }
        let end = ((bucket_index + 1) * stride).min(samples.len());
        let peak = samples[start..end]
            .iter()
            .map(|sample| (*sample as f32).abs() / i16::MAX as f32)
            .fold(0.0_f32, f32::max);
        buckets.push(peak);
    }

    let summary = WaveformSummary {
        duration_seconds,
        sample_rate_hz,
        buckets,
    };
    fs::write(destination, serde_json::to_vec_pretty(&summary)?)
        .with_context(|| format!("failed to save {}", destination.display()))?;
    Ok(summary)
}

pub fn load_waveform_summary(path: &Path) -> Result<WaveformSummary> {
    let bytes =
        fs::read(path).with_context(|| format!("failed to read waveform {}", path.display()))?;
    serde_json::from_slice(&bytes).map_err(Into::into)
}

fn probe_image(source: &Path, file_size: u64) -> Result<MediaMetadata> {
    let image = image::open(source)
        .with_context(|| format!("failed to open image {}", source.display()))?;
    let (width, height) = image.dimensions();
    let mime = match source
        .extension()
        .and_then(|ext| ext.to_str())
        .map(|ext| ext.to_ascii_lowercase())
        .as_deref()
    {
        Some("png") => Some("image/png".to_owned()),
        Some("jpg") | Some("jpeg") => Some("image/jpeg".to_owned()),
        Some("gif") => Some("image/gif".to_owned()),
        Some("bmp") => Some("image/bmp".to_owned()),
        Some("webp") => Some("image/webp".to_owned()),
        _ => None,
    };

    Ok(MediaMetadata {
        width: Some(width),
        height: Some(height),
        duration_seconds: None,
        frame_rate: None,
        has_audio: false,
        mime,
        codec: None,
        file_size,
    })
}

fn probe_av_with_ffprobe(source: &Path, kind: AssetKind, file_size: u64) -> Result<MediaMetadata> {
    let output = Command::new("ffprobe")
        .args([
            "-v",
            "quiet",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
        ])
        .arg(source)
        .output();

    let output = match output {
        Ok(output) if output.status.success() => output,
        Ok(output) => {
            warn!(
                "ffprobe returned {} for {}: {}",
                output.status,
                source.display(),
                String::from_utf8_lossy(&output.stderr)
            );
            return Ok(MediaMetadata {
                file_size,
                mime: Some(match kind {
                    AssetKind::Video => "video/*".to_owned(),
                    AssetKind::Audio => "audio/*".to_owned(),
                    _ => "application/octet-stream".to_owned(),
                }),
                ..Default::default()
            });
        }
        Err(error) => {
            warn!("ffprobe unavailable for {}: {error}", source.display());
            return Ok(MediaMetadata {
                file_size,
                mime: Some(match kind {
                    AssetKind::Video => "video/*".to_owned(),
                    AssetKind::Audio => "audio/*".to_owned(),
                    _ => "application/octet-stream".to_owned(),
                }),
                ..Default::default()
            });
        }
    };

    let json: Value = serde_json::from_slice(&output.stdout)
        .with_context(|| format!("failed to parse ffprobe output for {}", source.display()))?;

    let streams = json
        .get("streams")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();

    let format = json.get("format").cloned().unwrap_or(Value::Null);
    let duration_seconds = format
        .get("duration")
        .and_then(Value::as_str)
        .and_then(|raw| raw.parse::<f32>().ok());

    let mut metadata = MediaMetadata {
        duration_seconds,
        file_size,
        mime: Some(match kind {
            AssetKind::Video => "video/*".to_owned(),
            AssetKind::Audio => "audio/*".to_owned(),
            _ => "application/octet-stream".to_owned(),
        }),
        ..Default::default()
    };

    for stream in streams {
        match stream.get("codec_type").and_then(Value::as_str) {
            Some("video") => {
                metadata.width = stream
                    .get("width")
                    .and_then(Value::as_u64)
                    .and_then(|value| u32::try_from(value).ok());
                metadata.height = stream
                    .get("height")
                    .and_then(Value::as_u64)
                    .and_then(|value| u32::try_from(value).ok());
                metadata.codec = stream
                    .get("codec_name")
                    .and_then(Value::as_str)
                    .map(ToOwned::to_owned);
                metadata.frame_rate = stream
                    .get("avg_frame_rate")
                    .and_then(Value::as_str)
                    .and_then(parse_frame_rate);
            }
            Some("audio") => metadata.has_audio = true,
            _ => {}
        }
    }

    Ok(metadata)
}

fn generate_video_thumbnail(source: &Path, destination: &Path) -> Result<()> {
    let output = Command::new("ffmpeg")
        .args(["-y", "-i"])
        .arg(source)
        .args(["-vf", "thumbnail,scale=512:-1", "-frames:v", "1"])
        .arg(destination)
        .output();

    match output {
        Ok(output) if output.status.success() => Ok(()),
        Ok(output) => bail!(
            "ffmpeg thumbnail generation failed for {}: {}",
            source.display(),
            String::from_utf8_lossy(&output.stderr)
        ),
        Err(error) => Err(anyhow!(
            "ffmpeg is unavailable for video thumbnail generation: {error}"
        )),
    }
}

fn extract_video_frame_batch_to_disk(
    source: &Path,
    content_hash: &str,
    frame_index: u64,
    fps: f32,
    cache_dir: &Path,
) -> Result<()> {
    let start_frame = frame_index.saturating_sub(VIDEO_PREFETCH_BEFORE);
    let frame_count = (VIDEO_PREFETCH_BEFORE + VIDEO_PREFETCH_AFTER + 1) as usize;
    let batch_dir = cache_dir.join(format!("batch_{start_frame:08}"));
    if batch_dir.exists() {
        let _ = fs::remove_dir_all(&batch_dir);
    }
    fs::create_dir_all(&batch_dir)
        .with_context(|| format!("failed to create {}", batch_dir.display()))?;
    let pattern = batch_dir.join("frame_%04d.png");
    let start_seconds = start_frame as f32 / fps.max(1.0);
    let output = Command::new("ffmpeg")
        .args(["-y", "-ss", &format!("{start_seconds:.3}"), "-i"])
        .arg(source)
        .args(["-frames:v", &frame_count.to_string(), "-vsync", "0"])
        .arg(&pattern)
        .output();

    match output {
        Ok(output) if output.status.success() => {}
        Ok(output) => {
            let _ = fs::remove_dir_all(&batch_dir);
            bail!(
                "ffmpeg batched frame extraction failed for {}: {}",
                source.display(),
                String::from_utf8_lossy(&output.stderr)
            );
        }
        Err(error) => {
            let _ = fs::remove_dir_all(&batch_dir);
            return Err(anyhow!(
                "ffmpeg is unavailable for batched frame extraction: {error}"
            ));
        }
    }

    let mut generated = fs::read_dir(&batch_dir)?
        .filter_map(|entry| entry.ok())
        .map(|entry| entry.path())
        .filter(|path| {
            path.extension()
                .and_then(|ext| ext.to_str())
                .is_some_and(|ext| ext.eq_ignore_ascii_case("png"))
        })
        .collect::<Vec<_>>();
    generated.sort();

    for (offset, path) in generated.iter().enumerate() {
        let target_frame = start_frame + offset as u64;
        let destination = cache_dir.join(format!("{content_hash}_{target_frame:08}.png"));
        if !destination.exists() {
            fs::copy(path, &destination).with_context(|| {
                format!(
                    "failed to copy {} to {}",
                    path.display(),
                    destination.display()
                )
            })?;
        }
    }

    let _ = fs::remove_dir_all(&batch_dir);
    Ok(())
}

fn decode_video_frame_batch_to_memory(
    source: &Path,
    namespace_hash: &str,
    content_hash: &str,
    frame_index: u64,
    fps: f32,
    width: u32,
    height: u32,
) -> Result<()> {
    let frame_bytes = (width as usize)
        .saturating_mul(height as usize)
        .saturating_mul(4);
    if frame_bytes == 0 {
        bail!(
            "video frame dimensions are invalid for {}",
            source.display()
        );
    }

    let preferred_frames = (VIDEO_PREFETCH_BEFORE + VIDEO_PREFETCH_AFTER + 1) as usize;
    let budget_frames = (VIDEO_PREFETCH_MEMORY_BUDGET_BYTES / frame_bytes)
        .max(VIDEO_PREFETCH_MIN_FRAMES)
        .max(1);
    let frame_count = preferred_frames.min(budget_frames).max(1);
    let before_count = VIDEO_PREFETCH_BEFORE.min(frame_index) as usize;
    let before_count = before_count.min(frame_count.saturating_sub(1));
    let start_frame = frame_index.saturating_sub(before_count as u64);
    let start_seconds = start_frame as f32 / fps.max(1.0);

    let output = Command::new("ffmpeg")
        .args(["-v", "error", "-ss", &format!("{start_seconds:.3}"), "-i"])
        .arg(source)
        .args([
            "-frames:v",
            &frame_count.to_string(),
            "-vsync",
            "0",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgba",
            "-",
        ])
        .output();

    let output = match output {
        Ok(output) if output.status.success() => output,
        Ok(output) => {
            bail!(
                "ffmpeg raw batch decode failed for {}: {}",
                source.display(),
                String::from_utf8_lossy(&output.stderr)
            );
        }
        Err(error) => {
            return Err(anyhow!(
                "ffmpeg is unavailable for raw batch decode: {error}"
            ));
        }
    };

    let decoded_frames = output.stdout.len() / frame_bytes;
    if decoded_frames == 0 {
        bail!("ffmpeg returned no raw frames for {}", source.display());
    }

    let mut cache = global_video_frame_cache()
        .lock()
        .map_err(|_| anyhow!("video frame cache lock poisoned"))?;
    for offset in 0..decoded_frames {
        let byte_start = offset * frame_bytes;
        let byte_end = byte_start + frame_bytes;
        let bytes = output.stdout[byte_start..byte_end].to_vec();
        let image = image::RgbaImage::from_raw(width, height, bytes).ok_or_else(|| {
            anyhow!(
                "failed to reconstruct raw RGBA frame {} for {}",
                start_frame + offset as u64,
                source.display()
            )
        })?;
        cache.insert(
            format!(
                "{namespace_hash}:{content_hash}:{}",
                start_frame + offset as u64
            ),
            image,
        );
    }
    Ok(())
}

fn prime_memory_cache_from_disk(
    cache: &mut VideoFrameCache,
    cache_dir: &Path,
    content_hash: &str,
    frame_index: u64,
) -> Result<()> {
    let start = frame_index.saturating_sub(VIDEO_PREFETCH_BEFORE);
    let end = frame_index.saturating_add(VIDEO_PREFETCH_AFTER);
    for candidate in start..=end {
        let path = cache_dir.join(format!("{content_hash}_{candidate:08}.png"));
        if !path.exists() {
            continue;
        }
        let image = image::open(&path)
            .with_context(|| format!("failed to open prefetched frame {}", path.display()))?
            .to_rgba8();
        let key_prefix = cache_dir
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or("video");
        cache.insert(format!("{key_prefix}:{content_hash}:{candidate}"), image);
    }
    Ok(())
}

fn parse_frame_rate(raw: &str) -> Option<f32> {
    let (num, den) = raw.split_once('/')?;
    let numerator = num.parse::<f32>().ok()?;
    let denominator = den.parse::<f32>().ok()?;
    if denominator.abs() < f32::EPSILON {
        None
    } else {
        Some(numerator / denominator)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{ImageBuffer, Rgba};
    use tempfile::tempdir;

    #[test]
    fn hashing_is_deterministic() {
        let temp = tempdir().unwrap();
        let path = temp.path().join("sample.png");
        let image = ImageBuffer::<Rgba<u8>, _>::from_pixel(8, 8, Rgba([1, 2, 3, 255]));
        image.save(&path).unwrap();

        let first = compute_content_hash(&path).unwrap();
        let second = compute_content_hash(&path).unwrap();

        assert_eq!(first, second);
    }

    #[test]
    fn probing_images_extracts_dimensions() {
        let temp = tempdir().unwrap();
        let path = temp.path().join("image.png");
        let image = ImageBuffer::<Rgba<u8>, _>::from_pixel(32, 16, Rgba([10, 20, 30, 255]));
        image.save(&path).unwrap();

        let plan = prepare_import_plan(&path).unwrap();

        assert_eq!(plan.kind, AssetKind::Image);
        assert_eq!(plan.metadata.width, Some(32));
        assert_eq!(plan.metadata.height, Some(16));
    }
}
