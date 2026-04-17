use anyhow::{Context, Result, anyhow};
use serde::{Deserialize, Serialize};
use std::{
    env, fs,
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
};
use thiserror::Error;
use time::{OffsetDateTime, format_description::well_known::Rfc3339};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub enum BodyModelBackend {
    Hmr2Windows,
    FourDHumans,
    Phalp,
}

impl BodyModelBackend {
    pub fn label(&self) -> &'static str {
        match self {
            Self::Hmr2Windows => "HMR2 (Windows)",
            Self::FourDHumans => "4DHumans",
            Self::Phalp => "PHALP",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct BodyTrackArtifact {
    pub track_id: i64,
    pub frame_count: usize,
    pub start_frame: i64,
    pub end_frame: i64,
    pub mean_confidence: f32,
    pub joints_json: Option<String>,
    pub smpl_npz: Option<String>,
    pub preview_mesh_obj: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct BodyModelManifest {
    pub generated_at: String,
    pub backend: String,
    pub source_video: String,
    pub render_video: Option<String>,
    pub raw_tracklet_pkl: Option<String>,
    pub selected_track_id: Option<i64>,
    pub tracks: Vec<BodyTrackArtifact>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct BodyModelWorkerStatus {
    pub phase: String,
    pub message: String,
    pub progress: f32,
    pub backend: Option<String>,
    pub updated_at: String,
    pub manifest_path: Option<String>,
    pub error: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Default)]
pub struct BodyModelInstallStatus {
    pub python_path: Option<PathBuf>,
    pub backend_root: Option<PathBuf>,
    pub smpl_model_path: Option<PathBuf>,
    pub runtime_ready: bool,
    pub smpl_ready: bool,
    pub overall_ready: bool,
    pub install_error: Option<String>,
}

#[derive(Debug, Clone)]
pub struct BodyModelRuntime {
    pub workspace_root: PathBuf,
    pub python_path: Option<PathBuf>,
    pub four_d_humans_root: Option<PathBuf>,
    pub phalp_root: Option<PathBuf>,
    pub smpl_model_path: Option<PathBuf>,
    pub worker_script_path: PathBuf,
    pub install_status: Option<BodyModelInstallStatus>,
}

impl BodyModelRuntime {
    pub fn discover(workspace_root: impl Into<PathBuf>) -> Self {
        let workspace_root = workspace_root.into();
        let python_path = [
            env::var_os("ASCII_V2_BODY_PYTHON")
                .map(PathBuf::from)
                .filter(|path| path.is_file()),
            [
                workspace_root
                    .join(".venv-body")
                    .join("Scripts")
                    .join("python.exe"),
                workspace_root
                    .join(".venv-model")
                    .join("Scripts")
                    .join("python.exe"),
            ]
            .into_iter()
            .find(|path| path.is_file()),
        ]
        .into_iter()
        .flatten()
        .next();

        let four_d_humans_root = [
            workspace_root.join("vendor").join("4D-Humans"),
            workspace_root.join("vendor").join("4d-humans"),
        ]
        .into_iter()
        .find(|path| path.join("track.py").is_file());
        let phalp_root = workspace_root
            .join("vendor")
            .join("PHALP")
            .join("scripts")
            .join("demo.py")
            .parent()
            .and_then(|parent| parent.parent())
            .map(Path::to_path_buf)
            .filter(|path| path.join("scripts").join("demo.py").is_file());
        let smpl_model_path = discover_smpl_model(&workspace_root);
        let worker_script_path = workspace_root.join("scripts").join("body_model_worker.py");
        let install_status = discover_install_status(&workspace_root);
        Self {
            workspace_root,
            python_path,
            four_d_humans_root,
            phalp_root,
            smpl_model_path,
            worker_script_path,
            install_status,
        }
    }

    pub fn available_backend(&self) -> Option<BodyModelBackend> {
        if self.four_d_humans_root.is_some() {
            Some(BodyModelBackend::Hmr2Windows)
        } else if self.phalp_root.is_some() {
            Some(BodyModelBackend::Phalp)
        } else {
            None
        }
    }

    pub fn missing_items(&self) -> Vec<&'static str> {
        let mut missing = Vec::new();
        if self.python_path.is_none() {
            missing.push(".venv-body/Scripts/python.exe");
        }
        if self.available_backend().is_none() {
            missing.push("vendor/4D-Humans");
        }
        if self.smpl_model_path.is_none() {
            missing.push("SMPL neutral model");
        }
        if !self.worker_script_path.is_file() {
            missing.push("scripts/body_model_worker.py");
        }
        missing
    }

    pub fn is_ready(&self) -> bool {
        if let Some(status) = &self.install_status {
            status.runtime_ready && status.smpl_ready
        } else {
            self.missing_items().is_empty()
        }
    }

    pub fn summary(&self) -> String {
        if let Some(status) = &self.install_status {
            if status.runtime_ready && status.smpl_ready {
                return format!(
                    "Body model runtime ready ({})",
                    self.available_backend()
                        .map(|backend| backend.label())
                        .unwrap_or("unknown")
                );
            }
            if status.runtime_ready && !status.smpl_ready {
                return "Body model Python runtime is installed, but the SMPL neutral model is missing. Place it under models/ and rerun the app.".to_owned();
            }
            if let Some(error) = &status.install_error {
                return format!(
                    "Body model install incomplete: {}. Rerun scripts/setup-body-model-runtime.ps1",
                    error
                );
            }
        }

        if self.is_ready() {
            format!(
                "Body model runtime ready ({})",
                self.available_backend()
                    .map(|backend| backend.label())
                    .unwrap_or("unknown")
            )
        } else if self.python_path.is_some()
            && self.available_backend().is_some()
            && self.smpl_model_path.is_none()
        {
            "Body model Python runtime is installed, but the SMPL neutral model is missing. Place it under models/ and rerun the app.".to_owned()
        } else {
            format!(
                "Missing body-model runtime: {}. Run scripts/setup-body-model-runtime.ps1",
                self.missing_items().join(", ")
            )
        }
    }
}

#[derive(Debug, Clone)]
pub struct BodyModelRequest {
    pub source_video: PathBuf,
    pub output_dir: PathBuf,
    pub status_path: PathBuf,
    pub manifest_path: PathBuf,
    pub log_path: PathBuf,
}

#[derive(Debug, Error)]
pub enum BodyModelError {
    #[error("body model runtime is not ready")]
    RuntimeUnavailable,
}

pub fn spawn_body_model_worker(
    runtime: &BodyModelRuntime,
    request: &BodyModelRequest,
) -> Result<Child> {
    if !runtime.is_ready() {
        return Err(BodyModelError::RuntimeUnavailable.into());
    }
    fs::create_dir_all(&request.output_dir)
        .with_context(|| format!("failed to create {}", request.output_dir.display()))?;
    if let Some(parent) = request.status_path.parent() {
        fs::create_dir_all(parent)
            .with_context(|| format!("failed to create {}", parent.display()))?;
    }

    let python = runtime
        .python_path
        .as_ref()
        .ok_or(BodyModelError::RuntimeUnavailable)?;
    let backend_root = runtime
        .four_d_humans_root
        .as_ref()
        .ok_or(BodyModelError::RuntimeUnavailable)?;
    let log_file = fs::File::create(&request.log_path)
        .with_context(|| format!("failed to create {}", request.log_path.display()))?;
    let log_file_err = log_file
        .try_clone()
        .with_context(|| format!("failed to clone {}", request.log_path.display()))?;

    let mut command = Command::new(python);
    command
        .arg(&runtime.worker_script_path)
        .arg("generate")
        .arg("--source")
        .arg(&request.source_video)
        .arg("--output")
        .arg(&request.output_dir)
        .arg("--manifest")
        .arg(&request.manifest_path)
        .arg("--status")
        .arg(&request.status_path)
        .arg("--backend-root")
        .arg(backend_root);

    if let Some(smpl_model) = &runtime.smpl_model_path {
        command.arg("--smpl-model").arg(smpl_model);
    }

    command
        .current_dir(&runtime.workspace_root)
        .stdin(Stdio::null())
        .stdout(Stdio::from(log_file))
        .stderr(Stdio::from(log_file_err));

    command
        .spawn()
        .with_context(|| format!("failed to spawn {}", runtime.worker_script_path.display()))
}

pub fn read_worker_status(path: &Path) -> Result<Option<BodyModelWorkerStatus>> {
    if !path.is_file() {
        return Ok(None);
    }
    let bytes = fs::read(path).with_context(|| format!("failed to read {}", path.display()))?;
    let status = serde_json::from_slice(&bytes)
        .with_context(|| format!("failed to parse {}", path.display()))?;
    Ok(Some(status))
}

pub fn read_manifest(path: &Path) -> Result<BodyModelManifest> {
    let bytes = fs::read(path).with_context(|| format!("failed to read {}", path.display()))?;
    serde_json::from_slice(&bytes).with_context(|| format!("failed to parse {}", path.display()))
}

pub fn relative_to(root: &Path, path: &Path) -> String {
    path.strip_prefix(root)
        .unwrap_or(path)
        .to_string_lossy()
        .replace('\\', "/")
}

pub fn now_rfc3339() -> Result<String> {
    OffsetDateTime::now_utc()
        .format(&Rfc3339)
        .map_err(Into::into)
}

fn discover_smpl_model(workspace_root: &Path) -> Option<PathBuf> {
    env::var_os("ASCII_V2_SMPL_MODEL_PATH")
        .map(PathBuf::from)
        .filter(|path| path.is_file())
        .or_else(|| {
            [
                workspace_root
                    .join("models")
                    .join("basicModel_neutral_lbs_10_207_0_v1.0.0.pkl"),
                workspace_root
                    .join("vendor")
                    .join("smpl")
                    .join("basicModel_neutral_lbs_10_207_0_v1.0.0.pkl"),
            ]
            .into_iter()
            .find(|path| path.is_file())
        })
}

fn discover_install_status(workspace_root: &Path) -> Option<BodyModelInstallStatus> {
    let bytes = fs::read(
        workspace_root
            .join(".tmp-runtime")
            .join("body-model-runtime-status.json"),
    )
    .ok()?;
    serde_json::from_slice(&bytes).ok()
}

pub fn job_paths(project_root: &Path, job_id: &str) -> Result<BodyModelRequest> {
    let output_dir = project_root.join("cache").join("body_models").join(job_id);
    let status_path = output_dir.join("status.json");
    let manifest_path = output_dir.join("manifest.json");
    let log_path = output_dir.join("worker.log");
    Ok(BodyModelRequest {
        source_video: PathBuf::new(),
        output_dir,
        status_path,
        manifest_path,
        log_path,
    })
}

pub fn resolve_existing_artifact(output_dir: &Path, relative: &str) -> Result<PathBuf> {
    let resolved = output_dir.join(relative);
    if !resolved.exists() {
        return Err(anyhow!(
            "expected artifact {} under {}",
            relative,
            output_dir.display()
        ));
    }
    Ok(resolved)
}
