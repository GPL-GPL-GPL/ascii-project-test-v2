//! Windows-focused shell helpers and repo-local runtime discovery.

use anyhow::Result;
use rfd::FileDialog;
use std::{
    env,
    path::{Path, PathBuf},
};

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DevRuntimeStatus {
    pub workspace_root: PathBuf,
    pub ffmpeg_path: Option<PathBuf>,
    pub ffprobe_path: Option<PathBuf>,
    pub onnxruntime_path: Option<PathBuf>,
    pub onnxruntime_shared_path: Option<PathBuf>,
    pub depth_model_path: Option<PathBuf>,
}

impl DevRuntimeStatus {
    pub fn missing_items(&self) -> Vec<&'static str> {
        let mut missing = Vec::new();
        if self.ffmpeg_path.is_none() {
            missing.push("ffmpeg.exe");
        }
        if self.ffprobe_path.is_none() {
            missing.push("ffprobe.exe");
        }
        if self.onnxruntime_path.is_none() {
            missing.push("onnxruntime.dll");
        }
        if self.onnxruntime_shared_path.is_none() {
            missing.push("onnxruntime_providers_shared.dll");
        }
        if self.depth_model_path.is_none() {
            missing.push("models/depth-small.onnx");
        }
        missing
    }

    pub fn is_complete(&self) -> bool {
        self.missing_items().is_empty()
    }

    pub fn summary(&self) -> String {
        let missing = self.missing_items();
        if missing.is_empty() {
            "Repo-local runtime ready".to_owned()
        } else {
            format!(
                "Missing runtime assets: {}. Run scripts/setup-dev-runtime.ps1",
                missing.join(", ")
            )
        }
    }

}

pub fn ensure_windows_runtime() -> Result<DevRuntimeStatus> {
    #[cfg(not(target_os = "windows"))]
    anyhow::bail!("platform-win helpers can only be used on Windows");

    #[cfg(target_os = "windows")]
    {
        let status = discover_dev_runtime();
        configure_process_runtime(&status);
        Ok(status)
    }
}

pub fn discover_dev_runtime() -> DevRuntimeStatus {
    let workspace_root = discover_workspace_root();
    DevRuntimeStatus {
        ffmpeg_path: discover_repo_binary(&workspace_root, "ffmpeg.exe")
            .or_else(|| command_from_path("ffmpeg.exe")),
        ffprobe_path: discover_repo_binary(&workspace_root, "ffprobe.exe")
            .or_else(|| command_from_path("ffprobe.exe")),
        onnxruntime_path: discover_onnxruntime_dll(&workspace_root),
        onnxruntime_shared_path: discover_onnxruntime_shared_dll(&workspace_root),
        depth_model_path: discover_default_depth_model(&workspace_root),
        workspace_root,
    }
}

pub fn discover_workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("."))
}

pub fn discover_repo_binary(workspace_root: &Path, binary_name: &str) -> Option<PathBuf> {
    [
        workspace_root
            .join("vendor")
            .join("ffmpeg")
            .join("bin")
            .join(binary_name),
        workspace_root.join("vendor").join("bin").join(binary_name),
        workspace_root.join(binary_name),
    ]
    .into_iter()
    .find(|path| path.is_file())
}

pub fn discover_onnxruntime_dll(workspace_root: &Path) -> Option<PathBuf> {
    [
        workspace_root
            .join("vendor")
            .join("onnxruntime")
            .join("onnxruntime.dll"),
        workspace_root.join("onnxruntime.dll"),
    ]
    .into_iter()
    .find(|path| path.is_file())
}

pub fn discover_onnxruntime_shared_dll(workspace_root: &Path) -> Option<PathBuf> {
    [
        workspace_root
            .join("vendor")
            .join("onnxruntime")
            .join("onnxruntime_providers_shared.dll"),
        workspace_root.join("onnxruntime_providers_shared.dll"),
    ]
    .into_iter()
    .find(|path| path.is_file())
}

pub fn discover_default_depth_model(workspace_root: &Path) -> Option<PathBuf> {
    [
        workspace_root.join("models").join("depth-small.onnx"),
        workspace_root
            .join("assets")
            .join("models")
            .join("depth-small.onnx"),
    ]
    .into_iter()
    .find(|path| path.is_file())
}

pub fn configure_process_runtime(status: &DevRuntimeStatus) {
    if let Some(ffmpeg_dir) = status
        .ffmpeg_path
        .as_ref()
        .and_then(|path| path.parent())
        .map(Path::to_path_buf)
    {
        prepend_path_entry(&ffmpeg_dir);
        set_env_var("ASCII_V2_FFMPEG_DIR", &ffmpeg_dir);
    }
    if let Some(ffmpeg) = &status.ffmpeg_path {
        set_env_var("ASCII_V2_FFMPEG_PATH", ffmpeg);
    }
    if let Some(ffprobe) = &status.ffprobe_path {
        set_env_var("ASCII_V2_FFPROBE_PATH", ffprobe);
    }
    if let Some(onnxruntime) = &status.onnxruntime_path {
        if let Some(onnx_dir) = onnxruntime.parent() {
            prepend_path_entry(onnx_dir);
        }
        set_env_var("ORT_DYLIB_PATH", onnxruntime);
    }
    if let Some(model) = &status.depth_model_path {
        set_env_var("ASCII_DEPTH_MODEL_PATH", model);
    }
}

pub fn pick_project_root() -> Option<PathBuf> {
    FileDialog::new()
        .set_title("Open Project Folder")
        .pick_folder()
}

pub fn pick_new_project_root() -> Option<PathBuf> {
    FileDialog::new()
        .set_title("Choose New Project Folder")
        .pick_folder()
}

pub fn pick_import_media() -> Option<PathBuf> {
    let mut dialog = FileDialog::new();
    if let Some(directory) = default_media_pick_dir() {
        dialog = dialog.set_directory(directory);
    }
    dialog
        .set_title("Import Media")
        .add_filter(
            "Media",
            &[
                "png", "jpg", "jpeg", "gif", "bmp", "webp", "mp4", "avi", "mov", "webm", "mkv",
                "wav", "mp3", "flac", "aac", "ogg", "m4a",
            ],
        )
        .pick_file()
}

pub fn pick_open_file() -> Option<PathBuf> {
    let mut dialog = FileDialog::new();
    if let Some(directory) = default_media_pick_dir() {
        dialog = dialog.set_directory(directory);
    }
    dialog
        .set_title("Open File")
        .add_filter(
            "Media",
            &[
                "png", "jpg", "jpeg", "gif", "bmp", "webp", "mp4", "avi", "mov", "webm", "mkv",
                "wav", "mp3", "flac", "aac", "ogg", "m4a",
            ],
        )
        .pick_file()
}

pub fn pick_export_destination(default_name: &str, extension: &str) -> Option<PathBuf> {
    FileDialog::new()
        .set_title("Export")
        .set_file_name(default_name)
        .add_filter(extension, &[extension])
        .save_file()
}

pub fn pick_save_project_root() -> Option<PathBuf> {
    FileDialog::new().set_title("Save Project As").pick_folder()
}

fn command_from_path(binary_name: &str) -> Option<PathBuf> {
    let path_var = env::var_os("PATH")?;
    env::split_paths(&path_var)
        .map(|entry| entry.join(binary_name))
        .find(|path| path.is_file())
}

fn default_media_pick_dir() -> Option<PathBuf> {
    let user_profile = env::var_os("USERPROFILE").map(PathBuf::from)?;
    [
        user_profile.join("Downloads"),
        user_profile.join("Videos"),
        user_profile.join("Pictures"),
        user_profile,
    ]
    .into_iter()
    .find(|path| path.is_dir())
}

fn prepend_path_entry(entry: &Path) {
    let mut paths = env::var_os("PATH")
        .map(|value| env::split_paths(&value).collect::<Vec<_>>())
        .unwrap_or_default();
    if paths.iter().any(|existing| existing == entry) {
        return;
    }
    paths.insert(0, entry.to_path_buf());
    if let Ok(joined) = env::join_paths(paths) {
        set_env_var("PATH", joined);
    }
}

fn set_env_var<K: AsRef<std::ffi::OsStr>, V: AsRef<std::ffi::OsStr>>(key: K, value: V) {
    // SAFETY: this desktop app updates process-local environment variables during startup
    // before launching any user-managed child processes. The values come from discovered
    // filesystem paths inside the current workspace or the inherited PATH.
    unsafe { env::set_var(key, value) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use tempfile::tempdir;

    #[test]
    fn runtime_status_reports_missing_assets() {
        let status = DevRuntimeStatus::default();
        assert!(!status.is_complete());
        assert!(status.summary().contains("scripts/setup-dev-runtime.ps1"));
    }

    #[test]
    fn discovery_finds_repo_local_runtime_files() {
        let temp = tempdir().unwrap();
        let workspace = temp.path();
        let ffmpeg_dir = workspace.join("vendor").join("ffmpeg").join("bin");
        let ort_dir = workspace.join("vendor").join("onnxruntime");
        let model_dir = workspace.join("models");
        fs::create_dir_all(&ffmpeg_dir).unwrap();
        fs::create_dir_all(&ort_dir).unwrap();
        fs::create_dir_all(&model_dir).unwrap();
        fs::write(ffmpeg_dir.join("ffmpeg.exe"), b"bin").unwrap();
        fs::write(ffmpeg_dir.join("ffprobe.exe"), b"bin").unwrap();
        fs::write(ort_dir.join("onnxruntime.dll"), b"dll").unwrap();
        fs::write(ort_dir.join("onnxruntime_providers_shared.dll"), b"dll").unwrap();
        fs::write(model_dir.join("depth-small.onnx"), b"model").unwrap();

        assert!(discover_repo_binary(workspace, "ffmpeg.exe").is_some());
        assert!(discover_repo_binary(workspace, "ffprobe.exe").is_some());
        assert!(discover_onnxruntime_dll(workspace).is_some());
        assert!(discover_onnxruntime_shared_dll(workspace).is_some());
        assert!(discover_default_depth_model(workspace).is_some());
    }

    #[test]
    fn default_media_dir_prefers_downloads_then_videos() {
        let temp = tempdir().unwrap();
        let user_root = temp.path().join("User");
        let downloads = user_root.join("Downloads");
        let videos = user_root.join("Videos");
        fs::create_dir_all(&videos).unwrap();

        let previous = env::var_os("USERPROFILE");
        unsafe { env::set_var("USERPROFILE", &user_root) };
        assert_eq!(default_media_pick_dir(), Some(videos.clone()));

        fs::create_dir_all(&downloads).unwrap();
        assert_eq!(default_media_pick_dir(), Some(downloads));

        match previous {
            Some(value) => unsafe { env::set_var("USERPROFILE", value) },
            None => unsafe { env::remove_var("USERPROFILE") },
        }
    }
}
