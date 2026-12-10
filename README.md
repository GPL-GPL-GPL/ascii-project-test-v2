# ascii-project-test-v2

A native Windows desktop editor for stylized image and video effects (pixel sort, ASCII art, chromatic shift, streak and glitch) with depth-based 3D previews, written in Rust on `winit`, `wgpu` and `egui`. Depth maps come from an on-device model (Depth Anything V2 Small through ONNX Runtime with DirectML). It is a native rewrite of an earlier version of the editor and is still in progress.

## Status

Runs today: open an image or video into a temporary session, preview it on the GPU, switch to the 3D tab for depth-based extrude or parallax views with an orbit camera, play video sources on the timeline, and export PNG, or MP4 for video sources.

Not built yet: a node graph editor. The effect chain is stored and rendered as a graph, but the app has no control to add, remove or reconnect nodes. A new session contains only the source and output nodes, so the five effects (and ASCII text/HTML export, which needs an ASCII node) are not reachable from the UI yet. They are implemented in both renderers and covered by tests. Clip trimming and additional timeline tracks are also not built.

## Current implementation scope

- Rust workspace with project/database foundations: each project is a folder with a SQLite database (`project.sqlite`, schema version 3) plus `assets/`, `cache/`, `proxies/`, `exports/` and `thumbnails/`
- native `winit` + `wgpu` + `egui` shell (Windows only)
- persisted project model and asset registry: imported media is copied into the project and identified by content hash; video imports get a proxy file and, when they carry audio, a waveform summary
- temporary sessions under `%LOCALAPPDATA%\ascii-project-test-v2\sessions` (the five most recent are kept, and the latest is reopened on launch), with **Save Project As** to keep one as a normal project
- typed canonical render graph: typed node kinds and parameters, compiled in dependency order with cycle detection
- effect nodes in the graph model: pixel sort, ASCII (blocks, classic or dense charsets), chromatic shift, streak, glitch; edited and bypassed in the inspector when present in a composition
- GPU renderer on `wgpu` with WGSL shaders, with a CPU renderer kept for parity tests and as a fallback in debug builds
- custom timeline canvas: one video track, clips added on import, drag to move clips, click to set the playhead, scroll to zoom and pan, waveform overlay, Space to play or pause
- depth inference: ONNX Runtime with DirectML, falling back to a CPU estimate from luminance and edges when the runtime or model is missing; for video, depth is prepared per frame (every 1, 2 or 4 frames) and cached before 3D playback
- 3D preview: extrude and parallax modes with depth strength, smoothing and layer controls; drag to orbit, middle-drag to pan, scroll to dolly
- export: PNG, ASCII text, ASCII HTML, and MP4 (video sources only; frames are rendered to PNG and encoded with FFmpeg, with the source video's audio); ASCII text and HTML need an ASCII node in the composition
- media probing, frame decoding, proxies and waveforms through the FFmpeg command-line tools

## Workspace

| Crate | Role |
|-------|------|
| `app-shell` | The desktop app: window, egui panels, timeline, 3D tab, export |
| `project-core` | Project folders, SQLite persistence, compositions, sequences, assets |
| `render-core` | Graph compilation, GPU and CPU renderers, WGSL shaders |
| `media-core` | Import, hashing, thumbnails, FFmpeg frame extraction and encoding |
| `ml-core` | Depth providers: DirectML through ONNX Runtime, CPU fallback |
| `platform-win` | File dialogs and discovery of the local FFmpeg, ONNX Runtime and model files |

## Running

```powershell
.\scripts\setup-dev-runtime.ps1     # downloads FFmpeg, ONNX Runtime (DirectML) and the depth model
cargo run -p app-shell
cargo test
```

`setup-dev-runtime.ps1` places FFmpeg in `vendor\ffmpeg\bin` (gyan.dev essentials build), ONNX Runtime DirectML 1.24.2 in `vendor\onnxruntime` (from NuGet), and the Depth Anything V2 Small ONNX model at `models\depth-small.onnx` (from the onnx-community repository on Hugging Face). Pass `-Force` to download again. The app also finds `ffmpeg.exe` and `ffprobe.exe` on `PATH`, and reports any missing runtime file in its status bar.

GPU tests are skipped when no graphics adapter is available.
