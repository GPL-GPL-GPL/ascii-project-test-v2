# ascii-project-test-v2

Native Rust rewrite of the media effects editor.

Current implementation scope:

- Rust workspace with project/database foundations
- native `winit` + `wgpu` + `egui` shell
- persisted project model and asset registry
- custom node graph canvas
- custom timeline canvas
- typed canonical render graph
- CPU-backed preview/export prototype for image compositions

The existing `ascii-project-test` application remains the behavior reference while this workspace grows into the full native replacement.
