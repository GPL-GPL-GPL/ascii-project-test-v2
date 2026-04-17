mod studio;

use anyhow::Result;
use egui::ViewportId;
use egui_wgpu::{RendererOptions, WgpuConfiguration, winit::Painter};
use egui_winit::{State as EguiWinitState, pixels_per_point};
use platform_win::ensure_windows_runtime;
use std::{num::NonZeroU32, sync::Arc, time::Instant};
use studio::StudioState;
use tracing::{error, info};
use tracing_subscriber::EnvFilter;
use winit::{
    application::ApplicationHandler,
    dpi::LogicalSize,
    event::WindowEvent,
    event_loop::{ActiveEventLoop, ControlFlow, EventLoop},
    window::{Window, WindowId},
};

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(EnvFilter::from_default_env().add_directive("info".parse()?))
        .init();

    let runtime_status = ensure_windows_runtime()?;
    if runtime_status.is_complete() {
        info!("{}", runtime_status.summary());
    } else {
        error!("{}", runtime_status.summary());
    }

    let event_loop = EventLoop::new()?;
    let mut app = NativeStudioApp::new(runtime_status);
    event_loop.run_app(&mut app)?;
    Ok(())
}

struct NativeStudioApp {
    egui_ctx: egui::Context,
    egui_state: Option<EguiWinitState>,
    painter: Option<Painter>,
    window: Option<Arc<Window>>,
    studio: StudioState,
}

impl Default for NativeStudioApp {
    fn default() -> Self {
        Self::new(platform_win::DevRuntimeStatus::default())
    }
}

impl NativeStudioApp {
    fn new(runtime_status: platform_win::DevRuntimeStatus) -> Self {
        Self {
            egui_ctx: egui::Context::default(),
            egui_state: None,
            painter: None,
            window: None,
            studio: StudioState::new(runtime_status),
        }
    }

    fn initialize_window(&mut self, event_loop: &ActiveEventLoop) -> Result<()> {
        if self.window.is_some() {
            return Ok(());
        }

        let attributes = Window::default_attributes()
            .with_title("ascii-project-test-v2")
            .with_inner_size(LogicalSize::new(1600.0, 980.0));
        let window = Arc::new(event_loop.create_window(attributes)?);

        let mut painter = pollster::block_on(Painter::new(
            self.egui_ctx.clone(),
            WgpuConfiguration {
                desired_maximum_frame_latency: Some(1),
                ..WgpuConfiguration::default()
            },
            false,
            RendererOptions::default(),
        ));
        pollster::block_on(painter.set_window(ViewportId::ROOT, Some(window.clone())))?;

        let egui_state = EguiWinitState::new(
            self.egui_ctx.clone(),
            ViewportId::ROOT,
            window.as_ref(),
            Some(window.scale_factor() as f32),
            window.theme(),
            painter.max_texture_side(),
        );

        self.window = Some(window);
        self.painter = Some(painter);
        self.egui_state = Some(egui_state);
        info!("Native shell initialized");
        Ok(())
    }

    fn redraw(&mut self) {
        let (Some(window), Some(egui_state), Some(painter)) = (
            self.window.as_ref(),
            self.egui_state.as_mut(),
            self.painter.as_mut(),
        ) else {
            return;
        };

        let render_state = painter.render_state();
        let raw_input = egui_state.take_egui_input(window.as_ref());
        let full_output = self.egui_ctx.run_ui(raw_input, |ui| {
            self.studio.ui(ui, render_state.as_ref());
        });
        egui_state.handle_platform_output(window.as_ref(), full_output.platform_output);

        let ppp = pixels_per_point(&self.egui_ctx, window.as_ref());
        let clipped_primitives = self.egui_ctx.tessellate(full_output.shapes, ppp);
        let present_start = Instant::now();
        let _vsync = painter.paint_and_update_textures(
            ViewportId::ROOT,
            ppp,
            [0.05, 0.06, 0.08, 1.0],
            &clipped_primitives,
            &full_output.textures_delta,
            vec![],
        );
        self.studio
            .note_present_timing(present_start.elapsed().as_secs_f32() * 1000.0);
    }
}

impl ApplicationHandler for NativeStudioApp {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if let Err(error) = self.initialize_window(event_loop) {
            error!("failed to initialize native window: {error:#}");
            event_loop.exit();
        }
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        window_id: WindowId,
        event: WindowEvent,
    ) {
        let Some(window) = self.window.as_ref() else {
            return;
        };
        if window.id() != window_id {
            return;
        }

        if let Some(egui_state) = self.egui_state.as_mut() {
            let event_response = egui_state.on_window_event(window.as_ref(), &event);
            if event_response.repaint {
                window.request_redraw();
            }
        }

        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(size) => {
                if let Some(painter) = self.painter.as_mut() {
                    if let (Some(width), Some(height)) =
                        (NonZeroU32::new(size.width), NonZeroU32::new(size.height))
                    {
                        painter.on_window_resized(ViewportId::ROOT, width, height);
                    }
                }
                window.request_redraw();
            }
            WindowEvent::RedrawRequested => self.redraw(),
            WindowEvent::ScaleFactorChanged { .. } => window.request_redraw(),
            _ => {}
        }
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        event_loop.set_control_flow(ControlFlow::Wait);
        if let Some(window) = &self.window {
            if self.studio.should_request_redraw() {
                event_loop.set_control_flow(ControlFlow::Poll);
                window.request_redraw();
            } else if let Some(deadline) = self.studio.next_redraw_deadline() {
                event_loop.set_control_flow(ControlFlow::WaitUntil(deadline));
            }
        }
    }
}
