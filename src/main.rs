mod application;
mod graphics;
mod lighting;

use anyhow::Result;
use imgui::Context as ImguiContext;
use imgui_winit_support::{HiDpiMode, WinitPlatform};
use std::time::Instant;
use winit::{
    dpi::LogicalSize,
    event::{Event, WindowEvent},
    event_loop::{ControlFlow, EventLoop},
    window::Window,
};

#[allow(deprecated)]
fn main() -> Result<()> {
    let event_loop = EventLoop::new()?;
    event_loop.set_control_flow(ControlFlow::Poll);
    let attrs = Window::default_attributes()
        .with_title("Lab 2 - Lighting (Vulkan)")
        .with_inner_size(LogicalSize::new(1280.0, 720.0));
    let window = event_loop.create_window(attrs)?;

    let mut imgui = ImguiContext::create();
    imgui.set_ini_filename(None);
    let mut platform = WinitPlatform::new(&mut imgui);
    platform.attach_window(imgui.io_mut(), &window, HiDpiMode::Default);
    let mut graphics = graphics::Graphics::new(&window, &mut imgui)?;
    let mut app = application::initialize();
    graphics.upload_vertices(&app.vertices)?;
    graphics.upload_indices(&app.indices)?;
    let start = Instant::now();
    let mut last_frame = Instant::now();

    event_loop.run(move |event, target| {
        platform.handle_event(imgui.io_mut(), &window, &event);
        match event {
            Event::WindowEvent {
                event: WindowEvent::CloseRequested,
                ..
            } => target.exit(),
            Event::WindowEvent {
                event: WindowEvent::Resized(size),
                ..
            } => graphics.resize(size.width, size.height),
            Event::AboutToWait => {
                if window.inner_size().width == 0 || window.inner_size().height == 0 {
                    return;
                }
                let now = Instant::now();
                imgui.io_mut().update_delta_time(now - last_frame);
                last_frame = now;
                if let Err(error) = platform.prepare_frame(imgui.io_mut(), &window) {
                    eprintln!("ImGui frame preparation failed: {error}");
                    target.exit();
                    return;
                }
                let ui = imgui.new_frame();
                application::update(ui, start.elapsed().as_secs_f64(), &mut app);
                graphics.set_cone_controls(app.controls);
                graphics.set_camera(app.camera);
                graphics.set_lighting(&app.lighting, app.materials);
                platform.prepare_render(ui, &window);
                let draw_data = imgui.render();
                if let Err(error) = graphics.draw(draw_data, application::render) {
                    eprintln!("Vulkan frame failed: {error:#}");
                    target.exit();
                }
            }
            _ => {}
        }
    })?;
    Ok(())
}
