use crate::graphics::camera::Camera;

#[derive(Clone, Copy)]
pub struct ConeControls {
    pub orthographic: bool,
    pub position: [f32; 3],
    pub rotation_deg: [f32; 3],
    pub scale: [f32; 3],
    pub tint: [f32; 3],
    pub animation_enabled: bool,
    pub animation_playing: bool,
    pub animation_time: f32,
    pub animation_speed: f32,
    pub orbit_radius: f32,
    pub wave_height: f32,
}

impl Default for ConeControls {
    fn default() -> Self {
        Self {
            orthographic: false,
            position: [0.0; 3],
            rotation_deg: [0.0; 3],
            scale: [1.0; 3],
            tint: [1.0; 3],
            animation_enabled: false,
            animation_playing: true,
            animation_time: 0.0,
            animation_speed: 1.0,
            orbit_radius: 1.5,
            wave_height: 0.7,
        }
    }
}

pub struct AppState {
    pub vertices: Vec<[f32; 6]>,
    pub indices: Vec<u32>,
    pub controls: ConeControls,
    pub camera: Camera,
    last_elapsed: f64,
}

pub fn initialize() -> AppState {
    let (vertices, indices) = build_cone(5);
    println!("Cone vertices: {}", vertices.len());
    println!("Cone triangles: {}", indices.len() / 3);

    AppState {
        vertices,
        indices,
        controls: ConeControls::default(),
        camera: Camera::default(),
        last_elapsed: 0.0,
    }
}

pub fn update(ui: &imgui::Ui, elapsed: f64, app: &mut AppState) {
    let dt = (elapsed - app.last_elapsed).clamp(0.0, 0.05) as f32;
    app.last_elapsed = elapsed;

    let controls = &mut app.controls;
    if controls.animation_enabled && controls.animation_playing {
        controls.animation_time += dt * controls.animation_speed;
    }

    ui.window("Cone Controls")
        .size([390.0, 610.0], imgui::Condition::FirstUseEver)
        .build(|| {
            ui.text(format!(
                "Variant 9: Cone | {} vertices | {} triangles",
                app.vertices.len(),
                app.indices.len() / 3
            ));

            ui.separator();
            ui.text("1. Projection");
            ui.checkbox(
                "Orthographic (off = Perspective)",
                &mut controls.orthographic,
            );

            ui.separator();
            ui.text("2. Position");
            ui.slider("Position X", -5.0, 5.0, &mut controls.position[0]);
            ui.slider("Position Y", -5.0, 5.0, &mut controls.position[1]);
            ui.slider("Position Z", -5.0, 5.0, &mut controls.position[2]);

            ui.text("Rotation (degrees)");
            ui.slider("Rotation X", -180.0, 180.0, &mut controls.rotation_deg[0]);
            ui.slider("Rotation Y", -180.0, 180.0, &mut controls.rotation_deg[1]);
            ui.slider("Rotation Z", -180.0, 180.0, &mut controls.rotation_deg[2]);

            ui.text("Scale");
            ui.slider("Scale X", 0.1, 3.0, &mut controls.scale[0]);
            ui.slider("Scale Y", 0.1, 3.0, &mut controls.scale[1]);
            ui.slider("Scale Z", 0.1, 3.0, &mut controls.scale[2]);

            if ui.button("Reset transform") {
                controls.position = [0.0; 3];
                controls.rotation_deg = [0.0; 3];
                controls.scale = [1.0; 3];
            }

            ui.separator();
            ui.text("3. Animation (complex orbital path)");
            ui.checkbox("Enable animation", &mut controls.animation_enabled);
            ui.checkbox("Play", &mut controls.animation_playing);
            ui.slider("Speed", 0.1, 4.0, &mut controls.animation_speed);
            ui.slider("Orbit radius", 0.0, 3.0, &mut controls.orbit_radius);
            ui.slider("Vertical wave", 0.0, 2.0, &mut controls.wave_height);
            if ui.button("Restart animation") {
                controls.animation_time = 0.0;
            }

            ui.separator();
            ui.text("4-5. Color tint x procedural vertex colors");
            ui.color_edit3("Cone tint", &mut controls.tint);
            ui.text("Vertex colors depend on local x, y, z.");
            app.camera.ui(ui);
        });
}

pub fn render(frame: crate::graphics::FrameData) {
    let _unused = (frame.framebuffer, frame.command_buffer);
}

fn make_vertex(x: f32, y: f32, z: f32) -> [f32; 6] {
    let red = 0.35 + 0.65 * ((x + 1.0) * 0.5).clamp(0.0, 1.0);
    let green = 0.35 + 0.65 * ((y + 1.0) * 0.5).clamp(0.0, 1.0);
    let blue = 0.35 + 0.65 * ((z + 1.0) * 0.5).clamp(0.0, 1.0);
    [x, y, z, red, green, blue]
}

pub fn build_cone(segments: usize) -> (Vec<[f32; 6]>, Vec<u32>) {
    assert!(segments >= 3, "cone must have at least 3 segments");
    let mut vertices = Vec::with_capacity(segments + 2);
    let mut indices = Vec::with_capacity(segments * 6);

    // Apex
    vertices.push(make_vertex(0.0, 1.0, 0.0));

    // Circle at y = -1
    for i in 0..segments {
        let angle = std::f32::consts::TAU * i as f32 / segments as f32;
        vertices.push(make_vertex(angle.cos(), -1.0, angle.sin()));
    }

    let center = vertices.len() as u32;
    vertices.push(make_vertex(0.0, -1.0, 0.0));

    for i in 0..segments {
        let current = (i + 1) as u32;
        let next = ((i + 1) % segments + 1) as u32;
        // Side triangle
        indices.extend_from_slice(&[0, next, current]);
        // Bottom triangle (opposite winding)
        indices.extend_from_slice(&[center, current, next]);
    }

    let expanded_vertices: Vec<[f32; 6]> = indices
        .iter()
        .map(|&index| vertices[index as usize])
        .collect();

    let expanded_indices: Vec<u32> = (0..expanded_vertices.len() as u32).collect();

    (expanded_vertices, expanded_indices)
}
