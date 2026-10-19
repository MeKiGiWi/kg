pub fn initialize() -> AppState {
    let (vertices, indices) = build_cone(50);

    println!("Cone vertices: {}", vertices.len());
    println!("Cone triangles: {}", indices.len() / 3);

    AppState { vertices, indices }
}

pub fn update(ui: &imgui::Ui, _time: f64, app: &mut AppState) {
    ui.window("Cone")
        .size([320.0, 200.0], imgui::Condition::FirstUseEver)
        .build(|| {
            ui.text("lab 1 3d graphics");
            ui.separator();
            ui.text("variant 9: Cone");

            ui.text(format!("Vertices: {}", app.vertices.len()));
            ui.text(format!("Triangles: {}", app.indices.len() / 3));
        });
}

pub fn render(frame: crate::graphics::FrameData) {
    let _handles_for_future_lab_work = (frame.framebuffer, frame.command_buffer);
}

pub fn build_cone(segments: usize) -> (Vec<[f32; 3]>, Vec<u32>) {
    let mut vertices = Vec::new();
    let mut indeces = Vec::new();

    // top of cone
    vertices.push([0.0, 1.0, 0.0]);

    for i in 0..segments {
        let angle = std::f32::consts::TAU * i as f32 / segments as f32;

        let x = angle.cos();
        let z = angle.sin();

        vertices.push([x, -1.0, z]);
    }

    let center_ind = vertices.len() as u32;
    vertices.push([0.0, -1.0, 0.0]);

    for i in 0..segments {
        let current = (i + 1) as u32;
        let next = ((i + 1) % segments + 1) as u32;

        // side
        indeces.extend_from_slice(&[0, next, current]);

        // bottom
        indeces.extend_from_slice(&[center_ind, current, next]);
    }

    (vertices, indeces)
}

pub struct AppState {
    pub vertices: Vec<[f32; 3]>,
    pub indices: Vec<u32>,
}
