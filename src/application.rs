use crate::graphics::camera::Camera;
use crate::lighting::{Lighting, Material, PointLight, SpotLight};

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
    pub texture: [usize; 2],
    pub psychedelic: [bool; 2],
    pub wave_amplitude: [f32; 2],
    pub effect_speed: [f32; 2],
    pub rgb_split: [f32; 2],
    pub rainbow: [f32; 2],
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
            texture: [0, 2],
            psychedelic: [true, false],
            wave_amplitude: [0.13, 0.13],
            effect_speed: [1.0, 1.0],
            rgb_split: [0.022, 0.022],
            rainbow: [0.25, 0.25],
        }
    }
}

pub struct AppState {
    pub vertices: Vec<[f32; 11]>,
    pub indices: Vec<u32>,
    pub controls: ConeControls,
    pub camera: Camera,
    pub lighting: Lighting,
    pub materials: [Material; 2],
    last_elapsed: f64,
}

fn default_materials() -> [Material; 2] {
    [
        Material::default(),
        Material {
            albedo: [0.45, 0.7, 1.0],
            ..Material::default()
        },
    ]
}

pub fn initialize() -> AppState {
    let (vertices, indices) = build_cone(50);
    println!("Cone vertices: {}", vertices.len());
    println!("Cone triangles: {}", indices.len() / 3);

    AppState {
        vertices,
        indices,
        controls: ConeControls::default(),
        camera: Camera::default(),
        lighting: Lighting::default(),
        materials: default_materials(),
        last_elapsed: 0.0,
    }
}

pub fn update(ui: &imgui::Ui, elapsed: f64, app: &mut AppState) {
    let dt = (elapsed - app.last_elapsed).clamp(0.0, 0.05) as f32;
    app.last_elapsed = elapsed;

    let controls = &mut app.controls;
    if controls.animation_enabled && controls.animation_playing {
        controls.animation_time += dt * controls.animation_speed;
    } else {
        controls.animation_time += dt;
    }

    ui.window("Cone Controls")
        .size([430.0, 640.0], imgui::Condition::FirstUseEver)
        .build(|| {
            ui.text(format!(
                "Variant 9: Cone | {} vertices | {} triangles",
                app.vertices.len(),
                app.indices.len() / 3
            ));

            ui.separator();
            for i in 0..2 {
                ui.tree_node_config(format!("Cone {} texture", i + 1))
                    .default_open(i == 0)
                    .build(|| {
                        let labels = ["Psycho", "Me", "Sanya", "Floor"];
                        let mut selected = controls.texture[i];
                        if ui.combo_simple_string(format!("Texture##{i}"), &mut selected, &labels) {
                            controls.texture[i] = selected.min(3);
                        }
                        ui.checkbox(
                            format!("Enable vortex effect##{i}"),
                            &mut controls.psychedelic[i],
                        );
                        ui.slider(
                            format!("Animation speed##{i}"),
                            0.0,
                            4.0,
                            &mut controls.effect_speed[i],
                        );
                        ui.slider(
                            format!("Vortex strength##{i}"),
                            0.0,
                            0.30,
                            &mut controls.wave_amplitude[i],
                        );
                        ui.slider(
                            format!("RGB split##{i}"),
                            0.0,
                            0.04,
                            &mut controls.rgb_split[i],
                        );
                        ui.slider(
                            format!("Rainbow intensity##{i}"),
                            0.0,
                            1.0,
                            &mut controls.rainbow[i],
                        );
                    });
            }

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
            ui.separator();
            ui.tree_node_config("6. Lighting and materials")
                .default_open(true)
                .build(|| {
                    ui.text("Blinn-Phong lighting");
                    ui.separator();
                    ui.text("Ambient");
                    ui.color_edit3("Ambient color", &mut app.lighting.ambient_color);
                    ui.slider(
                        "Ambient intensity",
                        0.0,
                        2.0,
                        &mut app.lighting.ambient_intensity,
                    );
                    ui.separator();
                    ui.text("Directional light");
                    ui.checkbox("Directional enabled", &mut app.lighting.directional_enabled);
                    ui.color_edit3("Directional color", &mut app.lighting.directional_color);
                    ui.slider(
                        "Directional intensity",
                        0.0,
                        8.0,
                        &mut app.lighting.directional_intensity,
                    );
                    for axis in 0..3 {
                        ui.slider(
                            format!("Direction {axis}"),
                            -2.0,
                            2.0,
                            &mut app.lighting.directional_direction[axis],
                        );
                    }

                    ui.separator();
                    ui.checkbox(
                        "Enable specular highlights",
                        &mut app.lighting.specular_enabled,
                    );
                    ui.separator();
                    ui.text("Texture maps");
                    ui.checkbox(
                        "Enable specular maps",
                        &mut app.lighting.specular_maps_enabled,
                    );
                    ui.slider(
                        "Specular map strength",
                        0.0,
                        2.0,
                        &mut app.lighting.specular_map_strength,
                    );
                    ui.checkbox(
                        "Enable emissive maps",
                        &mut app.lighting.emissive_maps_enabled,
                    );
                    ui.slider(
                        "Emissive strength",
                        0.0,
                        3.0,
                        &mut app.lighting.emissive_strength,
                    );
                    ui.separator();
                    ui.text("Materials (two cones)");
                    for (i, mat) in app.materials.iter_mut().enumerate() {
                        ui.tree_node_config(format!("Cone {} material", i + 1))
                            .default_open(true)
                            .build(|| {
                                ui.color_edit3(format!("Albedo##{i}"), &mut mat.albedo);
                                ui.color_edit3(format!("Highlight color##{i}"), &mut mat.specular);
                                ui.slider(
                                    format!("Highlight shininess##{i}"),
                                    2.0,
                                    256.0,
                                    &mut mat.shininess,
                                );
                                if ui.button(format!("Reset##cone_material_{i}")) {
                                    *mat = default_materials()[i];
                                }
                            });
                    }

                    ui.separator();
                    ui.text("Shadows");
                    ui.checkbox(
                        "Enable directional shadows",
                        &mut app.lighting.directional_shadows,
                    );
                    ui.checkbox(
                        "Enable spotlight shadows",
                        &mut app.lighting.spotlight_shadows,
                    );
                    if !app.lighting.spots.is_empty() {
                        let mut selected = app
                            .lighting
                            .shadow_spot_index
                            .min(app.lighting.spots.len() - 1);
                        let labels: Vec<String> = (0..app.lighting.spots.len())
                            .map(|i| format!("Spotlight #{i}"))
                            .collect();
                        let labels: Vec<&str> = labels.iter().map(String::as_str).collect();
                        if ui.combo_simple_string(
                            "Shadow-casting spotlight",
                            &mut selected,
                            &labels,
                        ) {
                            app.lighting.shadow_spot_index = selected;
                        }
                    }
                    ui.slider(
                        "Orthographic size",
                        2.0,
                        20.0,
                        &mut app.lighting.directional_ortho_size,
                    );
                    ui.slider(
                        "Directional depth bias",
                        0.0,
                        0.01,
                        &mut app.lighting.directional_depth_bias,
                    );
                    ui.slider(
                        "Spotlight depth bias",
                        0.0,
                        0.01,
                        &mut app.lighting.spotlight_depth_bias,
                    );

                    ui.separator();
                    ui.text(format!("Point lights: {}", app.lighting.points.len()));
                    if ui.button("Add point light") {
                        app.lighting.points.push(PointLight::default());
                    }
                    let mut remove_point = None;
                    for (i, light) in app.lighting.points.iter_mut().enumerate() {
                        ui.tree_node_config(format!("Point light #{i}"))
                            .default_open(i == 0)
                            .build(|| {
                                for axis in 0..3 {
                                    ui.slider(
                                        format!("Position {axis}##p{i}"),
                                        -10.0,
                                        10.0,
                                        &mut light.position[axis],
                                    );
                                }
                                ui.color_edit3(format!("Color##p{i}"), &mut light.color);
                                ui.slider(
                                    format!("Intensity##p{i}"),
                                    0.0,
                                    100.0,
                                    &mut light.intensity,
                                );
                                if ui.button(format!("Delete point##{i}")) {
                                    remove_point = Some(i);
                                }
                            });
                    }
                    if let Some(i) = remove_point {
                        app.lighting.points.remove(i);
                    }

                    ui.separator();
                    ui.text(format!("Spotlights: {}", app.lighting.spots.len()));
                    if ui.button("Add spotlight") {
                        app.lighting.spots.push(SpotLight::default());
                    }
                    let mut remove_spot = None;
                    for (i, light) in app.lighting.spots.iter_mut().enumerate() {
                        ui.tree_node_config(format!("Spotlight #{i}"))
                            .default_open(i == 0)
                            .build(|| {
                                for axis in 0..3 {
                                    ui.slider(
                                        format!("Position {axis}##s{i}"),
                                        -10.0,
                                        10.0,
                                        &mut light.position[axis],
                                    );
                                    ui.slider(
                                        format!("Direction {axis}##s{i}"),
                                        -2.0,
                                        2.0,
                                        &mut light.direction[axis],
                                    );
                                }
                                ui.color_edit3(format!("Color##s{i}"), &mut light.color);
                                ui.slider(
                                    format!("Intensity##s{i}"),
                                    0.0,
                                    100.0,
                                    &mut light.intensity,
                                );
                                ui.slider(
                                    format!("Inner angle##s{i}"),
                                    1.0,
                                    88.0,
                                    &mut light.inner_deg,
                                );
                                ui.slider(
                                    format!("Outer angle##s{i}"),
                                    1.0,
                                    89.0,
                                    &mut light.outer_deg,
                                );
                                light.outer_deg = light.outer_deg.max(light.inner_deg);
                                if ui.button(format!("Delete spotlight##{i}")) {
                                    remove_spot = Some(i);
                                }
                            });
                    }
                    if let Some(i) = remove_spot {
                        app.lighting.spots.remove(i);
                    }
                    ui.separator();
                    ui.checkbox(
                        "Show light markers / spotlight cones",
                        &mut app.lighting.show_markers,
                    );
                });
        });
}

pub fn render(frame: crate::graphics::FrameData) {
    let _unused = (frame.framebuffer, frame.command_buffer);
}

fn make_vertex(x: f32, y: f32, z: f32, normal: [f32; 3], uv: [f32; 2]) -> [f32; 11] {
    let red = 0.35 + 0.65 * ((x + 1.0) * 0.5).clamp(0.0, 1.0);
    let green = 0.35 + 0.65 * ((y + 1.0) * 0.5).clamp(0.0, 1.0);
    let blue = 0.35 + 0.65 * ((z + 1.0) * 0.5).clamp(0.0, 1.0);
    [
        x, y, z, red, green, blue, normal[0], normal[1], normal[2], uv[0], uv[1],
    ]
}

pub fn build_cone(segments: usize) -> (Vec<[f32; 11]>, Vec<u32>) {
    use glam::Vec3;
    assert!(segments >= 3);
    let mut points = vec![[0.0, 1.0, 0.0]];
    for i in 0..segments {
        let angle = std::f32::consts::TAU * (i as f32) / (segments as f32);
        points.push([angle.cos(), -1.0, angle.sin()]);
    }
    let center = points.len();
    points.push([0.0, -1.0, 0.0]);

    let mut vertices = Vec::with_capacity(segments * 6);
    for i in 0..segments {
        let current = i + 1;
        let next = (i + 1) % segments + 1;
        for face in [[0, next, current], [center, current, next]] {
            let a = Vec3::from_array(points[face[0]]);
            let b = Vec3::from_array(points[face[1]]);
            let c = Vec3::from_array(points[face[2]]);
            let n = (b - a).cross(c - a).normalize().to_array();
            let mut face_uv: [[f32; 2]; 3] = std::array::from_fn(|j| {
                let p = points[face[j]];
                if face[0] == 0 {
                    [
                        (p[2].atan2(p[0]) / std::f32::consts::TAU + 1.0) % 1.0,
                        (1.0 - p[1]) * 0.5,
                    ]
                } else {
                    [p[0] * 0.5 + 0.5, p[2] * 0.5 + 0.5]
                }
            });
            if face[0] == 0 {
                let min_u = face_uv.iter().map(|uv| uv[0]).fold(f32::INFINITY, f32::min);
                let max_u = face_uv
                    .iter()
                    .map(|uv| uv[0])
                    .fold(f32::NEG_INFINITY, f32::max);
                if max_u - min_u > 0.5 {
                    for uv in &mut face_uv {
                        if uv[0] < 0.5 {
                            uv[0] += 1.0;
                        }
                    }
                }
                face_uv[0][0] = (face_uv[1][0] + face_uv[2][0]) * 0.5;
            }
            for (j, index) in face.into_iter().enumerate() {
                let p = points[index];
                let uv = face_uv[j];
                vertices.push(make_vertex(p[0], p[1], p[2], n, uv));
            }
        }
    }
    let indices: Vec<u32> = (0..vertices.len() as u32).collect();
    (vertices, indices)
}

#[cfg(test)]
mod tests {
    use super::build_cone;

    #[test]
    fn procedural_normals_and_triangles() {
        let (vertices, indices) = build_cone(50);
        assert_eq!(vertices.len(), 300);
        assert_eq!(indices.len(), 300);
        for v in vertices {
            let length2 = v[6] * v[6] + v[7] * v[7] + v[8] * v[8];
            assert!((length2 - 1.0).abs() < 1e-5);
        }
    }
}
