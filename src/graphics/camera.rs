use glam::{Mat4, Vec3};

#[derive(Clone, Copy)]
pub struct Camera {
    pub position: [f32; 3],
    pub yaw: f32,
    pub pitch: f32,
    pub fov: f32,
}

impl Default for Camera {
    fn default() -> Self {
        Self {
            position: [3.0, 2.0, 6.0],
            yaw: -116.565,
            pitch: -16.6,
            fov: 60.0,
        }
    }
}

impl Camera {
    pub fn view_matrix(&self) -> Mat4 {
        let yaw = self.yaw.to_radians();
        let pitch = self.pitch.to_radians();

        let forward = Vec3::new(
            yaw.cos() * pitch.cos(),
            pitch.sin(),
            yaw.sin() * pitch.cos(),
        );

        let eye = Vec3::from_array(self.position);

        glam::camera::rh::view::look_at_mat4(eye, eye + forward, Vec3::Y)
    }

    pub fn projection_matrix(&self, aspect: f32, orthographic: bool) -> Mat4 {
        if orthographic {
            let half_height = 3.0;
            let half_width = half_height * aspect;

            glam::camera::rh::proj::vulkan::orthographic(
                -half_width,
                half_width,
                -half_height,
                half_height,
                0.1,
                100.0,
            )
        } else {
            glam::camera::rh::proj::vulkan::perspective(self.fov.to_radians(), aspect, 0.1, 100.0)
        }
    }

    pub fn ui(&mut self, ui: &imgui::Ui) {
        ui.separator();
        ui.text("5. Camera");

        ui.text("Camera Position");
        ui.slider("Camera X", -15.0, 15.0, &mut self.position[0]);
        ui.slider("Camera Y", -15.0, 15.0, &mut self.position[1]);
        ui.slider("Camera Z", -15.0, 15.0, &mut self.position[2]);

        ui.text("Camera Rotation");
        ui.slider("Yaw", -180.0, 180.0, &mut self.yaw);
        ui.slider("Pitch", -89.0, 89.0, &mut self.pitch);

        ui.text("Field of View");
        ui.slider("FOV", 20.0, 120.0, &mut self.fov);

        if ui.button("Reset camera") {
            *self = Self::default();
        }
    }
}
