// CPU-side editable lights. GPU packing is defined in graphics/mod.rs.
#[derive(Clone, Copy)]
pub struct Material {
    pub albedo: [f32; 3],
    pub specular: [f32; 3],
    pub shininess: f32,
}

impl Default for Material {
    fn default() -> Self {
        Self {
            albedo: [1.0, 0.75, 0.5],
            specular: [1.0; 3],
            shininess: 48.0,
        }
    }
}

#[derive(Clone)]
pub struct PointLight {
    pub position: [f32; 3],
    pub color: [f32; 3],
    pub intensity: f32,
}

impl Default for PointLight {
    fn default() -> Self {
        Self {
            position: [-1.0, 2.0, 1.5],
            color: [1.0, 0.25, 0.15],
            intensity: 5.0,
        }
    }
}

#[derive(Clone)]
pub struct SpotLight {
    pub position: [f32; 3],
    // The direction the spotlight shines (not the direction toward the source).
    pub direction: [f32; 3],
    pub color: [f32; 3],
    pub intensity: f32,
    pub inner_deg: f32,
    pub outer_deg: f32,
}

impl Default for SpotLight {
    fn default() -> Self {
        Self {
            position: [3.5, 3.0, 2.0],
            direction: [-0.5, -1.0, -0.3],
            color: [0.25, 0.5, 1.0],
            intensity: 18.0,
            inner_deg: 15.0,
            outer_deg: 28.0,
        }
    }
}

#[derive(Clone)]
pub struct Lighting {
    pub ambient_color: [f32; 3],
    pub ambient_intensity: f32,
    pub directional_enabled: bool,
    pub specular_enabled: bool,
    pub specular_maps_enabled: bool,
    pub specular_map_strength: f32,
    pub emissive_maps_enabled: bool,
    pub emissive_strength: f32,
    pub directional_shadows: bool,
    pub spotlight_shadows: bool,
    pub shadow_spot_index: usize,
    pub directional_ortho_size: f32,
    pub directional_depth_bias: f32,
    pub spotlight_depth_bias: f32,
    pub directional_direction: [f32; 3],
    pub directional_color: [f32; 3],
    pub directional_intensity: f32,
    pub points: Vec<PointLight>,
    pub spots: Vec<SpotLight>,
    pub show_markers: bool,
}

impl Default for Lighting {
    fn default() -> Self {
        Self {
            ambient_color: [0.25, 0.30, 0.4],
            ambient_intensity: 0.18,
            directional_enabled: true,
            specular_enabled: true,
            specular_maps_enabled: true,
            specular_map_strength: 1.0,
            emissive_maps_enabled: true,
            emissive_strength: 1.0,
            directional_shadows: true,
            spotlight_shadows: true,
            shadow_spot_index: 0,
            directional_ortho_size: 7.0,
            directional_depth_bias: 0.0012,
            spotlight_depth_bias: 0.0015,
            directional_direction: [-0.6, -1.0, -0.4],
            directional_color: [1.0, 0.95, 0.8],
            directional_intensity: 1.3,
            points: vec![PointLight::default()],
            spots: vec![SpotLight::default()],
            show_markers: true,
        }
    }
}
