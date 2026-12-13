use crate::application::ConeControls;
use crate::lighting::{Lighting, Material};
use anyhow::{Context as _, Result, anyhow, bail};
use ash::{Entry, vk};
use glam::{EulerRot, Mat4, Quat, Vec3};
use raw_window_handle::{HasDisplayHandle, HasWindowHandle};
use std::{
    ffi::{CStr, CString},
    os::raw::c_void,
};
use winit::window::Window;
pub mod camera;
use camera::Camera;

// Explicit std140/std430 layouts
#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct GpuScene {
    view_projection: [f32; 16],
    camera_position: [f32; 4],
    ambient: [f32; 4],
    directional_direction: [f32; 4],
    directional_color_intensity: [f32; 4],
    light_counts: [u32; 4],
    material_maps: [f32; 4],
    directional_light_vp: [f32; 16],
    spotlight_light_vp: [f32; 16],
    shadow_flags: [u32; 4],
    shadow_bias: [f32; 4],
}

#[derive(Clone, Copy)]
struct ShadowMap {
    image: vk::Image,
    memory: vk::DeviceMemory,
    view: vk::ImageView,
    initialized: bool,
}

impl Default for ShadowMap {
    fn default() -> Self {
        Self {
            image: vk::Image::null(),
            memory: vk::DeviceMemory::null(),
            view: vk::ImageView::null(),
            initialized: false,
        }
    }
}

#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct GpuModel {
    model: [f32; 16],
    normal_matrix: [f32; 16],
    albedo: [f32; 4],
    specular_shininess: [f32; 4],
}

#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct GpuPoint {
    position: [f32; 4],
    color_intensity: [f32; 4],
}

#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct GpuSpot {
    position: [f32; 4],
    direction_inner_cos: [f32; 4],
    color_intensity: [f32; 4],
    outer_cos: [f32; 4],
}

fn vec4(v: [f32; 3], w: f32) -> [f32; 4] {
    [v[0], v[1], v[2], w]
}

fn safe_direction(v: [f32; 3]) -> Vec3 {
    let d = Vec3::from_array(v);
    if d.length_squared() > 1e-8 {
        d.normalize()
    } else {
        Vec3::NEG_Y
    }
}

fn perlin_noise(x: f32, y: f32, seed: f32) -> f32 {
    let ix = x.floor();
    let iy = y.floor();
    let fx = x - ix;
    let fy = y - iy;
    let fade = |t: f32| t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
    let grad = |gx: f32, gy: f32, dx: f32, dy: f32| {
        let h = ((gx * 127.1 + gy * 311.7 + seed * 74.7).sin() * 43758.5453)
            .fract()
            .abs();
        let angle = h * std::f32::consts::TAU;
        angle.cos() * dx + angle.sin() * dy
    };
    let u = fade(fx);
    let v = fade(fy);
    let n00 = grad(ix, iy, fx, fy);
    let n10 = grad(ix + 1.0, iy, fx - 1.0, fy);
    let n01 = grad(ix, iy + 1.0, fx, fy - 1.0);
    let n11 = grad(ix + 1.0, iy + 1.0, fx - 1.0, fy - 1.0);
    let nx0 = n00 + (n10 - n00) * u;
    let nx1 = n01 + (n11 - n01) * u;
    ((nx0 + (nx1 - nx0) * v) * 0.5 + 0.5).clamp(0.0, 1.0)
}

fn perlin_fbm(x: f32, y: f32) -> f32 {
    let mut sum = 0.0;
    let mut weight = 0.0;
    let mut amp = 0.55;
    for octave in 0..5 {
        let f = 1.0 + octave as f32 * 1.75;
        sum += perlin_noise(x * f, y * f, octave as f32) * amp;
        weight += amp;
        amp *= 0.5;
    }
    sum / weight
}

pub struct FrameData {
    pub framebuffer: vk::Framebuffer,
    pub command_buffer: vk::CommandBuffer,
}

pub struct Graphics {
    _entry: Entry,
    instance: ash::Instance,
    debug: Option<(ash::ext::debug_utils::Instance, vk::DebugUtilsMessengerEXT)>,
    surface_loader: ash::khr::surface::Instance,
    surface: vk::SurfaceKHR,
    physical: vk::PhysicalDevice,
    device: ash::Device,
    queue: vk::Queue,
    swapchain_loader: ash::khr::swapchain::Device,
    swapchain: vk::SwapchainKHR,
    images: Vec<vk::Image>,
    views: Vec<vk::ImageView>,
    extent: vk::Extent2D,
    format: vk::Format,
    depth: vk::Image,
    depth_memory: vk::DeviceMemory,
    depth_view: vk::ImageView,
    depth_format: vk::Format,
    render_pass: vk::RenderPass,
    framebuffers: Vec<vk::Framebuffer>,
    imgui_render_pass: vk::RenderPass,
    imgui_framebuffers: Vec<vk::Framebuffer>,
    command_pool: vk::CommandPool,
    command_buffer: vk::CommandBuffer,
    image_available: vk::Semaphore,
    render_finished: Vec<vk::Semaphore>,
    fence: vk::Fence,
    current_image: u32,
    dirty: bool,
    pending_size: Option<(u32, u32)>,
    imgui_renderer: Option<imgui_rs_vulkan_renderer::Renderer>,
    vertex_buffer: vk::Buffer,
    vertex_memory: vk::DeviceMemory,
    index_buffer: vk::Buffer,
    index_memory: vk::DeviceMemory,
    index_count: u32,
    room_buffer: vk::Buffer,
    room_memory: vk::DeviceMemory,
    room_index_buffer: vk::Buffer,
    room_index_memory: vk::DeviceMemory,
    cone_controls: ConeControls,
    camera: Camera,
    cone_pipeline: vk::Pipeline,
    cone_pipeline_layout: vk::PipelineLayout,
    scene_set_layout: vk::DescriptorSetLayout,
    model_set_layout: vk::DescriptorSetLayout,
    texture_set_layout: vk::DescriptorSetLayout,
    descriptor_pool: vk::DescriptorPool,
    scene_set: vk::DescriptorSet,
    model_sets: [vk::DescriptorSet; 4],
    texture_sets: [vk::DescriptorSet; 5],
    textures: [(vk::Image, vk::DeviceMemory, vk::ImageView); 5],
    tech_textures: [(vk::Image, vk::DeviceMemory, vk::ImageView); 3],
    texture_sampler: vk::Sampler,
    shadow_maps: [ShadowMap; 2],
    shadow_sampler: vk::Sampler,
    shadow_pipeline: vk::Pipeline,
    shadow_pipeline_layout: vk::PipelineLayout,
    scene_buffer: vk::Buffer,
    scene_memory: vk::DeviceMemory,
    model_buffer: vk::Buffer,
    model_memory: vk::DeviceMemory,
    model_stride: u64,
    point_buffer: vk::Buffer,
    point_memory: vk::DeviceMemory,
    point_capacity: usize,
    spot_buffer: vk::Buffer,
    spot_memory: vk::DeviceMemory,
    spot_capacity: usize,
    lighting: Lighting,
    materials: [Material; 2],
    marker_buffer: vk::Buffer,
    marker_memory: vk::DeviceMemory,
    marker_cube_count: u32,
    marker_line_start: u32,
    marker_line_count: u32,
    marker_pipeline: vk::Pipeline,
    marker_wire_pipeline: vk::Pipeline,
    marker_layout: vk::PipelineLayout,
}

unsafe extern "system" fn debug_callback(
    _severity: vk::DebugUtilsMessageSeverityFlagsEXT,
    _types: vk::DebugUtilsMessageTypeFlagsEXT,
    data: *const vk::DebugUtilsMessengerCallbackDataEXT<'_>,
    _user: *mut c_void,
) -> vk::Bool32 {
    if !data.is_null() {
        let message = unsafe { CStr::from_ptr((*data).p_message) }.to_string_lossy();
        eprintln!("Vulkan validation: {message}");
    }
    vk::FALSE
}

impl Graphics {
    pub fn new(window: &Window, imgui: &mut imgui::Context) -> Result<Self> {
        let entry = unsafe { Entry::load() }.context("failed to load Vulkan loader")?;
        let app = CString::new("Vulkan Starter App")?;
        let app_info = vk::ApplicationInfo::default()
            .application_name(&app)
            .application_version(1)
            .engine_name(&app)
            .engine_version(1)
            .api_version(vk::API_VERSION_1_3);
        let display = window.display_handle()?.as_raw();
        let required = ash_window::enumerate_required_extensions(display)
            .context("failed to get surface instance extensions")?;
        let available = unsafe { entry.enumerate_instance_extension_properties(None) }
            .context("failed to enumerate instance extensions")?;
        let has_ext = |name: &CStr| {
            available
                .iter()
                .any(|p| unsafe { CStr::from_ptr(p.extension_name.as_ptr()) } == name)
        };
        let mut extensions = required.to_vec();
        let portability = has_ext(ash::khr::portability_enumeration::NAME);
        if portability {
            extensions.push(ash::khr::portability_enumeration::NAME.as_ptr());
        }
        let debug_enabled = cfg!(debug_assertions) && has_ext(ash::ext::debug_utils::NAME);
        if debug_enabled {
            extensions.push(ash::ext::debug_utils::NAME.as_ptr());
        }
        let layers = unsafe { entry.enumerate_instance_layer_properties() }
            .context("failed to enumerate instance layers")?;
        let validation = CString::new("VK_LAYER_KHRONOS_validation")?;
        let validation_available = layers
            .iter()
            .any(|p| unsafe { CStr::from_ptr(p.layer_name.as_ptr()) } == validation.as_c_str());
        let layer_ptrs = if cfg!(debug_assertions) && validation_available {
            vec![validation.as_ptr()]
        } else {
            if cfg!(debug_assertions) {
                eprintln!("Vulkan validation layer unavailable");
            }
            vec![]
        };
        let mut info = vk::InstanceCreateInfo::default()
            .application_info(&app_info)
            .enabled_extension_names(&extensions)
            .enabled_layer_names(&layer_ptrs);
        if portability {
            info = info.flags(vk::InstanceCreateFlags::ENUMERATE_PORTABILITY_KHR);
        }
        let instance = unsafe { entry.create_instance(&info, None) }
            .context("failed to create Vulkan instance")?;
        let debug = if debug_enabled {
            let loader = ash::ext::debug_utils::Instance::new(&entry, &instance);
            let create = vk::DebugUtilsMessengerCreateInfoEXT::default()
                .message_severity(
                    vk::DebugUtilsMessageSeverityFlagsEXT::WARNING
                        | vk::DebugUtilsMessageSeverityFlagsEXT::ERROR,
                )
                .message_type(
                    vk::DebugUtilsMessageTypeFlagsEXT::GENERAL
                        | vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION
                        | vk::DebugUtilsMessageTypeFlagsEXT::PERFORMANCE,
                )
                .pfn_user_callback(Some(debug_callback));
            match unsafe { loader.create_debug_utils_messenger(&create, None) } {
                Ok(m) => Some((loader, m)),
                Err(e) => {
                    eprintln!("Could not create debug messenger: {e}");
                    None
                }
            }
        } else {
            None
        };
        let surface = unsafe {
            ash_window::create_surface(
                &entry,
                &instance,
                display,
                window.window_handle()?.as_raw(),
                None,
            )
        };
        let surface = surface.context("failed to create Vulkan surface")?;
        let surface_loader = ash::khr::surface::Instance::new(&entry, &instance);
        let devices = unsafe { instance.enumerate_physical_devices() }
            .context("failed to enumerate physical devices")?;
        let mut candidates = Vec::new();
        for physical in devices {
            let props = unsafe { instance.get_physical_device_properties(physical) };
            let mut dynamic_rendering = vk::PhysicalDeviceVulkan13Features::default();
            let mut feature_query =
                vk::PhysicalDeviceFeatures2::default().push_next(&mut dynamic_rendering);
            unsafe {
                instance.get_physical_device_features2(physical, &mut feature_query);
            }
            if props.api_version < vk::API_VERSION_1_3 || dynamic_rendering.dynamic_rendering == 0 {
                continue;
            }
            let queue_props =
                unsafe { instance.get_physical_device_queue_family_properties(physical) };
            let families = unsafe { instance.enumerate_device_extension_properties(physical) }
                .context("failed to enumerate device extensions")?;
            let has_swapchain = families.iter().any(|p| unsafe { CStr::from_ptr(p.extension_name.as_ptr()) } == ash::khr::swapchain::NAME);
            if !has_swapchain {
                continue;
            }
            for (i, q) in queue_props.iter().enumerate() {
                let present = unsafe {
                    surface_loader.get_physical_device_surface_support(physical, i as u32, surface)
                }
                .context("failed to query surface support")?;
                if q.queue_flags.contains(vk::QueueFlags::GRAPHICS) && present {
                    candidates.push((physical, i as u32, props));
                    break;
                }
            }
        }
        candidates.sort_by_key(|(_, _, p)| {
            (
                match p.device_type {
                    vk::PhysicalDeviceType::DISCRETE_GPU => 0,
                    vk::PhysicalDeviceType::INTEGRATED_GPU => 1,
                    _ => 2,
                },
                std::cmp::Reverse(p.api_version),
            )
        });
        let (physical, family, props) = candidates.into_iter().next().ok_or_else(|| {
            anyhow!("no physical device with graphics/present queue and VK_KHR_swapchain")
        })?;
        let name = unsafe { CStr::from_ptr(props.device_name.as_ptr()) }.to_string_lossy();
        println!(
            "Selected GPU: {name}\nVulkan API: {}.{}.{}\nGraphics queue family: {family}",
            vk::api_version_major(props.api_version),
            vk::api_version_minor(props.api_version),
            vk::api_version_patch(props.api_version)
        );
        let device_extensions =
            unsafe { instance.enumerate_device_extension_properties(physical) }?;
        let mut device_exts = vec![ash::khr::swapchain::NAME.as_ptr()];
        if device_extensions.iter().any(|p| unsafe { CStr::from_ptr(p.extension_name.as_ptr()) } == ash::khr::portability_subset::NAME) { device_exts.push(ash::khr::portability_subset::NAME.as_ptr()); }
        let priority = [1.0];
        let queue_info = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(family)
            .queue_priorities(&priority)];
        let mut enabled_13 = vk::PhysicalDeviceVulkan13Features::default().dynamic_rendering(true);
        let device_info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queue_info)
            .enabled_extension_names(&device_exts)
            .push_next(&mut enabled_13);
        let device = unsafe { instance.create_device(physical, &device_info, None) }
            .context("failed to create Vulkan device")?;
        let queue = unsafe { device.get_device_queue(family, 0) };
        let swapchain_loader = ash::khr::swapchain::Device::new(&instance, &device);
        let command_pool = unsafe {
            device.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(family)
                    .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            )
        }
        .context("failed to create command pool")?;
        let allocated = unsafe {
            device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(command_pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )
        }
        .context("failed to allocate main command buffer")?;
        let command_buffer = allocated[0];
        let image_available =
            unsafe { device.create_semaphore(&vk::SemaphoreCreateInfo::default(), None) }?;
        let fence = unsafe {
            device.create_fence(
                &vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED),
                None,
            )
        }?;
        let mut this = Self {
            _entry: entry,
            instance,
            debug,
            surface_loader,
            surface,
            physical,
            device,
            queue,
            swapchain_loader,
            swapchain: vk::SwapchainKHR::null(),
            images: vec![],
            views: vec![],
            extent: vk::Extent2D::default(),
            format: vk::Format::UNDEFINED,
            depth: vk::Image::null(),
            depth_memory: vk::DeviceMemory::null(),
            depth_view: vk::ImageView::null(),
            depth_format: vk::Format::UNDEFINED,
            render_pass: vk::RenderPass::null(),
            framebuffers: vec![],
            imgui_render_pass: vk::RenderPass::null(),
            imgui_framebuffers: vec![],
            command_pool,
            command_buffer,
            image_available,
            render_finished: Vec::new(),
            fence,
            current_image: 0,
            dirty: true,
            pending_size: None,
            imgui_renderer: None,
            vertex_buffer: vk::Buffer::null(),
            vertex_memory: vk::DeviceMemory::null(),
            index_buffer: vk::Buffer::null(),
            index_memory: vk::DeviceMemory::null(),
            index_count: 0,
            room_buffer: vk::Buffer::null(),
            room_memory: vk::DeviceMemory::null(),
            room_index_buffer: vk::Buffer::null(),
            room_index_memory: vk::DeviceMemory::null(),
            cone_controls: ConeControls::default(),
            camera: Camera::default(),
            cone_pipeline: vk::Pipeline::null(),
            cone_pipeline_layout: vk::PipelineLayout::null(),
            scene_set_layout: vk::DescriptorSetLayout::null(),
            model_set_layout: vk::DescriptorSetLayout::null(),
            texture_set_layout: vk::DescriptorSetLayout::null(),
            descriptor_pool: vk::DescriptorPool::null(),
            scene_set: vk::DescriptorSet::null(),
            model_sets: [vk::DescriptorSet::null(); 4],
            texture_sets: [vk::DescriptorSet::null(); 5],
            textures: [(
                vk::Image::null(),
                vk::DeviceMemory::null(),
                vk::ImageView::null(),
            ); 5],
            tech_textures: [(
                vk::Image::null(),
                vk::DeviceMemory::null(),
                vk::ImageView::null(),
            ); 3],
            texture_sampler: vk::Sampler::null(),
            shadow_maps: [ShadowMap::default(); 2],
            shadow_sampler: vk::Sampler::null(),
            shadow_pipeline: vk::Pipeline::null(),
            shadow_pipeline_layout: vk::PipelineLayout::null(),
            scene_buffer: vk::Buffer::null(),
            scene_memory: vk::DeviceMemory::null(),
            model_buffer: vk::Buffer::null(),
            model_memory: vk::DeviceMemory::null(),
            model_stride: 0,
            point_buffer: vk::Buffer::null(),
            point_memory: vk::DeviceMemory::null(),
            point_capacity: 0,
            spot_buffer: vk::Buffer::null(),
            spot_memory: vk::DeviceMemory::null(),
            spot_capacity: 0,
            lighting: Lighting::default(),
            materials: [Material::default(); 2],
            marker_buffer: vk::Buffer::null(),
            marker_memory: vk::DeviceMemory::null(),
            marker_cube_count: 0,
            marker_line_start: 0,
            marker_line_count: 0,
            marker_pipeline: vk::Pipeline::null(),
            marker_wire_pipeline: vk::Pipeline::null(),
            marker_layout: vk::PipelineLayout::null(),
        };
        this.create_descriptors()?;
        this.create_textures()?;
        this.create_shadow_maps()?;
        this.create_shadow_pipeline()?;
        this.create_room_geometry()?;
        this.create_marker_geometry()?;
        let size = window.inner_size();
        this.recreate(size.width, size.height)?;
        this.create_imgui(imgui)?;
        Ok(this)
    }

    fn create_imgui(&mut self, imgui: &mut imgui::Context) -> Result<()> {
        self.create_imgui_targets()?;
        self.imgui_renderer = Some(
            imgui_rs_vulkan_renderer::Renderer::with_default_allocator(
                &self.instance,
                self.physical,
                self.device.clone(),
                self.queue,
                self.command_pool,
                self.imgui_render_pass,
                imgui,
                Some(imgui_rs_vulkan_renderer::Options {
                    in_flight_frames: 1,
                    ..Default::default()
                }),
            )
            .context("failed to initialize ImGui Vulkan renderer")?,
        );
        Ok(())
    }

    fn create_imgui_targets(&mut self) -> Result<()> {
        let attachment = [vk::AttachmentDescription::default()
            .format(self.format)
            .samples(vk::SampleCountFlags::TYPE_1)
            .load_op(vk::AttachmentLoadOp::LOAD)
            .store_op(vk::AttachmentStoreOp::STORE)
            .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
            .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
            .initial_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .final_layout(vk::ImageLayout::PRESENT_SRC_KHR)];
        let color = [vk::AttachmentReference {
            attachment: 0,
            layout: vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
        }];
        let subpass = [vk::SubpassDescription::default()
            .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
            .color_attachments(&color)];
        let deps = [vk::SubpassDependency::default()
            .src_subpass(vk::SUBPASS_EXTERNAL)
            .dst_subpass(0)
            .src_stage_mask(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT)
            .dst_stage_mask(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT)
            .src_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)
            .dst_access_mask(
                vk::AccessFlags::COLOR_ATTACHMENT_READ | vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
            )
            .dependency_flags(vk::DependencyFlags::BY_REGION)];
        self.imgui_render_pass = unsafe {
            self.device.create_render_pass(
                &vk::RenderPassCreateInfo::default()
                    .attachments(&attachment)
                    .subpasses(&subpass)
                    .dependencies(&deps),
                None,
            )
        }
        .context("failed to create ImGui render pass")?;
        for &view in &self.views {
            self.imgui_framebuffers.push(
                unsafe {
                    self.device.create_framebuffer(
                        &vk::FramebufferCreateInfo::default()
                            .render_pass(self.imgui_render_pass)
                            .attachments(&[view])
                            .width(self.extent.width)
                            .height(self.extent.height)
                            .layers(1),
                        None,
                    )
                }
                .context("failed to create ImGui framebuffer")?,
            );
        }
        Ok(())
    }

    fn memory_type(&self, filter: u32, required: vk::MemoryPropertyFlags) -> Result<u32> {
        let props = unsafe {
            self.instance
                .get_physical_device_memory_properties(self.physical)
        };
        (0..props.memory_type_count)
            .find(|&i| {
                filter & (1 << i) != 0
                    && props.memory_types[i as usize]
                        .property_flags
                        .contains(required)
            })
            .ok_or_else(|| anyhow!("no compatible Vulkan memory type"))
    }

    fn create_host_buffer(
        &self,
        size: vk::DeviceSize,
        usage: vk::BufferUsageFlags,
    ) -> Result<(vk::Buffer, vk::DeviceMemory)> {
        let info = vk::BufferCreateInfo::default()
            .size(size)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);

        let buffer = unsafe { self.device.create_buffer(&info, None) }?;

        let requirements = unsafe { self.device.get_buffer_memory_requirements(buffer) };

        let flags = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;

        let memory_index = match self.memory_type(requirements.memory_type_bits, flags) {
            Ok(index) => index,
            Err(err) => {
                unsafe { self.device.destroy_buffer(buffer, None) };
                return Err(err);
            }
        };

        let alloc_info = vk::MemoryAllocateInfo::default()
            .allocation_size(requirements.size)
            .memory_type_index(memory_index);

        let memory = match unsafe { self.device.allocate_memory(&alloc_info, None) } {
            Ok(memory) => memory,
            Err(err) => {
                unsafe { self.device.destroy_buffer(buffer, None) };
                return Err(err.into());
            }
        };

        if let Err(err) = unsafe { self.device.bind_buffer_memory(buffer, memory, 0) } {
            unsafe {
                self.device.free_memory(memory, None);
                self.device.destroy_buffer(buffer, None);
            }
            return Err(err.into());
        }

        Ok((buffer, memory))
    }

    fn create_device_buffer(
        &self,
        bytes: &[u8],
        usage: vk::BufferUsageFlags,
    ) -> Result<(vk::Buffer, vk::DeviceMemory)> {
        let (staging, staging_mem) =
            self.create_host_buffer(bytes.len() as u64, vk::BufferUsageFlags::TRANSFER_SRC)?;
        let ptr = unsafe {
            self.device.map_memory(
                staging_mem,
                0,
                bytes.len() as u64,
                vk::MemoryMapFlags::empty(),
            )
        }?;
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr.cast(), bytes.len());
            self.device.unmap_memory(staging_mem);
        }
        let (buffer, memory) = self.create_device_local_buffer(
            bytes.len() as u64,
            usage | vk::BufferUsageFlags::TRANSFER_DST,
        )?;
        let cmd = unsafe {
            self.device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(self.command_pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )?
        }[0];
        unsafe {
            self.device.begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;
            self.device.cmd_copy_buffer(
                cmd,
                staging,
                buffer,
                &[vk::BufferCopy::default().size(bytes.len() as u64)],
            );
            self.device.end_command_buffer(cmd)?;
            self.device.queue_submit(
                self.queue,
                &[vk::SubmitInfo::default().command_buffers(&[cmd])],
                vk::Fence::null(),
            )?;
            self.device.queue_wait_idle(self.queue)?;
            self.device.free_command_buffers(self.command_pool, &[cmd]);
            self.device.destroy_buffer(staging, None);
            self.device.free_memory(staging_mem, None);
        }
        Ok((buffer, memory))
    }

    fn create_device_local_buffer(
        &self,
        size: u64,
        usage: vk::BufferUsageFlags,
    ) -> Result<(vk::Buffer, vk::DeviceMemory)> {
        let buffer = unsafe {
            self.device.create_buffer(
                &vk::BufferCreateInfo::default()
                    .size(size)
                    .usage(usage)
                    .sharing_mode(vk::SharingMode::EXCLUSIVE),
                None,
            )?
        };
        let req = unsafe { self.device.get_buffer_memory_requirements(buffer) };
        let index =
            self.memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)?;
        let memory = unsafe {
            self.device.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(req.size)
                    .memory_type_index(index),
                None,
            )?
        };
        unsafe {
            self.device.bind_buffer_memory(buffer, memory, 0)?;
        }
        Ok((buffer, memory))
    }

    pub fn upload_vertices(&mut self, vertices: &[[f32; 11]]) -> Result<()> {
        if vertices.is_empty() {
            bail!("No vertices to upload");
        }

        if self.vertex_buffer != vk::Buffer::null() {
            bail!("Vertex buffer already exists");
        }

        let size = std::mem::size_of_val(vertices);
        let (buffer, memory) = self.create_device_buffer(
            unsafe { std::slice::from_raw_parts(vertices.as_ptr().cast(), size) },
            vk::BufferUsageFlags::VERTEX_BUFFER,
        )?;

        self.vertex_buffer = buffer;
        self.vertex_memory = memory;

        println!("Vertex buffer uploaded: {} bytes", size);

        Ok(())
    }

    pub fn upload_indices(&mut self, indices: &[u32]) -> Result<()> {
        if indices.is_empty() {
            bail!("No indices to upload");
        }

        if self.index_buffer != vk::Buffer::null() {
            bail!("Index buffer already exists");
        }

        let size = std::mem::size_of_val(indices);
        let (buffer, memory) = self.create_device_buffer(
            unsafe { std::slice::from_raw_parts(indices.as_ptr().cast(), size) },
            vk::BufferUsageFlags::INDEX_BUFFER,
        )?;

        self.index_buffer = buffer;
        self.index_memory = memory;
        self.index_count = indices.len() as u32;

        println!("Index buffer uploaded: {} bytes", size);

        Ok(())
    }

    fn write_host<T: Copy>(&self, memory: vk::DeviceMemory, value: &[T]) -> Result<()> {
        if value.is_empty() {
            return Ok(());
        }
        let size = std::mem::size_of_val(value) as vk::DeviceSize;
        let ptr = unsafe {
            self.device
                .map_memory(memory, 0, size, vk::MemoryMapFlags::empty())
        }?;
        unsafe {
            std::ptr::copy_nonoverlapping(
                value.as_ptr().cast::<u8>(),
                ptr.cast::<u8>(),
                size as usize,
            );
            self.device.unmap_memory(memory);
        }
        Ok(())
    }

    fn write_host_at<T: Copy>(
        &self,
        memory: vk::DeviceMemory,
        offset: u64,
        value: &T,
    ) -> Result<()> {
        let size = std::mem::size_of::<T>() as u64;
        let ptr = unsafe {
            self.device
                .map_memory(memory, offset, size, vk::MemoryMapFlags::empty())
        }?;
        unsafe {
            std::ptr::copy_nonoverlapping(
                (value as *const T).cast::<u8>(),
                ptr.cast::<u8>(),
                size as usize,
            );
            self.device.unmap_memory(memory);
        }
        Ok(())
    }

    fn create_descriptors(&mut self) -> Result<()> {
        let scene_bindings = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT),
            vk::DescriptorSetLayoutBinding::default()
                .binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
            vk::DescriptorSetLayoutBinding::default()
                .binding(2)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
            vk::DescriptorSetLayoutBinding::default()
                .binding(3)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
            vk::DescriptorSetLayoutBinding::default()
                .binding(4)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
        ];
        let model_bindings = [vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT)];
        let texture_bindings = [0, 1, 2].map(|binding| {
            vk::DescriptorSetLayoutBinding::default()
                .binding(binding)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT)
        });
        unsafe {
            self.scene_set_layout = self.device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&scene_bindings),
                None,
            )?;
            self.model_set_layout = self.device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&model_bindings),
                None,
            )?;
            self.texture_set_layout = self.device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&texture_bindings),
                None,
            )?;
        }
        let pool_sizes = [
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::UNIFORM_BUFFER)
                .descriptor_count(3),
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC)
                .descriptor_count(4),
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(2),
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(17),
        ];
        self.descriptor_pool = unsafe {
            self.device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .pool_sizes(&pool_sizes)
                    .max_sets(10),
                None,
            )?
        };
        let layouts = [
            self.scene_set_layout,
            self.model_set_layout,
            self.model_set_layout,
            self.model_set_layout,
            self.model_set_layout,
        ];
        let sets = unsafe {
            self.device.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(self.descriptor_pool)
                    .set_layouts(&layouts),
            )?
        };
        self.scene_set = sets[0];
        self.model_sets = [sets[1], sets[2], sets[3], sets[4]];
        self.texture_sets = unsafe {
            self.device.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(self.descriptor_pool)
                    .set_layouts(&[self.texture_set_layout; 5]),
            )?
        }
        .try_into()
        .unwrap();

        (self.scene_buffer, self.scene_memory) = self.create_host_buffer(
            std::mem::size_of::<GpuScene>() as u64,
            vk::BufferUsageFlags::UNIFORM_BUFFER,
        )?;
        let align = unsafe { self.instance.get_physical_device_properties(self.physical) }
            .limits
            .min_uniform_buffer_offset_alignment
            .max(1);
        self.model_stride = (std::mem::size_of::<GpuModel>() as u64 + align - 1) / align * align;
        (self.model_buffer, self.model_memory) =
            self.create_host_buffer(self.model_stride * 4, vk::BufferUsageFlags::UNIFORM_BUFFER)?;
        self.grow_point_buffer(1)?;
        self.grow_spot_buffer(1)?;
        let scene_info = [vk::DescriptorBufferInfo::default()
            .buffer(self.scene_buffer)
            .range(std::mem::size_of::<GpuScene>() as u64)];
        unsafe {
            self.device.update_descriptor_sets(
                &[vk::WriteDescriptorSet::default()
                    .dst_set(self.scene_set)
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                    .buffer_info(&scene_info)],
                &[],
            );
        }
        for i in 0..4 {
            let info = [vk::DescriptorBufferInfo::default()
                .buffer(self.model_buffer)
                .range(std::mem::size_of::<GpuModel>() as u64)];
            unsafe {
                self.device.update_descriptor_sets(
                    &[vk::WriteDescriptorSet::default()
                        .dst_set(self.model_sets[i])
                        .dst_binding(0)
                        .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC)
                        .buffer_info(&info)],
                    &[],
                );
            }
        }
        Ok(())
    }

    fn create_textures(&mut self) -> Result<()> {
        let paths = [
            "textures/psycho.jpeg",
            "textures/me.jpg",
            "textures/sanya.jpg",
            "textures/floor.jpeg",
        ];
        self.texture_sampler = unsafe {
            self.device.create_sampler(
                &vk::SamplerCreateInfo::default()
                    .mag_filter(vk::Filter::LINEAR)
                    .min_filter(vk::Filter::LINEAR)
                    .address_mode_u(vk::SamplerAddressMode::REPEAT)
                    .address_mode_v(vk::SamplerAddressMode::REPEAT)
                    .address_mode_w(vk::SamplerAddressMode::REPEAT)
                    .max_lod(0.0),
                None,
            )?
        };
        let psycho = image::open(paths[0])?.to_rgba8();
        for (i, path) in paths.iter().enumerate() {
            let rgba = if i == 0 {
                psycho.clone()
            } else {
                image::open(path)
                    .with_context(|| format!("loading {path}"))?
                    .to_rgba8()
            };
            self.textures[i] =
                self.upload_rgba_texture(rgba.width(), rgba.height(), rgba.as_raw(), true)?;
        }
        self.textures[4] = self.upload_rgba_texture(1, 1, &[153, 153, 153, 255], true)?;
        let black = [0, 0, 0, 255];
        self.tech_textures[0] = self.upload_rgba_texture(1, 1, &black, false)?;
        let mut spec = Vec::with_capacity(psycho.as_raw().len());
        for px in psycho.pixels() {
            let lum =
                (0.2126 * px[0] as f32 + 0.7152 * px[1] as f32 + 0.0722 * px[2] as f32) / 255.0;
            let mask = ((lum - 0.24).max(0.0) / 0.76).powf(1.8);
            let value = (mask * 255.0) as u8;
            spec.extend_from_slice(&[value, value, value, 255]);
        }
        self.tech_textures[1] =
            self.upload_rgba_texture(psycho.width(), psycho.height(), &spec, false)?;
        let (ew, eh) = (512u32, 512u32);
        let mut emissive = Vec::with_capacity((ew * eh * 4) as usize);
        for y in 0..eh {
            for x in 0..ew {
                let n = perlin_fbm(x as f32 / 65.0, y as f32 / 65.0);
                let glow = (1.0 - (n - 0.5).abs() * 18.0).clamp(0.0, 1.0).powf(2.0);
                let hue =
                    (x as f32 / ew as f32 * 0.72 + y as f32 / eh as f32 * 0.18 + n * 0.10).fract();
                let blue = [0.12_f32, 0.42, 1.0];
                let violet = [0.58_f32, 0.12, 1.0];
                let pink = [1.0_f32, 0.16, 0.68];
                let color = if hue < 0.5 {
                    let t = hue * 2.0;
                    std::array::from_fn::<_, 3, _>(|i| blue[i] + (violet[i] - blue[i]) * t)
                } else {
                    let t = (hue - 0.5) * 2.0;
                    std::array::from_fn::<_, 3, _>(|i| violet[i] + (pink[i] - violet[i]) * t)
                };
                emissive.extend_from_slice(&[
                    (color[0] * glow * 255.0) as u8,
                    (color[1] * glow * 255.0) as u8,
                    (color[2] * glow * 255.0) as u8,
                    255,
                ]);
            }
        }
        self.tech_textures[2] = self.upload_rgba_texture(ew, eh, &emissive, false)?;
        for i in 0..5 {
            let spec_view = if i == 0 {
                self.tech_textures[1].2
            } else {
                self.tech_textures[0].2
            };
            let emissive_view = if i == 0 {
                self.tech_textures[2].2
            } else {
                self.tech_textures[0].2
            };
            for (binding, view) in [(0, self.textures[i].2), (1, spec_view), (2, emissive_view)] {
                let info = [vk::DescriptorImageInfo::default()
                    .sampler(self.texture_sampler)
                    .image_view(view)
                    .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
                unsafe {
                    self.device.update_descriptor_sets(
                        &[vk::WriteDescriptorSet::default()
                            .dst_set(self.texture_sets[i])
                            .dst_binding(binding)
                            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                            .image_info(&info)],
                        &[],
                    );
                }
            }
        }
        Ok(())
    }

    fn upload_rgba_texture(
        &self,
        width: u32,
        height: u32,
        bytes: &[u8],
        srgb: bool,
    ) -> Result<(vk::Image, vk::DeviceMemory, vk::ImageView)> {
        let format = if srgb {
            vk::Format::R8G8B8A8_SRGB
        } else {
            vk::Format::R8G8B8A8_UNORM
        };
        let (staging, staging_memory) =
            self.create_host_buffer(bytes.len() as u64, vk::BufferUsageFlags::TRANSFER_SRC)?;
        let ptr = unsafe {
            self.device.map_memory(
                staging_memory,
                0,
                bytes.len() as u64,
                vk::MemoryMapFlags::empty(),
            )?
        };
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr.cast(), bytes.len());
            self.device.unmap_memory(staging_memory);
        }
        let image = unsafe {
            self.device.create_image(
                &vk::ImageCreateInfo::default()
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(format)
                    .extent(vk::Extent3D {
                        width,
                        height,
                        depth: 1,
                    })
                    .mip_levels(1)
                    .array_layers(1)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .tiling(vk::ImageTiling::OPTIMAL)
                    .usage(vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED)
                    .sharing_mode(vk::SharingMode::EXCLUSIVE)
                    .initial_layout(vk::ImageLayout::UNDEFINED),
                None,
            )?
        };
        let req = unsafe { self.device.get_image_memory_requirements(image) };
        let mt = self.memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)?;
        let memory = unsafe {
            self.device.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(req.size)
                    .memory_type_index(mt),
                None,
            )?
        };
        unsafe {
            self.device.bind_image_memory(image, memory, 0)?;
        }
        let cmd = unsafe {
            self.device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(self.command_pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )?
        }[0];
        let range = vk::ImageSubresourceRange::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .level_count(1)
            .layer_count(1);
        unsafe {
            self.device.begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;
            self.device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::TOP_OF_PIPE,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[vk::ImageMemoryBarrier::default()
                    .old_layout(vk::ImageLayout::UNDEFINED)
                    .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .image(image)
                    .subresource_range(range)],
            );
            self.device.cmd_copy_buffer_to_image(
                cmd,
                staging,
                image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &[vk::BufferImageCopy::default()
                    .image_subresource(
                        vk::ImageSubresourceLayers::default()
                            .aspect_mask(vk::ImageAspectFlags::COLOR)
                            .layer_count(1),
                    )
                    .image_extent(vk::Extent3D {
                        width,
                        height,
                        depth: 1,
                    })],
            );
            self.device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::FRAGMENT_SHADER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[vk::ImageMemoryBarrier::default()
                    .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                    .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                    .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .dst_access_mask(vk::AccessFlags::SHADER_READ)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .image(image)
                    .subresource_range(range)],
            );
            self.device.end_command_buffer(cmd)?;
            self.device.queue_submit(
                self.queue,
                &[vk::SubmitInfo::default().command_buffers(&[cmd])],
                vk::Fence::null(),
            )?;
            self.device.queue_wait_idle(self.queue)?;
            self.device.free_command_buffers(self.command_pool, &[cmd]);
            self.device.destroy_buffer(staging, None);
            self.device.free_memory(staging_memory, None);
        }
        let view = unsafe {
            self.device.create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(image)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(format)
                    .subresource_range(range),
                None,
            )?
        };
        Ok((image, memory, view))
    }

    fn create_room_geometry(&mut self) -> Result<()> {
        let mut vertices: Vec<[f32; 11]> = Vec::new();
        let mut indices: Vec<u32> = Vec::new();
        let mut quad = |points: [[f32; 3]; 4], normal: [f32; 3], repeat: f32| {
            let base = vertices.len() as u32;
            let uvs = [[0.0, 0.0], [repeat, 0.0], [repeat, repeat], [0.0, repeat]];
            for j in 0..4 {
                let [x, y, z] = points[j];
                vertices.push([
                    x, y, z, 1.0, 1.0, 1.0, normal[0], normal[1], normal[2], uvs[j][0], uvs[j][1],
                ]);
            }
            indices.extend([base, base + 1, base + 2, base, base + 2, base + 3]);
        };
        // floor first: a 8x8 tiled surface under the cones
        quad(
            [
                [-4.0, -1.005, -4.0],
                [-4.0, -1.005, 4.0],
                [4.0, -1.005, 4.0],
                [4.0, -1.005, -4.0],
            ],
            [0.0, 1.0, 0.0],
            8.0,
        );
        // back and left walls, facing into the room
        quad(
            [
                [-4.0, -1.005, -4.0],
                [4.0, -1.005, -4.0],
                [4.0, 3.0, -4.0],
                [-4.0, 3.0, -4.0],
            ],
            [0.0, 0.0, 1.0],
            4.0,
        );
        quad(
            [
                [-4.0, -1.005, 4.0],
                [-4.0, -1.005, -4.0],
                [-4.0, 3.0, -4.0],
                [-4.0, 3.0, 4.0],
            ],
            [1.0, 0.0, 0.0],
            4.0,
        );
        let vertex_bytes = unsafe {
            std::slice::from_raw_parts(
                vertices.as_ptr().cast::<u8>(),
                std::mem::size_of_val(vertices.as_slice()),
            )
        };
        let index_bytes = unsafe {
            std::slice::from_raw_parts(
                indices.as_ptr().cast::<u8>(),
                std::mem::size_of_val(indices.as_slice()),
            )
        };
        (self.room_buffer, self.room_memory) =
            self.create_device_buffer(vertex_bytes, vk::BufferUsageFlags::VERTEX_BUFFER)?;
        (self.room_index_buffer, self.room_index_memory) =
            self.create_device_buffer(index_bytes, vk::BufferUsageFlags::INDEX_BUFFER)?;
        Ok(())
    }

    fn create_shadow_maps(&mut self) -> Result<()> {
        let format = [vk::Format::D32_SFLOAT, vk::Format::D16_UNORM]
            .into_iter()
            .find(|&f| {
                let props = unsafe {
                    self.instance
                        .get_physical_device_format_properties(self.physical, f)
                };
                props.optimal_tiling_features.contains(
                    vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT
                        | vk::FormatFeatureFlags::SAMPLED_IMAGE,
                )
            })
            .ok_or_else(|| anyhow!("no depth format supports both attachment and sampling"))?;
        self.depth_format = format;
        for i in 0..2 {
            let image = unsafe {
                self.device.create_image(
                    &vk::ImageCreateInfo::default()
                        .image_type(vk::ImageType::TYPE_2D)
                        .format(format)
                        .extent(vk::Extent3D {
                            width: 2048,
                            height: 2048,
                            depth: 1,
                        })
                        .mip_levels(1)
                        .array_layers(1)
                        .samples(vk::SampleCountFlags::TYPE_1)
                        .tiling(vk::ImageTiling::OPTIMAL)
                        .usage(
                            vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT
                                | vk::ImageUsageFlags::SAMPLED,
                        )
                        .sharing_mode(vk::SharingMode::EXCLUSIVE)
                        .initial_layout(vk::ImageLayout::UNDEFINED),
                    None,
                )?
            };
            let req = unsafe { self.device.get_image_memory_requirements(image) };
            let mt =
                self.memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)?;
            let memory = unsafe {
                self.device.allocate_memory(
                    &vk::MemoryAllocateInfo::default()
                        .allocation_size(req.size)
                        .memory_type_index(mt),
                    None,
                )?
            };
            unsafe {
                self.device.bind_image_memory(image, memory, 0)?;
            }
            let view = unsafe {
                self.device.create_image_view(
                    &vk::ImageViewCreateInfo::default()
                        .image(image)
                        .view_type(vk::ImageViewType::TYPE_2D)
                        .format(format)
                        .subresource_range(
                            vk::ImageSubresourceRange::default()
                                .aspect_mask(vk::ImageAspectFlags::DEPTH)
                                .level_count(1)
                                .layer_count(1),
                        ),
                    None,
                )?
            };
            self.shadow_maps[i] = ShadowMap {
                image,
                memory,
                view,
                initialized: false,
            };
        }
        self.shadow_sampler = unsafe {
            self.device.create_sampler(
                &vk::SamplerCreateInfo::default()
                    .mag_filter(vk::Filter::NEAREST)
                    .min_filter(vk::Filter::NEAREST)
                    .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_BORDER)
                    .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_BORDER)
                    .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_BORDER)
                    .border_color(vk::BorderColor::FLOAT_OPAQUE_WHITE)
                    .compare_enable(true)
                    .compare_op(vk::CompareOp::LESS)
                    .min_lod(0.0)
                    .max_lod(0.0),
                None,
            )?
        };
        for i in 0..2 {
            let info = [vk::DescriptorImageInfo::default()
                .sampler(self.shadow_sampler)
                .image_view(self.shadow_maps[i].view)
                .image_layout(vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL)];
            unsafe {
                self.device.update_descriptor_sets(
                    &[vk::WriteDescriptorSet::default()
                        .dst_set(self.scene_set)
                        .dst_binding(3 + i as u32)
                        .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                        .image_info(&info)],
                    &[],
                );
            }
        }
        Ok(())
    }

    fn create_shadow_pipeline(&mut self) -> Result<()> {
        let module = self
            .create_shader_module(include_bytes!(concat!(env!("OUT_DIR"), "/shadow.vert.spv")))?;
        let result = (|| -> Result<()> {
            let entry = CString::new("main")?;
            let stages = [vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::VERTEX)
                .module(module)
                .name(entry.as_c_str())];
            let binding = [vk::VertexInputBindingDescription::default()
                .binding(0)
                .stride(44)
                .input_rate(vk::VertexInputRate::VERTEX)];
            let attrib = [vk::VertexInputAttributeDescription::default()
                .location(0)
                .binding(0)
                .format(vk::Format::R32G32B32_SFLOAT)
                .offset(0)];
            let vertex_input = vk::PipelineVertexInputStateCreateInfo::default()
                .vertex_binding_descriptions(&binding)
                .vertex_attribute_descriptions(&attrib);
            let assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
                .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
            let viewport = vk::PipelineViewportStateCreateInfo::default()
                .viewport_count(1)
                .scissor_count(1);
            let raster = vk::PipelineRasterizationStateCreateInfo::default()
                .polygon_mode(vk::PolygonMode::FILL)
                .cull_mode(vk::CullModeFlags::NONE)
                .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
                .depth_bias_enable(true)
                .line_width(1.0);
            let multisample = vk::PipelineMultisampleStateCreateInfo::default()
                .rasterization_samples(vk::SampleCountFlags::TYPE_1);
            let depth = vk::PipelineDepthStencilStateCreateInfo::default()
                .depth_test_enable(true)
                .depth_write_enable(true)
                .depth_compare_op(vk::CompareOp::LESS);
            let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&[]);
            let dynamics = [
                vk::DynamicState::VIEWPORT,
                vk::DynamicState::SCISSOR,
                vk::DynamicState::DEPTH_BIAS,
            ];
            let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamics);
            let sets = [self.scene_set_layout, self.model_set_layout];
            let push = [vk::PushConstantRange::default()
                .stage_flags(vk::ShaderStageFlags::VERTEX)
                .offset(0)
                .size(64)];
            self.shadow_pipeline_layout = unsafe {
                self.device.create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo::default()
                        .set_layouts(&sets)
                        .push_constant_ranges(&push),
                    None,
                )?
            };
            let mut rendering = vk::PipelineRenderingCreateInfo::default()
                .depth_attachment_format(self.depth_format);
            let pipeline_info = vk::GraphicsPipelineCreateInfo::default()
                .stages(&stages)
                .vertex_input_state(&vertex_input)
                .input_assembly_state(&assembly)
                .viewport_state(&viewport)
                .rasterization_state(&raster)
                .multisample_state(&multisample)
                .depth_stencil_state(&depth)
                .color_blend_state(&blend)
                .dynamic_state(&dynamic)
                .layout(self.shadow_pipeline_layout)
                .push_next(&mut rendering);
            self.shadow_pipeline = unsafe {
                self.device
                    .create_graphics_pipelines(vk::PipelineCache::null(), &[pipeline_info], None)
                    .map_err(|(_, e)| anyhow!("shadow pipeline creation failed: {e:?}"))?[0]
            };
            Ok(())
        })();
        unsafe {
            self.device.destroy_shader_module(module, None);
        }
        result
    }

    fn grow_point_buffer(&mut self, wanted: usize) -> Result<()> {
        if wanted <= self.point_capacity {
            return Ok(());
        }
        let capacity = wanted.next_power_of_two();
        let (new_buffer, new_memory) = self.create_host_buffer(
            (capacity * std::mem::size_of::<GpuPoint>()) as u64,
            vk::BufferUsageFlags::STORAGE_BUFFER,
        )?;
        let info = [vk::DescriptorBufferInfo::default()
            .buffer(new_buffer)
            .range(vk::WHOLE_SIZE)];
        unsafe {
            self.device.update_descriptor_sets(
                &[vk::WriteDescriptorSet::default()
                    .dst_set(self.scene_set)
                    .dst_binding(1)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(&info)],
                &[],
            );
            if self.point_buffer != vk::Buffer::null() {
                self.device.destroy_buffer(self.point_buffer, None);
                self.device.free_memory(self.point_memory, None);
            }
        }
        self.point_buffer = new_buffer;
        self.point_memory = new_memory;
        self.point_capacity = capacity;
        Ok(())
    }

    fn grow_spot_buffer(&mut self, wanted: usize) -> Result<()> {
        if wanted <= self.spot_capacity {
            return Ok(());
        }
        let capacity = wanted.next_power_of_two();
        let (new_buffer, new_memory) = self.create_host_buffer(
            (capacity * std::mem::size_of::<GpuSpot>()) as u64,
            vk::BufferUsageFlags::STORAGE_BUFFER,
        )?;
        let info = [vk::DescriptorBufferInfo::default()
            .buffer(new_buffer)
            .range(vk::WHOLE_SIZE)];
        unsafe {
            self.device.update_descriptor_sets(
                &[vk::WriteDescriptorSet::default()
                    .dst_set(self.scene_set)
                    .dst_binding(2)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(&info)],
                &[],
            );
            if self.spot_buffer != vk::Buffer::null() {
                self.device.destroy_buffer(self.spot_buffer, None);
                self.device.free_memory(self.spot_memory, None);
            }
        }
        self.spot_buffer = new_buffer;
        self.spot_memory = new_memory;
        self.spot_capacity = capacity;
        Ok(())
    }

    fn create_marker_geometry(&mut self) -> Result<()> {
        let corners = [
            [-1.0, -1.0, -1.0],
            [1.0, -1.0, -1.0],
            [1.0, 1.0, -1.0],
            [-1.0, 1.0, -1.0],
            [-1.0, -1.0, 1.0],
            [1.0, -1.0, 1.0],
            [1.0, 1.0, 1.0],
            [-1.0, 1.0, 1.0],
        ];
        let faces = [
            [0, 1, 2, 3],
            [4, 7, 6, 5],
            [0, 4, 5, 1],
            [3, 2, 6, 7],
            [0, 3, 7, 4],
            [1, 5, 6, 2],
        ];
        let mut vertices: Vec<[f32; 3]> = Vec::new();
        for [a, b, c, d] in faces {
            vertices.extend([
                corners[a], corners[b], corners[c], corners[a], corners[c], corners[d],
            ]);
        }
        self.marker_cube_count = vertices.len() as u32;
        self.marker_line_start = self.marker_cube_count;
        let sections = 16;
        for i in 0..sections {
            let a = std::f32::consts::TAU * i as f32 / sections as f32;
            let b = std::f32::consts::TAU * (i + 1) as f32 / sections as f32;
            let p = [a.cos(), a.sin(), -1.0];
            let q = [b.cos(), b.sin(), -1.0];
            vertices.extend([[0.0, 0.0, 0.0], p, p, q]);
        }
        self.marker_line_count = vertices.len() as u32 - self.marker_line_start;
        (self.marker_buffer, self.marker_memory) = self.create_host_buffer(
            std::mem::size_of_val(vertices.as_slice()) as u64,
            vk::BufferUsageFlags::VERTEX_BUFFER,
        )?;
        self.write_host(self.marker_memory, &vertices)?;
        Ok(())
    }

    fn upload_lighting_and_models(&mut self) -> Result<()> {
        let c = self.cone_controls;
        let view_projection = self.camera.projection_matrix(
            self.extent.width as f32 / self.extent.height as f32,
            c.orthographic,
        ) * self.camera.view_matrix();
        let l = self.lighting.clone();
        debug_assert_eq!(std::mem::size_of::<GpuScene>(), 320);
        debug_assert_eq!(std::mem::size_of::<GpuModel>(), 160);
        debug_assert_eq!(std::mem::size_of::<GpuPoint>(), 32);
        debug_assert_eq!(std::mem::size_of::<GpuSpot>(), 64);
        let directional_vp = self.directional_shadow_matrix();
        let spotlight_vp = self.spotlight_shadow_matrix();
        let spot_valid = self.lighting.shadow_spot_index < self.lighting.spots.len();
        let scene = GpuScene {
            view_projection: view_projection.to_cols_array(),
            camera_position: vec4(self.camera.position, 1.0),
            ambient: vec4(l.ambient_color, l.ambient_intensity),
            directional_direction: vec4(safe_direction(l.directional_direction).to_array(), 0.0),
            directional_color_intensity: vec4(l.directional_color, l.directional_intensity),
            light_counts: [
                l.points.len() as u32,
                l.spots.len() as u32,
                u32::from(l.directional_enabled),
                u32::from(l.specular_enabled),
            ],
            material_maps: [
                u32::from(l.specular_maps_enabled) as f32,
                l.specular_map_strength,
                u32::from(l.emissive_maps_enabled) as f32,
                l.emissive_strength,
            ],
            directional_light_vp: directional_vp.to_cols_array(),
            spotlight_light_vp: spotlight_vp.to_cols_array(),
            shadow_flags: [
                u32::from(l.directional_shadows && l.directional_enabled),
                u32::from(l.spotlight_shadows && spot_valid),
                l.shadow_spot_index as u32,
                0,
            ],
            shadow_bias: [l.directional_depth_bias, l.spotlight_depth_bias, 0.0, 0.0],
        };
        self.write_host(self.scene_memory, std::slice::from_ref(&scene))?;
        self.grow_point_buffer(l.points.len().max(1))?;
        self.grow_spot_buffer(l.spots.len().max(1))?;
        let points: Vec<GpuPoint> = l
            .points
            .iter()
            .map(|p| GpuPoint {
                position: vec4(p.position, 1.0),
                color_intensity: vec4(p.color, p.intensity),
            })
            .collect();
        let spots: Vec<GpuSpot> = l
            .spots
            .iter()
            .map(|p| GpuSpot {
                position: vec4(p.position, 1.0),
                direction_inner_cos: vec4(
                    safe_direction(p.direction).to_array(),
                    p.inner_deg.to_radians().cos(),
                ),
                color_intensity: vec4(p.color, p.intensity),
                outer_cos: [p.outer_deg.to_radians().cos(), 0.0, 0.0, 0.0],
            })
            .collect();
        self.write_host(self.point_memory, &points)?;
        self.write_host(self.spot_memory, &spots)?;

        let (position, quat) = self.cone_transform();
        for (i, offset_x) in [-1.35_f32, 2.0_f32].iter().enumerate() {
            let model = Mat4::from_scale_rotation_translation(
                Vec3::from_array(c.scale),
                quat,
                position + Vec3::new(*offset_x, 0.0, 0.0),
            );
            let mat = self.materials[i];
            let gpu = GpuModel {
                model: model.to_cols_array(),
                normal_matrix: model.inverse().transpose().to_cols_array(),
                albedo: vec4(
                    [
                        mat.albedo[0] * c.tint[0],
                        mat.albedo[1] * c.tint[1],
                        mat.albedo[2] * c.tint[2],
                    ],
                    1.0,
                ),
                specular_shininess: vec4(mat.specular, mat.shininess),
            };
            self.write_host_at(self.model_memory, self.model_stride * i as u64, &gpu)?;
        }
        let identity = Mat4::IDENTITY;
        let room_model = GpuModel {
            model: identity.to_cols_array(),
            normal_matrix: identity.to_cols_array(),
            albedo: [1.0, 1.0, 1.0, 1.0],
            specular_shininess: [0.15, 0.15, 0.15, 24.0],
        };
        self.write_host_at(self.model_memory, self.model_stride * 2, &room_model)?;
        self.write_host_at(self.model_memory, self.model_stride * 3, &room_model)?;
        Ok(())
    }

    fn directional_shadow_matrix(&self) -> Mat4 {
        let center = Vec3::new(0.0, 0.0, 0.0);
        let direction = safe_direction(self.lighting.directional_direction);
        let eye = center - direction * 15.0;
        let up = if direction.dot(Vec3::Y).abs() > 0.95 {
            Vec3::Z
        } else {
            Vec3::Y
        };
        let view = glam::camera::rh::view::look_at_mat4(eye, center, up);
        let size = self.lighting.directional_ortho_size.max(1.0);
        let proj =
            glam::camera::rh::proj::vulkan::orthographic(-size, size, -size, size, 0.1, 40.0);
        Mat4::from_scale(Vec3::new(1.0, -1.0, 1.0)) * proj * view
    }

    fn spotlight_shadow_matrix(&self) -> Mat4 {
        let Some(spot) = self.lighting.spots.get(self.lighting.shadow_spot_index) else {
            return Mat4::IDENTITY;
        };
        let pos = Vec3::from_array(spot.position);
        let dir = safe_direction(spot.direction);
        let up = if dir.dot(Vec3::Y).abs() > 0.95 {
            Vec3::Z
        } else {
            Vec3::Y
        };
        let view = glam::camera::rh::view::look_at_mat4(pos, pos + dir, up);
        let fov =
            (spot.outer_deg.to_radians() * 2.0).clamp(5.0_f32.to_radians(), 175.0_f32.to_radians());
        let proj = glam::camera::rh::proj::vulkan::perspective(fov, 1.0, 0.1, 35.0);
        Mat4::from_scale(Vec3::new(1.0, -1.0, 1.0)) * proj * view
    }

    fn cone_transform(&self) -> (Vec3, Quat) {
        let c = self.cone_controls;
        let mut position = Vec3::from_array(c.position);
        let mut rotation = Vec3::new(
            c.rotation_deg[0].to_radians(),
            c.rotation_deg[1].to_radians(),
            c.rotation_deg[2].to_radians(),
        );
        if c.animation_enabled {
            let t = c.animation_time;
            position += Vec3::new(
                c.orbit_radius * t.cos(),
                c.wave_height * (2.0 * t).sin(),
                c.orbit_radius * (0.7 * t).sin(),
            );
            rotation += Vec3::new(0.2 * (1.3 * t).sin(), t, 0.15 * t.sin());
        }
        (
            position,
            Quat::from_euler(EulerRot::XYZ, rotation.x, rotation.y, rotation.z),
        )
    }

    fn create_shader_module(&self, spirv: &[u8]) -> Result<vk::ShaderModule> {
        let code = ash::util::read_spv(&mut std::io::Cursor::new(spirv))?;

        let info = vk::ShaderModuleCreateInfo::default().code(&code);

        let module = unsafe { self.device.create_shader_module(&info, None) }?;

        Ok(module)
    }

    fn create_cone_pipeline(&mut self) -> Result<()> {
        let vert_code = include_bytes!(concat!(env!("OUT_DIR"), "/cone.vert.spv"));
        let frag_code = include_bytes!(concat!(env!("OUT_DIR"), "/cone.frag.spv"));

        let vert = self.create_shader_module(vert_code)?;

        let frag = match self.create_shader_module(frag_code) {
            Ok(module) => module,
            Err(err) => {
                unsafe {
                    self.device.destroy_shader_module(vert, None);
                }
                return Err(err);
            }
        };

        let result = (|| -> Result<(vk::PipelineLayout, vk::Pipeline)> {
            let entry = CString::new("main")?;

            let stages = [
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::VERTEX)
                    .module(vert)
                    .name(entry.as_c_str()),
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::FRAGMENT)
                    .module(frag)
                    .name(entry.as_c_str()),
            ];

            let bindings = [vk::VertexInputBindingDescription::default()
                .binding(0)
                .stride(44)
                .input_rate(vk::VertexInputRate::VERTEX)];

            let attributes = [
                vk::VertexInputAttributeDescription::default()
                    .location(0)
                    .binding(0)
                    .format(vk::Format::R32G32B32_SFLOAT)
                    .offset(0),
                vk::VertexInputAttributeDescription::default()
                    .location(1)
                    .binding(0)
                    .format(vk::Format::R32G32B32_SFLOAT)
                    .offset(12),
                vk::VertexInputAttributeDescription::default()
                    .location(2)
                    .binding(0)
                    .format(vk::Format::R32G32B32_SFLOAT)
                    .offset(24),
                vk::VertexInputAttributeDescription::default()
                    .location(3)
                    .binding(0)
                    .format(vk::Format::R32G32_SFLOAT)
                    .offset(36),
            ];

            let vertex_input = vk::PipelineVertexInputStateCreateInfo::default()
                .vertex_binding_descriptions(&bindings)
                .vertex_attribute_descriptions(&attributes);

            let assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
                .topology(vk::PrimitiveTopology::TRIANGLE_LIST);

            let viewport = vk::PipelineViewportStateCreateInfo::default()
                .viewport_count(1)
                .scissor_count(1);

            let rasterizer = vk::PipelineRasterizationStateCreateInfo::default()
                .polygon_mode(vk::PolygonMode::FILL)
                .cull_mode(vk::CullModeFlags::NONE)
                .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
                .line_width(1.0);

            let multisampling = vk::PipelineMultisampleStateCreateInfo::default()
                .rasterization_samples(vk::SampleCountFlags::TYPE_1);

            let depth = vk::PipelineDepthStencilStateCreateInfo::default()
                .depth_test_enable(true)
                .depth_write_enable(true)
                .depth_compare_op(vk::CompareOp::LESS);

            let color_attachment = [vk::PipelineColorBlendAttachmentState::default()
                .color_write_mask(
                    vk::ColorComponentFlags::R
                        | vk::ColorComponentFlags::G
                        | vk::ColorComponentFlags::B
                        | vk::ColorComponentFlags::A,
                )
                .blend_enable(false)];

            let color_blending =
                vk::PipelineColorBlendStateCreateInfo::default().attachments(&color_attachment);

            let dynamic_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];

            let dynamic =
                vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);

            let descriptor_layouts = [
                self.scene_set_layout,
                self.model_set_layout,
                self.texture_set_layout,
            ];
            let push_ranges = [vk::PushConstantRange::default()
                .stage_flags(vk::ShaderStageFlags::FRAGMENT)
                .offset(0)
                .size(32)];
            let layout_info = vk::PipelineLayoutCreateInfo::default()
                .set_layouts(&descriptor_layouts)
                .push_constant_ranges(&push_ranges);
            let layout = unsafe { self.device.create_pipeline_layout(&layout_info, None) }?;

            let info = vk::GraphicsPipelineCreateInfo::default()
                .stages(&stages)
                .vertex_input_state(&vertex_input)
                .input_assembly_state(&assembly)
                .viewport_state(&viewport)
                .rasterization_state(&rasterizer)
                .multisample_state(&multisampling)
                .depth_stencil_state(&depth)
                .color_blend_state(&color_blending)
                .dynamic_state(&dynamic)
                .layout(layout)
                .render_pass(self.render_pass)
                .subpass(0);

            let pipeline = match unsafe {
                self.device
                    .create_graphics_pipelines(vk::PipelineCache::null(), &[info], None)
            } {
                Ok(pipelines) => pipelines[0],

                Err((partial, err)) => {
                    unsafe {
                        for pipeline in partial {
                            if pipeline != vk::Pipeline::null() {
                                self.device.destroy_pipeline(pipeline, None);
                            }
                        }
                        self.device.destroy_pipeline_layout(layout, None);
                    }
                    return Err(anyhow!("Pipeline creation failed: {err:?}"));
                }
            };

            Ok((layout, pipeline))
        })();

        unsafe {
            self.device.destroy_shader_module(vert, None);
            self.device.destroy_shader_module(frag, None);
        }

        let (layout, pipeline) = result?;

        self.cone_pipeline_layout = layout;
        self.cone_pipeline = pipeline;

        println!("Cone graphics pipeline: OK");

        Ok(())
    }

    fn create_marker_pipelines(&mut self) -> Result<()> {
        let vert = self.create_shader_module(include_bytes!(concat!(
            env!("OUT_DIR"),
            "/light_marker.vert.spv"
        )))?;
        let frag = self.create_shader_module(include_bytes!(concat!(
            env!("OUT_DIR"),
            "/light_marker.frag.spv"
        )))?;
        let result = (|| -> Result<()> {
            let entry = CString::new("main")?;
            let stages = [
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::VERTEX)
                    .module(vert)
                    .name(entry.as_c_str()),
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::FRAGMENT)
                    .module(frag)
                    .name(entry.as_c_str()),
            ];
            let binding = [vk::VertexInputBindingDescription::default()
                .binding(0)
                .stride(12)
                .input_rate(vk::VertexInputRate::VERTEX)];
            let attrib = [vk::VertexInputAttributeDescription::default()
                .location(0)
                .binding(0)
                .format(vk::Format::R32G32B32_SFLOAT)
                .offset(0)];
            let vertex_input = vk::PipelineVertexInputStateCreateInfo::default()
                .vertex_binding_descriptions(&binding)
                .vertex_attribute_descriptions(&attrib);
            let viewport = vk::PipelineViewportStateCreateInfo::default()
                .viewport_count(1)
                .scissor_count(1);
            let raster = vk::PipelineRasterizationStateCreateInfo::default()
                .polygon_mode(vk::PolygonMode::FILL)
                .cull_mode(vk::CullModeFlags::NONE)
                .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
                .line_width(1.0);
            let multisample = vk::PipelineMultisampleStateCreateInfo::default()
                .rasterization_samples(vk::SampleCountFlags::TYPE_1);
            let depth = vk::PipelineDepthStencilStateCreateInfo::default()
                .depth_test_enable(true)
                .depth_write_enable(false)
                .depth_compare_op(vk::CompareOp::LESS_OR_EQUAL);
            let blend_attachment = [vk::PipelineColorBlendAttachmentState::default()
                .color_write_mask(
                    vk::ColorComponentFlags::R
                        | vk::ColorComponentFlags::G
                        | vk::ColorComponentFlags::B
                        | vk::ColorComponentFlags::A,
                )];
            let blend =
                vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend_attachment);
            let dyns = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
            let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyns);
            let push = [vk::PushConstantRange::default()
                .stage_flags(vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT)
                .offset(0)
                .size(80)];
            self.marker_layout = unsafe {
                self.device.create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&push),
                    None,
                )?
            };
            for topology in [
                vk::PrimitiveTopology::TRIANGLE_LIST,
                vk::PrimitiveTopology::LINE_LIST,
            ] {
                let assembly =
                    vk::PipelineInputAssemblyStateCreateInfo::default().topology(topology);
                let info = vk::GraphicsPipelineCreateInfo::default()
                    .stages(&stages)
                    .vertex_input_state(&vertex_input)
                    .input_assembly_state(&assembly)
                    .viewport_state(&viewport)
                    .rasterization_state(&raster)
                    .multisample_state(&multisample)
                    .depth_stencil_state(&depth)
                    .color_blend_state(&blend)
                    .dynamic_state(&dynamic)
                    .layout(self.marker_layout)
                    .render_pass(self.render_pass)
                    .subpass(0);
                let created = unsafe {
                    self.device
                        .create_graphics_pipelines(vk::PipelineCache::null(), &[info], None)
                }
                .map_err(|(_, e)| anyhow!("marker pipeline creation failed: {e:?}"))?;
                if topology == vk::PrimitiveTopology::TRIANGLE_LIST {
                    self.marker_pipeline = created[0];
                } else {
                    self.marker_wire_pipeline = created[0];
                }
            }
            Ok(())
        })();
        unsafe {
            self.device.destroy_shader_module(vert, None);
            self.device.destroy_shader_module(frag, None);
        }
        result
    }

    pub fn _check_shaders(&self) -> Result<()> {
        let vertex_code = include_bytes!(concat!(env!("OUT_DIR"), "/cone.vert.spv"));

        let fragment_code = include_bytes!(concat!(env!("OUT_DIR"), "/cone.frag.spv"));

        let vertex = self.create_shader_module(vertex_code)?;

        let fragment = match self.create_shader_module(fragment_code) {
            Ok(module) => module,
            Err(err) => {
                unsafe {
                    self.device.destroy_shader_module(vertex, None);
                }
                return Err(err);
            }
        };

        println!("Vertex shader: OK");
        println!("Fragment shader: OK");

        unsafe {
            self.device.destroy_shader_module(vertex, None);
            self.device.destroy_shader_module(fragment, None);
        }

        Ok(())
    }

    fn recreate(&mut self, width: u32, height: u32) -> Result<()> {
        if width == 0 || height == 0 {
            self.dirty = true;
            return Ok(());
        }
        unsafe { self.device.device_wait_idle() }
            .context("failed to wait for device idle before swapchain recreation")?;
        self.destroy_swapchain();
        let caps = unsafe {
            self.surface_loader
                .get_physical_device_surface_capabilities(self.physical, self.surface)
        }
        .context("failed to query surface capabilities")?;
        let formats = unsafe {
            self.surface_loader
                .get_physical_device_surface_formats(self.physical, self.surface)
        }
        .context("failed to query surface formats")?;
        if formats.is_empty() {
            bail!("surface exposes no formats");
        }
        let chosen = formats
            .iter()
            .find(|f| {
                f.format == vk::Format::B8G8R8A8_SRGB
                    && f.color_space == vk::ColorSpaceKHR::SRGB_NONLINEAR
            })
            .unwrap_or(&formats[0]);
        self.format = chosen.format;
        let modes = unsafe {
            self.surface_loader
                .get_physical_device_surface_present_modes(self.physical, self.surface)
        }
        .context("failed to query present modes")?;
        if !modes.contains(&vk::PresentModeKHR::FIFO) {
            bail!("surface does not support required FIFO present mode");
        }
        self.extent = if caps.current_extent.width != u32::MAX {
            caps.current_extent
        } else {
            vk::Extent2D {
                width: width.clamp(caps.min_image_extent.width, caps.max_image_extent.width),
                height: height.clamp(caps.min_image_extent.height, caps.max_image_extent.height),
            }
        };
        let mut count = caps.min_image_count + 1;
        if caps.max_image_count != 0 {
            count = count.min(caps.max_image_count);
        }
        let info = vk::SwapchainCreateInfoKHR::default()
            .surface(self.surface)
            .min_image_count(count)
            .image_format(self.format)
            .image_color_space(chosen.color_space)
            .image_extent(self.extent)
            .image_array_layers(1)
            .image_usage(vk::ImageUsageFlags::COLOR_ATTACHMENT)
            .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
            .pre_transform(caps.current_transform)
            .composite_alpha(vk::CompositeAlphaFlagsKHR::OPAQUE)
            .present_mode(vk::PresentModeKHR::FIFO)
            .clipped(true);
        self.swapchain = unsafe { self.swapchain_loader.create_swapchain(&info, None) }
            .context("failed to create swapchain")?;
        self.images = unsafe { self.swapchain_loader.get_swapchain_images(self.swapchain) }
            .context("failed to get swapchain images")?;
        for _ in 0..self.images.len() {
            let semaphore = unsafe {
                self.device
                    .create_semaphore(&vk::SemaphoreCreateInfo::default(), None)
            }
            .context("failed to create per-image render-finished semaphore")?;
            self.render_finished.push(semaphore);
        }
        for &image in &self.images {
            let view = unsafe {
                self.device.create_image_view(
                    &vk::ImageViewCreateInfo::default()
                        .image(image)
                        .view_type(vk::ImageViewType::TYPE_2D)
                        .format(self.format)
                        .subresource_range(
                            vk::ImageSubresourceRange::default()
                                .aspect_mask(vk::ImageAspectFlags::COLOR)
                                .level_count(1)
                                .layer_count(1),
                        ),
                    None,
                )
            }
            .context("failed to create swapchain image view")?;
            self.views.push(view);
        }
        self.depth_format = [
            vk::Format::D24_UNORM_S8_UINT,
            vk::Format::D32_SFLOAT_S8_UINT,
        ]
        .into_iter()
        .find(|f| {
            let p = unsafe {
                self.instance
                    .get_physical_device_format_properties(self.physical, *f)
            };
            p.optimal_tiling_features
                .contains(vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT)
        })
        .ok_or_else(|| anyhow!("no supported depth/stencil format"))?;
        let aspects = vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL;
        let image_info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(self.depth_format)
            .extent(vk::Extent3D {
                width: self.extent.width,
                height: self.extent.height,
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        self.depth = unsafe { self.device.create_image(&image_info, None) }
            .context("failed to create depth image")?;
        let req = unsafe { self.device.get_image_memory_requirements(self.depth) };
        let memory_type =
            self.memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)?;
        self.depth_memory = unsafe {
            self.device.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(req.size)
                    .memory_type_index(memory_type),
                None,
            )
        }
        .context("failed to allocate depth image memory")?;
        unsafe {
            self.device
                .bind_image_memory(self.depth, self.depth_memory, 0)
        }
        .context("failed to bind depth image memory")?;
        self.depth_view = unsafe {
            self.device.create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(self.depth)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(self.depth_format)
                    .subresource_range(
                        vk::ImageSubresourceRange::default()
                            .aspect_mask(aspects)
                            .level_count(1)
                            .layer_count(1),
                    ),
                None,
            )
        }
        .context("failed to create depth image view")?;
        let attachments = [
            vk::AttachmentDescription::default()
                .format(self.format)
                .samples(vk::SampleCountFlags::TYPE_1)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(vk::AttachmentStoreOp::STORE)
                .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
                .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
                .initial_layout(vk::ImageLayout::UNDEFINED)
                .final_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL),
            vk::AttachmentDescription::default()
                .format(self.depth_format)
                .samples(vk::SampleCountFlags::TYPE_1)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(vk::AttachmentStoreOp::DONT_CARE)
                .stencil_load_op(vk::AttachmentLoadOp::CLEAR)
                .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
                .initial_layout(vk::ImageLayout::UNDEFINED)
                .final_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL),
        ];
        let color_ref = [vk::AttachmentReference {
            attachment: 0,
            layout: vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
        }];
        let depth_ref = vk::AttachmentReference {
            attachment: 1,
            layout: vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
        };
        let subpass = [vk::SubpassDescription::default()
            .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
            .color_attachments(&color_ref)
            .depth_stencil_attachment(&depth_ref)];
        let deps = [vk::SubpassDependency::default()
            .src_subpass(vk::SUBPASS_EXTERNAL)
            .dst_subpass(0)
            .src_stage_mask(
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
                    | vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS,
            )
            .dst_stage_mask(
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
                    | vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS,
            )
            .dst_access_mask(
                vk::AccessFlags::COLOR_ATTACHMENT_WRITE
                    | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE,
            )];
        self.render_pass = unsafe {
            self.device.create_render_pass(
                &vk::RenderPassCreateInfo::default()
                    .attachments(&attachments)
                    .subpasses(&subpass)
                    .dependencies(&deps),
                None,
            )
        }
        .context("failed to create main render pass")?;
        for &view in &self.views {
            let atts = [view, self.depth_view];
            self.framebuffers.push(
                unsafe {
                    self.device.create_framebuffer(
                        &vk::FramebufferCreateInfo::default()
                            .render_pass(self.render_pass)
                            .attachments(&atts)
                            .width(self.extent.width)
                            .height(self.extent.height)
                            .layers(1),
                        None,
                    )
                }
                .context("failed to create framebuffer")?,
            );
        }
        self.create_cone_pipeline()?;
        self.create_marker_pipelines()?;
        self.dirty = false;
        Ok(())
    }

    fn destroy_swapchain(&mut self) {
        unsafe {
            if self.cone_pipeline != vk::Pipeline::null() {
                self.device.destroy_pipeline(self.cone_pipeline, None);
                self.cone_pipeline = vk::Pipeline::null();
            }

            if self.cone_pipeline_layout != vk::PipelineLayout::null() {
                self.device
                    .destroy_pipeline_layout(self.cone_pipeline_layout, None);
                self.cone_pipeline_layout = vk::PipelineLayout::null();
            }
            for pipeline in [&mut self.marker_pipeline, &mut self.marker_wire_pipeline] {
                if *pipeline != vk::Pipeline::null() {
                    self.device.destroy_pipeline(*pipeline, None);
                    *pipeline = vk::Pipeline::null();
                }
            }
            if self.marker_layout != vk::PipelineLayout::null() {
                self.device
                    .destroy_pipeline_layout(self.marker_layout, None);
                self.marker_layout = vk::PipelineLayout::null();
            }
            for f in self.imgui_framebuffers.drain(..) {
                self.device.destroy_framebuffer(f, None);
            }
            if self.imgui_render_pass != vk::RenderPass::null() {
                self.device
                    .destroy_render_pass(self.imgui_render_pass, None);
                self.imgui_render_pass = vk::RenderPass::null();
            }
            for f in self.framebuffers.drain(..) {
                self.device.destroy_framebuffer(f, None);
            }
            if self.render_pass != vk::RenderPass::null() {
                self.device.destroy_render_pass(self.render_pass, None);
                self.render_pass = vk::RenderPass::null();
            }
            if self.depth_view != vk::ImageView::null() {
                self.device.destroy_image_view(self.depth_view, None);
                self.depth_view = vk::ImageView::null();
            }
            if self.depth != vk::Image::null() {
                self.device.destroy_image(self.depth, None);
                self.depth = vk::Image::null();
            }
            if self.depth_memory != vk::DeviceMemory::null() {
                self.device.free_memory(self.depth_memory, None);
                self.depth_memory = vk::DeviceMemory::null();
            }
            for v in self.views.drain(..) {
                self.device.destroy_image_view(v, None);
            }
            if self.swapchain != vk::SwapchainKHR::null() {
                self.swapchain_loader
                    .destroy_swapchain(self.swapchain, None);
                self.swapchain = vk::SwapchainKHR::null();
            }
            self.images.clear();
            for semaphore in self.render_finished.drain(..) {
                self.device.destroy_semaphore(semaphore, None);
            }
        }
    }

    pub fn resize(&mut self, width: u32, height: u32) {
        self.dirty = true;
        if width > 0 && height > 0 {
            self.pending_size = Some((width, height));
        }
    }

    pub fn set_cone_controls(&mut self, controls: ConeControls) {
        self.cone_controls = controls;
    }

    pub fn set_camera(&mut self, camera: Camera) {
        self.camera = camera;
    }

    pub fn set_lighting(&mut self, lighting: &Lighting, materials: [Material; 2]) {
        self.lighting = lighting.clone();
        self.materials = materials;
    }

    fn draw_cone(&self) {
        if self.vertex_buffer == vk::Buffer::null()
            || self.index_buffer == vk::Buffer::null()
            || self.cone_pipeline == vk::Pipeline::null()
            || self.index_count == 0
        {
            return;
        }

        let viewport = [vk::Viewport {
            x: 0.0,
            y: 0.0,
            width: self.extent.width as f32,
            height: self.extent.height as f32,
            min_depth: 0.0,
            max_depth: 1.0,
        }];
        let scissor = [vk::Rect2D {
            offset: vk::Offset2D::default(),
            extent: self.extent,
        }];
        let cmd = self.command_buffer;
        unsafe {
            self.device
                .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, self.cone_pipeline);
            self.device.cmd_set_viewport(cmd, 0, &viewport);
            self.device.cmd_set_scissor(cmd, 0, &scissor);
            self.device
                .cmd_bind_vertex_buffers(cmd, 0, &[self.vertex_buffer], &[0]);
            self.device
                .cmd_bind_index_buffer(cmd, self.index_buffer, 0, vk::IndexType::UINT32);
            self.device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::GRAPHICS,
                self.cone_pipeline_layout,
                0,
                &[self.scene_set],
                &[],
            );
            for i in 0..2 {
                let dynamic_offset = [self.model_stride as u32 * i as u32];
                self.device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::GRAPHICS,
                    self.cone_pipeline_layout,
                    1,
                    &[self.model_sets[i]],
                    &dynamic_offset,
                );
                self.device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::GRAPHICS,
                    self.cone_pipeline_layout,
                    2,
                    &[self.texture_sets[self.cone_controls.texture[i].min(3)]],
                    &[],
                );
                let effect = [
                    u32::from(self.cone_controls.psychedelic[i]) as f32,
                    self.cone_controls.animation_time,
                    self.cone_controls.wave_amplitude[i],
                    self.cone_controls.effect_speed[i],
                    self.cone_controls.rgb_split[i],
                    self.cone_controls.rainbow[i],
                    0.0,
                    0.0,
                ];
                let bytes = std::slice::from_raw_parts(effect.as_ptr().cast::<u8>(), 32);
                self.device.cmd_push_constants(
                    cmd,
                    self.cone_pipeline_layout,
                    vk::ShaderStageFlags::FRAGMENT,
                    0,
                    bytes,
                );
                self.device
                    .cmd_draw_indexed(cmd, self.index_count, 1, 0, 0, 0);
            }
        }
        self.draw_light_markers();
    }

    fn draw_room(&self) {
        if self.room_buffer == vk::Buffer::null() || self.room_index_buffer == vk::Buffer::null() {
            return;
        }
        let viewport = [vk::Viewport {
            x: 0.0,
            y: 0.0,
            width: self.extent.width as f32,
            height: self.extent.height as f32,
            min_depth: 0.0,
            max_depth: 1.0,
        }];
        let scissor = [vk::Rect2D {
            offset: vk::Offset2D::default(),
            extent: self.extent,
        }];
        unsafe {
            let cmd = self.command_buffer;
            self.device
                .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, self.cone_pipeline);
            self.device.cmd_set_viewport(cmd, 0, &viewport);
            self.device.cmd_set_scissor(cmd, 0, &scissor);
            self.device
                .cmd_bind_vertex_buffers(cmd, 0, &[self.room_buffer], &[0]);
            self.device.cmd_bind_index_buffer(
                cmd,
                self.room_index_buffer,
                0,
                vk::IndexType::UINT32,
            );
            self.device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::GRAPHICS,
                self.cone_pipeline_layout,
                0,
                &[self.scene_set],
                &[],
            );
            for (model, tex, first, count) in [(2usize, 3usize, 0u32, 6u32), (3, 4, 6, 12)] {
                let offset = [self.model_stride as u32 * model as u32];
                self.device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::GRAPHICS,
                    self.cone_pipeline_layout,
                    1,
                    &[self.model_sets[model]],
                    &offset,
                );
                self.device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::GRAPHICS,
                    self.cone_pipeline_layout,
                    2,
                    &[self.texture_sets[tex]],
                    &[],
                );
                self.device.cmd_push_constants(
                    cmd,
                    self.cone_pipeline_layout,
                    vk::ShaderStageFlags::FRAGMENT,
                    0,
                    &[0u8; 32],
                );
                self.device.cmd_draw_indexed(cmd, count, 1, first, 0, 0);
            }
        }
    }

    fn record_shadow_pass(&mut self, map_index: usize, light_vp: Mat4, bias: f32) {
        const SIZE: u32 = 2048;
        let cmd = self.command_buffer;
        let map = &mut self.shadow_maps[map_index];
        let old_layout = if map.initialized {
            vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL
        } else {
            vk::ImageLayout::UNDEFINED
        };
        let src_stage = if map.initialized {
            vk::PipelineStageFlags::FRAGMENT_SHADER
        } else {
            vk::PipelineStageFlags::TOP_OF_PIPE
        };
        let src_access = if map.initialized {
            vk::AccessFlags::SHADER_READ
        } else {
            vk::AccessFlags::empty()
        };
        unsafe {
            self.device.cmd_pipeline_barrier(
                cmd,
                src_stage,
                vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS
                    | vk::PipelineStageFlags::LATE_FRAGMENT_TESTS,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[vk::ImageMemoryBarrier::default()
                    .old_layout(old_layout)
                    .new_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
                    .src_access_mask(src_access)
                    .dst_access_mask(vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .image(map.image)
                    .subresource_range(
                        vk::ImageSubresourceRange::default()
                            .aspect_mask(vk::ImageAspectFlags::DEPTH)
                            .level_count(1)
                            .layer_count(1),
                    )],
            );
            let depth = vk::RenderingAttachmentInfo::default()
                .image_view(map.view)
                .image_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(vk::AttachmentStoreOp::STORE)
                .clear_value(vk::ClearValue {
                    depth_stencil: vk::ClearDepthStencilValue {
                        depth: 1.0,
                        stencil: 0,
                    },
                });
            let area = vk::Rect2D {
                offset: vk::Offset2D::default(),
                extent: vk::Extent2D {
                    width: SIZE,
                    height: SIZE,
                },
            };
            self.device.cmd_begin_rendering(
                cmd,
                &vk::RenderingInfo::default()
                    .render_area(area)
                    .layer_count(1)
                    .depth_attachment(&depth),
            );
            self.device.cmd_bind_pipeline(
                cmd,
                vk::PipelineBindPoint::GRAPHICS,
                self.shadow_pipeline,
            );
            let viewport = [vk::Viewport {
                x: 0.0,
                y: 0.0,
                width: SIZE as f32,
                height: SIZE as f32,
                min_depth: 0.0,
                max_depth: 1.0,
            }];
            let scissor = [area];
            self.device.cmd_set_viewport(cmd, 0, &viewport);
            self.device.cmd_set_scissor(cmd, 0, &scissor);
            self.device.cmd_set_depth_bias(cmd, bias, 0.0, 1.25);
            let vp = light_vp.to_cols_array();
            let bytes = std::slice::from_raw_parts(vp.as_ptr().cast::<u8>(), 64);
            self.device.cmd_push_constants(
                cmd,
                self.shadow_pipeline_layout,
                vk::ShaderStageFlags::VERTEX,
                0,
                bytes,
            );
            self.device
                .cmd_bind_vertex_buffers(cmd, 0, &[self.vertex_buffer], &[0]);
            self.device
                .cmd_bind_index_buffer(cmd, self.index_buffer, 0, vk::IndexType::UINT32);
            for i in 0..2 {
                let offset = [self.model_stride as u32 * i as u32];
                self.device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::GRAPHICS,
                    self.shadow_pipeline_layout,
                    1,
                    &[self.model_sets[i]],
                    &offset,
                );
                self.device
                    .cmd_draw_indexed(cmd, self.index_count, 1, 0, 0, 0);
            }
            self.device
                .cmd_bind_vertex_buffers(cmd, 0, &[self.room_buffer], &[0]);
            self.device.cmd_bind_index_buffer(
                cmd,
                self.room_index_buffer,
                0,
                vk::IndexType::UINT32,
            );
            for (model, first, count) in [(2usize, 0u32, 6u32), (3, 6, 12)] {
                let offset = [self.model_stride as u32 * model as u32];
                self.device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::GRAPHICS,
                    self.shadow_pipeline_layout,
                    1,
                    &[self.model_sets[model]],
                    &offset,
                );
                self.device.cmd_draw_indexed(cmd, count, 1, first, 0, 0);
            }
            self.device.cmd_end_rendering(cmd);
            self.device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS
                    | vk::PipelineStageFlags::LATE_FRAGMENT_TESTS,
                vk::PipelineStageFlags::FRAGMENT_SHADER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[vk::ImageMemoryBarrier::default()
                    .old_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
                    .new_layout(vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL)
                    .src_access_mask(vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE)
                    .dst_access_mask(vk::AccessFlags::SHADER_READ)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .image(map.image)
                    .subresource_range(
                        vk::ImageSubresourceRange::default()
                            .aspect_mask(vk::ImageAspectFlags::DEPTH)
                            .level_count(1)
                            .layer_count(1),
                    )],
            );
            map.initialized = true;
        }
    }

    fn draw_marker(
        &self,
        pipeline: vk::Pipeline,
        model: Mat4,
        color: [f32; 3],
        first: u32,
        count: u32,
        view_projection: Mat4,
    ) {
        let mut data = [0.0_f32; 20];
        data[..16].copy_from_slice(&(view_projection * model).to_cols_array());
        data[16..20].copy_from_slice(&vec4(color, 1.0));
        let bytes = unsafe {
            std::slice::from_raw_parts(data.as_ptr().cast::<u8>(), std::mem::size_of_val(&data))
        };
        unsafe {
            self.device.cmd_bind_pipeline(
                self.command_buffer,
                vk::PipelineBindPoint::GRAPHICS,
                pipeline,
            );
            self.device.cmd_push_constants(
                self.command_buffer,
                self.marker_layout,
                vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                0,
                bytes,
            );
            self.device
                .cmd_draw(self.command_buffer, count, 1, first, 0);
        }
    }

    fn draw_light_markers(&self) {
        if !self.lighting.show_markers || self.marker_pipeline == vk::Pipeline::null() {
            return;
        }
        let vp = self.camera.projection_matrix(
            self.extent.width as f32 / self.extent.height as f32,
            self.cone_controls.orthographic,
        ) * self.camera.view_matrix();
        unsafe {
            self.device.cmd_bind_vertex_buffers(
                self.command_buffer,
                0,
                &[self.marker_buffer],
                &[0],
            );
        }
        for p in &self.lighting.points {
            let model = Mat4::from_scale_rotation_translation(
                Vec3::splat(0.12),
                Quat::IDENTITY,
                Vec3::from_array(p.position),
            );
            self.draw_marker(
                self.marker_pipeline,
                model,
                p.color,
                0,
                self.marker_cube_count,
                vp,
            );
        }
        for p in &self.lighting.spots {
            let pos = Vec3::from_array(p.position);
            let cube =
                Mat4::from_scale_rotation_translation(Vec3::splat(0.12), Quat::IDENTITY, pos);
            self.draw_marker(
                self.marker_pipeline,
                cube,
                p.color,
                0,
                self.marker_cube_count,
                vp,
            );
            let direction = safe_direction(p.direction);
            {
                let rotation = Quat::from_rotation_arc(Vec3::NEG_Z, direction);
                let length = 1.5;
                let radius = length * p.outer_deg.to_radians().tan();
                let cone = Mat4::from_scale_rotation_translation(
                    Vec3::new(radius, radius, length),
                    rotation,
                    pos,
                );
                self.draw_marker(
                    self.marker_wire_pipeline,
                    cone,
                    [1.0; 3],
                    self.marker_line_start,
                    self.marker_line_count,
                    vp,
                );
            }
        }
    }

    pub fn draw(
        &mut self,
        draw_data: &imgui::DrawData,
        render: impl FnOnce(FrameData),
    ) -> Result<()> {
        if self.dirty {
            let (w, h) = self
                .pending_size
                .take()
                .unwrap_or((self.extent.width, self.extent.height));
            let old_format = self.format;
            self.recreate(w, h)?;
            self.create_imgui_targets()?;
            if old_format != self.format {
                self.imgui_renderer
                    .as_mut()
                    .ok_or_else(|| anyhow!("ImGui renderer is missing"))?
                    .set_render_pass(self.imgui_render_pass)
                    .context("failed to refresh ImGui pipeline after swapchain format change")?;
            }
        }
        unsafe { self.device.wait_for_fences(&[self.fence], true, u64::MAX) }
            .context("failed to wait for frame fence")?;
        let acquired = unsafe {
            self.swapchain_loader.acquire_next_image(
                self.swapchain,
                u64::MAX,
                self.image_available,
                vk::Fence::null(),
            )
        };
        let (index, _) = match acquired {
            Ok(v) => v,
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => {
                self.dirty = true;
                return Ok(());
            }
            Err(e) => return Err(e).context("failed to acquire swapchain image"),
        };
        self.current_image = index;
        self.upload_lighting_and_models()?;
        unsafe {
            self.device
                .reset_fences(&[self.fence])
                .context("failed to reset frame fence")?;
            self.device
                .reset_command_buffer(self.command_buffer, vk::CommandBufferResetFlags::empty())
                .context("failed to reset command buffer")?;
        }
        let begin = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        unsafe {
            self.device
                .begin_command_buffer(self.command_buffer, &begin)
        }
        .context("failed to begin command buffer")?;
        let directional_vp = self.directional_shadow_matrix();
        let spotlight_vp = self.spotlight_shadow_matrix();
        self.record_shadow_pass(0, directional_vp, self.lighting.directional_depth_bias);
        self.record_shadow_pass(1, spotlight_vp, self.lighting.spotlight_depth_bias);
        let clears = [
            vk::ClearValue {
                color: vk::ClearColorValue {
                    float32: [0.05, 0.05, 0.08, 1.0],
                },
            },
            vk::ClearValue {
                depth_stencil: vk::ClearDepthStencilValue {
                    depth: 1.0,
                    stencil: 0,
                },
            },
        ];
        let rp = vk::RenderPassBeginInfo::default()
            .render_pass(self.render_pass)
            .framebuffer(self.framebuffers[index as usize])
            .render_area(vk::Rect2D {
                offset: vk::Offset2D::default(),
                extent: self.extent,
            })
            .clear_values(&clears);
        unsafe {
            self.device.cmd_begin_render_pass(
                self.command_buffer,
                &rp,
                vk::SubpassContents::INLINE,
            );
        }
        self.draw_room();
        self.draw_cone();
        render(FrameData {
            framebuffer: self.framebuffers[index as usize],
            command_buffer: self.command_buffer,
        });
        unsafe {
            self.device.cmd_end_render_pass(self.command_buffer);
        }
        let ui_rp = vk::RenderPassBeginInfo::default()
            .render_pass(self.imgui_render_pass)
            .framebuffer(self.imgui_framebuffers[index as usize])
            .render_area(vk::Rect2D {
                offset: vk::Offset2D::default(),
                extent: self.extent,
            });
        unsafe {
            self.device.cmd_begin_render_pass(
                self.command_buffer,
                &ui_rp,
                vk::SubpassContents::INLINE,
            );
        }
        if let Some(renderer) = &mut self.imgui_renderer {
            renderer
                .cmd_draw(self.command_buffer, draw_data)
                .context("ImGui Vulkan draw failed")?;
        }
        unsafe {
            self.device.cmd_end_render_pass(self.command_buffer);
            self.device
                .end_command_buffer(self.command_buffer)
                .context("failed to end command buffer")?;
        }
        let waits = [self.image_available];
        let stages = [vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT];
        let signals = [self.render_finished[index as usize]];
        let cmds = [self.command_buffer];
        unsafe {
            self.device.queue_submit(
                self.queue,
                &[vk::SubmitInfo::default()
                    .wait_semaphores(&waits)
                    .wait_dst_stage_mask(&stages)
                    .command_buffers(&cmds)
                    .signal_semaphores(&signals)],
                self.fence,
            )
        }
        .context("failed to submit frame")?;
        let swaps = [self.swapchain];
        let indices = [index];
        match unsafe {
            self.swapchain_loader.queue_present(
                self.queue,
                &vk::PresentInfoKHR::default()
                    .wait_semaphores(&signals)
                    .swapchains(&swaps)
                    .image_indices(&indices),
            )
        } {
            Ok(suboptimal) => {
                if suboptimal {
                    self.dirty = true;
                }
            }
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR | vk::Result::SUBOPTIMAL_KHR) => {
                self.dirty = true
            }
            Err(e) => return Err(e).context("failed to present frame"),
        }
        Ok(())
    }
}

impl Drop for Graphics {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.device_wait_idle();
        }
        self.imgui_renderer.take();
        self.destroy_swapchain();
        unsafe {
            if self.vertex_buffer != vk::Buffer::null() {
                self.device.destroy_buffer(self.vertex_buffer, None);
                self.device.free_memory(self.vertex_memory, None);
            }
            if self.index_buffer != vk::Buffer::null() {
                self.device.destroy_buffer(self.index_buffer, None);
                self.device.free_memory(self.index_memory, None);
            }
            if self.room_buffer != vk::Buffer::null() {
                self.device.destroy_buffer(self.room_buffer, None);
                self.device.free_memory(self.room_memory, None);
            }
            if self.room_index_buffer != vk::Buffer::null() {
                self.device.destroy_buffer(self.room_index_buffer, None);
                self.device.free_memory(self.room_index_memory, None);
            }
            if self.descriptor_pool != vk::DescriptorPool::null() {
                self.device
                    .destroy_descriptor_pool(self.descriptor_pool, None);
            }
            for (buffer, memory) in [
                (self.scene_buffer, self.scene_memory),
                (self.model_buffer, self.model_memory),
                (self.point_buffer, self.point_memory),
                (self.spot_buffer, self.spot_memory),
                (self.marker_buffer, self.marker_memory),
            ] {
                if buffer != vk::Buffer::null() {
                    self.device.destroy_buffer(buffer, None);
                }
                if memory != vk::DeviceMemory::null() {
                    self.device.free_memory(memory, None);
                }
            }
            for (image, memory, view) in self.textures {
                if view != vk::ImageView::null() {
                    self.device.destroy_image_view(view, None);
                }
                if image != vk::Image::null() {
                    self.device.destroy_image(image, None);
                }
                if memory != vk::DeviceMemory::null() {
                    self.device.free_memory(memory, None);
                }
            }
            for (image, memory, view) in self.tech_textures {
                if view != vk::ImageView::null() {
                    self.device.destroy_image_view(view, None);
                }
                if image != vk::Image::null() {
                    self.device.destroy_image(image, None);
                }
                if memory != vk::DeviceMemory::null() {
                    self.device.free_memory(memory, None);
                }
            }
            for map in self.shadow_maps {
                if map.view != vk::ImageView::null() {
                    self.device.destroy_image_view(map.view, None);
                }
                if map.image != vk::Image::null() {
                    self.device.destroy_image(map.image, None);
                }
                if map.memory != vk::DeviceMemory::null() {
                    self.device.free_memory(map.memory, None);
                }
            }
            if self.texture_sampler != vk::Sampler::null() {
                self.device.destroy_sampler(self.texture_sampler, None);
            }
            if self.shadow_sampler != vk::Sampler::null() {
                self.device.destroy_sampler(self.shadow_sampler, None);
            }
            if self.shadow_pipeline != vk::Pipeline::null() {
                self.device.destroy_pipeline(self.shadow_pipeline, None);
            }
            if self.shadow_pipeline_layout != vk::PipelineLayout::null() {
                self.device
                    .destroy_pipeline_layout(self.shadow_pipeline_layout, None);
            }
            if self.scene_set_layout != vk::DescriptorSetLayout::null() {
                self.device
                    .destroy_descriptor_set_layout(self.scene_set_layout, None);
            }
            if self.model_set_layout != vk::DescriptorSetLayout::null() {
                self.device
                    .destroy_descriptor_set_layout(self.model_set_layout, None);
            }
            if self.texture_set_layout != vk::DescriptorSetLayout::null() {
                self.device
                    .destroy_descriptor_set_layout(self.texture_set_layout, None);
            }
            self.device.destroy_fence(self.fence, None);
            self.device.destroy_semaphore(self.image_available, None);
            self.device.destroy_command_pool(self.command_pool, None);
            self.device.destroy_device(None);
            self.surface_loader.destroy_surface(self.surface, None);
            if let Some((loader, messenger)) = self.debug.take() {
                loader.destroy_debug_utils_messenger(messenger, None);
            }
            self.instance.destroy_instance(None);
        }
    }
}
