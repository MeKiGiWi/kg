use crate::application::ConeControls;
use anyhow::{Context as _, Result, anyhow, bail};
use ash::{Entry, vk};
use glam::{EulerRot, Mat4, Quat, Vec3};
use raw_window_handle::{HasDisplayHandle, HasWindowHandle};
use std::{
    ffi::{CStr, CString},
    os::raw::c_void,
};
use winit::window::Window;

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
    cone_controls: ConeControls,
    cone_pipeline: vk::Pipeline,
    cone_pipeline_layout: vk::PipelineLayout,
    object_set_layout: vk::DescriptorSetLayout,
    object_descriptor_pool: vk::DescriptorPool,
    object_descriptor_sets: [vk::DescriptorSet; 2],
    object_uniform_buffers: [vk::Buffer; 2],
    object_uniform_memories: [vk::DeviceMemory; 2],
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
            .api_version(vk::API_VERSION_1_1);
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
        let device_info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queue_info)
            .enabled_extension_names(&device_exts);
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
            cone_controls: ConeControls::default(),
            cone_pipeline: vk::Pipeline::null(),
            cone_pipeline_layout: vk::PipelineLayout::null(),
            object_set_layout: vk::DescriptorSetLayout::null(),
            object_descriptor_pool: vk::DescriptorPool::null(),
            object_descriptor_sets: [vk::DescriptorSet::null(); 2],
            object_uniform_buffers: [vk::Buffer::null(); 2],
            object_uniform_memories: [vk::DeviceMemory::null(); 2],
        };
        this.create_object_descriptors()?;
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

    pub fn upload_vertices(&mut self, vertices: &[[f32; 6]]) -> Result<()> {
        if vertices.is_empty() {
            bail!("No vertices to upload");
        }

        if self.vertex_buffer != vk::Buffer::null() {
            bail!("Vertex buffer already exists");
        }

        let size = std::mem::size_of_val(vertices);

        let (buffer, memory) =
            self.create_host_buffer(size as vk::DeviceSize, vk::BufferUsageFlags::VERTEX_BUFFER)?;

        let mapped = match unsafe {
            self.device.map_memory(
                memory,
                0,
                size as vk::DeviceSize,
                vk::MemoryMapFlags::empty(),
            )
        } {
            Ok(ptr) => ptr,
            Err(err) => {
                unsafe {
                    self.device.destroy_buffer(buffer, None);
                    self.device.free_memory(memory, None);
                }
                return Err(err.into());
            }
        };

        unsafe {
            std::ptr::copy_nonoverlapping(vertices.as_ptr() as *const u8, mapped as *mut u8, size);

            self.device.unmap_memory(memory);
        }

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

        let (buffer, memory) =
            self.create_host_buffer(size as vk::DeviceSize, vk::BufferUsageFlags::INDEX_BUFFER)?;

        let mapped = match unsafe {
            self.device.map_memory(
                memory,
                0,
                size as vk::DeviceSize,
                vk::MemoryMapFlags::empty(),
            )
        } {
            Ok(ptr) => ptr,
            Err(err) => {
                unsafe {
                    self.device.destroy_buffer(buffer, None);
                    self.device.free_memory(memory, None);
                }
                return Err(err.into());
            }
        };

        unsafe {
            std::ptr::copy_nonoverlapping(indices.as_ptr() as *const u8, mapped as *mut u8, size);

            self.device.unmap_memory(memory);
        }

        self.index_buffer = buffer;
        self.index_memory = memory;
        self.index_count = indices.len() as u32;

        println!("Index buffer uploaded: {} bytes", size);

        Ok(())
    }

    fn create_object_descriptors(&mut self) -> Result<()> {
        let bindings = [vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::VERTEX)];

        self.object_set_layout = unsafe {
            self.device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                None,
            )?
        };

        let pool_sizes = [vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::UNIFORM_BUFFER)
            .descriptor_count(2)];

        self.object_descriptor_pool = unsafe {
            self.device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .pool_sizes(&pool_sizes)
                    .max_sets(2),
                None,
            )?
        };

        let layouts = [self.object_set_layout; 2];

        let sets = unsafe {
            self.device.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(self.object_descriptor_pool)
                    .set_layouts(&layouts),
            )?
        };

        self.object_descriptor_sets.copy_from_slice(&sets);

        let colors = [[1.0_f32, 0.55, 0.55, 1.0], [0.45_f32, 0.75, 1.0, 1.0]];

        for (i, color) in colors.iter().enumerate() {
            let size = std::mem::size_of_val(color);

            let (buffer, memory) = self
                .create_host_buffer(size as vk::DeviceSize, vk::BufferUsageFlags::UNIFORM_BUFFER)?;

            self.object_uniform_buffers[i] = buffer;
            self.object_uniform_memories[i] = memory;

            let ptr = unsafe {
                self.device.map_memory(
                    memory,
                    0,
                    size as vk::DeviceSize,
                    vk::MemoryMapFlags::empty(),
                )?
            };

            unsafe {
                std::ptr::copy_nonoverlapping(color.as_ptr().cast::<u8>(), ptr.cast::<u8>(), size);
                self.device.unmap_memory(memory);
            }

            let infos = [vk::DescriptorBufferInfo::default()
                .buffer(buffer)
                .offset(0)
                .range(size as vk::DeviceSize)];

            let writes = [vk::WriteDescriptorSet::default()
                .dst_set(self.object_descriptor_sets[i])
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                .buffer_info(&infos)];

            unsafe {
                self.device.update_descriptor_sets(&writes, &[]);
            }
        }

        Ok(())
    }

    fn create_shader_module(&self, spirv: &[u8]) -> Result<vk::ShaderModule> {
        let code = ash::util::read_spv(&mut std::io::Cursor::new(spirv))?;

        let info = vk::ShaderModuleCreateInfo::default().code(&code);

        let module = unsafe { self.device.create_shader_module(&info, None) }?;

        Ok(module)
    }

    fn create_cone_pipeline(&mut self) -> Result<()> {
        let vert_code = include_bytes!("../../shaders/cone.vert.spv");
        let frag_code = include_bytes!("../../shaders/cone.frag.spv");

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
                .stride(24)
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

            let push_ranges = [vk::PushConstantRange::default()
                .stage_flags(vk::ShaderStageFlags::VERTEX)
                .offset(0)
                .size(80)];

            let descriptor_layouts = [self.object_set_layout];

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

    pub fn _check_shaders(&self) -> Result<()> {
        let vertex_code = include_bytes!("../../shaders/cone.vert.spv");

        let fragment_code = include_bytes!("../../shaders/cone.frag.spv");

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

    fn draw_cone(&self) {
        if self.vertex_buffer == vk::Buffer::null()
            || self.index_buffer == vk::Buffer::null()
            || self.cone_pipeline == vk::Pipeline::null()
            || self.index_count == 0
        {
            return;
        }

        let c = self.cone_controls;
        let aspect = self.extent.width as f32 / self.extent.height as f32;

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

        let quat = Quat::from_euler(EulerRot::XYZ, rotation.x, rotation.y, rotation.z);
        let view =
            glam::camera::rh::view::look_at_mat4(Vec3::new(3.0, 2.0, 6.0), Vec3::ZERO, Vec3::Y);
        // glam 0.34's vulkan projection already flips NDC Y and uses depth [0, 1].
        let projection = if c.orthographic {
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
            glam::camera::rh::proj::vulkan::perspective(60.0_f32.to_radians(), aspect, 0.1, 100.0)
        };

        let viewport = [vk::Viewport {
            x: 0.0,
            y: 0.0,
            width: self.extent.width as f32,
            height: self.extent.height as f32,
            min_depth: 0.0,
            max_depth: 1.0,
        }];
        let scissor = [vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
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

            for (i, offset_x) in [-1.35_f32, 2.00_f32].iter().enumerate() {
                let cone_position = position + Vec3::new(*offset_x, 0.0, 0.0);

                let model = Mat4::from_scale_rotation_translation(
                    Vec3::from_array(c.scale),
                    quat,
                    cone_position,
                );

                let mut push = [0.0_f32; 20];
                push[..16].copy_from_slice(&(projection * view * model).to_cols_array());
                push[16..20].copy_from_slice(&[c.tint[0], c.tint[1], c.tint[2], 1.0]);

                let bytes = std::slice::from_raw_parts(
                    push.as_ptr().cast::<u8>(),
                    std::mem::size_of_val(&push),
                );

                self.device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::GRAPHICS,
                    self.cone_pipeline_layout,
                    0,
                    &[self.object_descriptor_sets[i]],
                    &[],
                );

                self.device.cmd_push_constants(
                    cmd,
                    self.cone_pipeline_layout,
                    vk::ShaderStageFlags::VERTEX,
                    0,
                    bytes,
                );

                self.device
                    .cmd_draw_indexed(cmd, self.index_count, 1, 0, 0, 0);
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
            if self.object_descriptor_pool != vk::DescriptorPool::null() {
                self.device
                    .destroy_descriptor_pool(self.object_descriptor_pool, None);
            }

            for i in 0..2 {
                if self.object_uniform_buffers[i] != vk::Buffer::null() {
                    self.device
                        .destroy_buffer(self.object_uniform_buffers[i], None);
                }

                if self.object_uniform_memories[i] != vk::DeviceMemory::null() {
                    self.device
                        .free_memory(self.object_uniform_memories[i], None);
                }
            }

            if self.object_set_layout != vk::DescriptorSetLayout::null() {
                self.device
                    .destroy_descriptor_set_layout(self.object_set_layout, None);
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
