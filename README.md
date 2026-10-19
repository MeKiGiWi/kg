# Vulkan Starter App (Rust)

Низкоуровневый учебный starter на `ash`: Vulkan instance/device, surface, swapchain, depth image, render pass, framebuffers, command buffer и синхронизация создаются приложением вручную. ImGui используется для демонстрационного UI.

Нужны Rust stable и LunarG Vulkan SDK. На macOS Vulkan работает через Vulkan-on-Metal ICD (например MoltenVK). При необходимости настройте окружение SDK:

```sh
source ~/VulkanSDK/<version>/setup-env.sh
cargo build
cargo run
```

`src/main.rs` управляет окном и кадрами, `src/application.rs` содержит прикладные hooks, `src/graphics/` — Vulkan initialization и swapchain. В `shaders/` можно добавлять `.vert`, `.frag` и `.comp`; если найден `glslc`, build script компилирует их в SPIR-V.
