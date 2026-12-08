// vk_host_fragment.cpp — Vulkan offscreen animation renderer using SPIR-V shaders.
// Executes via LavaPipe (Mesa CPU Vulkan) without a display.
// Renders NFRAMES frames of plasma animation (default 300 → 10 s at 30 fps),
// streams raw RGB to ffmpeg → result/<name>.mp4.
//
// Build: see Makefile target anim-spirv-vulkan
// Requires: libvulkan-dev, LavaPipe ICD (libvulkan_lvp.so already present)

#include "vk_benchmark_timer.h"
#include "../benchmark_options.h"
#include <vulkan/vulkan.h>
#include "../../src/common/error_utils_fmt.h"
#include "vk_pick_device.h"
#include "../procedural_texture.h"

#include <vector>
#include <fstream>
#include <iostream>
#include <cstring>
#include <cstdlib>
#include <cstdio>
#include <cmath>
#include <chrono>
#include <sys/stat.h>

static constexpr VkFormat COLOR_FMT = VK_FORMAT_R8G8B8A8_UNORM;
// Runtime parameters (overridden from argv)
static int W = 512, H = 512, NFRAMES = 300;
static float FPS = 30.f;

// ---------- helpers ----------

static void check(VkResult r, const char* where) {
    if (r != VK_SUCCESS) {
        logErrorFmt("Vulkan error {} at {}", (int)r, where);
        std::exit(1);
    }
}
#define VK(expr) check((expr), #expr)

static std::vector<uint32_t> readSpv(const char* path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        logErrorFmt("Cannot open {}", path);
        std::exit(1);
    }
    size_t sz = f.tellg(); f.seekg(0);
    std::vector<uint32_t> data(sz / 4);
    f.read(reinterpret_cast<char*>(data.data()), sz);
    return data;
}

// Write one RGBA frame as raw RGB to an open ffmpeg pipe (drops alpha)
static void writeFrameRGB(FILE* pipe, int w, int h, const uint8_t* rgba) {
    for (int i = 0; i < w * h; ++i)
        std::fwrite(rgba + i * 4, 1, 3, pipe);
}

// ---------- main ----------

int main(int argc, char** argv) {
    BenchmarkWallTime wallTime;
    BenchmarkOptions options(argc, argv);
    const char* vertSpv   = (argc > 1) ? argv[1] : "result/anim.vert.spv";
    const char* fragSpv   = (argc > 2) ? argv[2] : "result/anim.frag.spv";
    const char* animName  = (argc > 3) ? argv[3] : "spirv_anim";
    if (argc > 4) NFRAMES = std::atoi(argv[4]);
    if (argc > 5) W = std::atoi(argv[5]);
    if (argc > 6) H = std::atoi(argv[6]);
    static int VERT_COUNT = 6;
    if (argc > 7) VERT_COUNT = std::atoi(argv[7]);

    // --bench: pure GPU throughput mode — no readback, no ffmpeg.
    // Pre-records NFRAMES command buffers and submits them all at once.
    bool benchMode = options.bench;

    mkdir("result", 0755);

    // ── Instance ──────────────────────────────────────────────────────────────
    VkApplicationInfo appInfo{};
    appInfo.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    appInfo.pApplicationName = "spirv_anim";
    appInfo.apiVersion = VK_API_VERSION_1_1;

    VkInstanceCreateInfo instCI{};
    instCI.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    instCI.pApplicationInfo = &appInfo;

    VkInstance instance;
    VK(vkCreateInstance(&instCI, nullptr, &instance));

    // ── Physical device (prefer a real GPU; LavaPipe only as fallback) ────────
    uint32_t devCount = 0;
    vkEnumeratePhysicalDevices(instance, &devCount, nullptr);
    if (devCount == 0) { logError("No Vulkan device found"); return 1; }
    std::vector<VkPhysicalDevice> physDevs(devCount);
    vkEnumeratePhysicalDevices(instance, &devCount, physDevs.data());
    VkPhysicalDevice physDev = vkpick::best(physDevs);
    {
        VkPhysicalDeviceProperties props;
        vkGetPhysicalDeviceProperties(physDev, &props);
        std::cout << "Vulkan device: " << props.deviceName << "\n";
    }

    // ── Logical device + graphics queue ──────────────────────────────────────
    uint32_t qFamilyCount = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(physDev, &qFamilyCount, nullptr);
    std::vector<VkQueueFamilyProperties> qFamilies(qFamilyCount);
    vkGetPhysicalDeviceQueueFamilyProperties(physDev, &qFamilyCount, qFamilies.data());
    uint32_t qFamilyIdx = UINT32_MAX;
    for (uint32_t i = 0; i < qFamilyCount; ++i) {
        if (qFamilies[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) { qFamilyIdx = i; break; }
    }
    if (qFamilyIdx == UINT32_MAX) { logError("No graphics queue"); return 1; }

    float qPriority = 1.f;
    VkDeviceQueueCreateInfo qCI{};
    qCI.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qCI.queueFamilyIndex = qFamilyIdx;
    qCI.queueCount = 1;
    qCI.pQueuePriorities = &qPriority;

    VkDeviceCreateInfo devCI{};
    devCI.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    devCI.queueCreateInfoCount = 1;
    devCI.pQueueCreateInfos = &qCI;

    VkDevice device;
    VK(vkCreateDevice(physDev, &devCI, nullptr, &device));
    VkQueue queue;
    vkGetDeviceQueue(device, qFamilyIdx, 0, &queue);
    VulkanBenchmarkTimer gpuTimer(physDev, device, qFamilyIdx);

    // ── Color image (GPU) + readback buffer (host-visible) ───────────────────
    VkImageCreateInfo imgCI{};
    imgCI.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    imgCI.imageType = VK_IMAGE_TYPE_2D;
    imgCI.format = COLOR_FMT;
    imgCI.extent = {(uint32_t)W, (uint32_t)H, 1};
    imgCI.mipLevels = 1; imgCI.arrayLayers = 1;
    imgCI.samples = VK_SAMPLE_COUNT_1_BIT;
    imgCI.tiling = VK_IMAGE_TILING_OPTIMAL;
    imgCI.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    imgCI.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

    VkImage colorImage;
    VK(vkCreateImage(device, &imgCI, nullptr, &colorImage));

    VkMemoryRequirements imgReqs;
    vkGetImageMemoryRequirements(device, colorImage, &imgReqs);

    VkPhysicalDeviceMemoryProperties memProps;
    vkGetPhysicalDeviceMemoryProperties(physDev, &memProps);

    auto findMem = [&](uint32_t typeBits, VkMemoryPropertyFlags flags) -> uint32_t {
        for (uint32_t i = 0; i < memProps.memoryTypeCount; ++i)
            if ((typeBits & (1u << i)) && (memProps.memoryTypes[i].propertyFlags & flags) == flags)
                return i;
        logError("No suitable memory type"); std::exit(1);
    };

    VkMemoryAllocateInfo imgAlloc{};
    imgAlloc.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    imgAlloc.allocationSize = imgReqs.size;
    imgAlloc.memoryTypeIndex = findMem(imgReqs.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    VkDeviceMemory imgMem;
    VK(vkAllocateMemory(device, &imgAlloc, nullptr, &imgMem));
    VK(vkBindImageMemory(device, colorImage, imgMem, 0));

    // ── Depth image ──────────────────────────────────────────────────────────
    static const VkFormat DEPTH_FMT = VK_FORMAT_D32_SFLOAT;
    VkImageCreateInfo depthImgCI{};
    depthImgCI.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    depthImgCI.imageType = VK_IMAGE_TYPE_2D;
    depthImgCI.format = DEPTH_FMT;
    depthImgCI.extent = {(uint32_t)W, (uint32_t)H, 1};
    depthImgCI.mipLevels = 1; depthImgCI.arrayLayers = 1;
    depthImgCI.samples = VK_SAMPLE_COUNT_1_BIT;
    depthImgCI.tiling = VK_IMAGE_TILING_OPTIMAL;
    depthImgCI.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
    depthImgCI.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    VkImage depthImage;
    VK(vkCreateImage(device, &depthImgCI, nullptr, &depthImage));
    VkMemoryRequirements depthReqs;
    vkGetImageMemoryRequirements(device, depthImage, &depthReqs);
    VkMemoryAllocateInfo depthAlloc{};
    depthAlloc.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    depthAlloc.allocationSize = depthReqs.size;
    depthAlloc.memoryTypeIndex = findMem(depthReqs.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    VkDeviceMemory depthMem;
    VK(vkAllocateMemory(device, &depthAlloc, nullptr, &depthMem));
    VK(vkBindImageMemory(device, depthImage, depthMem, 0));

    // Readback buffer
    VkDeviceSize readSz = (VkDeviceSize)W * H * 4;
    VkBufferCreateInfo bufCI{};
    bufCI.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bufCI.size = readSz;
    bufCI.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    VkBuffer readBuf;
    VK(vkCreateBuffer(device, &bufCI, nullptr, &readBuf));

    VkMemoryRequirements bufReqs;
    vkGetBufferMemoryRequirements(device, readBuf, &bufReqs);
    VkMemoryAllocateInfo bufAlloc{};
    bufAlloc.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    bufAlloc.allocationSize = bufReqs.size;
    // The CPU reads this buffer back every frame, so prefer HOST_CACHED memory:
    // uncached (write-combined) memory reads at a fraction of memory bandwidth
    // (~350 MB/s on the Banana Pi F3's PowerVR, IP1 pilot3), which would charge
    // the GPU for a choice of the host. Non-coherent cached memory is
    // invalidated before each read. The chosen type is printed with the log.
    uint32_t readType = UINT32_MAX;
    VkMemoryPropertyFlags readFlags = 0;
    for (VkMemoryPropertyFlags want : {
             VkMemoryPropertyFlags(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT |
                                   VK_MEMORY_PROPERTY_HOST_COHERENT_BIT),
             VkMemoryPropertyFlags(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT),
             VkMemoryPropertyFlags(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)}) {
        for (uint32_t i = 0; i < memProps.memoryTypeCount && readType == UINT32_MAX; ++i)
            if ((bufReqs.memoryTypeBits & (1u << i)) && (memProps.memoryTypes[i].propertyFlags & want) == want)
                readType = i;
        if (readType != UINT32_MAX) break;
    }
    if (readType == UINT32_MAX) { logError("No host-visible memory type for readback"); return 1; }
    readFlags = memProps.memoryTypes[readType].propertyFlags;
    const bool readCoherent = readFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    std::printf("Readback memory: type %u (%s%s)\n", readType,
                (readFlags & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) ? "cached" : "uncached",
                readCoherent ? ", coherent" : ", non-coherent");
    bufAlloc.memoryTypeIndex = readType;
    VkDeviceMemory readMem;
    VK(vkAllocateMemory(device, &bufAlloc, nullptr, &readMem));
    VK(vkBindBufferMemory(device, readBuf, readMem, 0));
    // Mapped once for the whole run, as an application would.
    void* readPtr = nullptr;
    VK(vkMapMemory(device, readMem, 0, VK_WHOLE_SIZE, 0, &readPtr));

    // ── Image view ───────────────────────────────────────────────────────────
    VkImageViewCreateInfo ivCI{};
    ivCI.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    ivCI.image = colorImage;
    ivCI.viewType = VK_IMAGE_VIEW_TYPE_2D;
    ivCI.format = COLOR_FMT;
    ivCI.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    VkImageView colorView;
    VK(vkCreateImageView(device, &ivCI, nullptr, &colorView));

    // ── Depth image view ─────────────────────────────────────────────────────
    VkImageViewCreateInfo divCI{};
    divCI.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    divCI.image = depthImage;
    divCI.viewType = VK_IMAGE_VIEW_TYPE_2D;
    divCI.format = DEPTH_FMT;
    divCI.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
    VkImageView depthView;
    VK(vkCreateImageView(device, &divCI, nullptr, &depthView));

    // ── Render pass ──────────────────────────────────────────────────────────
    VkAttachmentDescription attachments[2]{};
    // attachment 0 — color
    attachments[0].format = COLOR_FMT;
    attachments[0].samples = VK_SAMPLE_COUNT_1_BIT;
    attachments[0].loadOp  = VK_ATTACHMENT_LOAD_OP_CLEAR;
    attachments[0].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    attachments[0].stencilLoadOp  = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    attachments[0].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    attachments[0].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    attachments[0].finalLayout   = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    // attachment 1 — depth
    attachments[1].format = DEPTH_FMT;
    attachments[1].samples = VK_SAMPLE_COUNT_1_BIT;
    attachments[1].loadOp  = VK_ATTACHMENT_LOAD_OP_CLEAR;
    attachments[1].storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    attachments[1].stencilLoadOp  = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    attachments[1].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    attachments[1].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    attachments[1].finalLayout   = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;

    VkAttachmentReference colorRef{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    VkAttachmentReference depthRef{1, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
    VkSubpassDescription subpass{};
    subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    subpass.colorAttachmentCount = 1;
    subpass.pColorAttachments = &colorRef;
    subpass.pDepthStencilAttachment = &depthRef;

    VkSubpassDependency dep{};
    dep.srcSubpass = VK_SUBPASS_EXTERNAL;
    dep.dstSubpass = 0;
    dep.srcStageMask  = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                        VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT;
    dep.dstStageMask  = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                        VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT;
    dep.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                        VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;

    // Outgoing dependency: the colour writes must be finished (and the image
    // in TRANSFER_SRC_OPTIMAL) before the readback copy recorded after the
    // render pass. Without it the implicit external dependency has no
    // destination access, so on a tile-based GPU (PowerVR on the Banana Pi
    // F3) the copy raced the tile stores and read stale memory whenever the
    // draw was slow enough (terrain, intermittently); LavaPipe runs commands
    // in order and never showed it.
    VkSubpassDependency depOut{};
    depOut.srcSubpass    = 0;
    depOut.dstSubpass    = VK_SUBPASS_EXTERNAL;
    depOut.srcStageMask  = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    depOut.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    depOut.dstStageMask  = VK_PIPELINE_STAGE_TRANSFER_BIT;
    depOut.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    VkSubpassDependency deps[2] = {dep, depOut};

    VkRenderPassCreateInfo rpCI{};
    rpCI.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
    rpCI.attachmentCount = 2; rpCI.pAttachments = attachments;
    rpCI.subpassCount    = 1; rpCI.pSubpasses   = &subpass;
    rpCI.dependencyCount = 2; rpCI.pDependencies = deps;
    VkRenderPass renderPass;
    VK(vkCreateRenderPass(device, &rpCI, nullptr, &renderPass));

    // ── Framebuffer ──────────────────────────────────────────────────────────
    VkImageView fbViews[2] = {colorView, depthView};
    VkFramebufferCreateInfo fbCI{};
    fbCI.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
    fbCI.renderPass = renderPass;
    fbCI.attachmentCount = 2; fbCI.pAttachments = fbViews;
    fbCI.width = W; fbCI.height = H; fbCI.layers = 1;
    VkFramebuffer framebuffer;
    VK(vkCreateFramebuffer(device, &fbCI, nullptr, &framebuffer));

    // ── Shader modules ───────────────────────────────────────────────────────
    auto makeShader = [&](const char* path) -> VkShaderModule {
        auto code = readSpv(path);
        VkShaderModuleCreateInfo smCI{};
        smCI.sType    = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        smCI.codeSize = code.size() * 4;
        smCI.pCode    = code.data();
        VkShaderModule sm;
        VK(vkCreateShaderModule(device, &smCI, nullptr, &sm));
        return sm;
    };
    VkShaderModule vertMod = makeShader(vertSpv);
    VkShaderModule fragMod = makeShader(fragSpv);

    // ── Optional texture (--texture N): procedural_texture.h's bytes as an
    //    RGBA8 UNORM image at set 0, binding 0, linear filter, repeat, no
    //    mips — the semantics tex_inline implements on the RISC-V side ─────
    VkImage texImage = VK_NULL_HANDLE;
    VkDeviceMemory texMem = VK_NULL_HANDLE;
    VkImageView texView = VK_NULL_HANDLE;
    VkSampler texSampler = VK_NULL_HANDLE;
    VkDescriptorSetLayout texSetLayout = VK_NULL_HANDLE;
    VkDescriptorPool texPool = VK_NULL_HANDLE;
    VkDescriptorSet texSet = VK_NULL_HANDLE;
    if (options.texture) {
        const int n = options.texture;
        const auto bytes = procedural_texture_rgba8(n);
        VkImageCreateInfo tCI{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        tCI.imageType = VK_IMAGE_TYPE_2D;
        tCI.format = VK_FORMAT_R8G8B8A8_UNORM;
        tCI.extent = {(uint32_t)n, (uint32_t)n, 1};
        tCI.mipLevels = 1; tCI.arrayLayers = 1;
        tCI.samples = VK_SAMPLE_COUNT_1_BIT;
        tCI.tiling = VK_IMAGE_TILING_OPTIMAL;
        tCI.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        tCI.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        VK(vkCreateImage(device, &tCI, nullptr, &texImage));
        VkMemoryRequirements tReqs;
        vkGetImageMemoryRequirements(device, texImage, &tReqs);
        VkMemoryAllocateInfo tAlloc{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        tAlloc.allocationSize = tReqs.size;
        tAlloc.memoryTypeIndex = findMem(tReqs.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        VK(vkAllocateMemory(device, &tAlloc, nullptr, &texMem));
        VK(vkBindImageMemory(device, texImage, texMem, 0));

        // Staging upload with a one-off command buffer.
        VkBufferCreateInfo sCI{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        sCI.size = bytes.size();
        sCI.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
        VkBuffer stage;
        VK(vkCreateBuffer(device, &sCI, nullptr, &stage));
        VkMemoryRequirements sReqs;
        vkGetBufferMemoryRequirements(device, stage, &sReqs);
        VkMemoryAllocateInfo sAlloc{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        sAlloc.allocationSize = sReqs.size;
        sAlloc.memoryTypeIndex = findMem(sReqs.memoryTypeBits,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        VkDeviceMemory stageMem;
        VK(vkAllocateMemory(device, &sAlloc, nullptr, &stageMem));
        VK(vkBindBufferMemory(device, stage, stageMem, 0));
        void* sp;
        VK(vkMapMemory(device, stageMem, 0, bytes.size(), 0, &sp));
        std::memcpy(sp, bytes.data(), bytes.size());
        vkUnmapMemory(device, stageMem);

        VkCommandPoolCreateInfo upPoolCI{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        upPoolCI.queueFamilyIndex = qFamilyIdx;
        VkCommandPool upPool;
        VK(vkCreateCommandPool(device, &upPoolCI, nullptr, &upPool));
        VkCommandBufferAllocateInfo upAI{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        upAI.commandPool = upPool; upAI.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; upAI.commandBufferCount = 1;
        VkCommandBuffer up;
        VK(vkAllocateCommandBuffers(device, &upAI, &up));
        VkCommandBufferBeginInfo upBegin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        upBegin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        VK(vkBeginCommandBuffer(up, &upBegin));
        VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = texImage;
        b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        b.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        vkCmdPipelineBarrier(up, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             0, 0, nullptr, 0, nullptr, 1, &b);
        VkBufferImageCopy copy{};
        copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        copy.imageExtent = {(uint32_t)n, (uint32_t)n, 1};
        vkCmdCopyBufferToImage(up, stage, texImage, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);
        b.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        b.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(up, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                             0, 0, nullptr, 0, nullptr, 1, &b);
        VK(vkEndCommandBuffer(up));
        VkSubmitInfo upSubmit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        upSubmit.commandBufferCount = 1; upSubmit.pCommandBuffers = &up;
        VK(vkQueueSubmit(queue, 1, &upSubmit, VK_NULL_HANDLE));
        VK(vkQueueWaitIdle(queue));
        vkDestroyCommandPool(device, upPool, nullptr);
        vkDestroyBuffer(device, stage, nullptr);
        vkFreeMemory(device, stageMem, nullptr);

        VkImageViewCreateInfo tvCI{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        tvCI.image = texImage;
        tvCI.viewType = VK_IMAGE_VIEW_TYPE_2D;
        tvCI.format = VK_FORMAT_R8G8B8A8_UNORM;
        tvCI.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        VK(vkCreateImageView(device, &tvCI, nullptr, &texView));
        VkSamplerCreateInfo smpCI{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
        smpCI.magFilter = smpCI.minFilter = VK_FILTER_LINEAR;
        smpCI.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        smpCI.addressModeU = smpCI.addressModeV = smpCI.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT;
        smpCI.maxLod = 0.f;
        VK(vkCreateSampler(device, &smpCI, nullptr, &texSampler));

        VkDescriptorSetLayoutBinding dslb{};
        dslb.binding = 0;
        dslb.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        dslb.descriptorCount = 1;
        dslb.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
        VkDescriptorSetLayoutCreateInfo dslCI{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        dslCI.bindingCount = 1; dslCI.pBindings = &dslb;
        VK(vkCreateDescriptorSetLayout(device, &dslCI, nullptr, &texSetLayout));
        VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1};
        VkDescriptorPoolCreateInfo dpCI{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        dpCI.maxSets = 1; dpCI.poolSizeCount = 1; dpCI.pPoolSizes = &ps;
        VK(vkCreateDescriptorPool(device, &dpCI, nullptr, &texPool));
        VkDescriptorSetAllocateInfo dsAI{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        dsAI.descriptorPool = texPool; dsAI.descriptorSetCount = 1; dsAI.pSetLayouts = &texSetLayout;
        VK(vkAllocateDescriptorSets(device, &dsAI, &texSet));
        VkDescriptorImageInfo dii{texSampler, texView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        VkWriteDescriptorSet wds{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        wds.dstSet = texSet; wds.dstBinding = 0; wds.descriptorCount = 1;
        wds.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        wds.pImageInfo = &dii;
        vkUpdateDescriptorSets(device, 1, &wds, 0, nullptr);
        std::printf("[%s] texture %dx%d bound to set 0 binding 0\n", animName, n, n);
    }
    // ── Optional storage buffer (--ssbo N): procedural_buffer_vec4's floats in
    //    device-local memory (staging copy, as the texture), set 0 binding 0,
    //    fragment stage, read only. Shares the texture's set variables: the
    //    SPIR-V backend numbers samplers and SSBOs independently from 0, so a
    //    shader with both would collide at binding 0 — refused here. ──────
    VkBuffer ssboBuf = VK_NULL_HANDLE;
    VkDeviceMemory ssboMem = VK_NULL_HANDLE;
    if (options.ssbo) {
        if (options.texture) { logError("--texture and --ssbo both use set 0 binding 0"); return 1; }
        const int n = options.ssbo;
        const auto floats = procedural_buffer_vec4(n);
        const VkDeviceSize bytes = floats.size() * sizeof(float);
        auto makeBuf = [&](VkBufferUsageFlags usage, VkMemoryPropertyFlags props, VkBuffer& buf, VkDeviceMemory& mem) {
            VkBufferCreateInfo bCI{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
            bCI.size = bytes; bCI.usage = usage;
            VK(vkCreateBuffer(device, &bCI, nullptr, &buf));
            VkMemoryRequirements req;
            vkGetBufferMemoryRequirements(device, buf, &req);
            VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
            ai.allocationSize = req.size;
            ai.memoryTypeIndex = findMem(req.memoryTypeBits, props);
            VK(vkAllocateMemory(device, &ai, nullptr, &mem));
            VK(vkBindBufferMemory(device, buf, mem, 0));
        };
        makeBuf(VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, ssboBuf, ssboMem);
        VkBuffer stage; VkDeviceMemory stageMem;
        makeBuf(VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, stage, stageMem);
        void* sp;
        VK(vkMapMemory(device, stageMem, 0, bytes, 0, &sp));
        std::memcpy(sp, floats.data(), bytes);
        vkUnmapMemory(device, stageMem);

        VkCommandPoolCreateInfo upPoolCI{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        upPoolCI.queueFamilyIndex = qFamilyIdx;
        VkCommandPool upPool;
        VK(vkCreateCommandPool(device, &upPoolCI, nullptr, &upPool));
        VkCommandBufferAllocateInfo upAI{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        upAI.commandPool = upPool; upAI.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; upAI.commandBufferCount = 1;
        VkCommandBuffer up;
        VK(vkAllocateCommandBuffers(device, &upAI, &up));
        VkCommandBufferBeginInfo upBegin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        upBegin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        VK(vkBeginCommandBuffer(up, &upBegin));
        VkBufferCopy region{0, 0, bytes};
        vkCmdCopyBuffer(up, stage, ssboBuf, 1, &region);
        VkBufferMemoryBarrier bb{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
        bb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        bb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        bb.srcQueueFamilyIndex = bb.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        bb.buffer = ssboBuf; bb.offset = 0; bb.size = VK_WHOLE_SIZE;
        vkCmdPipelineBarrier(up, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                             0, 0, nullptr, 1, &bb, 0, nullptr);
        VK(vkEndCommandBuffer(up));
        VkSubmitInfo upSubmit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        upSubmit.commandBufferCount = 1; upSubmit.pCommandBuffers = &up;
        VK(vkQueueSubmit(queue, 1, &upSubmit, VK_NULL_HANDLE));
        VK(vkQueueWaitIdle(queue));
        vkDestroyCommandPool(device, upPool, nullptr);
        vkDestroyBuffer(device, stage, nullptr);
        vkFreeMemory(device, stageMem, nullptr);

        VkDescriptorSetLayoutBinding dslb{};
        dslb.binding = 0;
        dslb.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        dslb.descriptorCount = 1;
        dslb.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
        VkDescriptorSetLayoutCreateInfo dslCI{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        dslCI.bindingCount = 1; dslCI.pBindings = &dslb;
        VK(vkCreateDescriptorSetLayout(device, &dslCI, nullptr, &texSetLayout));
        VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1};
        VkDescriptorPoolCreateInfo dpCI{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        dpCI.maxSets = 1; dpCI.poolSizeCount = 1; dpCI.pPoolSizes = &ps;
        VK(vkCreateDescriptorPool(device, &dpCI, nullptr, &texPool));
        VkDescriptorSetAllocateInfo dsAI{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        dsAI.descriptorPool = texPool; dsAI.descriptorSetCount = 1; dsAI.pSetLayouts = &texSetLayout;
        VK(vkAllocateDescriptorSets(device, &dsAI, &texSet));
        VkDescriptorBufferInfo dbi{ssboBuf, 0, VK_WHOLE_SIZE};
        VkWriteDescriptorSet wds{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        wds.dstSet = texSet; wds.dstBinding = 0; wds.descriptorCount = 1;
        wds.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        wds.pBufferInfo = &dbi;
        vkUpdateDescriptorSets(device, 1, &wds, 0, nullptr);
        std::printf("[%s] ssbo %dx%d vec4 (%llu bytes) bound to set 0 binding 0\n", animName, n, n,
                    (unsigned long long)bytes);
    }

    auto destroyTexture = [&]() {
        if (ssboBuf) {
            vkDestroyDescriptorPool(device, texPool, nullptr);
            vkDestroyDescriptorSetLayout(device, texSetLayout, nullptr);
            vkDestroyBuffer(device, ssboBuf, nullptr);
            vkFreeMemory(device, ssboMem, nullptr);
        }
        if (!texImage) return;
        vkDestroyDescriptorPool(device, texPool, nullptr);
        vkDestroyDescriptorSetLayout(device, texSetLayout, nullptr);
        vkDestroySampler(device, texSampler, nullptr);
        vkDestroyImageView(device, texView, nullptr);
        vkDestroyImage(device, texImage, nullptr);
        vkFreeMemory(device, texMem, nullptr);
    };

    // ── Pipeline layout (push constant: float uTime) ─────────────────────────
    VkPushConstantRange pcRange{VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(float)};
    VkPipelineLayoutCreateInfo plCI{};
    plCI.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plCI.pushConstantRangeCount = 1;
    plCI.pPushConstantRanges = &pcRange;
    if (texSetLayout) { plCI.setLayoutCount = 1; plCI.pSetLayouts = &texSetLayout; }
    VkPipelineLayout pipelineLayout;
    VK(vkCreatePipelineLayout(device, &plCI, nullptr, &pipelineLayout));

    // ── Graphics pipeline ─────────────────────────────────────────────────────
    VkPipelineShaderStageCreateInfo stages[2]{};
    stages[0].sType  = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[0].stage  = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = vertMod;
    stages[0].pName  = "main";
    stages[1].sType  = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[1].stage  = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = fragMod;
    stages[1].pName  = "main";

    VkPipelineVertexInputStateCreateInfo viState{};
    viState.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;

    VkPipelineInputAssemblyStateCreateInfo iaState{};
    iaState.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    iaState.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

    VkViewport viewport{0, 0, (float)W, (float)H, 0.f, 1.f};
    VkRect2D scissor{{0,0},{(uint32_t)W,(uint32_t)H}};
    VkPipelineViewportStateCreateInfo vpState{};
    vpState.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
    vpState.viewportCount = 1; vpState.pViewports = &viewport;
    vpState.scissorCount  = 1; vpState.pScissors  = &scissor;

    VkPipelineRasterizationStateCreateInfo rsState{};
    rsState.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    rsState.polygonMode = VK_POLYGON_MODE_FILL;
    rsState.cullMode    = VK_CULL_MODE_NONE;
    rsState.frontFace   = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    rsState.lineWidth   = 1.f;

    VkPipelineMultisampleStateCreateInfo msState{};
    msState.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    msState.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

    VkPipelineDepthStencilStateCreateInfo dsState{};
    dsState.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
    dsState.depthTestEnable  = VK_TRUE;
    dsState.depthWriteEnable = VK_TRUE;
    dsState.depthCompareOp   = VK_COMPARE_OP_LESS;

    VkPipelineColorBlendAttachmentState cbAtt{};
    cbAtt.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                           VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
    VkPipelineColorBlendStateCreateInfo cbState{};
    cbState.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    cbState.attachmentCount = 1; cbState.pAttachments = &cbAtt;

    VkGraphicsPipelineCreateInfo gpCI{};
    gpCI.sType      = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    gpCI.stageCount = 2; gpCI.pStages = stages;
    gpCI.pVertexInputState   = &viState;
    gpCI.pInputAssemblyState = &iaState;
    gpCI.pViewportState      = &vpState;
    gpCI.pRasterizationState = &rsState;
    gpCI.pMultisampleState   = &msState;
    gpCI.pDepthStencilState  = &dsState;
    gpCI.pColorBlendState    = &cbState;
    gpCI.layout     = pipelineLayout;
    gpCI.renderPass = renderPass;

    VkPipeline pipeline;
    VK(vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &gpCI, nullptr, &pipeline));

    // ── Command pool + buffer ─────────────────────────────────────────────────
    VkCommandPoolCreateInfo cpCI{};
    cpCI.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpCI.queueFamilyIndex = qFamilyIdx;
    cpCI.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    VkCommandPool cmdPool;
    VK(vkCreateCommandPool(device, &cpCI, nullptr, &cmdPool));

    VkCommandBufferAllocateInfo cbAI{};
    cbAI.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbAI.commandPool = cmdPool;
    cbAI.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbAI.commandBufferCount = 1;
    VkCommandBuffer cmd;
    VK(vkAllocateCommandBuffers(device, &cbAI, &cmd));

    VkFenceCreateInfo fenceCI{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VkFence fence;
    VK(vkCreateFence(device, &fenceCI, nullptr, &fence));

    // ── ffmpeg pipe — opened lazily on the first frame so a killed process
    //    leaves no empty MP4 file on disk ────────────────────────────────────
    char mp4[256], ff_cmd[512];
    std::snprintf(mp4, sizeof(mp4), "result/%s.mp4", animName);
    std::snprintf(ff_cmd, sizeof(ff_cmd),
        "ffmpeg -y -f rawvideo -pixel_format rgb24 -video_size %dx%d "
        "-framerate %d -i pipe:0 "
        "-c:v libx264 -pix_fmt yuv420p -crf 18 %s 2>/dev/null",
        W, H, (int)FPS, mp4);
    FILE* ffpipe = nullptr;

    // ── Bench mode: all frames in one submit, no readback ────────────────────
    if (benchMode) {
        std::vector<VkCommandBuffer> cmds(NFRAMES);
        VkCommandBufferAllocateInfo cbAI2{};
        cbAI2.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cbAI2.commandPool = cmdPool;
        cbAI2.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cbAI2.commandBufferCount = NFRAMES;
        VK(vkAllocateCommandBuffers(device, &cbAI2, cmds.data()));

        for (int frame = 0; frame < NFRAMES; ++frame) {
            float uTime = frame / FPS;
            VkCommandBufferBeginInfo beginI{};
            beginI.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
            VK(vkBeginCommandBuffer(cmds[frame], &beginI));

            VkClearValue clearVals[2]{};
            clearVals[0].color = {{0.f, 0.f, 0.f, 1.f}};
            clearVals[1].depthStencil = {1.f, 0};
            VkRenderPassBeginInfo rpBegin{};
            rpBegin.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
            rpBegin.renderPass  = renderPass;
            rpBegin.framebuffer = framebuffer;
            rpBegin.renderArea  = {{0,0},{(uint32_t)W,(uint32_t)H}};
            rpBegin.clearValueCount = 2; rpBegin.pClearValues = clearVals;

            if (frame == 0) gpuTimer.begin(cmds[frame]);
            vkCmdBeginRenderPass(cmds[frame], &rpBegin, VK_SUBPASS_CONTENTS_INLINE);
            vkCmdBindPipeline(cmds[frame], VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
            if (texSet) vkCmdBindDescriptorSets(cmds[frame], VK_PIPELINE_BIND_POINT_GRAPHICS,
                                                pipelineLayout, 0, 1, &texSet, 0, nullptr);
            vkCmdPushConstants(cmds[frame], pipelineLayout,
                               VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                               0, sizeof(float), &uTime);
            vkCmdDraw(cmds[frame], VERT_COUNT, 1, 0, 0);
            vkCmdEndRenderPass(cmds[frame]);
            if (frame == NFRAMES - 1) gpuTimer.end(cmds[frame]);
            VK(vkEndCommandBuffer(cmds[frame]));
        }

        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = NFRAMES;
        si.pCommandBuffers    = cmds.data();

        auto t0 = std::chrono::high_resolution_clock::now();
        VK(vkQueueSubmit(queue, 1, &si, fence));
        VK(vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX));
        auto t1 = std::chrono::high_resolution_clock::now();

        gpuTimer.collect();
        gpuTimer.report(NFRAMES, "frame");
        double total_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        std::cout << "[" << animName << "] Vulkan host avg: " << total_ms / NFRAMES
                  << " ms/frame  (" << 1000.0 * NFRAMES / total_ms << " fps)\n";

        vkFreeCommandBuffers(device, cmdPool, NFRAMES, cmds.data());
        vkDestroyFence(device, fence, nullptr);
        vkDestroyCommandPool(device, cmdPool, nullptr);
        vkDestroyPipeline(device, pipeline, nullptr);
        vkDestroyPipelineLayout(device, pipelineLayout, nullptr); destroyTexture();
        vkDestroyShaderModule(device, vertMod, nullptr);
        vkDestroyShaderModule(device, fragMod, nullptr);
        vkDestroyFramebuffer(device, framebuffer, nullptr);
        vkDestroyRenderPass(device, renderPass, nullptr);
        vkDestroyImageView(device, depthView, nullptr);
        vkDestroyImage(device, depthImage, nullptr);
        vkFreeMemory(device, depthMem, nullptr);
        vkDestroyImageView(device, colorView, nullptr);
        vkDestroyImage(device, colorImage, nullptr);
        vkFreeMemory(device, imgMem, nullptr);
        vkDestroyBuffer(device, readBuf, nullptr);
        vkFreeMemory(device, readMem, nullptr);
        gpuTimer.close();
        vkDestroyDevice(device, nullptr);
        vkDestroyInstance(instance, nullptr);
        return 0;
    }

    // ── Animation render loop (per-frame submit + readback → ffmpeg) ──────────
    // Per-frame CPU phases (IP1 T1.9), consecutive and non-overlapping:
    // record (command buffer), submit (vkQueueSubmit), wait (fence, i.e. the
    // GPU work including the image copy when reading back), readback (map +
    // memcpy). "host" = record + submit + wait, as before. The GPU timestamps
    // ("device") are a separate clock and never added to these.
    const bool readback = options.video || options.readback;
    std::vector<uint8_t> pixels(W * H * 4);
    double total_ms = 0.0;

    for (int frame = 0; frame < NFRAMES; ++frame) {
        float uTime = frame / FPS;
        auto t0 = std::chrono::high_resolution_clock::now();

        // Record
        VkCommandBufferBeginInfo beginI{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        VK(vkBeginCommandBuffer(cmd, &beginI));

        VkClearValue clearVals[2]{};
        clearVals[0].color = {{0.f, 0.f, 0.f, 1.f}};
        clearVals[1].depthStencil = {1.f, 0};
        VkRenderPassBeginInfo rpBegin{};
        rpBegin.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
        rpBegin.renderPass  = renderPass;
        rpBegin.framebuffer = framebuffer;
        rpBegin.renderArea  = {{0,0},{(uint32_t)W,(uint32_t)H}};
        rpBegin.clearValueCount = 2; rpBegin.pClearValues = clearVals;

        gpuTimer.begin(cmd);
        vkCmdBeginRenderPass(cmd, &rpBegin, VK_SUBPASS_CONTENTS_INLINE);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
        if (texSet) vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                            pipelineLayout, 0, 1, &texSet, 0, nullptr);
        vkCmdPushConstants(cmd, pipelineLayout,
                           VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                           0, sizeof(float), &uTime);
        vkCmdDraw(cmd, VERT_COUNT, 1, 0, 0);
        vkCmdEndRenderPass(cmd);
        gpuTimer.end(cmd);

        // Copy image → readback buffer
        VkBufferImageCopy region{};
        region.bufferOffset      = 0;
        region.bufferRowLength   = 0;
        region.bufferImageHeight = 0;
        region.imageSubresource  = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        region.imageExtent       = {(uint32_t)W, (uint32_t)H, 1};
        if (readback) {
            vkCmdCopyImageToBuffer(cmd, colorImage, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                   readBuf, 1, &region);
            // Make the copy visible to host reads after the fence.
            VkBufferMemoryBarrier toHost{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
            toHost.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            toHost.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
            toHost.srcQueueFamilyIndex = toHost.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            toHost.buffer = readBuf; toHost.offset = 0; toHost.size = VK_WHOLE_SIZE;
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                                 0, 0, nullptr, 1, &toHost, 0, nullptr);
        }

        VK(vkEndCommandBuffer(cmd));
        auto t_rec = std::chrono::high_resolution_clock::now();

        // Submit
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1; si.pCommandBuffers = &cmd;
        VK(vkQueueSubmit(queue, 1, &si, fence));
        auto t_sub = std::chrono::high_resolution_clock::now();
        VK(vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX));
        VK(vkResetFences(device, 1, &fence));
        auto t1 = std::chrono::high_resolution_clock::now();
        if (readback) {
            if (!readCoherent) {
                VkMappedMemoryRange range{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE};
                range.memory = readMem; range.offset = 0; range.size = VK_WHOLE_SIZE;
                VK(vkInvalidateMappedMemoryRanges(device, 1, &range));
            }
            std::memcpy(pixels.data(), readPtr, pixels.size());
        }
        auto t_rb = std::chrono::high_resolution_clock::now();
        auto dms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
        const double host_ms = dms(t0, t1);
        total_ms += host_ms;
        const double device_ms = gpuTimer.collect();
        // One line per frame, printed outside the timed region.
        std::cout << "[" << animName << "] frame " << frame << " t=" << uTime
                  << "  host " << host_ms << " ms  device ";
        if (device_ms < 0) std::cout << "n/a";
        else               std::cout << device_ms << " ms";
        std::cout << "  phases record " << dms(t0, t_rec) << " submit " << dms(t_rec, t_sub)
                  << " wait " << dms(t_sub, t1) << " readback " << dms(t1, t_rb) << "\n";

        if (options.video) {
            // Pipe raw RGB frame to ffmpeg (open pipe on first frame)
            if (!ffpipe) {
                ffpipe = popen(ff_cmd, "w");
                if (!ffpipe) { logError("Cannot open ffmpeg pipe"); std::exit(1); }
            }
            writeFrameRGB(ffpipe, W, H, pixels.data());
        }
        VK(vkResetCommandBuffer(cmd, 0));
    }

    if (ffpipe) pclose(ffpipe);
    std::cout << "[" << animName << "] Vulkan host avg: " << total_ms / NFRAMES
              << " ms/frame  (" << 1000.0 * NFRAMES / total_ms << " fps)\n";
    if (options.video) std::cout << "[" << animName << "] MP4: " << mp4 << "\n";

    // ── Cleanup ───────────────────────────────────────────────────────────────
    vkDestroyFence(device, fence, nullptr);
    vkDestroyCommandPool(device, cmdPool, nullptr);
    vkDestroyPipeline(device, pipeline, nullptr);
    vkDestroyPipelineLayout(device, pipelineLayout, nullptr); destroyTexture();
    vkDestroyShaderModule(device, vertMod, nullptr);
    vkDestroyShaderModule(device, fragMod, nullptr);
    vkDestroyFramebuffer(device, framebuffer, nullptr);
    vkDestroyRenderPass(device, renderPass, nullptr);
    vkDestroyImageView(device, depthView, nullptr);
    vkDestroyImage(device, depthImage, nullptr);
    vkFreeMemory(device, depthMem, nullptr);
    vkDestroyImageView(device, colorView, nullptr);
    vkDestroyImage(device, colorImage, nullptr);
    vkFreeMemory(device, imgMem, nullptr);
    vkUnmapMemory(device, readMem);
    vkDestroyBuffer(device, readBuf, nullptr);
    vkFreeMemory(device, readMem, nullptr);
    gpuTimer.report(NFRAMES, "frame");
    gpuTimer.close();
    vkDestroyDevice(device, nullptr);
    vkDestroyInstance(instance, nullptr);

    return 0;
}
