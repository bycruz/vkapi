local ffi = require("ffi")
local jit = require("jit")

ffi.cdef[[
typedef unsigned long long uint64_t;
typedef unsigned int uint32_t;

typedef long long int64_t;
typedef int int32_t;

typedef uint64_t size_t;
typedef unsigned char uint8_t;

typedef void *VkInstance;
typedef void *VkDevice;
typedef void *VkPipelineCache;
typedef int32_t VkResult;
typedef int32_t VkStructureType;
typedef uint32_t VkFlags;
typedef void *VkPhysicalDevice;
typedef uint32_t VkBool32;
typedef VkFlags VkSampleCountFlags;
typedef uint64_t VkDeviceSize;
typedef uint32_t VkPhysicalDeviceType;
typedef void *VkBuffer;
typedef VkFlags VkBufferCreateFlags;
typedef VkFlags VkBufferUsageFlags;
typedef VkFlags VkPipelineStageFlags;
typedef uint32_t VkSharingMode;
typedef void VkAllocationCallbacks;
typedef VkFlags VkShaderModuleCreateFlags;
typedef uint64_t VkShaderModule;
typedef uint64_t VkPipelineLayout;
typedef uint64_t VkPipeline;
typedef uint64_t VkRenderPass;
typedef uint64_t VkFramebuffer;
typedef uint64_t VkCommandPool;
typedef void *VkCommandBuffer;
typedef void *VkQueue;
typedef uint64_t VkSemaphore;
typedef uint64_t VkFence;
typedef uint64_t VkImage;
typedef uint64_t VkDeviceMemory;
typedef uint64_t VkSampler;
typedef uint64_t VkImageView;
typedef uint64_t VkDescriptorSetLayout;
typedef uint64_t VkDescriptorPool;
typedef uint64_t VkDescriptorSet;
typedef VkFlags VkMemoryPropertyFlags;
typedef VkFlags VkMemoryHeapFlags;
typedef VkFlags VkDescriptorSetLayoutCreateFlags;
typedef VkFlags VkDescriptorPoolCreateFlags;
typedef int32_t VkDescriptorType;
typedef VkFlags VkShaderStageFlags;
typedef int32_t VkFormat;
typedef int32_t VkColorSpaceKHR;
typedef int32_t VkPresentModeKHR;
typedef int32_t VkSurfaceTransformFlagBitsKHR;
typedef int32_t VkCompositeAlphaFlagBitsKHR;
typedef VkFlags VkImageUsageFlags;
typedef VkFlags VkSwapchainCreateFlagsKHR;
typedef VkFlags VkSurfaceTransformFlagsKHR;
typedef VkFlags VkCompositeAlphaFlagsKHR;
typedef VkFlags VkPipelineLayoutCreateFlags;
typedef VkFlags VkPipelineCreateFlags;
typedef VkFlags VkRenderPassCreateFlags;
typedef VkFlags VkFramebufferCreateFlags;
typedef VkFlags VkCommandPoolCreateFlags;
typedef VkFlags VkCommandBufferUsageFlags;
typedef int32_t VkPipelineBindPoint;
typedef int32_t VkSubpassContents;
typedef int32_t VkCommandBufferLevel;
typedef VkFlags VkImageCreateFlags;
typedef int32_t VkImageType;
typedef int32_t VkImageTiling;
typedef int32_t VkImageLayout;
typedef VkFlags VkImageAspectFlags;
typedef VkFlags VkQueueFlags;
typedef int32_t VkImageViewType;
typedef int32_t VkComponentSwizzle;

typedef struct {
  uint32_t width;
  uint32_t height;
  uint32_t depth;
} VkExtent3D;

typedef struct {
  VkQueueFlags queueFlags;
  uint32_t queueCount;
  uint32_t timestampValidBits;
  VkExtent3D minImageTransferGranularity;
} VkQueueFamilyProperties;

typedef struct {
  int32_t x;
  int32_t y;
  int32_t z;
} VkOffset3D;

typedef struct {
  int32_t x;
  int32_t y;
} VkOffset2D;

typedef struct {
  uint32_t width;
  uint32_t height;
} VkExtent2D;

typedef struct {
  VkOffset2D offset;
  VkExtent2D extent;
} VkRect2D;

typedef uint64_t VkSwapchainKHR;
typedef uint64_t VkSurfaceKHR;

typedef struct {
  VkStructureType sType;
  const void *pNext;
  const char *pApplicationName;
  uint32_t applicationVersion;
  const char *pEngineName;
  uint32_t engineVersion;
  uint32_t apiVersion;
} VkApplicationInfo;

typedef struct {
  VkStructureType sType;
  const void *pNext;
  VkFlags flags;
  const VkApplicationInfo *pApplicationInfo;
  uint32_t enabledLayerCount;
  const char *const *ppEnabledLayerNames;
  uint32_t enabledExtensionCount;
  const char *const *ppEnabledExtensionNames;
} VkInstanceCreateInfo;

void *vkGetInstanceProcAddr(VkInstance instance, const char *pName);
void *vkGetDeviceProcAddr(VkDevice device, const char *pName);

VkResult vkCreateInstance(const VkInstanceCreateInfo *pCreateInfo,
                          const VkAllocationCallbacks *pAllocator,
                          VkInstance *pInstance);

VkResult vkEnumeratePhysicalDevices(VkInstance instance,
                                    uint32_t *pPhysicalDeviceCount,
                                    VkPhysicalDevice *pPhysicalDevices);

typedef struct {
  char extensionName[256];
  uint32_t specVersion;
} VkExtensionProperties;

VkResult vkEnumerateDeviceExtensionProperties(
    VkPhysicalDevice physicalDevice, const char *pLayerName,
    uint32_t *pPropertyCount, VkExtensionProperties *pProperties);

typedef struct {
  VkBool32 robustBufferAccess;
  VkBool32 fullDrawIndexUint32;
  VkBool32 imageCubeArray;
  VkBool32 independentBlend;
  VkBool32 geometryShader;
  VkBool32 tessellationShader;
  VkBool32 sampleRateShading;
  VkBool32 dualSrcBlend;
  VkBool32 logicOp;
  VkBool32 multiDrawIndirect;
  VkBool32 drawIndirectFirstInstance;
  VkBool32 depthClamp;
  VkBool32 depthBiasClamp;
  VkBool32 fillModeNonSolid;
  VkBool32 depthBounds;
  VkBool32 wideLines;
  VkBool32 largePoints;
  VkBool32 alphaToOne;
  VkBool32 multiViewport;
  VkBool32 samplerAnisotropy;
  VkBool32 textureCompressionETC2;
  VkBool32 textureCompressionASTC_LDR;
  VkBool32 textureCompressionBC;
  VkBool32 occlusionQueryPrecise;
  VkBool32 pipelineStatisticsQuery;
  VkBool32 vertexPipelineStoresAndAtomics;
  VkBool32 fragmentStoresAndAtomics;
  VkBool32 shaderTessellationAndGeometryPointSize;
  VkBool32 shaderImageGatherExtended;
  VkBool32 shaderStorageImageExtendedFormats;
  VkBool32 shaderStorageImageMultisample;
  VkBool32 shaderStorageImageReadWithoutFormat;
  VkBool32 shaderStorageImageWriteWithoutFormat;
  VkBool32 shaderUniformBufferArrayDynamicIndexing;
  VkBool32 shaderSampledImageArrayDynamicIndexing;
  VkBool32 shaderStorageBufferArrayDynamicIndexing;
  VkBool32 shaderStorageImageArrayDynamicIndexing;
  VkBool32 shaderClipDistance;
  VkBool32 shaderCullDistance;
  VkBool32 shaderFloat64;
  VkBool32 shaderInt64;
  VkBool32 shaderInt16;
  VkBool32 shaderResourceResidency;
  VkBool32 shaderResourceMinLod;
  VkBool32 sparseBinding;
  VkBool32 sparseResidencyBuffer;
  VkBool32 sparseResidencyImage2D;
  VkBool32 sparseResidencyImage3D;
  VkBool32 sparseResidency2Samples;
  VkBool32 sparseResidency4Samples;
  VkBool32 sparseResidency8Samples;
  VkBool32 sparseResidency16Samples;
  VkBool32 sparseResidencyAliased;
  VkBool32 variableMultisampleRate;
  VkBool32 inheritedQueries;
} VkPhysicalDeviceFeatures;

typedef struct {
  uint32_t maxImageDimension1D;
  uint32_t maxImageDimension2D;
  uint32_t maxImageDimension3D;
  uint32_t maxImageDimensionCube;
  uint32_t maxImageArrayLayers;
  uint32_t maxTexelBufferElements;
  uint32_t maxUniformBufferRange;
  uint32_t maxStorageBufferRange;
  uint32_t maxPushConstantsSize;
  uint32_t maxMemoryAllocationCount;
  uint32_t maxSamplerAllocationCount;
  VkDeviceSize bufferImageGranularity;
  VkDeviceSize sparseAddressSpaceSize;
  uint32_t maxBoundDescriptorSets;
  uint32_t maxPerStageDescriptorSamplers;
  uint32_t maxPerStageDescriptorUniformBuffers;
  uint32_t maxPerStageDescriptorStorageBuffers;
  uint32_t maxPerStageDescriptorSampledImages;
  uint32_t maxPerStageDescriptorStorageImages;
  uint32_t maxPerStageDescriptorInputAttachments;
  uint32_t maxPerStageResources;
  uint32_t maxDescriptorSetSamplers;
  uint32_t maxDescriptorSetUniformBuffers;
  uint32_t maxDescriptorSetUniformBuffersDynamic;
  uint32_t maxDescriptorSetStorageBuffers;
  uint32_t maxDescriptorSetStorageBuffersDynamic;
  uint32_t maxDescriptorSetSampledImages;
  uint32_t maxDescriptorSetStorageImages;
  uint32_t maxDescriptorSetInputAttachments;
  uint32_t maxVertexInputAttributes;
  uint32_t maxVertexInputBindings;
  uint32_t maxVertexInputAttributeOffset;
  uint32_t maxVertexInputBindingStride;
  uint32_t maxVertexOutputComponents;
  uint32_t maxTessellationGenerationLevel;
  uint32_t maxTessellationPatchSize;
  uint32_t maxTessellationControlPerVertexInputComponents;
  uint32_t maxTessellationControlPerVertexOutputComponents;
  uint32_t maxTessellationControlPerPatchOutputComponents;
  uint32_t maxTessellationControlTotalOutputComponents;
  uint32_t maxTessellationEvaluationInputComponents;
  uint32_t maxTessellationEvaluationOutputComponents;
  uint32_t maxGeometryShaderInvocations;
  uint32_t maxGeometryInputComponents;
  uint32_t maxGeometryOutputComponents;
  uint32_t maxGeometryOutputVertices;
  uint32_t maxGeometryTotalOutputComponents;
  uint32_t maxFragmentInputComponents;
  uint32_t maxFragmentOutputAttachments;
  uint32_t maxFragmentDualSrcAttachments;
  uint32_t maxFragmentCombinedOutputResources;
  uint32_t maxComputeSharedMemorySize;
  uint32_t maxComputeWorkGroupCount[3];
  uint32_t maxComputeWorkGroupInvocations;
  uint32_t maxComputeWorkGroupSize[3];
  uint32_t subPixelPrecisionBits;
  uint32_t subTexelPrecisionBits;
  uint32_t mipmapPrecisionBits;
  uint32_t maxDrawIndexedIndexValue;
  uint32_t maxDrawIndirectCount;
  float maxSamplerLodBias;
  float maxSamplerAnisotropy;
  uint32_t maxViewports;
  uint32_t maxViewportDimensions[2];
  float viewportBoundsRange[2];
  uint32_t viewportSubPixelBits;
  size_t minMemoryMapAlignment;
  VkDeviceSize minTexelBufferOffsetAlignment;
  VkDeviceSize minUniformBufferOffsetAlignment;
  VkDeviceSize minStorageBufferOffsetAlignment;
  int32_t minTexelOffset;
  uint32_t maxTexelOffset;
  int32_t minTexelGatherOffset;
  uint32_t maxTexelGatherOffset;
  float minInterpolationOffset;
  float maxInterpolationOffset;
  uint32_t subPixelInterpolationOffsetBits;
  uint32_t maxFramebufferWidth;
  uint32_t maxFramebufferHeight;
  uint32_t maxFramebufferLayers;
  VkSampleCountFlags framebufferColorSampleCounts;
  VkSampleCountFlags framebufferDepthSampleCounts;
  VkSampleCountFlags framebufferStencilSampleCounts;
  VkSampleCountFlags framebufferNoAttachmentsSampleCounts;
  uint32_t maxColorAttachments;
  VkSampleCountFlags sampledImageColorSampleCounts;
  VkSampleCountFlags sampledImageIntegerSampleCounts;
  VkSampleCountFlags sampledImageDepthSampleCounts;
  VkSampleCountFlags sampledImageStencilSampleCounts;
  VkSampleCountFlags storageImageSampleCounts;
  uint32_t maxSampleMaskWords;
  VkBool32 timestampComputeAndGraphics;
  float timestampPeriod;
  uint32_t maxClipDistances;
  uint32_t maxCullDistances;
  uint32_t maxCombinedClipAndCullDistances;
  uint32_t discreteQueuePriorities;
  float pointSizeRange[2];
  float lineWidthRange[2];
  float pointSizeGranularity;
  float lineWidthGranularity;
  VkBool32 strictLines;
  VkBool32 standardSampleLocations;
  VkDeviceSize optimalBufferCopyOffsetAlignment;
  VkDeviceSize optimalBufferCopyRowPitchAlignment;
  VkDeviceSize nonCoherentAtomSize;
} VkPhysicalDeviceLimits;

typedef struct {
  VkBool32 residencyStandard2DBlockShape;
  VkBool32 residencyStandard2DMultisampleBlockShape;
  VkBool32 residencyStandard3DBlockShape;
  VkBool32 residencyAlignedMipSize;
  VkBool32 residencyNonResidentStrict;
} VkPhysicalDeviceSparseProperties;

typedef struct {
  uint32_t apiVersion;
  uint32_t driverVersion;
  uint32_t vendorID;
  uint32_t deviceID;
  VkPhysicalDeviceType deviceType;
  char deviceName[256];
  uint8_t pipelineCacheUUID[16];
  VkPhysicalDeviceLimits limits;
  VkPhysicalDeviceSparseProperties sparseProperties;
} VkPhysicalDeviceProperties;

typedef struct {
  VkDeviceSize size;
  VkDeviceSize alignment;
  uint32_t memoryTypeBits;
} VkMemoryRequirements;

typedef struct {
  VkMemoryPropertyFlags propertyFlags;
  uint32_t heapIndex;
} VkMemoryType;

typedef struct {
  VkDeviceSize size;
  VkMemoryHeapFlags flags;
} VkMemoryHeap;

typedef struct {
  uint32_t memoryTypeCount;
  VkMemoryType memoryTypes[32];
  uint32_t memoryHeapCount;
  VkMemoryHeap memoryHeaps[16];
} VkPhysicalDeviceMemoryProperties;

typedef struct {
  VkStructureType sType;
  const void *pNext;
  VkDeviceSize allocationSize;
  uint32_t memoryTypeIndex;
} VkMemoryAllocateInfo;

typedef struct {
  VkStructureType sType;
  const void *pNext;
  VkFlags flags;
  uint32_t queueFamilyIndex;
  uint32_t queueCount;
  const float *pQueuePriorities;
} VkDeviceQueueCreateInfo;

typedef struct {
  VkStructureType sType;
  const void *pNext;
  VkFlags flags;
  uint32_t queueCreateInfoCount;
  const VkDeviceQueueCreateInfo *pQueueCreateInfos;
  uint32_t _enabledLayerCount;
  const char *const *_ppEnabledLayerNames;
  uint32_t enabledExtensionCount;
  const char *const *ppEnabledExtensionNames;
  const VkPhysicalDeviceFeatures *pEnabledFeatures;
} VkDeviceCreateInfo;

typedef struct {
  VkStructureType sType;
  const void *pNext;
  VkBufferCreateFlags flags;
  VkDeviceSize size;
  VkBufferUsageFlags usage;
  VkSharingMode sharingMode;
  uint32_t queueFamilyIndexCount;
  const uint32_t *pQueueFamilyIndices;
} VkBufferCreateInfo;

typedef struct {
  VkStructureType sType;
  const void *pNext;
  VkImageCreateFlags flags;
  VkImageType imageType;
  VkFormat format;
  VkExtent3D extent;
  uint32_t mipLevels;
  uint32_t arrayLayers;
  VkSampleCountFlags samples;
  VkImageTiling tiling;
  VkImageUsageFlags usage;
  VkSharingMode sharingMode;
  uint32_t queueFamilyIndexCount;
  const uint32_t *pQueueFamilyIndices;
  VkImageLayout initialLayout;
} VkImageCreateInfo;

typedef struct {
  VkImageAspectFlags aspectMask;
  uint32_t mipLevel;
  uint32_t baseArrayLayer;
  uint32_t layerCount;
} VkImageSubresourceLayers;

typedef struct {
  VkDeviceSize bufferOffset;
  uint32_t bufferRowLength;
  uint32_t bufferImageHeight;
  VkImageSubresourceLayers imageSubresource;
  VkOffset3D imageOffset;
  VkExtent3D imageExtent;
} VkBufferImageCopy;

typedef struct {
  VkStructureType sType;
  const void *pNext;
  VkShaderModuleCreateFlags flags;
  size_t codeSize;
  const uint32_t *pCode;
} VkShaderModuleCreateInfo;

typedef struct {
  VkShaderStageFlags stageFlags;
  uint32_t offset;
  uint32_t size;
} VkPushConstantRange;

typedef struct {
  VkStructureType sType;
  const void *pNext;
  VkPipelineLayoutCreateFlags flags;
  uint32_t setLayoutCount;
  const VkDescriptorSetLayout *pSetLayouts;
  uint32_t pushConstantRangeCount;
  const VkPushConstantRange *pPushConstantRanges;
} VkPipelineLayoutCreateInfo;

typedef struct {
  VkStructureType sType;
  const void *pNext;
  VkFlags flags;
  int32_t stage;
  VkShaderModule module;
  const char *pName;
  const void *pSpecializationInfo;
} VkPipelineShaderStageCreateInfo;

typedef struct {
  uint32_t binding;
  uint32_t stride;
  int32_t inputRate;
} VkVertexInputBindingDescription;

typedef struct {
  uint32_t location;
  uint32_t binding;
  VkFormat format;
  uint32_t offset;
} VkVertexInputAttributeDescription;

typedef struct {
  VkStructureType sType;
  const void *pNext;
  VkFlags flags;
  uint32_t vertexBindingDescriptionCount;
  const VkVertexInputBindingDescription *pVertexBindingDescriptions;
  uint32_t vertexAttributeDescriptionCount;
  const VkVertexInputAttributeDescription *pVertexAttributeDescriptions;
} VkPipelineVertexInputStateCreateInfo;

typedef struct {
  VkStructureType sType;
  const void *pNext;
  VkFlags flags;
  int32_t topology;
  VkBool32 primitiveRestartEnable;
} VkPipelineInputAssemblyStateCreateInfo;

typedef struct {
  float x;
  float y;
  float width;
  float height;
  float minDepth;
  float maxDepth;
} VkViewport;

typedef struct {
  VkStructureType sType;
  const void *pNext;
  VkFlags flags;
  uint32_t viewportCount;
  const VkViewport *pViewports;
  uint32_t scissorCount;
  const VkRect2D *pScissors;
} VkPipelineViewportStateCreateInfo;

typedef struct {
  VkStructureType sType;
  const void *pNext;
  VkFlags flags;
  VkBool32 depthClampEnable;
  VkBool32 rasterizerDiscardEnable;
  int32_t polygonMode;
  VkFlags cullMode;
  int32_t frontFace;
  VkBool32 depthBiasEnable;
  float depthBiasConstantFactor;
  float depthBiasClamp;
  float depthBiasSlopeFactor;
  float lineWidth;
} VkPipelineRasterizationStateCreateInfo;

typedef struct {
  VkStructureType sType;
  const void *pNext;
  VkFlags flags;
  VkSampleCountFlags rasterizationSamples;
  VkBool32 sampleShadingEnable;
  float minSampleShading;
  const uint32_t *pSampleMask;
  VkBool32 alphaToCoverageEnable;
  VkBool32 alphaToOneEnable;
} VkPipelineMultisampleStateCreateInfo;

typedef struct {
  int32_t failOp;
  int32_t passOp;
  int32_t depthFailOp;
  int32_t compareOp;
  uint32_t compareMask;
  uint32_t writeMask;
  uint32_t reference;
} VkStencilOpState;

typedef struct {
  VkStructureType sType;
  const void *pNext;
  VkFlags flags;
  VkBool32 depthTestEnable;
  VkBool32 depthWriteEnable;
  int32_t depthCompareOp;
  VkBool32 depthBoundsTestEnable;
  VkBool32 stencilTestEnable;
  VkStencilOpState front;
  VkStencilOpState back;
  float minDepthBounds;
  float maxDepthBounds;
} VkPipelineDepthStencilStateCreateInfo;

typedef struct {
  VkBool32 blendEnable;
  int32_t srcColorBlendFactor;
  int32_t dstColorBlendFactor;
  int32_t colorBlendOp;
  int32_t srcAlphaBlendFactor;
  int32_t dstAlphaBlendFactor;
  int32_t alphaBlendOp;
  VkFlags colorWriteMask;
} VkPipelineColorBlendAttachmentState;

typedef struct {
  VkStructureType sType;
  const void *pNext;
  VkFlags flags;
  VkBool32 logicOpEnable;
  int32_t logicOp;
  uint32_t attachmentCount;
  const VkPipelineColorBlendAttachmentState *pAttachments;
  float blendConstants[4];
} VkPipelineColorBlendStateCreateInfo;

typedef struct {
  VkStructureType sType;
  const void *pNext;
  VkFlags flags;
  uint32_t dynamicStateCount;
  const int32_t *pDynamicStates;
} VkPipelineDynamicStateCreateInfo;

typedef struct {
  VkFlags flags;
  VkFormat format;
  VkSampleCountFlags samples;
  int32_t loadOp;
  int32_t storeOp;
  int32_t stencilLoadOp;
  int32_t stencilStoreOp;
  VkImageLayout initialLayout;
  VkImageLayout finalLayout;
} VkAttachmentDescription;

typedef struct {
  uint32_t attachment;
  VkImageLayout layout;
} VkAttachmentReference;

typedef struct {
  VkFlags flags;
  int32_t pipelineBindPoint;
  uint32_t inputAttachmentCount;
  const VkAttachmentReference *pInputAttachments;
  uint32_t colorAttachmentCount;
  const VkAttachmentReference *pColorAttachments;
  const VkAttachmentReference *pResolveAttachments;
  const VkAttachmentReference *pDepthStencilAttachment;
  uint32_t preserveAttachmentCount;
  const uint32_t *pPreserveAttachments;
} VkSubpassDescription;

typedef struct {
  uint32_t srcSubpass;
  uint32_t dstSubpass;
  VkFlags srcStageMask;
  VkFlags dstStageMask;
  VkFlags srcAccessMask;
  VkFlags dstAccessMask;
  VkFlags dependencyFlags;
} VkSubpassDependency;

typedef struct {
  VkStructureType sType;
  const void *pNext;
  VkPipelineCreateFlags flags;
  uint32_t stageCount;
  const VkPipelineShaderStageCreateInfo *pStages;
  const VkPipelineVertexInputStateCreateInfo *pVertexInputState;
  const VkPipelineInputAssemblyStateCreateInfo *pInputAssemblyState;
  const void *pTessellationState;
  const VkPipelineViewportStateCreateInfo *pViewportState;
  const VkPipelineRasterizationStateCreateInfo *pRasterizationState;
  const VkPipelineMultisampleStateCreateInfo *pMultisampleState;
  const VkPipelineDepthStencilStateCreateInfo *pDepthStencilState;
  const VkPipelineColorBlendStateCreateInfo *pColorBlendState;
  const VkPipelineDynamicStateCreateInfo *pDynamicState;
  VkPipelineLayout layout;
  VkRenderPass renderPass;
  uint32_t subpass;
  VkPipeline basePipelineHandle;
  int32_t basePipelineIndex;
} VkGraphicsPipelineCreateInfo;

typedef struct {
  VkStructureType sType;
  const void *pNext;
  VkPipelineCreateFlags flags;
  VkPipelineShaderStageCreateInfo stage;
  VkPipelineLayout layout;
  VkPipeline basePipelineHandle;
  int32_t basePipelineIndex;
} VkComputePipelineCreateInfo;

typedef struct {
  VkStructureType sType;
  const void *pNext;
  VkRenderPassCreateFlags flags;
  uint32_t attachmentCount;
  const VkAttachmentDescription *pAttachments;
  uint32_t subpassCount;
  const VkSubpassDescription *pSubpasses;
  uint32_t dependencyCount;
  const VkSubpassDependency *pDependencies;
} VkRenderPassCreateInfo;

typedef struct {
  VkComponentSwizzle r;
  VkComponentSwizzle g;
  VkComponentSwizzle b;
  VkComponentSwizzle a;
} VkComponentMapping;

typedef struct {
  VkImageAspectFlags aspectMask;
  uint32_t baseMipLevel;
  uint32_t levelCount;
  uint32_t baseArrayLayer;
  uint32_t layerCount;
} VkImageSubresourceRange;

typedef union {
  float float32[4];
  int32_t int32[4];
  uint32_t uint32[4];
} VkClearColorValue;

typedef struct {
  float depth;
  uint32_t stencil;
} VkClearDepthStencilValue;

typedef union {
  VkClearColorValue color;
  VkClearDepthStencilValue depthStencil;
} VkClearValue;

typedef struct {
  VkStructureType sType;
  const void *pNext;
  VkFlags flags;
  VkImage image;
  VkImageViewType viewType;
  VkFormat format;
  VkComponentMapping components;
  VkImageSubresourceRange subresourceRange;
} VkImageViewCreateInfo;

typedef struct {
  VkStructureType sType;
  const void *pNext;
  VkFramebufferCreateFlags flags;
  VkRenderPass renderPass;
  uint32_t attachmentCount;
  const void *pAttachments;
  uint32_t width;
  uint32_t height;
  uint32_t layers;
} VkFramebufferCreateInfo;

typedef struct {
  VkStructureType sType;
  const void *pNext;
  VkCommandPoolCreateFlags flags;
  uint32_t queueFamilyIndex;
} VkCommandPoolCreateInfo;

typedef struct {
  VkStructureType sType;
  const void *pNext;
  VkCommandPool commandPool;
  VkCommandBufferLevel level;
  uint32_t commandBufferCount;
} VkCommandBufferAllocateInfo;

typedef struct {
  VkStructureType sType;
  const void *pNext;
  VkCommandBufferUsageFlags flags;
  const void *pInheritanceInfo;
} VkCommandBufferBeginInfo;

typedef struct {
  VkStructureType sType;
  const void *pNext;
  VkFlags flags;
} VkSemaphoreCreateInfo;

typedef struct {
  VkStructureType sType;
  const void *pNext;
  VkFlags flags;
} VkFenceCreateInfo;

typedef struct {
  uint32_t binding;
  VkDescriptorType descriptorType;
  uint32_t descriptorCount;
  VkShaderStageFlags stageFlags;
  const void *pImmutableSamplers;
} VkDescriptorSetLayoutBinding;

typedef struct {
  VkStructureType sType;
  const void *pNext;
  VkDescriptorSetLayoutCreateFlags flags;
  uint32_t bindingCount;
  const VkDescriptorSetLayoutBinding *pBindings;
} VkDescriptorSetLayoutCreateInfo;

typedef struct {
  VkDescriptorType type;
  uint32_t descriptorCount;
} VkDescriptorPoolSize;

typedef struct {
  VkStructureType sType;
  const void *pNext;
  VkDescriptorPoolCreateFlags flags;
  uint32_t maxSets;
  uint32_t poolSizeCount;
  const VkDescriptorPoolSize *pPoolSizes;
} VkDescriptorPoolCreateInfo;

typedef struct {
  VkStructureType sType;
  const void *pNext;
  VkDescriptorPool descriptorPool;
  uint32_t descriptorSetCount;
  const VkDescriptorSetLayout *pSetLayouts;
} VkDescriptorSetAllocateInfo;

typedef struct {
  VkBuffer buffer;
  VkDeviceSize offset;
  VkDeviceSize range;
} VkDescriptorBufferInfo;

typedef struct {
  VkSampler sampler;
  VkImageView imageView;
  VkImageLayout imageLayout;
} VkDescriptorImageInfo;

typedef struct {
  VkStructureType sType;
  const void *pNext;
  VkDescriptorSet dstSet;
  uint32_t dstBinding;
  uint32_t dstArrayElement;
  uint32_t descriptorCount;
  VkDescriptorType descriptorType;
  const VkDescriptorImageInfo *pImageInfo;
  const VkDescriptorBufferInfo *pBufferInfo;
  const void *pTexelBufferView;
} VkWriteDescriptorSet;

typedef struct {
  uint32_t minImageCount;
  uint32_t maxImageCount;
  VkExtent2D currentExtent;
  VkExtent2D minImageExtent;
  VkExtent2D maxImageExtent;
  uint32_t maxImageArrayLayers;
  VkSurfaceTransformFlagsKHR supportedTransforms;
  VkSurfaceTransformFlagBitsKHR currentTransform;
  VkCompositeAlphaFlagsKHR supportedCompositeAlpha;
  VkImageUsageFlags supportedUsageFlags;
} VkSurfaceCapabilitiesKHR;

typedef struct {
  VkFormat format;
  VkColorSpaceKHR colorSpace;
} VkSurfaceFormatKHR;

typedef struct {
  VkStructureType sType;
  const void *pNext;
  VkSwapchainCreateFlagsKHR flags;
  VkSurfaceKHR surface;
  uint32_t minImageCount;
  VkFormat imageFormat;
  VkColorSpaceKHR imageColorSpace;
  VkExtent2D imageExtent;
  uint32_t imageArrayLayers;
  VkImageUsageFlags imageUsage;
  VkSharingMode imageSharingMode;
  uint32_t queueFamilyIndexCount;
  const uint32_t *pQueueFamilyIndices;
  VkSurfaceTransformFlagBitsKHR preTransform;
  VkCompositeAlphaFlagBitsKHR compositeAlpha;
  VkPresentModeKHR presentMode;
  VkBool32 clipped;
  VkSwapchainKHR oldSwapchain;
} VkSwapchainCreateInfoKHR;

typedef struct {
  VkStructureType sType;
  const void *pNext;
  VkRenderPass renderPass;
  VkFramebuffer framebuffer;
  VkRect2D renderArea;
  uint32_t clearValueCount;
  const VkClearValue *pClearValues;
} VkRenderPassBeginInfo;

typedef struct {
  VkStructureType sType;
  const void *pNext;
  uint32_t waitSemaphoreCount;
  const VkSemaphore *pWaitSemaphores;
  const VkPipelineStageFlags *pWaitDstStageMask;
  uint32_t commandBufferCount;
  const VkCommandBuffer *pCommandBuffers;
  uint32_t signalSemaphoreCount;
  const VkSemaphore *pSignalSemaphores;
} VkSubmitInfo;

typedef struct {
  VkStructureType sType;
  const void *pNext;
  uint32_t waitSemaphoreCount;
  const VkSemaphore *pWaitSemaphores;
  uint32_t swapchainCount;
  const VkSwapchainKHR *pSwapchains;
  const uint32_t *pImageIndices;
  VkResult *pResults;
} VkPresentInfoKHR;

/* VK_KHR_present_id: a present can be numbered, and VK_KHR_present_wait waits
   for one of those numbers to have reached the display. Chained onto
   VkPresentInfoKHR, one id per swapchain. */
typedef struct {
  VkStructureType sType;
  const void *pNext;
  uint32_t swapchainCount;
  const uint64_t *pPresentIds;
} VkPresentIdKHR;

typedef struct {
  VkStructureType sType;
  void *pNext;
  VkBool32 presentId;
} VkPhysicalDevicePresentIdFeaturesKHR;

typedef struct {
  VkStructureType sType;
  void *pNext;
  VkBool32 presentWait;
} VkPhysicalDevicePresentWaitFeaturesKHR;

/* The 1.1 way of asking about features: the ones named by chaining their own
   structures onto this, which is what an extension added after 1.0 needs. */
typedef struct {
  VkStructureType sType;
  void *pNext;
  VkPhysicalDeviceFeatures features;
} VkPhysicalDeviceFeatures2;

typedef struct {
  VkStructureType sType;
  const void *pNext;
  VkFlags srcAccessMask;
  VkFlags dstAccessMask;
  VkImageLayout oldLayout;
  VkImageLayout newLayout;
  uint32_t srcQueueFamilyIndex;
  uint32_t dstQueueFamilyIndex;
  VkImage image;
  VkImageSubresourceRange subresourceRange;
} VkImageMemoryBarrier;

typedef struct {
  VkStructureType sType;
  const void *pNext;
  VkFlags srcAccessMask;
  VkFlags dstAccessMask;
} VkMemoryBarrier;

typedef int32_t VkFilter;
typedef int32_t VkSamplerMipmapMode;
typedef int32_t VkSamplerAddressMode;
typedef int32_t VkBorderColor;
typedef VkFlags VkSamplerCreateFlags;

typedef struct {
  VkStructureType sType;
  const void *pNext;
  VkSamplerCreateFlags flags;
  VkFilter magFilter;
  VkFilter minFilter;
  VkSamplerMipmapMode mipmapMode;
  VkSamplerAddressMode addressModeU;
  VkSamplerAddressMode addressModeV;
  VkSamplerAddressMode addressModeW;
  float mipLodBias;
  VkBool32 anisotropyEnable;
  float maxAnisotropy;
  VkBool32 compareEnable;
  int32_t compareOp;
  float minLod;
  float maxLod;
  VkBorderColor borderColor;
  VkBool32 unnormalizedCoordinates;
} VkSamplerCreateInfo;

VkResult vkGetPhysicalDeviceProperties(VkPhysicalDevice physicalDevice,
                                       VkPhysicalDeviceProperties *pProperties);

void vkGetPhysicalDeviceMemoryProperties(
    VkPhysicalDevice physicalDevice,
    VkPhysicalDeviceMemoryProperties *pMemoryProperties);

void vkGetPhysicalDeviceFeatures(VkPhysicalDevice physicalDevice,
                                 VkPhysicalDeviceFeatures *pFeatures);

void vkGetPhysicalDeviceQueueFamilyProperties(
    VkPhysicalDevice physicalDevice, uint32_t *pQueueFamilyPropertyCount,
    VkQueueFamilyProperties *pQueueFamilyProperties);

VkResult vkGetPhysicalDeviceSurfaceCapabilitiesKHR(
    VkPhysicalDevice physicalDevice, VkSurfaceKHR surface,
    VkSurfaceCapabilitiesKHR *pSurfaceCapabilities);

VkResult vkGetPhysicalDeviceSurfaceFormatsKHR(
    VkPhysicalDevice physicalDevice, VkSurfaceKHR surface,
    uint32_t *pSurfaceFormatCount, VkSurfaceFormatKHR *pSurfaceFormats);

VkResult vkGetPhysicalDeviceSurfacePresentModesKHR(
    VkPhysicalDevice physicalDevice, VkSurfaceKHR surface,
    uint32_t *pPresentModeCount, VkPresentModeKHR *pPresentModes);

VkResult vkCreatePipelineLayout(VkDevice device,
                                const VkPipelineLayoutCreateInfo *pCreateInfo,
                                const VkAllocationCallbacks *pAllocator,
                                VkPipelineLayout *pPipelineLayout);

VkResult vkCreateGraphicsPipelines(
    VkDevice device, VkPipelineCache pipelineCache, uint32_t createInfoCount,
    const VkGraphicsPipelineCreateInfo *pCreateInfos,
    const VkAllocationCallbacks *pAllocator, VkPipeline *pPipelines);

VkResult vkCreateRenderPass(VkDevice device,
                            const VkRenderPassCreateInfo *pCreateInfo,
                            const VkAllocationCallbacks *pAllocator,
                            VkRenderPass *pRenderPass);

VkResult vkCreateImageView(VkDevice device,
                           const VkImageViewCreateInfo *pCreateInfo,
                           const VkAllocationCallbacks *pAllocator,
                           VkImageView *pView);

VkResult vkCreateFramebuffer(VkDevice device,
                             const VkFramebufferCreateInfo *pCreateInfo,
                             const VkAllocationCallbacks *pAllocator,
                             VkFramebuffer *pFramebuffer);

void vkGetBufferMemoryRequirements(VkDevice device, VkBuffer buffer,
                                   VkMemoryRequirements *pMemoryRequirements);

void vkGetImageMemoryRequirements(VkDevice device, VkImage image,
                                  VkMemoryRequirements *pMemoryRequirements);

VkResult vkCreateImage(VkDevice device, const VkImageCreateInfo *pCreateInfo,
                       const VkAllocationCallbacks *pAllocator,
                       VkImage *pImage);

VkResult vkBindImageMemory(VkDevice device, VkImage image,
                           VkDeviceMemory memory, VkDeviceSize memoryOffset);

void vkCmdCopyBufferToImage(VkCommandBuffer commandBuffer, VkBuffer srcBuffer,
                            VkImage dstImage, VkImageLayout dstImageLayout,
                            uint32_t regionCount,
                            const VkBufferImageCopy *pRegions);

void vkCmdCopyImageToBuffer(VkCommandBuffer commandBuffer, VkImage srcImage,
                            VkImageLayout srcImageLayout, VkBuffer dstBuffer,
                            uint32_t regionCount,
                            const VkBufferImageCopy *pRegions);

typedef struct {
  VkDeviceSize srcOffset;
  VkDeviceSize dstOffset;
  VkDeviceSize size;
} VkBufferCopy;

void vkCmdCopyBuffer(VkCommandBuffer commandBuffer, VkBuffer srcBuffer,
                     VkBuffer dstBuffer, uint32_t regionCount,
                     const VkBufferCopy *pRegions);

VkResult vkAllocateMemory(VkDevice device,
                          const VkMemoryAllocateInfo *pAllocateInfo,
                          const VkAllocationCallbacks *pAllocator,
                          VkDeviceMemory *pMemory);

VkResult vkBindBufferMemory(VkDevice device, VkBuffer buffer,
                            VkDeviceMemory memory, VkDeviceSize memoryOffset);

VkResult vkMapMemory(VkDevice device, VkDeviceMemory memory,
                     VkDeviceSize offset, VkDeviceSize size, VkFlags flags,
                     void **ppData);

void vkUnmapMemory(VkDevice device, VkDeviceMemory memory);

VkResult vkCreateCommandPool(VkDevice device,
                             const VkCommandPoolCreateInfo *pCreateInfo,
                             const VkAllocationCallbacks *pAllocator,
                             VkCommandPool *pCommandPool);

VkResult vkCreateDescriptorSetLayout(
    VkDevice device, const VkDescriptorSetLayoutCreateInfo *pCreateInfo,
    const VkAllocationCallbacks *pAllocator, VkDescriptorSetLayout *pSetLayout);

VkResult vkCreateDescriptorPool(VkDevice device,
                                const VkDescriptorPoolCreateInfo *pCreateInfo,
                                const VkAllocationCallbacks *pAllocator,
                                VkDescriptorPool *pDescriptorPool);

VkResult
vkAllocateDescriptorSets(VkDevice device,
                         const VkDescriptorSetAllocateInfo *pAllocateInfo,
                         VkDescriptorSet *pDescriptorSets);

void vkUpdateDescriptorSets(VkDevice device, uint32_t descriptorWriteCount,
                            const VkWriteDescriptorSet *pDescriptorWrites,
                            uint32_t descriptorCopyCount,
                            const void *pDescriptorCopies);

VkResult
vkAllocateCommandBuffers(VkDevice device,
                         const VkCommandBufferAllocateInfo *pAllocateInfo,
                         VkCommandBuffer *pCommandBuffers);

VkResult vkBeginCommandBuffer(VkCommandBuffer commandBuffer,
                              const VkCommandBufferBeginInfo *pBeginInfo);

VkResult vkEndCommandBuffer(VkCommandBuffer commandBuffer);

void vkCmdBeginRenderPass(VkCommandBuffer commandBuffer,
                          const VkRenderPassBeginInfo *pRenderPassBegin,
                          VkSubpassContents contents);

void vkCmdEndRenderPass(VkCommandBuffer commandBuffer);

void vkCmdBindPipeline(VkCommandBuffer commandBuffer,
                       VkPipelineBindPoint pipelineBindPoint,
                       VkPipeline pipeline);

void vkCmdDraw(VkCommandBuffer commandBuffer, uint32_t vertexCount,
               uint32_t instanceCount, uint32_t firstVertex,
               uint32_t firstInstance);

VkResult vkQueueSubmit(VkQueue queue, uint32_t submitCount,
                       const VkSubmitInfo *pSubmits, uint64_t fence);

VkResult vkQueueWaitIdle(VkQueue queue);

void vkGetDeviceQueue(VkDevice device, uint32_t queueFamilyIndex,
                      uint32_t queueIndex, VkQueue *pQueue);

VkResult vkCreateSemaphore(VkDevice device,
                           const VkSemaphoreCreateInfo *pCreateInfo,
                           const VkAllocationCallbacks *pAllocator,
                           VkSemaphore *pSemaphore);

VkResult vkCreateFence(VkDevice device, const VkFenceCreateInfo *pCreateInfo,
                       const VkAllocationCallbacks *pAllocator,
                       VkFence *pFence);

VkResult vkCreateSwapchainKHR(VkDevice device,
                              const VkSwapchainCreateInfoKHR *pCreateInfo,
                              const VkAllocationCallbacks *pAllocator,
                              VkSwapchainKHR *pSwapchain);

VkResult vkGetSwapchainImagesKHR(VkDevice device, VkSwapchainKHR swapchain,
                                 uint32_t *pSwapchainImageCount,
                                 VkImage *pSwapchainImages);

VkResult vkAcquireNextImageKHR(VkDevice device, VkSwapchainKHR swapchain,
                               uint64_t timeout, VkSemaphore semaphore,
                               VkFence fence, uint32_t *pImageIndex);

VkResult vkQueuePresentKHR(VkQueue queue, const VkPresentInfoKHR *pPresentInfo);

VkResult vkGetPhysicalDeviceFeatures2(VkPhysicalDevice physicalDevice,
                                       VkPhysicalDeviceFeatures2 *pFeatures);

void vkCmdUpdateBuffer(VkCommandBuffer commandBuffer, VkBuffer dstBuffer,
                       VkDeviceSize dstOffset, VkDeviceSize dataSize,
                       const void *pData);

VkResult vkWaitForFences(VkDevice device, uint32_t fenceCount,
                         const VkFence *pFences, VkBool32 waitAll,
                         uint64_t timeout);

VkResult vkResetFences(VkDevice device, uint32_t fenceCount,
                       const VkFence *pFences);

void vkCmdSetViewport(VkCommandBuffer commandBuffer, uint32_t firstViewport,
                      uint32_t viewportCount, const VkViewport *pViewports);

void vkCmdSetScissor(VkCommandBuffer commandBuffer, uint32_t firstScissor,
                     uint32_t scissorCount, const VkRect2D *pScissors);

void vkCmdBindVertexBuffers(VkCommandBuffer commandBuffer,
                            uint32_t firstBinding, uint32_t bindingCount,
                            const VkBuffer *pBuffers,
                            const VkDeviceSize *pOffsets);

typedef int32_t VkIndexType;

void vkCmdBindIndexBuffer(VkCommandBuffer commandBuffer, VkBuffer buffer,
                          VkDeviceSize offset, VkIndexType indexType);

void vkCmdDrawIndexed(VkCommandBuffer commandBuffer, uint32_t indexCount,
                      uint32_t instanceCount, uint32_t firstIndex,
                      int32_t vertexOffset, uint32_t firstInstance);

/* Parameters for one indexed draw read from a buffer instead of written into
   the command stream. stride in vkCmdDrawIndexedIndirect is the distance
   between consecutive commands, so an array of these carries a whole frame's
   draws in one call. firstInstance needs the drawIndirectFirstInstance
   feature, which is universally available on desktop. */
typedef struct {
  uint32_t indexCount;
  uint32_t instanceCount;
  uint32_t firstIndex;
  int32_t vertexOffset;
  uint32_t firstInstance;
} VkDrawIndexedIndirectCommand;

void vkCmdDrawIndexedIndirect(VkCommandBuffer commandBuffer, VkBuffer buffer,
                              VkDeviceSize offset, uint32_t drawCount,
                              uint32_t stride);

typedef uint32_t VkXlibSurfaceCreateFlagsKHR;
typedef uint32_t VkWin32SurfaceCreateFlagsKHR;

typedef struct VkXlibSurfaceCreateInfoKHR {
  VkStructureType sType;
  const void *pNext;
  VkXlibSurfaceCreateFlagsKHR flags;
  void *dpy;
  uint64_t window;
} VkXlibSurfaceCreateInfoKHR;

typedef struct VkWin32SurfaceCreateInfoKHR {
  VkStructureType sType;
  const void *pNext;
  VkWin32SurfaceCreateFlagsKHR flags;
  void *hinstance;
  void *hwnd;
} VkWin32SurfaceCreateInfoKHR;

typedef uint32_t VkAndroidSurfaceCreateFlagsKHR;

typedef struct VkAndroidSurfaceCreateInfoKHR {
  VkStructureType sType;
  const void *pNext;
  VkAndroidSurfaceCreateFlagsKHR flags;
  void *window;
} VkAndroidSurfaceCreateInfoKHR;

typedef uint32_t VkMetalSurfaceCreateFlagsEXT;

typedef struct VkMetalSurfaceCreateInfoEXT {
  VkStructureType sType;
  const void *pNext;
  VkMetalSurfaceCreateFlagsEXT flags;
  const void *pLayer;
} VkMetalSurfaceCreateInfoEXT;

VkResult vkCreateXlibSurfaceKHR(VkInstance instance,
                                const VkXlibSurfaceCreateInfoKHR *pCreateInfo,
                                const VkAllocationCallbacks *pAllocator,
                                VkSurfaceKHR *pSurface);

VkResult vkCreateWin32SurfaceKHR(VkInstance instance,
                                 const VkWin32SurfaceCreateInfoKHR *pCreateInfo,
                                 const VkAllocationCallbacks *pAllocator,
                                 VkSurfaceKHR *pSurface);

VkResult vkCreateAndroidSurfaceKHR(VkInstance instance,
                                   const VkAndroidSurfaceCreateInfoKHR *pCreateInfo,
                                   const VkAllocationCallbacks *pAllocator,
                                   VkSurfaceKHR *pSurface);

VkResult vkCreateMetalSurfaceEXT(VkInstance instance,
                                 const VkMetalSurfaceCreateInfoEXT *pCreateInfo,
                                 const VkAllocationCallbacks *pAllocator,
                                 VkSurfaceKHR *pSurface);

void vkDestroySurfaceKHR(VkInstance instance, VkSurfaceKHR surface,
                         const VkAllocationCallbacks *pAllocator);

VkResult vkCreateSampler(VkDevice device,
                         const VkSamplerCreateInfo *pCreateInfo,
                         const VkAllocationCallbacks *pAllocator,
                         VkSampler *pSampler);

void vkDestroySampler(VkDevice device, VkSampler sampler,
                      const VkAllocationCallbacks *pAllocator);

VkResult vkCreateComputePipelines(
    VkDevice device, VkPipelineCache pipelineCache, uint32_t createInfoCount,
    const VkComputePipelineCreateInfo *pCreateInfos,
    const VkAllocationCallbacks *pAllocator, VkPipeline *pPipelines);

void vkCmdDispatch(VkCommandBuffer commandBuffer, uint32_t groupCountX,
                   uint32_t groupCountY, uint32_t groupCountZ);

void vkCmdPushConstants(VkCommandBuffer commandBuffer, VkPipelineLayout layout,
                        VkShaderStageFlags stageFlags, uint32_t offset,
                        uint32_t size, const void *pValues);

void vkCmdPipelineBarrier(VkCommandBuffer commandBuffer, VkFlags srcStageMask,
                          VkFlags dstStageMask, VkFlags dependencyFlags,
                          uint32_t memoryBarrierCount,
                          const void *pMemoryBarriers,
                          uint32_t bufferMemoryBarrierCount,
                          const void *pBufferMemoryBarriers,
                          uint32_t imageMemoryBarrierCount,
                          const VkImageMemoryBarrier *pImageMemoryBarriers);

]]

local vkEnums = require("vkapi.ffi.enums")

local vk = {} --[[@as VkApi]]
for k, v in pairs(vkEnums) do
	vk[k] = v
end

-- Type constructors (typed as fields above)
do
	---@param ffiName string
	---@param structureTypeName string
	local function defStruct(ffiName, structureTypeName)
		local cons = ffi.typeof("Vk" .. ffiName)
			or error("Failed to find FFI type for Vk" .. ffiName)

		local structType = vk.StructureType[structureTypeName]
			or error("Failed to find structure type for " .. structureTypeName)

		-- Not recordable, tell luajit to not bother.
		local function fromTable(init)
			return cons(init)
		end
		jit.off(fromTable)

		vk[ffiName] = function(init)
			-- Need to explicitly omit the argument since the constructor treats nil as a null pointer
			local info = init == nil and cons() or fromTable(init)
			info.sType = structType
			return info
		end

		local arrayCons = ffi.typeof("Vk" .. ffiName .. "[?]")
		vk[ffiName .. "Array"] = function(count)
			local array = arrayCons(count)

			for i = 0, count - 1 do
				array[i].sType = structType
			end

			return array
		end
	end

	local function defType(ffiName)
		local cons = ffi.typeof("Vk" .. ffiName)
			or error("Failed to find FFI type for Vk" .. ffiName)

		local arrayCons = ffi.typeof("Vk" .. ffiName .. "[?]")

		vk[ffiName] = cons
		vk[ffiName .. "Array"] = arrayCons
	end

	defStruct("ApplicationInfo", "APPLICATION_INFO")
	defStruct("InstanceCreateInfo", "INSTANCE_CREATE_INFO")
	defStruct("DeviceQueueCreateInfo", "DEVICE_QUEUE_CREATE_INFO")
	defStruct("DeviceCreateInfo", "DEVICE_CREATE_INFO")
	defStruct("BufferCreateInfo", "BUFFER_CREATE_INFO")
	defStruct("ShaderModuleCreateInfo", "SHADER_MODULE_CREATE_INFO")
	defStruct("PipelineLayoutCreateInfo", "PIPELINE_LAYOUT_CREATE_INFO")
	defStruct("PipelineShaderStageCreateInfo", "PIPELINE_SHADER_STAGE_CREATE_INFO")
	defStruct("PipelineVertexInputStateCreateInfo", "PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO")
	defStruct("PipelineInputAssemblyStateCreateInfo", "PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO")
	defStruct("PipelineViewportStateCreateInfo", "PIPELINE_VIEWPORT_STATE_CREATE_INFO")
	defStruct("PipelineRasterizationStateCreateInfo", "PIPELINE_RASTERIZATION_STATE_CREATE_INFO")
	defStruct("PipelineMultisampleStateCreateInfo", "PIPELINE_MULTISAMPLE_STATE_CREATE_INFO")
	defStruct("PipelineDepthStencilStateCreateInfo", "PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO")
	defStruct("PipelineColorBlendStateCreateInfo", "PIPELINE_COLOR_BLEND_STATE_CREATE_INFO")
	defStruct("PipelineDynamicStateCreateInfo", "PIPELINE_DYNAMIC_STATE_CREATE_INFO")
	defStruct("GraphicsPipelineCreateInfo", "GRAPHICS_PIPELINE_CREATE_INFO")
	defStruct("ComputePipelineCreateInfo", "COMPUTE_PIPELINE_CREATE_INFO")
	defType("AttachmentReference")
	defType("AttachmentDescription")
	defType("SubpassDescription")
	defType("SubpassDependency")
	defType("VertexInputBindingDescription")
	defType("VertexInputAttributeDescription")
	defType("PipelineColorBlendAttachmentState")
	defType("PushConstantRange")
	defStruct("RenderPassCreateInfo", "RENDER_PASS_CREATE_INFO")
	defStruct("ImageViewCreateInfo", "IMAGE_VIEW_CREATE_INFO")
	defStruct("FramebufferCreateInfo", "FRAMEBUFFER_CREATE_INFO")
	defStruct("CommandPoolCreateInfo", "COMMAND_POOL_CREATE_INFO")
	defType("MemoryRequirements")
	defStruct("MemoryAllocateInfo", "MEMORY_ALLOCATE_INFO")
	defStruct("ImageCreateInfo", "IMAGE_CREATE_INFO")
	defStruct("SamplerCreateInfo", "SAMPLER_CREATE_INFO")
	defStruct("DescriptorSetLayoutCreateInfo", "DESCRIPTOR_SET_LAYOUT_CREATE_INFO")
	defStruct("DescriptorPoolCreateInfo", "DESCRIPTOR_POOL_CREATE_INFO")
	defStruct("DescriptorSetAllocateInfo", "DESCRIPTOR_SET_ALLOCATE_INFO")
	defStruct("WriteDescriptorSet", "WRITE_DESCRIPTOR_SET")
	defStruct("CommandBufferAllocateInfo", "COMMAND_BUFFER_ALLOCATE_INFO")
	defStruct("CommandBufferBeginInfo", "COMMAND_BUFFER_BEGIN_INFO")
	defStruct("SemaphoreCreateInfo", "SEMAPHORE_CREATE_INFO")
	defStruct("FenceCreateInfo", "FENCE_CREATE_INFO")
	defStruct("SwapchainCreateInfoKHR", "SWAPCHAIN_CREATE_INFO_KHR")
	defStruct("XlibSurfaceCreateInfoKHR", "XLIB_SURFACE_CREATE_INFO_KHR")
	defStruct("Win32SurfaceCreateInfoKHR", "WIN32_SURFACE_CREATE_INFO_KHR")
	defStruct("AndroidSurfaceCreateInfoKHR", "ANDROID_SURFACE_CREATE_INFO_KHR")
	defStruct("MetalSurfaceCreateInfoEXT", "METAL_SURFACE_CREATE_INFO_EXT")
	defStruct("PresentInfoKHR", "PRESENT_INFO_KHR")
	defStruct("PresentIdKHR", "PRESENT_ID_KHR")
	defStruct("PhysicalDevicePresentIdFeaturesKHR", "PHYSICAL_DEVICE_PRESENT_ID_FEATURES_KHR")
	defStruct("PhysicalDevicePresentWaitFeaturesKHR", "PHYSICAL_DEVICE_PRESENT_WAIT_FEATURES_KHR")
	defStruct("PhysicalDeviceFeatures2", "PHYSICAL_DEVICE_FEATURES_2")
	defStruct("RenderPassBeginInfo", "RENDER_PASS_BEGIN_INFO")
	defType("PhysicalDeviceProperties")
	defType("PhysicalDeviceMemoryProperties")
	defType("SurfaceCapabilitiesKHR")
	defStruct("SubmitInfo", "SUBMIT_INFO")
	defStruct("ImageMemoryBarrier", "IMAGE_MEMORY_BARRIER")
	defStruct("MemoryBarrier", "MEMORY_BARRIER")
	defType("ClearValue")
	defType("Viewport")
	defType("Rect2D")
	defType("Offset3D")
	defType("Extent3D")
	defType("ImageSubresourceLayers")
	defType("ImageSubresourceRange")
	defType("BufferImageCopy")
	defType("BufferCopy")
	defType("DrawIndexedIndirectCommand")
	defType("CommandBuffer")
	defType("ImageView")
	defType("SwapchainKHR")
	defType("Semaphore")
	defType("Fence")
	defType("Buffer")
	defType("DeviceSize")
	defType("PhysicalDeviceFeatures")
	defType("DescriptorSetLayout")
	defType("DescriptorSetLayoutBinding")
	defType("DescriptorSet")
	defType("DescriptorPoolSize")
	defType("DescriptorBufferInfo")
	defType("DescriptorImageInfo")
	defType("ShaderModule")
	defType("PipelineLayout")
	defType("Pipeline")
	defType("RenderPass")
	defType("Framebuffer")
	defType("CommandPool")
	defType("Image")
	defType("Sampler")
	defType("DeviceMemory")
	defType("DescriptorPool")
	defType("Queue")
	defType("Device")
	defType("PhysicalDevice")
	defType("SurfaceKHR")
end

-- Constants
do
	vk.NULL = ffi.cast("void*", 0)
	vk.SUBPASS_EXTERNAL = 0xFFFFFFFF
end

local Instance = require("vkapi.instance")(vk)

do
	local C
	if jit.ios then
		-- iOS has no Vulkan loader and no way to load code at run time: the
		-- app links MoltenVK statically and lde's symbol registry answers this
		-- name with the functions linked into the executable.
		C = ffi.load("vulkan")

		-- MoltenVK binds textures through Metal argument buffers, and the simulator's
		-- Metal aborts the app when it is given one. MoltenVK reads its settings when
		-- the first instance is made; one already in the environment is kept.
		if os.getenv("SIMULATOR_UDID") ~= nil then
			pcall(ffi.cdef, "int vkapi_setenv(const char *name, const char *value, int overwrite) __asm__(\"setenv\");")
			ffi.C.vkapi_setenv("MVK_CONFIG_USE_METAL_ARGUMENT_BUFFERS", "0", 0)
		end
	elseif jit.os == "Windows" then
		C = ffi.load("vulkan-1.dll")
	elseif jit.os == "OSX" then
		-- macOS has no Vulkan of its own: it comes from MoltenVK, by itself or behind the loader. A copy an
		-- app carries next to itself is first, then where the loader is looked for by name, and then the
		-- folders Homebrew and the Vulkan SDK install into, which a program is not shown by itself.
		for _, name in ipairs({
			"@executable_path/libMoltenVK.dylib", "@executable_path/../Frameworks/libMoltenVK.dylib",
			"libvulkan.1.dylib", "/opt/homebrew/lib/libvulkan.1.dylib", "/usr/local/lib/libvulkan.1.dylib",
			"/opt/homebrew/lib/libMoltenVK.dylib", "/usr/local/lib/libMoltenVK.dylib",
		}) do
			local loaded, library = pcall(ffi.load, name)
			if loaded then
				C = library
				break
			end
		end
		if C == nil then
			error("vkapi: could not load Vulkan. On macOS it comes from MoltenVK: brew install molten-vk vulkan-loader")
		end
	else
		local loaded, loadedLibrary = pcall(ffi.load, "vulkan.so.1")
		if not loaded then
			loaded, loadedLibrary = pcall(ffi.load, "vulkan.so")
		end
		if not loaded then
			loaded, loadedLibrary = pcall(ffi.load, "libvulkan.so")
		end
		if not loaded then
			error("vkapi: could not load the Vulkan loader")
		end
		C = loadedLibrary
	end

	---@class vk.ApplicationInfo
	---@field name string
	---@field version number
	---@field engineName string
	---@field engineVersion number
	---@field apiVersion vk.ApiVersion

	---@class vk.InstanceCreateInfo
	---@field flags vk.InstanceCreateFlagBits|integer|nil
	---@field applicationInfo vk.ApplicationInfo
	---@field enabledLayerNames string[]
	---@field enabledExtensionNames vk.InstanceExtensionName[]

	local instance = ffi.new("VkInstance[1]")

	---@param info vk.InstanceCreateInfo
	---@param allocator ffi.cdata*?
	---@return vk.Instance
	function vk.createInstance(info, allocator)
		local layerCount = info.enabledLayerNames and #info.enabledLayerNames or 0
		local layerNames = ffi.new("const char*[?]", math.max(layerCount, 1))
		for i = 1, layerCount do
			layerNames[i - 1] = ffi.cast("const char*", info.enabledLayerNames[i])
		end

		local extCount = info.enabledExtensionNames and #info.enabledExtensionNames or 0
		local extNames = ffi.new("const char*[?]", math.max(extCount, 1))
		for i = 1, extCount do
			extNames[i - 1] = ffi.cast("const char*", info.enabledExtensionNames[i])
		end

		local appInfo = vk.ApplicationInfo()
		appInfo.pApplicationName = (info.applicationInfo.name or "Vulkan Application")
		appInfo.applicationVersion = (info.applicationInfo.version or 1)
		appInfo.pEngineName = (info.applicationInfo.engineName or "None")
		appInfo.engineVersion = (info.applicationInfo.engineVersion or 1)
		appInfo.apiVersion = assert(info.applicationInfo.apiVersion, "API version must be specified in applicationInfo")

		local createInfo = vk.InstanceCreateInfo()
		createInfo.flags = info.flags or 0
		createInfo.pApplicationInfo = appInfo
		createInfo.enabledLayerCount = layerCount
		createInfo.ppEnabledLayerNames = layerNames
		createInfo.enabledExtensionCount = extCount
		createInfo.ppEnabledExtensionNames = extNames

		local result = C.vkCreateInstance(createInfo, allocator, instance)
		if result ~= 0 then
			error("Failed to create Vulkan instance, error code: " .. tostring(result))
		end

		return Instance.new(instance[0])
	end

	---@param physicalDevice VkPhysicalDevice
	function vk.getPhysicalDeviceProperties(physicalDevice)
		local properties = vk.PhysicalDeviceProperties()
		C.vkGetPhysicalDeviceProperties(physicalDevice, properties)
		return properties --[[@as VkPhysicalDeviceProperties]]
	end

	---@param physicalDevice VkPhysicalDevice
	---@return VkPhysicalDeviceMemoryProperties
	function vk.getPhysicalDeviceMemoryProperties(physicalDevice)
		local memProperties = vk.PhysicalDeviceMemoryProperties()
		C.vkGetPhysicalDeviceMemoryProperties(physicalDevice, memProperties)
		return memProperties --[[@as VkPhysicalDeviceMemoryProperties]]
	end

	--- Features the physical device supports.
	---
	--- A feature has to be both supported here and enabled when the device is
	--- created, and enabling one that is not supported is invalid, so this is
	--- what device creation has to consult.
	---@param physicalDevice VkPhysicalDevice
	---@return VkPhysicalDeviceFeatures
	function vk.getPhysicalDeviceFeatures(physicalDevice)
		local features = vk.PhysicalDeviceFeatures()
		C.vkGetPhysicalDeviceFeatures(physicalDevice, features)
		return features --[[@as VkPhysicalDeviceFeatures]]
	end

	--- The 1.1 way of asking what a device supports: the features this version
	--- knows about are written into the returned structure, and the ones an
	--- extension added are written into the structures chained onto it -- which
	--- is the only way to ask about those, since they are not fields of the 1.0
	--- structure. Both are read back the same way: out of what was passed in.
	---@param physicalDevice VkPhysicalDevice
	---@param next ffi.cdata*? # The feature structures of the extensions to ask about, chained
	---@return VkPhysicalDeviceFeatures2
	function vk.getPhysicalDeviceFeatures2(physicalDevice, next)
		local features = vk.PhysicalDeviceFeatures2({ pNext = next })
		C.vkGetPhysicalDeviceFeatures2(physicalDevice, features)
		return features --[[@as VkPhysicalDeviceFeatures2]]
	end

	--- Names of the device extensions a physical device supports. The portability
	--- subset extension is required of portability implementations when the
	--- device lists it (MoltenVK on Apple platforms), so device creation has to
	--- ask what is there before enabling it.
	---@param physicalDevice VkPhysicalDevice
	---@return string[]
	function vk.enumerateDeviceExtensionProperties(physicalDevice)
		local count = ffi.new("uint32_t[1]")
		local result = C.vkEnumerateDeviceExtensionProperties(physicalDevice, nil, count, nil)
		if result ~= 0 then
			error("Failed to enumerate device extensions, error code: " .. tostring(result))
		end

		local properties = ffi.new("VkExtensionProperties[?]", count[0])
		result = C.vkEnumerateDeviceExtensionProperties(physicalDevice, nil, count, properties)
		if result ~= 0 then
			error("Failed to enumerate device extensions, error code: " .. tostring(result))
		end

		local names = {}
		for i = 0, count[0] - 1 do
			names[i + 1] = ffi.string(properties[i].extensionName)
		end
		return names
	end

	---@param physicalDevice VkPhysicalDevice
	---@return VkQueueFamilyProperties[]
	function vk.getPhysicalDeviceQueueFamilyProperties(physicalDevice)
		local count = ffi.new("uint32_t[1]")
		C.vkGetPhysicalDeviceQueueFamilyProperties(physicalDevice, count, nil)

		local properties = ffi.new("VkQueueFamilyProperties[?]", count[0])
		C.vkGetPhysicalDeviceQueueFamilyProperties(physicalDevice, count, properties)

		local propertyTable = {}
		for i = 0, count[0] - 1 do
			propertyTable[i + 1] = properties[i]
		end
		return propertyTable
	end

	---@param physicalDevice VkPhysicalDevice
	---@param surface VkSurfaceKHR
	---@return VkSurfaceCapabilitiesKHR
	function vk.getPhysicalDeviceSurfaceCapabilitiesKHR(physicalDevice, surface)
		local capabilities = vk.SurfaceCapabilitiesKHR()
		local result = C.vkGetPhysicalDeviceSurfaceCapabilitiesKHR(physicalDevice, surface, capabilities)
		if result ~= 0 then
			error("Failed to get physical device surface capabilities, error code: " .. tostring(result))
		end
		return capabilities --[[@as VkSurfaceCapabilitiesKHR]]
	end

	local count = ffi.new("uint32_t[1]")

	---@param physicalDevice VkPhysicalDevice
	---@param surface VkSurfaceKHR
	---@return VkSurfaceFormatKHR[]
	function vk.getPhysicalDeviceSurfaceFormatsKHR(physicalDevice, surface)
		local result = C.vkGetPhysicalDeviceSurfaceFormatsKHR(physicalDevice, surface, count, nil)
		if result ~= 0 then
			error("Failed to get surface format count, error code: " .. tostring(result))
		end

		local formats = ffi.new("VkSurfaceFormatKHR[?]", count[0])
		result = C.vkGetPhysicalDeviceSurfaceFormatsKHR(physicalDevice, surface, count, formats)
		if result ~= 0 then
			error("Failed to get surface formats, error code: " .. tostring(result))
		end

		local formatTable = {}
		for i = 0, count[0] - 1 do
			formatTable[i + 1] = formats[i]
		end
		return formatTable
	end

	---@param physicalDevice VkPhysicalDevice
	---@param surface VkSurfaceKHR
	---@return vk.PresentModeKHR[]
	function vk.getPhysicalDeviceSurfacePresentModesKHR(physicalDevice, surface)
		local result = C.vkGetPhysicalDeviceSurfacePresentModesKHR(physicalDevice, surface, count, nil)
		if result ~= 0 then
			error("Failed to get present mode count, error code: " .. tostring(result))
		end

		local modes = ffi.new("VkPresentModeKHR[?]", count[0])
		result = C.vkGetPhysicalDeviceSurfacePresentModesKHR(physicalDevice, surface, count, modes)
		if result ~= 0 then
			error("Failed to get present modes, error code: " .. tostring(result))
		end

		local modeTable = {}
		for i = 0, count[0] - 1 do
			modeTable[i + 1] = modes[i]
		end
		return modeTable
	end

	---@type fun(instance: VkInstance, name: string): ffi.cdata*
	vk.getInstanceProcAddr = C.vkGetInstanceProcAddr

	---@type fun(device: VkDevice, name: string): ffi.cdata*
	vk.getDeviceProcAddr = C.vkGetDeviceProcAddr
end

---@class vk.AndroidSurfaceCreateInfoKHR
---@field sType VkStructureType
---@field pNext ffi.cdata*?
---@field flags number
---@field window ffi.cdata*?

---@class VkApi: vk.RawEnums
---@field ApplicationInfo fun(init: VkApplicationInfo?): VkApplicationInfo
---@field InstanceCreateInfo fun(init: VkInstanceCreateInfo?): VkInstanceCreateInfo
---@field DeviceQueueCreateInfo fun(init: VkDeviceQueueCreateInfo?): VkDeviceQueueCreateInfo
---@field DeviceCreateInfo fun(init: VkDeviceCreateInfo?): VkDeviceCreateInfo
---@field BufferCreateInfo fun(init: VkBufferCreateInfo?): VkBufferCreateInfo
---@field ShaderModuleCreateInfo fun(init: VkShaderModuleCreateInfo?): VkShaderModuleCreateInfo
---@field PipelineLayoutCreateInfo fun(init: VkPipelineLayoutCreateInfo?): VkPipelineLayoutCreateInfo
---@field PipelineShaderStageCreateInfo fun(init: VkPipelineShaderStageCreateInfo?): VkPipelineShaderStageCreateInfo
---@field PipelineVertexInputStateCreateInfo fun(init: VkPipelineVertexInputStateCreateInfo?): VkPipelineVertexInputStateCreateInfo
---@field PipelineInputAssemblyStateCreateInfo fun(init: VkPipelineInputAssemblyStateCreateInfo?): VkPipelineInputAssemblyStateCreateInfo
---@field PipelineViewportStateCreateInfo fun(init: VkPipelineViewportStateCreateInfo?): VkPipelineViewportStateCreateInfo
---@field PipelineRasterizationStateCreateInfo fun(init: VkPipelineRasterizationStateCreateInfo?): VkPipelineRasterizationStateCreateInfo
---@field PipelineMultisampleStateCreateInfo fun(init: VkPipelineMultisampleStateCreateInfo?): VkPipelineMultisampleStateCreateInfo
---@field PipelineDepthStencilStateCreateInfo fun(init: VkPipelineDepthStencilStateCreateInfo?): VkPipelineDepthStencilStateCreateInfo
---@field PipelineColorBlendStateCreateInfo fun(init: VkPipelineColorBlendStateCreateInfo?): VkPipelineColorBlendStateCreateInfo
---@field PipelineDynamicStateCreateInfo fun(init: VkPipelineDynamicStateCreateInfo?): VkPipelineDynamicStateCreateInfo
---@field GraphicsPipelineCreateInfo fun(init: VkGraphicsPipelineCreateInfo?): VkGraphicsPipelineCreateInfo
---@field ComputePipelineCreateInfo fun(init: VkComputePipelineCreateInfo?): VkComputePipelineCreateInfo
---@field AttachmentReference fun(init: VkAttachmentReference?): VkAttachmentReference
---@field AttachmentDescription fun(init: VkAttachmentDescription?): VkAttachmentDescription
---@field SubpassDescription fun(init: VkSubpassDescription?): VkSubpassDescription
---@field SubpassDependency fun(init: VkSubpassDependency?): VkSubpassDependency
---@field VertexInputBindingDescription fun(init: VkVertexInputBindingDescription?): VkVertexInputBindingDescription
---@field VertexInputAttributeDescription fun(init: VkVertexInputAttributeDescription?): VkVertexInputAttributeDescription
---@field PipelineColorBlendAttachmentState fun(init: VkPipelineColorBlendAttachmentState?): VkPipelineColorBlendAttachmentState
---@field PushConstantRange fun(init: VkPushConstantRange?): VkPushConstantRange
---@field AttachmentReferenceArray fun(count: number): VkAttachmentReference[]
---@field AttachmentDescriptionArray fun(count: number): VkAttachmentDescription[]
---@field SubpassDescriptionArray fun(count: number): VkSubpassDescription[]
---@field SubpassDependencyArray fun(count: number): VkSubpassDependency[]
---@field VertexInputBindingDescriptionArray fun(count: number): VkVertexInputBindingDescription[]
---@field VertexInputAttributeDescriptionArray fun(count: number): VkVertexInputAttributeDescription[]
---@field PipelineColorBlendAttachmentStateArray fun(count: number): VkPipelineColorBlendAttachmentState[]
---@field RenderPassCreateInfo fun(init: VkRenderPassCreateInfo?): VkRenderPassCreateInfo
---@field ImageViewCreateInfo fun(init: VkImageViewCreateInfo?): VkImageViewCreateInfo
---@field FramebufferCreateInfo fun(init: VkFramebufferCreateInfo?): VkFramebufferCreateInfo
---@field CommandPoolCreateInfo fun(init: VkCommandPoolCreateInfo?): VkCommandPoolCreateInfo
---@field MemoryRequirements fun(init: VkMemoryRequirements?): VkMemoryRequirements
---@field MemoryAllocateInfo fun(init: VkMemoryAllocateInfo?): VkMemoryAllocateInfo
---@field ImageCreateInfo fun(init: VkImageCreateInfo?): VkImageCreateInfo
---@field SamplerCreateInfo fun(init: VkSamplerCreateInfo?): VkSamplerCreateInfo
---@field DescriptorSetLayoutCreateInfo fun(init: VkDescriptorSetLayoutCreateInfo?): VkDescriptorSetLayoutCreateInfo
---@field DescriptorPoolCreateInfo fun(init: VkDescriptorPoolCreateInfo?): VkDescriptorPoolCreateInfo
---@field DescriptorSetAllocateInfo fun(init: VkDescriptorSetAllocateInfo?): VkDescriptorSetAllocateInfo
---@field WriteDescriptorSet fun(init: VkWriteDescriptorSet?): VkWriteDescriptorSet
---@field CommandBufferAllocateInfo fun(init: VkCommandBufferAllocateInfo?): VkCommandBufferAllocateInfo
---@field CommandBufferBeginInfo fun(init: VkCommandBufferBeginInfo?): VkCommandBufferBeginInfo
---@field SemaphoreCreateInfo fun(init: VkSemaphoreCreateInfo?): VkSemaphoreCreateInfo
---@field FenceCreateInfo fun(init: VkFenceCreateInfo?): VkFenceCreateInfo
---@field SwapchainCreateInfoKHR fun(init: VkSwapchainCreateInfoKHR?): VkSwapchainCreateInfoKHR
---@field XlibSurfaceCreateInfoKHR fun(init: VkXlibSurfaceCreateInfoKHR?): VkXlibSurfaceCreateInfoKHR
---@field Win32SurfaceCreateInfoKHR fun(init: VkWin32SurfaceCreateInfoKHR?): VkWin32SurfaceCreateInfoKHR
---@field AndroidSurfaceCreateInfoKHR fun(init: vk.AndroidSurfaceCreateInfoKHR?): vk.AndroidSurfaceCreateInfoKHR
---@field PresentInfoKHR fun(init: VkPresentInfoKHR?): VkPresentInfoKHR
---@field PresentIdKHR fun(init: VkPresentIdKHR?): VkPresentIdKHR
---@field PhysicalDeviceFeatures2 fun(init: VkPhysicalDeviceFeatures2?): VkPhysicalDeviceFeatures2
---@field PhysicalDevicePresentIdFeaturesKHR fun(init: VkPhysicalDevicePresentIdFeaturesKHR?): VkPhysicalDevicePresentIdFeaturesKHR
---@field PhysicalDevicePresentWaitFeaturesKHR fun(init: VkPhysicalDevicePresentWaitFeaturesKHR?): VkPhysicalDevicePresentWaitFeaturesKHR
---@field RenderPassBeginInfo fun(init: VkRenderPassBeginInfo?): VkRenderPassBeginInfo
---@field PhysicalDeviceProperties fun(init: VkPhysicalDeviceProperties?): VkPhysicalDeviceProperties
---@field PhysicalDeviceMemoryProperties fun(init: VkPhysicalDeviceMemoryProperties?): VkPhysicalDeviceMemoryProperties
---@field SurfaceCapabilitiesKHR fun(init: VkSurfaceCapabilitiesKHR?): VkSurfaceCapabilitiesKHR
---@field SubmitInfo fun(init: VkSubmitInfo?): VkSubmitInfo
---@field ImageMemoryBarrier fun(init: VkImageMemoryBarrier?): VkImageMemoryBarrier
---@field MemoryBarrier fun(init: VkMemoryBarrier?): VkMemoryBarrier
---@field ClearValue fun(init: VkClearValue?): VkClearValue
---@field Viewport fun(init: VkViewport?): VkViewport
---@field Rect2D fun(init: VkRect2D?): VkRect2D
---@field BufferImageCopy fun(init: VkBufferImageCopy?): VkBufferImageCopy
---@field PhysicalDeviceFeatures fun(init: VkPhysicalDeviceFeatures?): VkPhysicalDeviceFeatures
---@field ImageMemoryBarrierArray fun(count: number): VkImageMemoryBarrier[]
---@field ClearValueArray fun(count: number): VkClearValue[]
---@field BufferImageCopyArray fun(count: number): VkBufferImageCopy[]
---@field BufferCopyArray fun(count: number): VkBufferCopy[]
---@field DrawIndexedIndirectCommand fun(init: VkDrawIndexedIndirectCommand?): VkDrawIndexedIndirectCommand
---@field DrawIndexedIndirectCommandArray fun(count: number): VkDrawIndexedIndirectCommand[]
---@field DeviceQueueCreateInfoArray fun(count: number): VkDeviceQueueCreateInfo[]
---@field PipelineShaderStageCreateInfoArray fun(count: number): VkPipelineShaderStageCreateInfo[]
---@field GraphicsPipelineCreateInfoArray fun(count: number): VkGraphicsPipelineCreateInfo[]
---@field WriteDescriptorSetArray fun(count: number): VkWriteDescriptorSet[]
---@field SubmitInfoArray fun(count: number): VkSubmitInfo[]
---@field CommandBufferArray fun(count: number): VkCommandBuffer[]
---@field ImageViewArray fun(count: number): VkImageView[]
---@field ViewportArray fun(count: number): VkViewport[]
---@field Rect2DArray fun(count: number): VkRect2D[]
---@field SwapchainKHRArray fun(count: number): VkSwapchainKHR[]
---@field SemaphoreArray fun(count: number): VkSemaphore[]
---@field FenceArray fun(count: number): VkFence[]
---@field BufferArray fun(count: number): VkBuffer[]
---@field DeviceSizeArray fun(count: number): VkDeviceSize[]
---@field MemoryRequirementsArray fun(count: number): VkMemoryRequirements[]
---@field PhysicalDeviceFeaturesArray fun(count: number): VkPhysicalDeviceFeatures[]
---@field DescriptorSetLayoutArray fun(count: number): VkDescriptorSetLayout[]
---@field DescriptorSetLayoutBindingArray fun(count: number): VkDescriptorSetLayoutBinding[]
---@field DescriptorSetArray fun(count: number): VkDescriptorSet[]
---@field DescriptorPoolSizeArray fun(count: number): VkDescriptorPoolSize[]
---@field DescriptorBufferInfoArray fun(count: number): VkDescriptorBufferInfo[]
---@field DescriptorImageInfoArray fun(count: number): VkDescriptorImageInfo[]
---@field ShaderModuleArray fun(count: number): VkShaderModule[]
---@field PipelineLayoutArray fun(count: number): VkPipelineLayout[]
---@field PipelineArray fun(count: number): VkPipeline[]
---@field RenderPassArray fun(count: number): VkRenderPass[]
---@field FramebufferArray fun(count: number): VkFramebuffer[]
---@field CommandPoolArray fun(count: number): VkCommandPool[]
---@field ImageArray fun(count: number): VkImage[]
---@field SamplerArray fun(count: number): VkSampler[]
---@field DeviceMemoryArray fun(count: number): VkDeviceMemory[]
---@field DescriptorPoolArray fun(count: number): VkDescriptorPool[]
---@field QueueArray fun(count: number): VkQueue[]
---@field DeviceArray fun(count: number): VkDevice[]
---@field PhysicalDeviceArray fun(count: number): VkPhysicalDevice[]
---@field SurfaceKHRArray fun(count: number): VkSurfaceKHR[]
---@field NULL 0
---@field SUBPASS_EXTERNAL integer
---@field getInstanceProcAddr fun(instance: VkInstance, name: string): ffi.cdata*
---@field getDeviceProcAddr fun(device: VkDevice, name: string): ffi.cdata*
---@field ImageSubresourceRange fun(init: VkImageSubresourceRange?): VkImageSubresourceRange
---@field ImageSubresourceLayers fun(init: VkImageSubresourceLayers?): VkImageSubresourceLayers
---@field Offset3D fun(init: VkOffset3D?): VkOffset3D
---@field Extent3D fun(init: VkExtent3D?): VkExtent3D
---@field createInstance fun(info: vk.InstanceCreateInfo, allocator: ffi.cdata*?): vk.Instance
---@field getPhysicalDeviceProperties fun(physicalDevice: VkPhysicalDevice): VkPhysicalDeviceProperties
---@field getPhysicalDeviceMemoryProperties fun(physicalDevice: VkPhysicalDevice): VkPhysicalDeviceMemoryProperties
---@field getPhysicalDeviceFeatures fun(physicalDevice: VkPhysicalDevice): VkPhysicalDeviceFeatures
---@field getPhysicalDeviceFeatures2 fun(physicalDevice: VkPhysicalDevice, next: ffi.cdata*?): VkPhysicalDeviceFeatures2
---@field getPhysicalDeviceQueueFamilyProperties fun(physicalDevice: VkPhysicalDevice): VkQueueFamilyProperties[]
---@field getPhysicalDeviceSurfaceCapabilitiesKHR fun(physicalDevice: VkPhysicalDevice, surface: VkSurfaceKHR): VkSurfaceCapabilitiesKHR
---@field getPhysicalDeviceSurfaceFormatsKHR fun(physicalDevice: VkPhysicalDevice, surface: VkSurfaceKHR): VkSurfaceFormatKHR[]
---@field getPhysicalDeviceSurfacePresentModesKHR fun(physicalDevice: VkPhysicalDevice, surface: VkSurfaceKHR): vk.PresentModeKHR[]
---@class vk.MetalSurfaceCreateInfoEXT
---@field sType VkStructureType
---@field pNext ffi.ptr<unknown>?
---@field flags number
---@field pLayer ffi.ptr<unknown>?

return vk
