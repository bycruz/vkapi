local ffi = require("ffi")
local jit = require("jit")

---@param vk VkApi
local function build(vk)
	---@class vk.Device
	---@field handle VkDevice
	---@field v1_0 vk.Device.Fns
	---@field new fun(handle: VkDevice): vk.Device
	local Device = {}
	Device.__index = Device

	local buffer = vk.BufferArray(1)

	---@param info VkBufferCreateInfo
	---@param allocator ffi.cdata*?
	---@return VkBuffer
	function Device:createBuffer(info, allocator)
		local result = self.v1_0.vkCreateBuffer(self.handle, vk.BufferCreateInfo(info), allocator, buffer)
		if result ~= 0 then
			error("Failed to create Vulkan buffer, error code: " .. tostring(result))
		end
		return buffer[0]
	end

	---@param buffer VkBuffer
	---@param allocator ffi.cdata*?
	function Device:destroyBuffer(buffer, allocator)
		self.v1_0.vkDestroyBuffer(self.handle, buffer, allocator)
	end

	local shaderModule = vk.ShaderModuleArray(1)

	---@param info VkShaderModuleCreateInfo
	---@param allocator ffi.cdata*?
	---@return VkShaderModule
	function Device:createShaderModule(info, allocator)
		local result = self.v1_0.vkCreateShaderModule(self.handle, vk.ShaderModuleCreateInfo(info), allocator, shaderModule)
		if result ~= 0 then
			error("Failed to create Vulkan shader module, error code: " .. tostring(result))
		end
		return shaderModule[0]
	end

	local pipelineLayout = vk.PipelineLayoutArray(1)

	---@param info VkPipelineLayoutCreateInfo
	---@param allocator ffi.cdata*?
	---@return VkPipelineLayout
	function Device:createPipelineLayout(info, allocator)
		local result = self.v1_0.vkCreatePipelineLayout(self.handle, vk.PipelineLayoutCreateInfo(info), allocator, pipelineLayout)
		if result ~= 0 then
			error("Failed to create Vulkan pipeline layout, error code: " .. tostring(result))
		end
		return pipelineLayout[0]
	end

	---@class vk.PipelineShaderStageCreateInfo
	---@field stage vk.ShaderStageFlagBits
	---@field module VkShaderModule
	---@field name string?

	---@class vk.ComputePipelineCreateInfo
	---@field stage vk.PipelineShaderStageCreateInfo
	---@field layout VkPipelineLayout

	---@class vk.VertexInputBindingDescription
	---@field binding number
	---@field stride number
	---@field inputRate vk.VertexInputRate

	---@class vk.VertexInputAttributeDescription
	---@field location number
	---@field binding number
	---@field format vk.Format
	---@field offset number

	---@class vk.PipelineVertexInputStateCreateInfo
	---@field bindings vk.VertexInputBindingDescription[]?
	---@field attributes vk.VertexInputAttributeDescription[]?

	---@class vk.PipelineInputAssemblyStateCreateInfo
	---@field topology vk.PrimitiveTopology
	---@field primitiveRestartEnable boolean?

	---@class vk.PipelineViewportStateCreateInfo
	---@field viewportCount number?
	---@field scissorCount number?

	---@class vk.PipelineRasterizationStateCreateInfo
	---@field depthClampEnable boolean?
	---@field rasterizerDiscardEnable boolean?
	---@field polygonMode vk.PolygonMode
	---@field cullMode vk.CullModeFlagBits
	---@field frontFace vk.FrontFace
	---@field depthBiasEnable boolean?
	---@field depthBiasConstantFactor number?
	---@field depthBiasClamp number?
	---@field depthBiasSlopeFactor number?
	---@field lineWidth number

	---@class vk.PipelineMultisampleStateCreateInfo
	---@field rasterizationSamples vk.SampleCountFlagBits
	---@field sampleShadingEnable boolean?
	---@field minSampleShading number?

	---@class vk.PipelineDepthStencilStateCreateInfo
	---@field depthTestEnable boolean?
	---@field depthWriteEnable boolean?
	---@field depthCompareOp vk.CompareOp?
	---@field depthBoundsTestEnable boolean?

	---@class vk.PipelineColorBlendAttachmentState
	---@field blendEnable boolean?
	---@field srcColorBlendFactor vk.BlendFactor?
	---@field dstColorBlendFactor vk.BlendFactor?
	---@field colorBlendOp vk.BlendOp?
	---@field srcAlphaBlendFactor vk.BlendFactor?
	---@field dstAlphaBlendFactor vk.BlendFactor?
	---@field alphaBlendOp vk.BlendOp?
	---@field colorWriteMask vk.ColorComponentFlagBits?

	---@class vk.PipelineColorBlendStateCreateInfo
	---@field logicOpEnable boolean?
	---@field logicOp vk.LogicOp?
	---@field attachments vk.PipelineColorBlendAttachmentState[]?

	---@class vk.PipelineDynamicStateCreateInfo
	---@field dynamicStates vk.DynamicState[]

	---@class vk.GraphicsPipelineCreateInfo
	---@field stages vk.PipelineShaderStageCreateInfo[]
	---@field vertexInputState vk.PipelineVertexInputStateCreateInfo?
	---@field inputAssemblyState vk.PipelineInputAssemblyStateCreateInfo?
	---@field viewportState vk.PipelineViewportStateCreateInfo?
	---@field rasterizationState vk.PipelineRasterizationStateCreateInfo?
	---@field multisampleState vk.PipelineMultisampleStateCreateInfo?
	---@field depthStencilState vk.PipelineDepthStencilStateCreateInfo?
	---@field colorBlendState vk.PipelineColorBlendStateCreateInfo?
	---@field dynamicState vk.PipelineDynamicStateCreateInfo?
	---@field layout VkPipelineLayout
	---@field renderPass VkRenderPass
	---@field subpass number?

	---@param pipelineCache VkPipelineCache?
	---@param infos vk.GraphicsPipelineCreateInfo[]
	---@param allocator ffi.cdata*?
	---@return VkPipeline[]
	function Device:createGraphicsPipelines(pipelineCache, infos, allocator)
		local count = #infos
		local infoArray = vk.GraphicsPipelineCreateInfoArray(count)

		for i = 1, count do
			local info = infos[i]

			local stageCount = #info.stages
			local stages = vk.PipelineShaderStageCreateInfoArray(stageCount)
			for j, stage in ipairs(info.stages) do
				stages[j - 1].stage = stage.stage
				stages[j - 1].module = stage.module
				stages[j - 1].pName = stage.name or "main"
			end

			---@type VkPipelineVertexInputStateCreateInfo?
			local vertexInputState = nil
			if info.vertexInputState then
				local bindings = info.vertexInputState.bindings or {}
				local attributes = info.vertexInputState.attributes or {}

				local bindingArray = vk.VertexInputBindingDescriptionArray(math.max(#bindings, 1))
				for j, b in ipairs(bindings) do
					bindingArray[j - 1].binding = b.binding
					bindingArray[j - 1].stride = b.stride
					bindingArray[j - 1].inputRate = b.inputRate
				end

				local attrArray = vk.VertexInputAttributeDescriptionArray(math.max(#attributes, 1))
				for j, a in ipairs(attributes) do
					attrArray[j - 1].location = a.location
					attrArray[j - 1].binding = a.binding
					attrArray[j - 1].format = a.format
					attrArray[j - 1].offset = a.offset
				end

				vertexInputState = vk.PipelineVertexInputStateCreateInfo()
				vertexInputState.vertexBindingDescriptionCount = #bindings
				vertexInputState.pVertexBindingDescriptions = bindingArray
				vertexInputState.vertexAttributeDescriptionCount = #attributes
				vertexInputState.pVertexAttributeDescriptions = attrArray
			end

			---@type VkPipelineInputAssemblyStateCreateInfo?
			local inputAssemblyState = nil
			if info.inputAssemblyState then
				inputAssemblyState = vk.PipelineInputAssemblyStateCreateInfo()
				inputAssemblyState.topology = info.inputAssemblyState.topology
				inputAssemblyState.primitiveRestartEnable = info.inputAssemblyState.primitiveRestartEnable and 1 or 0
			end

			---@type VkPipelineViewportStateCreateInfo?
			local viewportState = nil
			if info.viewportState then
				viewportState = vk.PipelineViewportStateCreateInfo()
				viewportState.viewportCount = info.viewportState.viewportCount or 1
				viewportState.scissorCount = info.viewportState.scissorCount or 1
			end

			---@type VkPipelineRasterizationStateCreateInfo?
			local rasterizationState = nil
			if info.rasterizationState then
				local rs = info.rasterizationState ---@cast rs -nil
				rasterizationState = vk.PipelineRasterizationStateCreateInfo()
				rasterizationState.depthClampEnable = rs.depthClampEnable and 1 or 0
				rasterizationState.rasterizerDiscardEnable = rs.rasterizerDiscardEnable and 1 or 0
				rasterizationState.polygonMode = rs.polygonMode
				rasterizationState.cullMode = rs.cullMode
				rasterizationState.frontFace = rs.frontFace
				rasterizationState.depthBiasEnable = rs.depthBiasEnable and 1 or 0
				rasterizationState.depthBiasConstantFactor = rs.depthBiasConstantFactor or 0
				rasterizationState.depthBiasClamp = rs.depthBiasClamp or 0
				rasterizationState.depthBiasSlopeFactor = rs.depthBiasSlopeFactor or 0
				rasterizationState.lineWidth = rs.lineWidth
			end

			---@type VkPipelineMultisampleStateCreateInfo?
			local multisampleState = nil
			if info.multisampleState then
				multisampleState = vk.PipelineMultisampleStateCreateInfo()
				multisampleState.rasterizationSamples = info.multisampleState.rasterizationSamples
				multisampleState.sampleShadingEnable = info.multisampleState.sampleShadingEnable and 1 or 0
				multisampleState.minSampleShading = info.multisampleState.minSampleShading or 0
			end

			---@type VkPipelineDepthStencilStateCreateInfo?
			local depthStencilState = nil
			if info.depthStencilState then
				local ds = info.depthStencilState ---@cast ds -nil
				depthStencilState = vk.PipelineDepthStencilStateCreateInfo()
				depthStencilState.depthBoundsTestEnable = ds.depthBoundsTestEnable and 1 or 0
				depthStencilState.depthTestEnable = ds.depthTestEnable and 1 or 0
				depthStencilState.depthWriteEnable = ds.depthWriteEnable and 1 or 0
				depthStencilState.depthCompareOp = ds.depthCompareOp or 0
			end

			---@type VkPipelineColorBlendStateCreateInfo?
			local colorBlendState = nil
			if info.colorBlendState then
				local cb = info.colorBlendState ---@cast cb -nil
				local attachments = cb.attachments or {}
				local attachmentArray = vk.PipelineColorBlendAttachmentStateArray(math.max(#attachments, 1))
				for j, att in ipairs(attachments) do
					attachmentArray[j - 1].blendEnable = att.blendEnable and 1 or 0
					attachmentArray[j - 1].srcColorBlendFactor = att.srcColorBlendFactor or 0
					attachmentArray[j - 1].dstColorBlendFactor = att.dstColorBlendFactor or 0
					attachmentArray[j - 1].colorBlendOp = att.colorBlendOp or 0
					attachmentArray[j - 1].srcAlphaBlendFactor = att.srcAlphaBlendFactor or 0
					attachmentArray[j - 1].dstAlphaBlendFactor = att.dstAlphaBlendFactor or 0
					attachmentArray[j - 1].alphaBlendOp = att.alphaBlendOp or 0
					attachmentArray[j - 1].colorWriteMask = att.colorWriteMask or 0xF
				end

				colorBlendState = vk.PipelineColorBlendStateCreateInfo()
				colorBlendState.logicOpEnable = cb.logicOpEnable and 1 or 0
				colorBlendState.logicOp = cb.logicOp or 0
				colorBlendState.attachmentCount = #attachments
				colorBlendState.pAttachments = attachmentArray
			end

			---@type VkPipelineDynamicStateCreateInfo?
			local dynamicState = nil
			if info.dynamicState then
				local ds = info.dynamicState.dynamicStates
				local stateArray = ffi.new("int32_t[?]", #ds, ds)
				dynamicState = vk.PipelineDynamicStateCreateInfo()
				dynamicState.dynamicStateCount = #ds
				dynamicState.pDynamicStates = stateArray
			end

			infoArray[i - 1].stageCount = stageCount
			infoArray[i - 1].pStages = stages
			infoArray[i - 1].pVertexInputState = vertexInputState
			infoArray[i - 1].pInputAssemblyState = inputAssemblyState
			infoArray[i - 1].pViewportState = viewportState
			infoArray[i - 1].pRasterizationState = rasterizationState
			infoArray[i - 1].pMultisampleState = multisampleState
			infoArray[i - 1].pDepthStencilState = depthStencilState
			infoArray[i - 1].pColorBlendState = colorBlendState
			infoArray[i - 1].pDynamicState = dynamicState
			infoArray[i - 1].layout = info.layout
			infoArray[i - 1].renderPass = info.renderPass
			infoArray[i - 1].subpass = info.subpass or 0
		end

		local pipelines = vk.PipelineArray(count)
		local result = self.v1_0.vkCreateGraphicsPipelines(self.handle, pipelineCache or vk.NULL, count, infoArray,
			allocator,
			pipelines)
		if result ~= 0 then
			error("Failed to create Vulkan graphics pipelines, error code: " .. tostring(result))
		end

		local pipelineList = {}
		for i = 0, count - 1 do
			pipelineList[i + 1] = pipelines[i]
		end
		return pipelineList
	end

	local pipeline = vk.PipelineArray(1)

	---@param pipelineCache VkPipelineCache?
	---@param info vk.ComputePipelineCreateInfo
	---@param allocator ffi.cdata*?
	---@return VkPipeline
	function Device:createComputePipeline(pipelineCache, info, allocator)
		local createInfo = vk.ComputePipelineCreateInfo()
		local stage = vk.PipelineShaderStageCreateInfo()
		stage.stage = info.stage.stage
		stage.module = info.stage.module
		stage.pName = info.stage.name or "main"
		ffi.copy(createInfo.stage, stage, assert(ffi.sizeof(stage)))
		createInfo.layout = info.layout
		local result = self.v1_0.vkCreateComputePipelines(self.handle, pipelineCache or vk.NULL, 1, createInfo, allocator,
			pipeline)
		if result ~= 0 then
			error("Failed to create Vulkan compute pipeline, error code: " .. tostring(result))
		end
		return pipeline[0]
	end

	---@param pipeline VkPipeline
	---@param allocator ffi.cdata*?
	function Device:destroyPipeline(pipeline, allocator)
		self.v1_0.vkDestroyPipeline(self.handle, pipeline, allocator)
	end

	---@param pipelineLayout VkPipelineLayout
	---@param allocator ffi.cdata*?
	function Device:destroyPipelineLayout(pipelineLayout, allocator)
		self.v1_0.vkDestroyPipelineLayout(self.handle, pipelineLayout, allocator)
	end

	---@class vk.AttachmentDescription
	---@field format vk.Format
	---@field samples vk.SampleCountFlagBits?
	---@field loadOp vk.AttachmentLoadOp
	---@field storeOp vk.AttachmentStoreOp
	---@field stencilLoadOp vk.AttachmentLoadOp?
	---@field stencilStoreOp vk.AttachmentStoreOp?
	---@field initialLayout vk.ImageLayout
	---@field finalLayout vk.ImageLayout

	---@class vk.AttachmentReference
	---@field attachment number
	---@field layout vk.ImageLayout

	---@class vk.SubpassDescription
	---@field pipelineBindPoint vk.PipelineBindPoint
	---@field inputAttachments vk.AttachmentReference[]?
	---@field colorAttachments vk.AttachmentReference[]?
	---@field resolveAttachments vk.AttachmentReference[]?
	---@field depthStencilAttachment vk.AttachmentReference?
	---@field preserveAttachments number[]?

	---@class vk.SubpassDependency
	---@field srcSubpass number
	---@field dstSubpass number
	---@field srcStageMask vk.PipelineStageFlagBits
	---@field dstStageMask vk.PipelineStageFlagBits
	---@field srcAccessMask vk.AccessFlags?
	---@field dstAccessMask vk.AccessFlags?
	---@field dependencyFlags number?

	---@class vk.RenderPassCreateInfo
	---@field attachments vk.AttachmentDescription[]?
	---@field subpasses vk.SubpassDescription[]
	---@field dependencies vk.SubpassDependency[]?

	local renderPass = vk.RenderPassArray(1)

	---@param info vk.RenderPassCreateInfo
	---@param allocator ffi.cdata*?
	---@return VkRenderPass
	function Device:createRenderPass(info, allocator)
		local attachments = info.attachments or {}
		local subpasses = info.subpasses
		local dependencies = info.dependencies or {}

		local attachmentArray = vk.AttachmentDescriptionArray(math.max(#attachments, 1))
		for i, att in ipairs(attachments) do
			attachmentArray[i - 1].format = att.format
			attachmentArray[i - 1].samples = att.samples or 1
			attachmentArray[i - 1].loadOp = att.loadOp
			attachmentArray[i - 1].storeOp = att.storeOp
			attachmentArray[i - 1].stencilLoadOp = att.stencilLoadOp or 0
			attachmentArray[i - 1].stencilStoreOp = att.stencilStoreOp or 0
			attachmentArray[i - 1].initialLayout = att.initialLayout
			attachmentArray[i - 1].finalLayout = att.finalLayout
		end

		local subpassArray = vk.SubpassDescriptionArray(#subpasses)
		local refArrays = {}
		for i, sub in ipairs(subpasses) do
			subpassArray[i - 1].pipelineBindPoint = sub.pipelineBindPoint

			local colorAtts = sub.colorAttachments or {}
			if #colorAtts > 0 then
				local colorRefArray = vk.AttachmentReferenceArray(#colorAtts)
				for j, ref in ipairs(colorAtts) do
					colorRefArray[j - 1].attachment = ref.attachment
					colorRefArray[j - 1].layout = ref.layout
				end
				subpassArray[i - 1].colorAttachmentCount = #colorAtts
				subpassArray[i - 1].pColorAttachments = colorRefArray
				refArrays[#refArrays + 1] = colorRefArray
			end

			local inputAtts = sub.inputAttachments or {}
			if #inputAtts > 0 then
				local inputRefArray = vk.AttachmentReferenceArray(#inputAtts)
				for j, ref in ipairs(inputAtts) do
					inputRefArray[j - 1].attachment = ref.attachment
					inputRefArray[j - 1].layout = ref.layout
				end
				subpassArray[i - 1].inputAttachmentCount = #inputAtts
				subpassArray[i - 1].pInputAttachments = inputRefArray
				refArrays[#refArrays + 1] = inputRefArray
			end

			local resolveAtts = sub.resolveAttachments or {}
			if #resolveAtts > 0 then
				local resolveRefArray = vk.AttachmentReferenceArray(#resolveAtts)
				for j, ref in ipairs(resolveAtts) do
					resolveRefArray[j - 1].attachment = ref.attachment
					resolveRefArray[j - 1].layout = ref.layout
				end
				subpassArray[i - 1].pResolveAttachments = resolveRefArray
				refArrays[#refArrays + 1] = resolveRefArray
			end

			if sub.depthStencilAttachment then
				local depthRef = vk.AttachmentReference()
				depthRef.attachment = sub.depthStencilAttachment.attachment
				depthRef.layout = sub.depthStencilAttachment.layout
				subpassArray[i - 1].pDepthStencilAttachment = depthRef
				refArrays[#refArrays + 1] = depthRef
			end

			local preserveAtts = sub.preserveAttachments or {}
			if #preserveAtts > 0 then
				local preserveArray = ffi.new("uint32_t[?]", #preserveAtts, preserveAtts)
				subpassArray[i - 1].preserveAttachmentCount = #preserveAtts
				subpassArray[i - 1].pPreserveAttachments = preserveArray
				refArrays[#refArrays + 1] = preserveArray
			end
		end

		local dependencyArray = vk.SubpassDependencyArray(math.max(#dependencies, 1))
		for i, dep in ipairs(dependencies) do
			dependencyArray[i - 1].srcSubpass = dep.srcSubpass
			dependencyArray[i - 1].dstSubpass = dep.dstSubpass
			dependencyArray[i - 1].srcStageMask = dep.srcStageMask
			dependencyArray[i - 1].dstStageMask = dep.dstStageMask
			dependencyArray[i - 1].srcAccessMask = dep.srcAccessMask or 0
			dependencyArray[i - 1].dstAccessMask = dep.dstAccessMask or 0
			dependencyArray[i - 1].dependencyFlags = dep.dependencyFlags or 0
		end

		local createInfo = vk.RenderPassCreateInfo({
			attachmentCount = #attachments,
			pAttachments = attachmentArray,
			subpassCount = #subpasses,
			pSubpasses = subpassArray,
			dependencyCount = #dependencies,
			pDependencies = dependencyArray
		})

		local result = self.v1_0.vkCreateRenderPass(self.handle, createInfo, allocator, renderPass)
		if result ~= 0 then
			error("Failed to create Vulkan render pass, error code: " .. tostring(result))
		end
		return renderPass[0]
	end

	local imageView = vk.ImageViewArray(1)

	---@param info VkImageViewCreateInfo
	---@param allocator ffi.cdata*?
	---@return VkImageView
	function Device:createImageView(info, allocator)
		local result = self.v1_0.vkCreateImageView(self.handle, vk.ImageViewCreateInfo(info), allocator, imageView)
		if result ~= 0 then
			error("Failed to create Vulkan image view, error code: " .. tostring(result))
		end
		return imageView[0]
	end

	local framebuffer = vk.FramebufferArray(1)

	---@param info VkFramebufferCreateInfo
	---@param allocator ffi.cdata*?
	---@return VkFramebuffer
	function Device:createFramebuffer(info, allocator)
		local result = self.v1_0.vkCreateFramebuffer(self.handle, vk.FramebufferCreateInfo(info), allocator, framebuffer)
		if result ~= 0 then
			error("Failed to create Vulkan framebuffer, error code: " .. tostring(result))
		end
		return framebuffer[0]
	end

	local commandPool = vk.CommandPoolArray(1)

	---@param info VkCommandPoolCreateInfo
	---@param allocator ffi.cdata*?
	---@return VkCommandPool
	function Device:createCommandPool(info, allocator)
		local result = self.v1_0.vkCreateCommandPool(self.handle, vk.CommandPoolCreateInfo(info), allocator, commandPool)
		if result ~= 0 then
			error("Failed to create Vulkan command pool, error code: " .. tostring(result))
		end
		return commandPool[0]
	end

	---@param buffer VkBuffer
	---@return VkMemoryRequirements
	function Device:getBufferMemoryRequirements(buffer)
		local memRequirements = vk.MemoryRequirements()
		self.v1_0.vkGetBufferMemoryRequirements(self.handle, buffer, memRequirements)
		return memRequirements
	end

	---@param image VkImage
	---@return VkMemoryRequirements
	function Device:getImageMemoryRequirements(image)
		local memRequirements = vk.MemoryRequirements()
		self.v1_0.vkGetImageMemoryRequirements(self.handle, image, memRequirements)
		return memRequirements
	end

	local image = vk.ImageArray(1)

	---@param info VkImageCreateInfo
	---@param allocator ffi.cdata*?
	---@return VkImage
	function Device:createImage(info, allocator)
		local result = self.v1_0.vkCreateImage(self.handle, vk.ImageCreateInfo(info), allocator, image)
		if result ~= 0 then
			error("Failed to create Vulkan image, error code: " .. tostring(result))
		end
		return image[0]
	end

	---@param image VkImage
	---@param memory VkDeviceMemory
	---@param memoryOffset VkDeviceSize
	function Device:bindImageMemory(image, memory, memoryOffset)
		local result = self.v1_0.vkBindImageMemory(self.handle, image, memory, memoryOffset)
		if result ~= 0 then
			error("Failed to bind image memory, error code: " .. tostring(result))
		end
	end

	local sampler = vk.SamplerArray(1)

	---@param createInfo VkSamplerCreateInfo
	---@param allocator ffi.cdata*?
	---@return VkSampler
	function Device:createSampler(createInfo, allocator)
		local info = vk.SamplerCreateInfo(createInfo)
		local result = self.v1_0.vkCreateSampler(self.handle, info, allocator, sampler)
		if result ~= 0 then
			error("Failed to create Vulkan sampler, error code: " .. tostring(result))
		end
		return sampler[0]
	end

	---@param sampler VkSampler
	---@param allocator ffi.cdata*?
	function Device:destroySampler(sampler, allocator)
		self.v1_0.vkDestroySampler(self.handle, sampler, allocator)
	end

	---@param imageView VkImageView
	---@param allocator ffi.cdata*?
	function Device:destroyImageView(imageView, allocator)
		self.v1_0.vkDestroyImageView(self.handle, imageView, allocator)
	end

	---@param image VkImage
	---@param allocator ffi.cdata*?
	function Device:destroyImage(image, allocator)
		self.v1_0.vkDestroyImage(self.handle, image, allocator)
	end

	---@param renderPass VkRenderPass
	---@param allocator ffi.cdata*?
	function Device:destroyRenderPass(renderPass, allocator)
		self.v1_0.vkDestroyRenderPass(self.handle, renderPass, allocator)
	end

	---@param framebuffer VkFramebuffer
	---@param allocator ffi.cdata*?
	function Device:destroyFramebuffer(framebuffer, allocator)
		self.v1_0.vkDestroyFramebuffer(self.handle, framebuffer, allocator)
	end

	---@param commandPool VkCommandPool
	---@param allocator ffi.cdata*?
	function Device:destroyCommandPool(commandPool, allocator)
		self.v1_0.vkDestroyCommandPool(self.handle, commandPool, allocator)
	end

	---@param shaderModule VkShaderModule
	---@param allocator ffi.cdata*?
	function Device:destroyShaderModule(shaderModule, allocator)
		self.v1_0.vkDestroyShaderModule(self.handle, shaderModule, allocator)
	end

	---@param fence VkFence
	---@param allocator ffi.cdata*?
	function Device:destroyFence(fence, allocator)
		self.v1_0.vkDestroyFence(self.handle, fence, allocator)
	end

	---@param semaphore VkSemaphore
	---@param allocator ffi.cdata*?
	function Device:destroySemaphore(semaphore, allocator)
		self.v1_0.vkDestroySemaphore(self.handle, semaphore, allocator)
	end

	---@param memory VkDeviceMemory
	---@param allocator ffi.cdata*?
	function Device:freeMemory(memory, allocator)
		self.v1_0.vkFreeMemory(self.handle, memory, allocator)
	end

	---@param commandPool VkCommandPool
	---@param flags vk.CommandPoolResetFlagBits?
	function Device:resetCommandPool(commandPool, flags)
		local result = self.v1_0.vkResetCommandPool(self.handle, commandPool, flags or 0)
		if result ~= 0 then
			error("Failed to reset command pool, error code: " .. tostring(result))
		end
	end

	---@param commandBuffer VkCommandBuffer
	---@param flags vk.CommandBufferResetFlagBits?
	function Device:resetCommandBuffer(commandBuffer, flags)
		local result = self.v1_0.vkResetCommandBuffer(commandBuffer, flags or 0)
		if result ~= 0 then
			error("Failed to reset command buffer, error code: " .. tostring(result))
		end
	end

	local memory = vk.DeviceMemoryArray(1)

	---@param info VkMemoryAllocateInfo
	---@param allocator ffi.cdata*?
	---@return VkDeviceMemory
	function Device:allocateMemory(info, allocator)
		local allocInfo = vk.MemoryAllocateInfo(info)
		local result = self.v1_0.vkAllocateMemory(self.handle, allocInfo, allocator, memory)
		if result ~= 0 then
			error("Failed to allocate Vulkan memory, error code: " .. tostring(result))
		end
		return memory[0]
	end

	---@param buffer VkBuffer
	---@param memory VkDeviceMemory
	---@param memoryOffset VkDeviceSize
	function Device:bindBufferMemory(buffer, memory, memoryOffset)
		local result = self.v1_0.vkBindBufferMemory(self.handle, buffer, memory, memoryOffset)
		if result ~= 0 then
			error("Failed to bind buffer memory, error code: " .. tostring(result))
		end
	end

	---@param memory VkDeviceMemory
	---@param offset number
	---@param size number
	---@param flags number?
	---@return ffi.cdata*
	function Device:mapMemory(memory, offset, size, flags)
		local data = ffi.new("void*[1]")
		local result = self.v1_0.vkMapMemory(self.handle, memory, offset, size, flags or 0, data)
		if result ~= 0 then
			error("Failed to map memory, error code: " .. tostring(result))
		end
		return data[0]
	end

	---@param memory VkDeviceMemory
	function Device:unmapMemory(memory)
		self.v1_0.vkUnmapMemory(self.handle, memory)
	end

	local layout = vk.DescriptorSetLayoutArray(1)

	---@param info VkDescriptorSetLayoutCreateInfo
	---@param allocator ffi.cdata*?
	---@return VkDescriptorSetLayout
	function Device:createDescriptorSetLayout(info, allocator)
		local result = self.v1_0.vkCreateDescriptorSetLayout(self.handle, vk.DescriptorSetLayoutCreateInfo(info), allocator, layout)
		if result ~= 0 then
			error("Failed to create Vulkan descriptor set layout, error code: " .. tostring(result))
		end
		return layout[0]
	end

	local pool = vk.DescriptorPoolArray(1)

	---@param info VkDescriptorPoolCreateInfo
	---@param allocator ffi.cdata*?
	---@return VkDescriptorPool
	function Device:createDescriptorPool(info, allocator)
		local result = self.v1_0.vkCreateDescriptorPool(self.handle, vk.DescriptorPoolCreateInfo(info), allocator, pool)
		if result ~= 0 then
			error("Failed to create Vulkan descriptor pool, error code: " .. tostring(result))
		end
		return pool[0]
	end

	---@param layout VkDescriptorSetLayout
	---@param allocator ffi.cdata*?
	function Device:destroyDescriptorSetLayout(layout, allocator)
		self.v1_0.vkDestroyDescriptorSetLayout(self.handle, layout, allocator)
	end

	---@param pool VkDescriptorPool
	---@param allocator ffi.cdata*?
	function Device:destroyDescriptorPool(pool, allocator)
		self.v1_0.vkDestroyDescriptorPool(self.handle, pool, allocator)
	end

	---@param info VkDescriptorSetAllocateInfo
	---@return VkDescriptorSet[]
	function Device:allocateDescriptorSets(info)
		local allocInfo = vk.DescriptorSetAllocateInfo(info)
		local descriptorSets = vk.DescriptorSetArray(allocInfo.descriptorSetCount)

		local result = self.v1_0.vkAllocateDescriptorSets(self.handle, allocInfo, descriptorSets)
		if result ~= 0 then
			error("Failed to allocate Vulkan descriptor sets, error code: " .. tostring(result))
		end

		local sets = {}
		for i = 0, allocInfo.descriptorSetCount - 1 do
			sets[i + 1] = descriptorSets[i]
		end
		return sets
	end

	--- Hands descriptor sets back to the pool they came from, which is what a pool made
	--- with FREE_DESCRIPTOR_SET is for: how many sets a pool holds is fixed when it is
	--- made, so a program that makes one per texture runs out of sets rather than out of
	--- memory.
	---@param pool VkDescriptorPool
	---@param sets VkDescriptorSet[]
	---@param allocator ffi.cdata*?
	function Device:freeDescriptorSets(pool, sets, allocator)
		local count = #sets

		if count == 0 then
			return
		end

		local array = vk.DescriptorSetArray(count)
		for index, set in ipairs(sets) do
			array[index - 1] = set
		end

		local result = self.v1_0.vkFreeDescriptorSets(self.handle, pool, count, array)
		if result ~= 0 then
			error("Failed to free Vulkan descriptor sets, error code: " .. tostring(result))
		end
	end

	---@param count number
	---@param writes VkWriteDescriptorSet[]
	function Device:updateDescriptorSets(count, writes)
		self.v1_0.vkUpdateDescriptorSets(self.handle, count, writes, 0, nil)
	end

	---@param info VkCommandBufferAllocateInfo
	---@return VkCommandBuffer[]
	function Device:allocateCommandBuffers(info)
		local allocInfo = vk.CommandBufferAllocateInfo(info)
		local commandBuffers = vk.CommandBufferArray(allocInfo.commandBufferCount)

		local result = self.v1_0.vkAllocateCommandBuffers(self.handle, allocInfo, commandBuffers)
		if result ~= 0 then
			error("Failed to allocate Vulkan command buffers, error code: " .. tostring(result))
		end

		local commandBufferList = {}
		for i = 0, allocInfo.commandBufferCount - 1 do
			commandBufferList[i + 1] = commandBuffers[i]
		end
		return commandBufferList
	end

	---@param commandBuffer VkCommandBuffer
	---@param info VkCommandBufferBeginInfo
	function Device:beginCommandBuffer(commandBuffer, info)
		local result = self.v1_0.vkBeginCommandBuffer(commandBuffer, info)
		if result ~= 0 then
			error("Failed to begin Vulkan command buffer, error code: " .. tostring(result))
		end
	end

	---@param commandBuffer VkCommandBuffer
	function Device:endCommandBuffer(commandBuffer)
		local result = self.v1_0.vkEndCommandBuffer(commandBuffer)
		if result ~= 0 then
			error("Failed to end Vulkan command buffer, error code: " .. tostring(result))
		end
	end

	---@param commandBuffer VkCommandBuffer
	---@param info VkRenderPassBeginInfo
	---@param contents vk.SubpassContents
	function Device:cmdBeginRenderPass(commandBuffer, info, contents)
		self.v1_0.vkCmdBeginRenderPass(commandBuffer, info, contents)
	end

	---@param commandBuffer VkCommandBuffer
	function Device:cmdEndRenderPass(commandBuffer)
		self.v1_0.vkCmdEndRenderPass(commandBuffer)
	end

	---@param commandBuffer VkCommandBuffer
	---@param pipelineBindPoint vk.PipelineBindPoint
	---@param pipeline VkPipeline
	function Device:cmdBindPipeline(commandBuffer, pipelineBindPoint, pipeline)
		self.v1_0.vkCmdBindPipeline(commandBuffer, pipelineBindPoint, pipeline)
	end

	---@param commandBuffer VkCommandBuffer
	---@param pipelineBindPoint vk.PipelineBindPoint
	---@param layout VkPipelineLayout
	---@param firstSet number
	---@param descriptorSetCount number
	---@param descriptorSets VkDescriptorSet[]
	---@param dynamicOffsetCount number
	---@param dynamicOffsets ffi.cdata*?
	function Device:cmdBindDescriptorSets(commandBuffer, pipelineBindPoint, layout, firstSet, descriptorSetCount, descriptorSets, dynamicOffsetCount, dynamicOffsets)
		self.v1_0.vkCmdBindDescriptorSets(commandBuffer, pipelineBindPoint, layout, firstSet, descriptorSetCount, descriptorSets, dynamicOffsetCount, dynamicOffsets)
	end

	---@param commandBuffer VkCommandBuffer
	---@param vertexCount number
	---@param instanceCount number
	---@param firstVertex number
	---@param firstInstance number
	function Device:cmdDraw(commandBuffer, vertexCount, instanceCount, firstVertex, firstInstance)
		self.v1_0.vkCmdDraw(commandBuffer, vertexCount, instanceCount, firstVertex, firstInstance)
	end

	---@param commandBuffer VkCommandBuffer
	---@param dstBuffer VkBuffer
	---@param dstOffset VkDeviceSize
	---@param dataSize VkDeviceSize
	---@param pData ffi.cdata*
	function Device:cmdUpdateBuffer(commandBuffer, dstBuffer, dstOffset, dataSize, pData)
		self.v1_0.vkCmdUpdateBuffer(commandBuffer, dstBuffer, dstOffset, dataSize, pData)
	end

	---@param commandBuffer VkCommandBuffer
	---@param srcBuffer VkBuffer
	---@param dstImage VkImage
	---@param dstImageLayout vk.ImageLayout
	---@param regionCount number
	---@param pRegions ffi.cdata*
	function Device:cmdCopyBufferToImage(commandBuffer, srcBuffer, dstImage, dstImageLayout, regionCount, pRegions)
		self.v1_0.vkCmdCopyBufferToImage(commandBuffer, srcBuffer, dstImage, dstImageLayout, regionCount, pRegions)
	end

	---@param commandBuffer VkCommandBuffer
	---@param srcImage VkImage
	---@param srcImageLayout vk.ImageLayout
	---@param dstBuffer VkBuffer
	---@param regionCount number
	---@param pRegions ffi.cdata*
	function Device:cmdCopyImageToBuffer(commandBuffer, srcImage, srcImageLayout, dstBuffer, regionCount, pRegions)
		self.v1_0.vkCmdCopyImageToBuffer(commandBuffer, srcImage, srcImageLayout, dstBuffer, regionCount, pRegions)
	end

	---@param commandBuffer VkCommandBuffer
	---@param srcBuffer VkBuffer
	---@param dstBuffer VkBuffer
	---@param regionCount number
	---@param pRegions ffi.cdata*
	function Device:cmdCopyBuffer(commandBuffer, srcBuffer, dstBuffer, regionCount, pRegions)
		self.v1_0.vkCmdCopyBuffer(commandBuffer, srcBuffer, dstBuffer, regionCount, pRegions)
	end

	---@param commandBuffer VkCommandBuffer
	---@param groupCountX number
	---@param groupCountY number
	---@param groupCountZ number
	function Device:cmdDispatch(commandBuffer, groupCountX, groupCountY, groupCountZ)
		self.v1_0.vkCmdDispatch(commandBuffer, groupCountX, groupCountY, groupCountZ)
	end

	---@param commandBuffer VkCommandBuffer
	---@param srcStageMask vk.PipelineStageFlagBits
	---@param dstStageMask vk.PipelineStageFlagBits
	---@param imageMemoryBarrierCount number
	---@param pImageMemoryBarriers ffi.cdata*?
	---@param memoryBarrierCount number?
	---@param pMemoryBarriers ffi.cdata*?
	function Device:cmdPipelineBarrier(commandBuffer, srcStageMask, dstStageMask, imageMemoryBarrierCount, pImageMemoryBarriers, memoryBarrierCount, pMemoryBarriers)
		self.v1_0.vkCmdPipelineBarrier(commandBuffer, srcStageMask, dstStageMask, 0, memoryBarrierCount or 0, pMemoryBarriers, 0, nil, imageMemoryBarrierCount, pImageMemoryBarriers)
	end

	---@param count number
	---@param fences ffi.ptr<VkFence>
	---@param waitAll boolean
	---@param timeout number
	function Device:waitForFences(count, fences, waitAll, timeout)
		local result = self.v1_0.vkWaitForFences(self.handle, count, fences, waitAll and 1 or 0, timeout)
		if result ~= 0 then
			error("Failed to wait for fences, error code: " .. tostring(result))
		end
	end

	---@param count number
	---@param fences ffi.ptr<VkFence>
	function Device:resetFences(count, fences)
		local result = self.v1_0.vkResetFences(self.handle, count, fences)
		if result ~= 0 then
			error("Failed to reset fences, error code: " .. tostring(result))
		end
	end

	---@param commandBuffer VkCommandBuffer
	---@param firstViewport number
	---@param viewportCount number
	---@param pViewports ffi.cdata*
	function Device:cmdSetViewport(commandBuffer, firstViewport, viewportCount, pViewports)
		self.v1_0.vkCmdSetViewport(commandBuffer, firstViewport, viewportCount, pViewports)
	end

	---@param commandBuffer VkCommandBuffer
	---@param firstScissor number
	---@param scissorCount number
	---@param pScissors ffi.cdata*
	function Device:cmdSetScissor(commandBuffer, firstScissor, scissorCount, pScissors)
		self.v1_0.vkCmdSetScissor(commandBuffer, firstScissor, scissorCount, pScissors)
	end

	---@param commandBuffer VkCommandBuffer
	---@param firstBinding number
	---@param bindingCount number
	---@param pBuffers ffi.cdata*
	---@param pOffsets ffi.cdata*
	function Device:cmdBindVertexBuffers(commandBuffer, firstBinding, bindingCount, pBuffers, pOffsets)
		self.v1_0.vkCmdBindVertexBuffers(commandBuffer, firstBinding, bindingCount, pBuffers, pOffsets)
	end

	---@param commandBuffer VkCommandBuffer
	---@param buffer VkBuffer
	---@param offset number
	---@param indexType number
	function Device:cmdBindIndexBuffer(commandBuffer, buffer, offset, indexType)
		self.v1_0.vkCmdBindIndexBuffer(commandBuffer, buffer, offset, indexType)
	end

	---@param commandBuffer VkCommandBuffer
	---@param indexCount number
	---@param instanceCount number
	---@param firstIndex number
	---@param vertexOffset number
	---@param firstInstance number
	function Device:cmdDrawIndexed(commandBuffer, indexCount, instanceCount, firstIndex, vertexOffset, firstInstance)
		self.v1_0.vkCmdDrawIndexed(commandBuffer, indexCount, instanceCount, firstIndex, vertexOffset, firstInstance)
	end

	--- Issue `drawCount` indexed draws recorded in `buffer`, starting `offset`
	--- bytes in and reading one command every `stride` bytes.
	---
	--- Every draw in the call shares the bound vertex buffers and index buffer,
	--- so the commands select their geometry through firstIndex and
	--- vertexOffset rather than by rebinding.
	---@param commandBuffer VkCommandBuffer
	---@param buffer VkBuffer
	---@param offset VkDeviceSize
	---@param drawCount number
	---@param stride number
	function Device:cmdDrawIndexedIndirect(commandBuffer, buffer, offset, drawCount, stride)
		self.v1_0.vkCmdDrawIndexedIndirect(commandBuffer, buffer, offset, drawCount, stride)
	end

	---@param commandBuffer VkCommandBuffer
	---@param layout VkPipelineLayout
	---@param stageFlags vk.ShaderStageFlagBits
	---@param offset number
	---@param size number
	---@param pValues ffi.cdata*
	function Device:cmdPushConstants(commandBuffer, layout, stageFlags, offset, size, pValues)
		self.v1_0.vkCmdPushConstants(commandBuffer, layout, stageFlags, offset, size, pValues)
	end

	---@param queue VkQueue
	---@param count number
	---@param submits VkSubmitInfo[]
	---@param fence number?
	function Device:queueSubmit(queue, count, submits, fence)
		local result = self.v1_0.vkQueueSubmit(queue, count, submits, fence or 0)
		if result ~= 0 then
			error("Failed to submit to Vulkan queue, error code: " .. tostring(result))
		end
	end

	---@param queue VkQueue
	function Device:queueWaitIdle(queue)
		local result = self.v1_0.vkQueueWaitIdle(queue)
		if result ~= 0 then
			error("Failed to wait for Vulkan queue idle, error code: " .. tostring(result))
		end
	end

	local queue = vk.QueueArray(1)

	---@param queueFamilyIndex number
	---@param queueIndex number
	---@return VkQueue
	function Device:getDeviceQueue(queueFamilyIndex, queueIndex)
		self.v1_0.vkGetDeviceQueue(self.handle, queueFamilyIndex, queueIndex, queue)
		return queue[0]
	end

	local semaphore = vk.SemaphoreArray(1)

	---@param info VkSemaphoreCreateInfo
	---@param allocator ffi.cdata*?
	---@return VkSemaphore
	function Device:createSemaphore(info, allocator)
		local result = self.v1_0.vkCreateSemaphore(self.handle, vk.SemaphoreCreateInfo(info), allocator, semaphore)
		if result ~= 0 then
			error("Failed to create Vulkan semaphore, error code: " .. tostring(result))
		end
		return semaphore[0]
	end

	local fence = vk.FenceArray(1)

	---@param info VkFenceCreateInfo
	---@param allocator ffi.cdata*?
	---@return VkFence
	function Device:createFence(info, allocator)
		local result = self.v1_0.vkCreateFence(self.handle, vk.FenceCreateInfo(info), allocator, fence)
		if result ~= 0 then
			error("Failed to create Vulkan fence, error code: " .. tostring(result))
		end
		return fence[0]
	end

	---@param swapchain VkSwapchainKHR
	---@param allocator ffi.cdata*?
	function Device:destroySwapchainKHR(swapchain, allocator)
		self.v1_0.vkDestroySwapchainKHR(self.handle, swapchain, allocator)
	end

	local swapchain = vk.SwapchainKHRArray(1)

	---@param info VkSwapchainCreateInfoKHR
	---@param allocator ffi.cdata*?
	---@return VkSwapchainKHR
	function Device:createSwapchainKHR(info, allocator)
		local result = self.v1_0.vkCreateSwapchainKHR(self.handle, info, allocator, swapchain)
		if result ~= 0 then
			error("Failed to create Vulkan swapchain, error code: " .. tostring(result))
		end

		return swapchain[0]
	end

	local count = ffi.new("uint32_t[1]")

	---@param swapchain VkSwapchainKHR
	---@return VkImage[]
	function Device:getSwapchainImagesKHR(swapchain)
		local result = self.v1_0.vkGetSwapchainImagesKHR(self.handle, swapchain, count, nil)
		if result ~= 0 then
			error("Failed to get swapchain image count, error code: " .. tostring(result))
		end

		local images = vk.ImageArray(count[0])
		result = self.v1_0.vkGetSwapchainImagesKHR(self.handle, swapchain, count, images)
		if result ~= 0 then
			error("Failed to get swapchain images, error code: " .. tostring(result))
		end

		local imageTable = {}
		for i = 0, count[0] - 1 do
			imageTable[i + 1] = images[i]
		end

		return imageTable
	end

	local imageIndex = ffi.new("uint32_t[1]")

	---@param swapchain VkSwapchainKHR
	---@param timeout number
	---@param semaphore VkSemaphore?
	---@param fence VkFence?
	---@return vk.Result result
	---@return number imageIndex
	function Device:acquireNextImageKHR(swapchain, timeout, semaphore, fence)
		return self.v1_0.vkAcquireNextImageKHR(self.handle, swapchain, timeout, semaphore or 0, fence or 0, imageIndex), imageIndex[0]
	end

	do
		local swapchains = vk.SwapchainKHRArray(1)
		local imageIndices = ffi.new("uint32_t[1]")
		local semaphores = vk.SemaphoreArray(1)

		local info = vk.PresentInfoKHR()
		info.swapchainCount = 1
		info.pSwapchains = swapchains
		info.pImageIndices = imageIndices

		local presentIds = ffi.new("uint64_t[1]")
		local idInfo = vk.PresentIdKHR()
		idInfo.swapchainCount = 1
		idInfo.pPresentIds = presentIds

		---@param queue VkQueue
		---@param handle VkSwapchainKHR
		---@param imageIndex number
		---@param waitSemaphore VkSemaphore?
		---@param presentId number? # The number this present is, which a wait can name it by
		---@return vk.Result result
		function Device:queuePresentKHR(queue, handle, imageIndex, waitSemaphore, presentId)
			swapchains[0] = handle
			imageIndices[0] = imageIndex
			if waitSemaphore then
				semaphores[0] = waitSemaphore
				info.pWaitSemaphores = semaphores
				info.waitSemaphoreCount = 1
			else
				info.waitSemaphoreCount = 0
			end

			if presentId then
				presentIds[0] = presentId
				info.pNext = idInfo
			else
				info.pNext = nil
			end

			return self.v1_0.vkQueuePresentKHR(queue, info)
		end
	end

	---@param swapchain VkSwapchainKHR
	---@param presentId number
	---@param timeout number? # Nanoseconds, or endless
	---@return vk.Result result
	function Device:waitForPresentKHR(swapchain, presentId, timeout)
		return self.v1_0.vkWaitForPresentKHR(self.handle, swapchain, presentId, timeout or 0xFFFFFFFFFFFFFFFF)
	end

	local freeCommandBuffer = ffi.new("VkCommandBuffer[1]")

	---@param pool VkCommandPool
	---@param commandBuffer VkCommandBuffer
	function Device:freeCommandBuffers(pool, commandBuffer)
		freeCommandBuffer[0] = commandBuffer
		self.v1_0.vkFreeCommandBuffers(self.handle, pool, 1, freeCommandBuffer)
	end

	---@class vk.Device.Fns
	---@field vkCreateBuffer fun(device: VkDevice, info: ffi.cdata*, allocator: ffi.cdata*?, buffer: ffi.cdata*): VkResult
	---@field vkDestroyBuffer fun(device: VkDevice, buffer: VkBuffer, allocator: ffi.cdata*?)
	---@field vkCreateShaderModule fun(device: VkDevice, info: ffi.cdata*, allocator: ffi.cdata*?, shaderModule: ffi.cdata*): VkResult
	---@field vkCreatePipelineLayout fun(device: VkDevice, info: VkPipelineLayoutCreateInfo, allocator: ffi.cdata*?, pipelineLayout: ffi.cdata*): VkResult
	---@field vkCreateGraphicsPipelines fun(device: VkDevice, pipelineCache: VkPipelineCache, count: number, infos: ffi.cdata*, allocator: ffi.cdata*?, pipelines: ffi.cdata*): VkResult
	---@field vkCreateRenderPass fun(device: VkDevice, info: ffi.cdata*, allocator: ffi.cdata*?, renderPass: ffi.cdata*): VkResult
	---@field vkCreateImageView fun(device: VkDevice, info: ffi.cdata*, allocator: ffi.cdata*?, imageView: ffi.cdata*): VkResult
	---@field vkCreateFramebuffer fun(device: VkDevice, info: ffi.cdata*, allocator: ffi.cdata*?, framebuffer: ffi.cdata*): VkResult
	---@field vkGetBufferMemoryRequirements fun(device: VkDevice, buffer: VkBuffer, memRequirements: ffi.cdata*)
	---@field vkGetImageMemoryRequirements fun(device: VkDevice, image: VkImage, memRequirements: ffi.cdata*)
	---@field vkCreateImage fun(device: VkDevice, info: ffi.cdata*, allocator: ffi.cdata*?, image: ffi.cdata*): VkResult
	---@field vkBindImageMemory fun(device: VkDevice, image: VkImage, memory: VkDeviceMemory, offset: number): VkResult
	---@field vkAllocateMemory fun(device: VkDevice, info: ffi.cdata*, allocator: ffi.cdata*?, memory: ffi.cdata*): VkResult
	---@field vkBindBufferMemory fun(device: VkDevice, buffer: VkBuffer, memory: VkDeviceMemory, offset: number): VkResult
	---@field vkMapMemory fun(device: VkDevice, memory: VkDeviceMemory, offset: number, size: number, flags: number, data: ffi.cdata*): VkResult
	---@field vkUnmapMemory fun(device: VkDevice, memory: VkDeviceMemory)
	---@field vkCreateCommandPool fun(device: VkDevice, info: ffi.cdata*, allocator: ffi.cdata*?, commandPool: ffi.cdata*): VkResult
	---@field vkCreateDescriptorSetLayout fun(device: VkDevice, info: ffi.cdata*, allocator: ffi.cdata*?, layout: ffi.cdata*): VkResult
	---@field vkCreateDescriptorPool fun(device: VkDevice, info: ffi.cdata*, allocator: ffi.cdata*?, pool: ffi.cdata*): VkResult
	---@field vkAllocateDescriptorSets fun(device: VkDevice, info: ffi.cdata*, descriptorSets: ffi.cdata*): VkResult
	---@field vkFreeDescriptorSets fun(device: VkDevice, pool: VkDescriptorPool, count: number, sets: ffi.cdata*): VkResult
	---@field vkUpdateDescriptorSets fun(device: VkDevice, writeCount: number, writes: ffi.cdata*, copyCount: number, copies: ffi.cdata*?)
	---@field vkAllocateCommandBuffers fun(device: VkDevice, info: ffi.cdata*, commandBuffers: ffi.cdata*): VkResult
	---@field vkBeginCommandBuffer fun(commandBuffer: VkCommandBuffer, info: VkCommandBufferBeginInfo?): VkResult
	---@field vkEndCommandBuffer fun(commandBuffer: VkCommandBuffer): VkResult
	---@field vkCmdBeginRenderPass fun(commandBuffer: VkCommandBuffer, info: ffi.cdata*, contents: vk.SubpassContents)
	---@field vkCmdEndRenderPass fun(commandBuffer: VkCommandBuffer)
	---@field vkCmdBindPipeline fun(commandBuffer: VkCommandBuffer, pipelineBindPoint: vk.PipelineBindPoint, pipeline: VkPipeline)
	---@field vkCmdBindDescriptorSets fun(commandBuffer: VkCommandBuffer, pipelineBindPoint: vk.PipelineBindPoint, layout: VkPipelineLayout, firstSet: number, count: number, sets: ffi.cdata*, dynamicOffsetCount: number, dynamicOffsets: ffi.cdata*?)
	---@field vkCmdDraw fun(commandBuffer: VkCommandBuffer, vertexCount: number, instanceCount: number, firstVertex: number, firstInstance: number)
	---@field vkCmdUpdateBuffer fun(commandBuffer: VkCommandBuffer, dstBuffer: VkBuffer, dstOffset: number, dataSize: number, pData: ffi.cdata*)
	---@field vkCmdCopyBufferToImage fun(commandBuffer: VkCommandBuffer, srcBuffer: VkBuffer, dstImage: VkImage, dstImageLayout: vk.ImageLayout, regionCount: number, pRegions: ffi.cdata*)
	---@field vkCmdCopyImageToBuffer fun(commandBuffer: VkCommandBuffer, srcImage: VkImage, srcImageLayout: vk.ImageLayout, dstBuffer: VkBuffer, regionCount: number, pRegions: ffi.cdata*)
	---@field vkCmdCopyBuffer fun(commandBuffer: VkCommandBuffer, srcBuffer: VkBuffer, dstBuffer: VkBuffer, regionCount: number, pRegions: ffi.cdata*)
	---@field vkCmdSetViewport fun(commandBuffer: VkCommandBuffer, firstViewport: number, viewportCount: number, pViewports: ffi.cdata*)
	---@field vkCmdSetScissor fun(commandBuffer: VkCommandBuffer, firstScissor: number, scissorCount: number, pScissors: ffi.cdata*)
	---@field vkCmdBindVertexBuffers fun(commandBuffer: VkCommandBuffer, firstBinding: number, bindingCount: number, pBuffers: ffi.cdata*, pOffsets: ffi.cdata*)
	---@field vkCmdBindIndexBuffer fun(commandBuffer: VkCommandBuffer, buffer: VkBuffer, offset: number, indexType: number)
	---@field vkCmdDrawIndexed fun(commandBuffer: VkCommandBuffer, indexCount: number, instanceCount: number, firstIndex: number, vertexOffset: number, firstInstance: number)
	---@field vkCmdDrawIndexedIndirect fun(commandBuffer: VkCommandBuffer, buffer: VkBuffer, offset: VkDeviceSize, drawCount: number, stride: number)
	---@field vkQueueSubmit fun(queue: VkQueue, submitCount: number, submits: ffi.cdata*, fence: number): VkResult
	---@field vkQueueWaitIdle fun(queue: VkQueue): VkResult
	---@field vkGetDeviceQueue fun(device: VkDevice, queueFamilyIndex: number, queueIndex: number, queue: ffi.cdata*)
	---@field vkCreateSemaphore fun(device: VkDevice, info: ffi.cdata*, allocator: ffi.cdata*?, semaphore: ffi.cdata*): VkResult
	---@field vkCreateFence fun(device: VkDevice, info: ffi.cdata*, allocator: ffi.cdata*?, fence: ffi.cdata*): VkResult
	---@field vkWaitForFences fun(device: VkDevice, fenceCount: number, pFences: ffi.cdata*, waitAll: number, timeout: number): VkResult
	---@field vkResetFences fun(device: VkDevice, fenceCount: number, pFences: ffi.cdata*): VkResult
	---@field vkCreateSwapchainKHR fun(device: VkDevice, info: ffi.cdata*, allocator: ffi.cdata*?, swapchain: ffi.cdata*): VkResult
	---@field vkGetSwapchainImagesKHR fun(device: VkDevice, swapchain: VkSwapchainKHR, count: ffi.cdata*, images: ffi.cdata*?): VkResult
	---@field vkAcquireNextImageKHR fun(device: VkDevice, swapchain: VkSwapchainKHR, timeout: number, semaphore: VkSemaphore?, fence: VkFence?, imageIndex: ffi.cdata*): VkResult
	---@field vkQueuePresentKHR fun(queue: VkQueue, info: VkPresentInfoKHR): VkResult
	---@field vkWaitForPresentKHR fun(device: VkDevice, swapchain: VkSwapchainKHR, presentId: number, timeout: number): vk.Result
	---@field vkFreeCommandBuffers fun(device: VkDevice, pool: VkCommandPool, count: number, buffers: ffi.cdata*)
	---@field vkCreateSampler fun(device: VkDevice, info: ffi.cdata*, allocator: ffi.cdata*?, sampler: ffi.cdata*): VkResult
	---@field vkDestroySampler fun(device: VkDevice, sampler: VkSampler, allocator: ffi.cdata*?)
	---@field vkCmdPushConstants fun(commandBuffer: VkCommandBuffer, layout: VkPipelineLayout, stageFlags: number, offset: number, size: number, pValues: ffi.cdata*)
	---@field vkCmdPipelineBarrier fun(commandBuffer: VkCommandBuffer, srcStageMask: number, dstStageMask: number, dependencyFlags: number, memoryBarrierCount: number, pMemoryBarriers: ffi.cdata*?, bufferMemoryBarrierCount: number, pBufferMemoryBarriers: ffi.cdata*?, imageMemoryBarrierCount: number, pImageMemoryBarriers: ffi.cdata*?)
	---@field vkCreateComputePipelines fun(device: VkDevice, pipelineCache: VkPipelineCache, count: number, infos: ffi.cdata*, allocator: ffi.cdata*?, pipelines: ffi.cdata*): VkResult
	---@field vkCmdDispatch fun(commandBuffer: VkCommandBuffer, groupCountX: number, groupCountY: number, groupCountZ: number)
	---@field vkDestroyImage fun(device: VkDevice, image: VkImage, allocator: ffi.cdata*?)
	---@field vkDestroyPipeline fun(device: VkDevice, pipeline: VkPipeline, allocator: ffi.cdata*?)
	---@field vkDestroyPipelineLayout fun(device: VkDevice, pipelineLayout: VkPipelineLayout, allocator: ffi.cdata*?)
	---@field vkDestroyRenderPass fun(device: VkDevice, renderPass: VkRenderPass, allocator: ffi.cdata*?)
	---@field vkDestroyImageView fun(device: VkDevice, imageView: VkImageView, allocator: ffi.cdata*?)
	---@field vkDestroyFramebuffer fun(device: VkDevice, framebuffer: VkFramebuffer, allocator: ffi.cdata*?)
	---@field vkDestroyDescriptorSetLayout fun(device: VkDevice, layout: VkDescriptorSetLayout, allocator: ffi.cdata*?)
	---@field vkDestroyCommandPool fun(device: VkDevice, commandPool: VkCommandPool, allocator: ffi.cdata*?)
	---@field vkDestroyShaderModule fun(device: VkDevice, shaderModule: VkShaderModule, allocator: ffi.cdata*?)
	---@field vkDestroyBuffer fun(device: VkDevice, buffer: VkBuffer, allocator: ffi.cdata*?)
	---@field vkFreeMemory fun(device: VkDevice, memory: VkDeviceMemory, allocator: ffi.cdata*?)
	---@field vkDestroySemaphore fun(device: VkDevice, semaphore: VkSemaphore, allocator: ffi.cdata*?)
	---@field vkDestroyFence fun(device: VkDevice, fence: VkFence, allocator: ffi.cdata*?)
	---@field vkDestroySwapchainKHR fun(device: VkDevice, swapchain: VkSwapchainKHR, allocator: ffi.cdata*?)
	---@field vkDestroyDescriptorPool fun(device: VkDevice, pool: VkDescriptorPool, allocator: ffi.cdata*?)
	---@field vkResetCommandPool fun(device: VkDevice, commandPool: VkCommandPool, flags: vk.CommandPoolResetFlagBits): VkResult
	---@field vkResetCommandBuffer fun(commandBuffer: VkCommandBuffer, flags: vk.CommandBufferResetFlagBits): VkResult

	---@format disable-next
	local v1_0Types = {
		vkCreateBuffer = "VkResult(*)(VkDevice, const VkBufferCreateInfo*, const VkAllocationCallbacks*, VkBuffer*)",
		vkCreateShaderModule = "VkResult(*)(VkDevice, const VkShaderModuleCreateInfo*, const VkAllocationCallbacks*, VkShaderModule*)",
		vkCreatePipelineLayout = "VkResult(*)(VkDevice, const VkPipelineLayoutCreateInfo*, const VkAllocationCallbacks*, VkPipelineLayout*)",
		vkCreateGraphicsPipelines = "VkResult(*)(VkDevice, VkPipelineCache, uint32_t, const VkGraphicsPipelineCreateInfo*, const VkAllocationCallbacks*, VkPipeline*)",
		vkCreateRenderPass = "VkResult(*)(VkDevice, const VkRenderPassCreateInfo*, const VkAllocationCallbacks*, VkRenderPass*)",
		vkCreateImageView = "VkResult(*)(VkDevice, const VkImageViewCreateInfo*, const VkAllocationCallbacks*, VkImageView*)",
		vkCreateFramebuffer = "VkResult(*)(VkDevice, const VkFramebufferCreateInfo*, const VkAllocationCallbacks*, VkFramebuffer*)",
		vkGetBufferMemoryRequirements = "void(*)(VkDevice, VkBuffer, VkMemoryRequirements*)",
		vkGetImageMemoryRequirements = "void(*)(VkDevice, VkImage, VkMemoryRequirements*)",
		vkCreateImage = "VkResult(*)(VkDevice, const VkImageCreateInfo*, const VkAllocationCallbacks*, VkImage*)",
		vkBindImageMemory = "VkResult(*)(VkDevice, VkImage, VkDeviceMemory, VkDeviceSize)",
		vkAllocateMemory = "VkResult(*)(VkDevice, const VkMemoryAllocateInfo*, const VkAllocationCallbacks*, VkDeviceMemory*)",
		vkBindBufferMemory = "VkResult(*)(VkDevice, VkBuffer, VkDeviceMemory, VkDeviceSize)",
		vkMapMemory = "VkResult(*)(VkDevice, VkDeviceMemory, VkDeviceSize, VkDeviceSize, VkFlags, void**)",
		vkUnmapMemory = "void(*)(VkDevice, VkDeviceMemory)",
		vkCreateCommandPool = "VkResult(*)(VkDevice, const VkCommandPoolCreateInfo*, const VkAllocationCallbacks*, VkCommandPool*)",
		vkCreateDescriptorSetLayout = "VkResult(*)(VkDevice, const VkDescriptorSetLayoutCreateInfo*, const VkAllocationCallbacks*, VkDescriptorSetLayout*)",
		vkCreateDescriptorPool = "VkResult(*)(VkDevice, const VkDescriptorPoolCreateInfo*, const VkAllocationCallbacks*, VkDescriptorPool*)",
		vkAllocateDescriptorSets = "VkResult(*)(VkDevice, const VkDescriptorSetAllocateInfo*, VkDescriptorSet*)",
		vkFreeDescriptorSets = "VkResult(*)(VkDevice, VkDescriptorPool, uint32_t, const VkDescriptorSet*)",
		vkUpdateDescriptorSets = "void(*)(VkDevice, uint32_t, const VkWriteDescriptorSet*, uint32_t, const void*)",
		vkAllocateCommandBuffers = "VkResult(*)(VkDevice, const VkCommandBufferAllocateInfo*, VkCommandBuffer*)",
		vkBeginCommandBuffer = "VkResult(*)(VkCommandBuffer, const VkCommandBufferBeginInfo*)",
		vkEndCommandBuffer = "VkResult(*)(VkCommandBuffer)",
		vkCmdBeginRenderPass = "void(*)(VkCommandBuffer, const VkRenderPassBeginInfo*, VkSubpassContents)",
		vkCmdEndRenderPass = "void(*)(VkCommandBuffer)",
		vkCmdBindPipeline = "void(*)(VkCommandBuffer, VkPipelineBindPoint, VkPipeline)",
		vkCmdDraw = "void(*)(VkCommandBuffer, uint32_t, uint32_t, uint32_t, uint32_t)",
		vkCmdBindDescriptorSets = "void(*)(VkCommandBuffer, VkPipelineBindPoint, VkPipelineLayout, uint32_t, uint32_t, const VkDescriptorSet*, uint32_t, const uint32_t*)",
		vkCmdCopyBufferToImage = "void(*)(VkCommandBuffer, VkBuffer, VkImage, VkImageLayout, uint32_t, const VkBufferImageCopy*)",
		vkCmdCopyImageToBuffer = "void(*)(VkCommandBuffer, VkImage, VkImageLayout, VkBuffer, uint32_t, const VkBufferImageCopy*)",
		vkCmdCopyBuffer = "void(*)(VkCommandBuffer, VkBuffer, VkBuffer, uint32_t, const VkBufferCopy*)",
		vkCmdUpdateBuffer = "void(*)(VkCommandBuffer, VkBuffer, VkDeviceSize, VkDeviceSize, const void*)",
		vkCmdSetViewport = "void(*)(VkCommandBuffer, uint32_t, uint32_t, const VkViewport*)",
		vkCmdSetScissor = "void(*)(VkCommandBuffer, uint32_t, uint32_t, const VkRect2D*)",
		vkCmdBindVertexBuffers = "void(*)(VkCommandBuffer, uint32_t, uint32_t, const VkBuffer*, const VkDeviceSize*)",
		vkCmdBindIndexBuffer = "void(*)(VkCommandBuffer, VkBuffer, VkDeviceSize, VkIndexType)",
		vkCmdDrawIndexed = "void(*)(VkCommandBuffer, uint32_t, uint32_t, uint32_t, int32_t, uint32_t)",
		vkCmdDrawIndexedIndirect = "void(*)(VkCommandBuffer, VkBuffer, VkDeviceSize, uint32_t, uint32_t)",
		vkQueueSubmit = "VkResult(*)(VkQueue, uint32_t, const VkSubmitInfo*, uint64_t)",
		vkQueueWaitIdle = "VkResult(*)(VkQueue)",
		vkGetDeviceQueue = "void(*)(VkDevice, uint32_t, uint32_t, VkQueue*)",
		vkCreateSemaphore = "VkResult(*)(VkDevice, const VkSemaphoreCreateInfo*, const VkAllocationCallbacks*, VkSemaphore*)",
		vkCreateFence = "VkResult(*)(VkDevice, const VkFenceCreateInfo*, const VkAllocationCallbacks*, VkFence*)",
		vkWaitForFences = "VkResult(*)(VkDevice, uint32_t, const VkFence*, VkBool32, uint64_t)",
		vkResetFences = "VkResult(*)(VkDevice, uint32_t, const VkFence*)",
		vkCreateSwapchainKHR = "VkResult(*)(VkDevice, const VkSwapchainCreateInfoKHR*, const VkAllocationCallbacks*, VkSwapchainKHR*)",
		vkGetSwapchainImagesKHR = "VkResult(*)(VkDevice, VkSwapchainKHR, uint32_t*, VkImage*)",
		vkAcquireNextImageKHR = "VkResult(*)(VkDevice, VkSwapchainKHR, uint64_t, VkSemaphore, VkFence, uint32_t*)",
		vkQueuePresentKHR = "VkResult(*)(VkQueue, const VkPresentInfoKHR*)",
		vkWaitForPresentKHR = "VkResult(*)(VkDevice, VkSwapchainKHR, uint64_t, uint64_t)",
		vkFreeCommandBuffers = "void(*)(VkDevice, VkCommandPool, uint32_t, const VkCommandBuffer*)",
		vkCreateSampler = "VkResult(*)(VkDevice, const VkSamplerCreateInfo*, const VkAllocationCallbacks*, VkSampler*)",
		vkDestroySampler = "void(*)(VkDevice, VkSampler, const VkAllocationCallbacks*)",
		vkDestroyDescriptorPool = "void(*)(VkDevice, VkDescriptorPool, const VkAllocationCallbacks*)",
		vkDestroyDescriptorSetLayout = "void(*)(VkDevice, VkDescriptorSetLayout, const VkAllocationCallbacks*)",
		vkDestroyImageView = "void(*)(VkDevice, VkImageView, const VkAllocationCallbacks*)",
		vkDestroyFramebuffer = "void(*)(VkDevice, VkFramebuffer, const VkAllocationCallbacks*)",
		vkDestroyCommandPool = "void(*)(VkDevice, VkCommandPool, const VkAllocationCallbacks*)",
		vkDestroyShaderModule = "void(*)(VkDevice, VkShaderModule, const VkAllocationCallbacks*)",
		vkDestroyFence = "void(*)(VkDevice, VkFence, const VkAllocationCallbacks*)",
		vkDestroySemaphore = "void(*)(VkDevice, VkSemaphore, const VkAllocationCallbacks*)",
		vkDestroySwapchainKHR = "void(*)(VkDevice, VkSwapchainKHR, const VkAllocationCallbacks*)",
		vkDestroyBuffer = "void(*)(VkDevice, VkBuffer, const VkAllocationCallbacks*)",
		vkDestroyImage = "void(*)(VkDevice, VkImage, const VkAllocationCallbacks*)",
		vkDestroyPipeline = "void(*)(VkDevice, VkPipeline, const VkAllocationCallbacks*)",
		vkDestroyPipelineLayout = "void(*)(VkDevice, VkPipelineLayout, const VkAllocationCallbacks*)",
		vkFreeMemory = "void(*)(VkDevice, VkDeviceMemory, const VkAllocationCallbacks*)",
		vkResetCommandPool = "VkResult(*)(VkDevice, VkCommandPool, VkFlags)",
		vkResetCommandBuffer = "VkResult(*)(VkCommandBuffer, VkFlags)",
		vkCmdPipelineBarrier = "void(*)(VkCommandBuffer, VkFlags, VkFlags, VkFlags, uint32_t, const void*, uint32_t, const void*, uint32_t, const VkImageMemoryBarrier*)",
		vkCreateComputePipelines = "VkResult(*)(VkDevice, VkPipelineCache, uint32_t, const VkComputePipelineCreateInfo*, const VkAllocationCallbacks*, VkPipeline*)",
		vkCmdDispatch = "void(*)(VkCommandBuffer, uint32_t, uint32_t, uint32_t)",
		vkCmdPushConstants = "void(*)(VkCommandBuffer, VkPipelineLayout, VkShaderStageFlags, uint32_t, uint32_t, const void*)",
		vkDestroyRenderPass = "void(*)(VkDevice, VkRenderPass, const VkAllocationCallbacks*)",
	}

	-- LuaJIT does not intern function-type strings: every ffi.typeof/ffi.cast
	-- with one parses a fresh ctype and permanently consumes an id from a fixed
	-- pool (~32k for the whole process). Casting the signatures above on every
	-- device creation therefore leaks ids until the process dies with
	-- "table overflow" (~153 devices), and costs ~230us per device. Parse each
	-- signature exactly once, then reuse the ctype objects (~14ns per cast).
	---@type table<string, ffi.ctype>?
	local v1_0Ctypes

	-- Not recordable, tell luajit to not bother.
	local function buildV1_0Ctypes()
		local ctypes = {}
		for name, funcType in pairs(v1_0Types) do
			ctypes[name] = ffi.typeof(funcType)
		end
		return ctypes
	end
	jit.off(buildV1_0Ctypes)

	local function getV1_0Ctypes()
		local ctypes = v1_0Ctypes
		if ctypes == nil then
			ctypes = buildV1_0Ctypes()
			v1_0Ctypes = ctypes
		end
		---@cast ctypes table<string, ffi.ctype>
		return ctypes
	end

	---@param handle VkDevice
	function Device.new(handle)
		local ctypes = getV1_0Ctypes()

		---@type vk.Device.Fns
		local v1_0 = {}
		for name, ctype in pairs(ctypes) do
			v1_0[name] = ffi.cast(ctype, vk.getDeviceProcAddr(handle, name))
		end

		return setmetatable({
			handle = handle,
			v1_0 = v1_0
		}, Device)
	end

	return Device
end

return build
