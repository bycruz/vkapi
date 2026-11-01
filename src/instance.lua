local ffi = require("ffi")

---@param vk VkApi
local function build(vk)
	local Device = require("vkapi.device")(vk)

	---@class vk.Instance
	---@field handle VkInstance
	---@field v1_0 vk.Instance.Fns
	---@field new fun(handle: VkInstance): vk.Instance
	local Instance = {}
	Instance.__index = Instance

	---@class vk.DeviceQueueCreateInfo
	---@field queueFamilyIndex integer
	---@field queueCount integer
	---@field queuePriorities number[]

	---@class vk.DeviceCreateInfo
	---@field queueCreateInfos vk.DeviceQueueCreateInfo[]
	---@field enabledExtensionNames vk.DeviceExtensionName[]
	---@field enabledFeatures VkPhysicalDeviceFeatures?
	---@field next ffi.cdata*? # The feature structures of the extensions being enabled, chained

	local device = vk.DeviceArray(1)

	---@param physicalDevice VkPhysicalDevice
	---@param info vk.DeviceCreateInfo?
	---@param allocator ffi.cdata*?
	---@return vk.Device
	function Instance:createDevice(physicalDevice, info, allocator)
		info = info or {}

		-- Convert queue create infos
		local queueCreateInfos = nil
		local queueCreateInfoCount = 0
		if info.queueCreateInfos and #info.queueCreateInfos > 0 then
			queueCreateInfoCount = #info.queueCreateInfos
			queueCreateInfos = vk.DeviceQueueCreateInfoArray(queueCreateInfoCount)
			for i, qci in ipairs(info.queueCreateInfos) do
				queueCreateInfos[i - 1].queueFamilyIndex = qci.queueFamilyIndex
				queueCreateInfos[i - 1].queueCount = qci.queueCount
				queueCreateInfos[i - 1].pQueuePriorities = ffi.new("float[?]", #qci.queuePriorities, qci.queuePriorities)
			end
		end

		-- Convert extension names
		local extensionNames = nil
		local extensionCount = 0
		if info.enabledExtensionNames and #info.enabledExtensionNames > 0 then
			extensionCount = #info.enabledExtensionNames
			extensionNames = ffi.new("const char*[?]", extensionCount)
			for i, name in ipairs(info.enabledExtensionNames) do
				extensionNames[i - 1] = name
			end
		end

		local enabledFeatures = nil
		if info.enabledFeatures then -- todo: support v2+ features
			enabledFeatures = vk.PhysicalDeviceFeatures(info.enabledFeatures)
		end

		local deviceCreateInfo = vk.DeviceCreateInfo({
			-- The features an extension added are enabled by chaining their own
			-- structures onto the device, which is what `next` is for: the 1.0
			-- fields below cannot name one.
			pNext = info.next,
			queueCreateInfoCount = queueCreateInfoCount,
			pQueueCreateInfos = queueCreateInfos,
			enabledExtensionCount = extensionCount,
			ppEnabledExtensionNames = extensionNames,
			pEnabledFeatures = enabledFeatures
		})

		local result = self.v1_0.vkCreateDevice(physicalDevice, deviceCreateInfo, allocator, device)
		if result ~= 0 then
			error("Failed to create Vulkan device, error code: " .. tostring(result))
		end

		return Device.new(device[0])
	end

	local deviceCount = ffi.new("uint32_t[1]", 0)

	---@return VkPhysicalDevice[]
	function Instance:enumeratePhysicalDevices()
		local result = self.v1_0.vkEnumeratePhysicalDevices(self.handle, deviceCount, nil)
		if result ~= 0 then
			error("Failed to enumerate physical devices, error code: " .. tostring(result))
		end

		local devices = vk.PhysicalDeviceArray(deviceCount[0])
		result = self.v1_0.vkEnumeratePhysicalDevices(self.handle, deviceCount, devices)
		if result ~= 0 then
			error("Failed to enumerate physical devices, error code: " .. tostring(result))
		end

		local deviceList = {}
		for i = 0, deviceCount[0] - 1 do
			deviceList[i + 1] = devices[i]
		end

		return deviceList
	end

	local surface = vk.SurfaceKHRArray(1)

	---@param createInfo VkXlibSurfaceCreateInfoKHR
	---@param allocator ffi.cdata*?
	---@return VkSurfaceKHR
	function Instance:createXlibSurfaceKHR(createInfo, allocator)
		local result = self.v1_0.vkCreateXlibSurfaceKHR(self.handle, vk.XlibSurfaceCreateInfoKHR(createInfo), allocator, surface)
		if result ~= 0 then
			error("Failed to create Xlib surface, error code: " .. tostring(result))
		end

		return surface[0]
	end

	---@param createInfo VkWin32SurfaceCreateInfoKHR
	---@param allocator ffi.cdata*?
	---@return VkSurfaceKHR
	function Instance:createWin32SurfaceKHR(createInfo, allocator)
		-- Need to cast these to void* as they'll probably be passed as just lua numbers
		local info = vk.Win32SurfaceCreateInfoKHR()
		info.hwnd = ffi.cast("void*", createInfo.hwnd)
		info.hinstance = ffi.cast("void*", createInfo.hinstance)

		local result = self.v1_0.vkCreateWin32SurfaceKHR(self.handle, info, allocator, surface)
		if result ~= 0 then
			error("Failed to create Win32 surface, error code: " .. tostring(result))
		end

		return surface[0]
	end

	---@class vk.Instance.Fns
	---@field vkCreateDevice fun(physicalDevice: VkPhysicalDevice, info: VkDeviceCreateInfo?, allocator: ffi.cdata*?, device: ffi.ptr<VkDevice>): VkResult
	---@field vkEnumeratePhysicalDevices fun(instance: VkInstance, count: ffi.cdata*, devices: ffi.cdata*?): VkResult
	---@field vkGetPhysicalDeviceFeatures fun(pd: VkPhysicalDevice, features: VkPhysicalDeviceFeatures)
	---@field vkCreateXlibSurfaceKHR fun(instance: VkInstance, info: ffi.cdata*, allocator: ffi.cdata*?, surface: ffi.cdata*): VkResult
	---@field vkCreateWin32SurfaceKHR fun(instance: VkInstance, info: VkWin32SurfaceCreateInfoKHR, allocator: ffi.cdata*?, surface: ffi.cdata*): VkResult

	---@format disable-next
	local v1_0Types = {
		vkCreateDevice = "VkResult(*)(VkPhysicalDevice, const VkDeviceCreateInfo*, const void*, VkDevice*)",
		vkEnumeratePhysicalDevices = "VkResult(*)(VkInstance, uint32_t*, VkPhysicalDevice*)",
		vkGetPhysicalDeviceFeatures = "void(*)(VkPhysicalDevice, VkPhysicalDeviceFeatures*)",
		vkCreateXlibSurfaceKHR = "VkResult(*)(VkInstance, const VkXlibSurfaceCreateInfoKHR*, const VkAllocationCallbacks*, VkSurfaceKHR*)",
		vkCreateWin32SurfaceKHR = "VkResult(*)(VkInstance, const VkWin32SurfaceCreateInfoKHR*, const VkAllocationCallbacks*, VkSurfaceKHR*)"
	}

	-- See the note in device.lua: function-type strings are not interned by
	-- LuaJIT, so parsing them on every instance creation leaks ctype ids.
	---@type table<string, ffi.ctype>?
	local v1_0Ctypes

	local function getV1_0Ctypes()
		local ctypes = v1_0Ctypes
		if ctypes == nil then
			ctypes = {}
			for name, funcType in pairs(v1_0Types) do
				ctypes[name] = ffi.typeof(funcType)
			end
			v1_0Ctypes = ctypes
		end
		---@cast ctypes table<string, ffi.ctype>
		return ctypes
	end

	---@param handle VkInstance
	function Instance.new(handle)
		local ctypes = getV1_0Ctypes()

		---@type vk.Instance.Fns
		local v1_0 = {}
		for name, ctype in pairs(ctypes) do
			v1_0[name] = ffi.cast(ctype, vk.getInstanceProcAddr(handle, name))
		end

		return setmetatable({
			handle = handle,
			v1_0 = v1_0
		}, Instance)
	end

	return Instance
end

return build
