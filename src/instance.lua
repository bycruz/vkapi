local ffi = require("ffi")

---@param vk vk
return function(vk)
	local VKDevice = require("vkapi.device")(vk)

	---@class vk.Instance
	---@field handle vk.ffi.Instance
	---@field v1_0 vk.Instance.Fns
	local VKInstance = {}
	VKInstance.__index = VKInstance

	---@class vk.DeviceQueueCreateInfo
	---@field queueFamilyIndex integer
	---@field queueCount integer
	---@field queuePriorities number[]

	---@class vk.DeviceCreateInfo
	---@field queueCreateInfos vk.DeviceQueueCreateInfo[]
	---@field enabledExtensionNames vk.DeviceExtensionName[]
	---@field enabledFeatures vk.ffi.PhysicalDeviceFeatures?
	---@field next ffi.cdata*? # The feature structures of the extensions being enabled, chained

	local device = vk.DeviceArray(1)

	---@param physicalDevice vk.ffi.PhysicalDevice
	---@param info vk.DeviceCreateInfo?
	---@param allocator ffi.cdata*?
	---@return vk.Device
	function VKInstance:createDevice(physicalDevice, info, allocator)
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

		return VKDevice.new(device[0])
	end

	local deviceCount = ffi.new("uint32_t[1]", 0)

	---@return vk.ffi.PhysicalDevice[]
	function VKInstance:enumeratePhysicalDevices()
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

	---@param createInfo vk.ffi.XlibSurfaceCreateInfoKHR
	---@param allocator ffi.cdata*?
	---@return vk.ffi.SurfaceKHR
	function VKInstance:createXlibSurfaceKHR(createInfo, allocator)
		local result = self.v1_0.vkCreateXlibSurfaceKHR(self.handle, vk.XlibSurfaceCreateInfoKHR(createInfo), allocator, surface)
		if result ~= 0 then
			error("Failed to create Xlib surface, error code: " .. tostring(result))
		end

		return surface[0]
	end

	---@param createInfo vk.ffi.Win32SurfaceCreateInfoKHR
	---@param allocator ffi.cdata*?
	---@return vk.ffi.SurfaceKHR
	function VKInstance:createWin32SurfaceKHR(createInfo, allocator)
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
	---@field vkCreateDevice fun(physicalDevice: vk.ffi.PhysicalDevice, info: vk.ffi.DeviceCreateInfo?, allocator: ffi.cdata*?, device: vk.ffi.Device*): vk.ffi.Result
	---@field vkEnumeratePhysicalDevices fun(instance: vk.ffi.Instance, count: ffi.cdata*, devices: ffi.cdata*?): vk.ffi.Result
	---@field vkGetPhysicalDeviceFeatures fun(pd: vk.ffi.PhysicalDevice, features: vk.ffi.PhysicalDeviceFeatures)
	---@field vkCreateXlibSurfaceKHR fun(instance: vk.ffi.Instance, info: ffi.cdata*, allocator: ffi.cdata*?, surface: ffi.cdata*): vk.ffi.Result
	---@field vkCreateWin32SurfaceKHR fun(instance: vk.ffi.Instance, info: vk.ffi.Win32SurfaceCreateInfoKHR, allocator: ffi.cdata*?, surface: ffi.cdata*): vk.ffi.Result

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
	---@type table<string, ffi.ctype>
	local v1_0Ctypes

	---@return table<string, ffi.ctype>
	local function getV1_0Ctypes()
		local ctypes = v1_0Ctypes
		if not ctypes then
			ctypes = {}
			for name, funcType in pairs(v1_0Types) do
				ctypes[name] = ffi.typeof(funcType)
			end
			v1_0Ctypes = ctypes
		end
		return ctypes
	end

	---@param handle vk.ffi.Instance
	function VKInstance.new(handle)
		local ctypes = getV1_0Ctypes()

		---@type vk.Instance.Fns
		local v1_0 = {}
		for name, ctype in pairs(ctypes) do
			v1_0[name] = ffi.cast(ctype, vk.getInstanceProcAddr(handle, name))
		end

		return setmetatable({
			handle = handle,
			v1_0 = v1_0
		}, VKInstance)
	end

	return VKInstance
end
