-- Regression tests for the FFI layer itself.
--
-- LuaJIT does not intern function-type strings: every ffi.typeof/ffi.cast with
-- one parses a fresh ctype and permanently consumes an id from a fixed pool
-- (~32k per process). Casting the device/instance signature tables on every
-- wrapper creation therefore leaked ids until the process died with an
-- unrecoverable "table overflow" after ~153 devices. The ctypes must be parsed
-- once and reused, so many more wrappers than that have to keep working.

local test = require("lde-test")
local headless = require("tests.fixture.headless")
local vk = require("vkapi")

local WRAPPERS = 400

test.it("device wrappers must not leak ctype ids", function()
	local ctx = headless.createContext()
	local VKDevice = require("vkapi.device")(vk)

	for i = 1, WRAPPERS do
		local device = VKDevice.new(ctx.device.handle)
		if i == WRAPPERS then
			-- the function table must still be usable at the end
			test.truthy(device.v1_0.vkCreateBuffer)
			test.truthy(device.v1_0.vkCmdDraw)
		end
	end
end)

test.it("metal surface and portability instance flag are bound", function()
	local ffi = require("ffi")
	local vk = require("vkapi")
	local info = vk.MetalSurfaceCreateInfoEXT({
		sType = vk.StructureType.METAL_SURFACE_CREATE_INFO_EXT,
		flags = 0,
		pLayer = ffi.cast("void*", 0x1234),
	})
	test.equal(info.sType, vk.StructureType.METAL_SURFACE_CREATE_INFO_EXT)
	test.equal(info.pLayer, ffi.cast("void*", 0x1234))

	local createInfo = vk.InstanceCreateInfo({
		sType = vk.StructureType.INSTANCE_CREATE_INFO,
		flags = vk.InstanceCreateFlagBits.ENUMERATE_PORTABILITY_BIT_KHR,
	})
	test.equal(createInfo.flags, 1)
	test.equal(createInfo.sType, vk.StructureType.INSTANCE_CREATE_INFO)
end)

test.it("instance wrappers must not leak ctype ids", function()
	local ctx = headless.createContext()
	local VKInstance = require("vkapi.instance")(vk)

	for i = 1, WRAPPERS do
		local instance = VKInstance.new(ctx.instance.handle)
		if i == WRAPPERS then
			test.truthy(instance.v1_0.vkCreateDevice)
		end
	end
end)
