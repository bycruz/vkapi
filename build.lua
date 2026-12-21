-- Links MoltenVK, the Vulkan implementation for Apple platforms, into iOS apps.
--
-- iOS has no Vulkan loader and forbids loading code at run time, so vkapi's
-- `ffi.load("vulkan")` has to be answered by code linked into the app. lde's
-- static lookup keys a library by the name of the native artifact a package
-- builds, so on iOS this script links the MoltenVK static archive into a dev
-- library called `vulkan`: the build records the archive, the system frameworks
-- and the exported symbol table in the sidecar lde uses to link that native code
-- into the executable, and the generated launcher registers every vk* export in
-- the symbol registry under the aliases of `vulkan`.
--
-- The archive comes from a pinned MoltenVK release rather than the repository,
-- the way treble vendors its decoders: the script is the recipe, and the
-- extracted release is cached across rebuilds. The all-platform archive is used
-- because it is the one that carries the simulator slice (the iOS-only archive
-- has the device slice alone); `ld` picks the architecture out of the simulator
-- slice's universal archive for the target being linked.
--
-- On every other target there is nothing to build here: the Vulkan loader is
-- provided by the system or installed alongside the app.
local build = require("lde-build")

local MOLTENVK_VERSION = "1.4.2"
local MOLTENVK_ARCHIVE = "MoltenVK-all.tar"

-- A directory lde keeps across rebuilds and never bundles, as in treble and image.
local CACHE_DIR = build.cacheDir or "../.vkapi-native"

local target = build.target or ""
local isIOS = target:find("-apple-ios", 1, true) ~= nil
local isSimulator = target:find("simulator", 1, true) ~= nil

if not isIOS then
	return
end

local ARCHIVE_URL = string.format("https://github.com/KhronosGroup/MoltenVK/releases/download/v%s/%s",
	MOLTENVK_VERSION, MOLTENVK_ARCHIVE)
local EXTRACT_DIR = string.format("%s/moltenvk-%s", CACHE_DIR, MOLTENVK_VERSION)

-- Device apps link the arm64 slice; simulator apps link the universal
-- arm64/x86_64 slice, from which the linker takes the slice matching -target.
local slice = isSimulator and "ios-arm64_x86_64-simulator" or "ios-arm64"
local moltenvk = string.format("%s/MoltenVK/MoltenVK/static/MoltenVK.xcframework/%s/libMoltenVK.a",
	EXTRACT_DIR, slice)

if not build:exists(moltenvk) then
	local tarball = EXTRACT_DIR .. "/" .. MOLTENVK_ARCHIVE
	build:write(tarball, build:fetch(ARCHIVE_URL))
	build:extract(tarball, EXTRACT_DIR)
	build:delete(tarball)
end

-- What MoltenVK's runtime calls into on iOS (see its user guide). It is C++
-- internally, so the app has to link libc++ beside it.
local FRAMEWORKS = {
	"Metal",
	"QuartzCore",
	"IOSurface",
	"UIKit",
	"Foundation",
	"CoreGraphics",
}

local linkArgs = { "-dynamiclib", "-Wl,-all_load" }

-- The archive is passed as a plain input so lde records it for the final app
-- link and copies it beside the sidecar; -all_load makes the dev library export
-- every MoltenVK symbol, which is what lde reads to register them by name.
-- native/moltenvk.c is the artifact's own object: lde only takes an artifact as
-- statically linkable when its metadata lists at least one object.
linkArgs[#linkArgs + 1] = "-o"
linkArgs[#linkArgs + 1] = "vulkan.so"
linkArgs[#linkArgs + 1] = "native/moltenvk.c"
linkArgs[#linkArgs + 1] = moltenvk

for _, framework in ipairs(FRAMEWORKS) do
	linkArgs[#linkArgs + 1] = "-framework"
	linkArgs[#linkArgs + 1] = framework
end

linkArgs[#linkArgs + 1] = "-lc++"

build:cc(linkArgs)

if not build:exists("vulkan.so") then
	error("MoltenVK did not link into vulkan.so")
end
