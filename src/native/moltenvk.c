/* MoltenVK itself is linked as a prebuilt static archive; this translation unit
   is the one object of vkapi's own in that link. lde records it beside the
   archive in the static-link metadata, and treats a native artifact as
   statically linkable only when it has at least one object. */
#include <TargetConditionals.h>
#include <stdlib.h>

/* MoltenVK writes pages about itself to the terminal a Mac program was started
   from unless it is asked for errors alone, and it reads its settings as it is
   loaded, before anything in Lua runs. One already in the environment is kept. */
#if TARGET_OS_OSX
__attribute__((constructor(101))) static void vkapi_quiet_moltenvk(void)
{
	setenv("MVK_CONFIG_LOG_LEVEL", "1", 0);
}
#endif

void lde_vulkan_ios_anchor(void)
{
}
