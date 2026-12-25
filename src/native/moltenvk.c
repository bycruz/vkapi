/* MoltenVK itself is linked as a prebuilt static archive; this translation unit
   is the one object of vkapi's own in that link. lde records it beside the
   archive in the static-link metadata, and treats a native artifact as
   statically linkable only when it has at least one object. */
#include <TargetConditionals.h>
#include <stdlib.h>
#if TARGET_OS_OSX
#include <sys/types.h>
#include <sys/sysctl.h>
#endif

/* MoltenVK writes pages about itself to the terminal a Mac program was started
   from unless it is asked for errors alone, and it reads its settings as it is
   loaded, before anything in Lua runs. One already in the environment is kept.

   The GPU of an Intel Mac in a virtual machine, as CI has, says it has argument
   buffers, and Metal aborts the program which makes one. MoltenVK does so with
   the first instance. A real Intel Mac has them. */
#if TARGET_OS_OSX
__attribute__((constructor(101))) static void vkapi_configure_moltenvk(void)
{
	setenv("MVK_CONFIG_LOG_LEVEL", "1", 0);
#if TARGET_CPU_X86_64
	int isVirtual = 0;
	size_t size = sizeof(isVirtual);
	if (sysctlbyname("kern.hv_vmm_present", &isVirtual, &size, NULL, 0) == 0 && isVirtual)
		setenv("MVK_CONFIG_USE_METAL_ARGUMENT_BUFFERS", "0", 0);
#endif
}
#endif

void lde_vulkan_ios_anchor(void)
{
}
