/* MoltenVK itself is linked as a prebuilt static archive; this translation unit
   is the one object of vkapi's own in that link. lde records it beside the
   archive in the static-link metadata, and treats a native artifact as
   statically linkable only when it has at least one object. It has no work to
   do beyond keeping that record. */
void lde_vulkan_ios_anchor(void)
{
}
