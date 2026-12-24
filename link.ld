/* link.ld -- one flat image, linked at 0 and position-independent.
 * .text.boot comes first: the image's first bytes are the arm64 Image header,
 * and its first 2 KiB double as the exception vector table (boot.s).
 * .late is engine code that is linked after the rest, so that adding to it
 * moves nothing. .last is platform code behind that, for the same reason:
 * what is added there moves no routine that was timed where it lies.
 * .last.kbd is behind that again: drivers.s's part of the keyboard, which
 * only an image built with KBD has.
 * .bss is not stored in the image; boot.s clears it. */
ENTRY(_start)
SECTIONS
{
    . = 0;
    .text   : { *(.text.boot) *(.text .text.*) }
    .rodata : { *(.rodata .rodata.*) }
    .late   : { *(.late) *(.last) *(.last.kbd) }
    . = ALIGN(4096);
    __bss_start = .;
    .bss (NOLOAD) : { *(.bss .bss.*) }
    . = ALIGN(16);
    __bss_end = .;
    /DISCARD/ : { *(.comment) *(.note*) *(.eh_frame*) *(.ARM.attributes) }
}
