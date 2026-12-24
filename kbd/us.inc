// kbd/us.inc -- kbd.s's keys for `make KBD=us`: the United States layout
// (ANSI INCITS 154, as Microsoft's "US" and xkeyboard-config's us have it).
//
// t_keys: a byte a key, for key numbers 0x04 to 0x38 (HID Usage Tables,
// keyboard page) and then 0x64, the key ISO boards have beside the left
// Shift; KEYS of them plain, then KEYS with Shift. A byte is ASCII, or 0
// for a key that types nothing (Escape, Tab). Enter is a carriage return and
// Backspace 0x7f, which are what a serial console sends.
//
// This layout has no AltGr and no letter outside ASCII. Its board has no
// key 0x32 and no key 0x64; one that sends them gets the backslash key's,
// which is what the Usage Tables call 0x64 and what Microsoft's layout gives
// for both (xkeyboard-config's gives 0x64 the less-than sign).

t_keys: .ascii  "abcdefghijklmnopqrstuvwxyz"    // 0x04
        .ascii  "1234567890"                    // 0x1e
        .byte   13, 0, 0x7f, 0, 32              // 0x28: Enter, Escape, Backspace, Tab, Space
        .ascii  "-=[]\\\\;'`,./"                // 0x2d; 0x31 and 0x32 the same
        .ascii  "\\"                            // 0x64
        .ascii  "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        .ascii  "!@#$%^&*()"
        .byte   13, 0, 0x7f, 0, 32
        .ascii  "_+{}||:\"~<>?"
        .ascii  "|"
