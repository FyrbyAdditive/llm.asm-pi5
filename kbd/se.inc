// kbd/se.inc -- kbd.s's keys for `make KBD=se`: the Swedish layout
// (SS 66 22 41, as Microsoft's "Swedish" and xkeyboard-config's se have it
// and the keys are printed).
//
// t_keys and t_altgr: as kbd/uk.inc.
//
// The two dead keys: the key beside Backspace an acute accent (U+00B4), with
// Shift a grave accent; the key beside Enter's top a diaeresis (U+00A8),
// with Shift a circumflex, with AltGr a tilde. All five are dead, as on
// Microsoft's layout and xkeyboard-config's: kbd.s joins one with the next
// letter, and with Space it is typed alone. t_dead: the five as kbd.s's
// t_join has its columns: grave, acute, circumflex, tilde, diaeresis. With
// AltGr: what is printed on the keys, and no more (the euro sign on both E
// and 5).

        .equ    ALTGR, 1
        .equ    LATIN, 1
        .equ    DEAD, 1

t_keys: .ascii  "abcdefghijklmnopqrstuvwxyz"    // 0x04
        .ascii  "1234567890"                    // 0x1e
        .byte   13, 0, 0x7f, 0, 32              // 0x28: Enter, Escape, Backspace, Tab, Space
        .byte   '+', 0xb4, 0xe5, 0xa8           // 0x2d: plus, the acute accent, a with a ring, the diaeresis
        .byte   0x27, 0x27, 0xf6, 0xe4          // 0x31 and 0x32 the same; o and a with a diaeresis
        .byte   0xa7, ',', '.', '-'             // 0x35: the section sign
        .ascii  "<"                             // 0x64
        .ascii  "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        .byte   '!', 0x22, '#', 0xa4, '%', '&', '/', '(', ')', '='       // 0xa4: the currency sign
        .byte   13, 0, 0x7f, 0, 32
        .byte   '?', '`', 0xc5, '^'
        .byte   '*', '*', 0xd6, 0xc4
        .byte   0xbd, ';', ':', '_'             // 0xbd: one half
        .ascii  ">"
t_altgr:
        .byte   0x1f, '@',  0x20, 0xa3,  0x21, '$',  0x22, 0x80         // 2, 3 (the pound sign), 4, 5 (the euro sign)
        .byte   0x24, '{',  0x25, '[',  0x26, ']',  0x27, '}'           // 7, 8, 9, 0
        .byte   0x2d, 0x5c, 0x30, '~',  0x64, '|'
        .byte   0x08, 0x80, 0x10, 0xb5          // E: the euro sign; M: the micro sign
        .byte   0
t_dead: .byte   0x60, 0xb4, 0x5e, 0x7e, 0xa8
