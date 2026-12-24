// kbd/es.inc -- kbd.s's keys for `make KBD=es`: the Spanish layout of Spain
// (as Microsoft's "Spanish" and xkeyboard-config's es have it and the keys
// are printed).
//
// t_keys and t_altgr: as kbd/uk.inc.
//
// The two dead keys: the key beside P a grave accent, with Shift a
// circumflex; the key beside N with a tilde an acute accent (U+00B4), with
// Shift a diaeresis (U+00A8). All four are dead: kbd.s joins one with the
// next letter, and with Space it is typed alone. t_dead: the four as
// kbd.s's t_join has its columns, grave, acute, circumflex, tilde,
// diaeresis, with a 0 for the tilde: on 4 with AltGr it is typed at once,
// as xkeyboard-config's es has it (Microsoft's has it dead; n with a tilde
// has its key). With AltGr: what is printed on the keys (the euro sign on
// both E and 5, as Microsoft's layout has it; xkeyboard-config's has one
// half on 5). The key above Enter on an ANSI board, 0x31, gets what ISO's
// 0x32 has.

        .equ    ALTGR, 1
        .equ    LATIN, 1
        .equ    DEAD, 1

t_keys: .ascii  "abcdefghijklmnopqrstuvwxyz"    // 0x04
        .ascii  "1234567890"                    // 0x1e
        .byte   13, 0, 0x7f, 0, 32              // 0x28: Enter, Escape, Backspace, Tab, Space
        .byte   0x27, 0xa1, '`', '+'            // 0x2d: the apostrophe, the inverted exclamation mark
        .byte   0xe7, 0xe7, 0xf1, 0xb4          // 0x31 and 0x32 the same, c with a cedilla; n with a tilde; the acute accent
        .byte   0xba, ',', '.', '-'             // 0x35: the masculine ordinal
        .ascii  "<"                             // 0x64
        .ascii  "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        .byte   '!', 0x22, 0xb7, '$', '%', '&', '/', '(', ')', '='       // 0xb7: the middle dot
        .byte   13, 0, 0x7f, 0, 32
        .byte   '?', 0xbf, '^', '*'             // 0xbf: the inverted question mark
        .byte   0xc7, 0xc7, 0xd1, 0xa8          // 0xa8: the diaeresis
        .byte   0xaa, ';', ':', '_'             // 0xaa: the feminine ordinal
        .ascii  ">"
t_altgr:
        .byte   0x35, 0x5c, 0x1e, '|',  0x1f, '@',  0x20, '#'           // beside 1; 1, 2, 3
        .byte   0x21, '~',  0x22, 0x80, 0x23, 0xac, 0x08, 0x80          // 4, 5 (the euro sign), 6 (the not sign); E
        .byte   0x2f, '[',  0x30, ']',  0x34, '{',  0x31, '}',  0x32, '}'
        .byte   0
t_dead: .byte   0x60, 0xb4, 0x5e, 0, 0xa8
