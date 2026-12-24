// kbd/uk.inc -- kbd.s's keys for `make KBD=uk`: the United Kingdom layout
// (BS 4822, as Microsoft's "United Kingdom" has it and the keys are
// printed).
//
// t_keys: as kbd/us.inc. A byte from 0xa0 is that Latin-1 character, typed
// as its two bytes of UTF-8. t_altgr: pairs for a key held with AltGr, the
// key number and its byte, to a 0; 0x80 there is the euro sign. A key that
// is not in the pairs types nothing with AltGr.
//
// With AltGr: what is printed on the keys, the euro sign on 4 and the
// broken bar beside 1. Microsoft's layout has the five vowels with an acute
// accent there too, which are not printed and are not here;
// xkeyboard-config's gb gives a plain bar beside 1 and more on other keys.
// The key above Enter on an ANSI board, 0x31, gets what ISO's 0x32 has.

        .equ    ALTGR, 1
        .equ    LATIN, 1

t_keys: .ascii  "abcdefghijklmnopqrstuvwxyz"    // 0x04
        .ascii  "1234567890"                    // 0x1e
        .byte   13, 0, 0x7f, 0, 32              // 0x28: Enter, Escape, Backspace, Tab, Space
        .ascii  "-=[]##;'`,./"                  // 0x2d; 0x31 and 0x32 the same
        .ascii  "\\"                            // 0x64
        .ascii  "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        .byte   '!', 0x22, 0xa3, '$', '%', '^', '&', '*', '(', ')'       // 0xa3: the pound sign
        .byte   13, 0, 0x7f, 0, 32
        .byte   '_', '+', '{', '}', '~', '~', ':', '@', 0xac, '<', '>', '?'     // 0xac: the not sign
        .ascii  "|"
t_altgr:
        .byte   0x21, 0x80                      // 4: the euro sign
        .byte   0x35, 0xa6                      // beside 1: the broken bar
        .byte   0
