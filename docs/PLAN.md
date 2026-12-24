# llm.asm bare-metal on Raspberry Pi 5: plan for Claude Code

Nov 30, 2026 · @Tim Ellis

## Goal and scope

Build a pure-assembly, no-OS image that boots a Raspberry Pi 5 straight into Qwen3-0.6B chat, with two ways in: the upstream-style console, and a dedicated serial port that carries a machine protocol to the model. Development runs with Claude Code on a DGX Spark-class machine: an ARM64 Linux host, the same architecture as the Pi. QEMU is the first target, the Pi the second.

Assumptions to correct before starting:

- **Normal interface** means what upstream `02-baremetal-os` offers: an interactive `asm-llm>` prompt on a screen and on a console UART. On the Pi that is an HDMI text console (output) plus a REPL on the debug UART. A USB keyboard needs an xHCI driver for RP1 and is a stretch goal.
- **Serial port interface to the LLM** means a second UART on GPIO 14/15 for programs: framed requests, streamed tokens, cancel, timing stats. It can also run as a plain-text REPL.
- **Model**: Qwen3-0.6B Q8\_0, `.asmbin` v2, 614 MiB. Weights plus KV cache need about 1.1 GiB, so a 2 GB Pi 5 should fit and 4 GB is comfortable.
- **Out of scope**: networking on the Pi, Wi-Fi, SD writes, other Pi models.

Done means:

1. Cold boot reaches the prompt on the debug UART and on HDMI with 4 of 4 cores online.
2. Greedy output is byte-identical to the Linux ARM64 engine (exact build) on upstream's five parity prompts.
3. The host client completes a streamed request and a cancel over the LLM port, and a 1,000-request soak shows no framing error.
4. Decode speed in tok/s is measured and recorded. No target is promised in advance.

## Design philosophy

The image is written in the spirit of upstream `02-baremetal-os`: as small and clean as it can be. Code may be ported in from elsewhere, but it is rewritten to these rules; the habits of the place it came from do not come with it.

1. **Pure assembly.** A64 only, no C, no libc, no runtime dependencies. Nothing third-party is linked in, and the SD card holds only our image, the model, two text files and Raspberry Pi's device tree. (Since 16 Dec 2026 also a sheet, `README.txt`, and the licence: `docs/DESIGN.md`, D19.)
2. **Size is a tracked number.** The image is as small as it can be while giving the best performance without losing quality. There is no fixed limit. Every milestone reports the size, and a change that adds bytes says what they buy. (Reworded by Tim Ellis on 9 Dec 2026: "as minimal as possible to enable optimum performance without losing quality". Until then the rule named a budget of 40 KB stripped, against upstream's 27 KB on x86, and `docs/DESIGN.md` a line per file; those figures are estimates now, not limits, and nothing is reported as over them.)
3. **One of everything.** One board, with QEMU `virt` as a test double chosen at assemble time. One model format (`.asmbin` v2, Qwen3 Q8\_0). One matmul kernel in the shipped image. No run-time feature selection, no config file, no option without a user. (Tim Ellis, 9 Dec 2026: "we are doing per-device optimisations, so our own kernel for this build is fine". The shipped image's arithmetic is chosen and tuned for the Pi 5's Cortex-A76 and need not be the one kernel upstream's layout allows: what the Radxa ZERO 3W fork gained, the batched prompt, the row kernel, the two-stage output layer and row-scaled weights, may come in where it measures faster here. Each is decided in M8 with its bytes, its speed and its effect on the replies; the verification build stays the reference engine's arithmetic.) The same day, on the scope: "the pi repo is just for pi5 we are not building or bloating it for 2 boards", and "this is to be highly specifically optimised for the pi5 hardware". One exception to the one kernel was decided on 10 Dec 2026 ("actually yes do 2 stage output layer"): the output layer's coarse first pass for a greedy pick, `docs/DESIGN.md` D12.
4. **Direct calls.** The REPL calls the tokenizer and transformer as plain functions. No syscall emulation, no interface structs, no layer whose only job is to adapt another layer.
5. **Upstream's machine model.** Identity map with large blocks, interrupts masked, everything polled, a bump arena, a spin-barrier thread pool.
6. **One file per concern**, mirroring upstream: boot, drivers, fbcon, runtime, smp, kernel.
7. **Ported means rewritten.** A routine taken from another project is re-expressed in our register conventions, naming and layout, stripped of every path we do not use, and credited in the file header and `NOTICE`. If it cannot be made to fit, write it fresh.
8. **Hard numerical verification.** The exact build matches a reference engine byte for byte. Verification code lives in `tests/`, never in the image.

## Where the code comes from

The project is a new repository of its own, not a fork. The platform is written fresh with upstream as the model, and the engine is ported routine by routine under rule 7.

| Part | Reference | How it enters our tree |
| --- | --- | --- |
| Platform: boot, drivers, SMP, runtime, REPL, framebuffer console | [Upstream `02-baremetal-os`](https://github.com/alesha-pro/llm.asm/tree/main/02-baremetal-os), file for file | Written fresh in A64. Structure and behaviour follow upstream; the hardware underneath is the Pi's. |
| Engine: math, matmul, tokenizer, transformer | Upstream `shared/*.asm` is the specification. [jpr5/llm.asm](https://github.com/jpr5/llm.asm) `aarch64/*.s` is a proven A64 translation of it. | Ported one routine at a time into our conventions, each checked against test vectors before the next. |
| Pi hardware knowledge | Raspberry Pi docs, the device tree, other bare-metal projects | Facts only. No code is copied. |
| Reference engine (oracle) | jpr5's Linux binary, exact build, run natively on the Spark | Test-time only. It produces the reference bytes and kernel test vectors; none of it ships. |

What the engine port keeps: the `.asmbin` v2 loader for Qwen3 Q8\_0, the exact matmul kernel (verification build only), and one dotprod (`sdot`) kernel for the shipped image.

What it leaves behind from the jpr5 engine: run-time kernel selection, the interleaved weight copies, the i8mm kernel, NUMA handling, Q4 weights (but for Q4_K in the second image, for Qwen3-1.7B: `docs/DESIGN.md`, D17), Qwen3.5 and `.asmbin` v3, worker mode, and the Linux syscalls and CLI.

Not used at all: jpr5's bare-metal platform. It targets UEFI cloud machines and runs the engine as a Linux program behind a syscall shim, with ACPI parsing and a network stack. That is a different design from ours (rule 4).

Both references are MIT-licensed. The Pi 5's Cortex-A76 supports dotprod, which the fast kernel needs; `boot.s` checks for it once and halts with a message if it is missing.

## Raspberry Pi 5 facts

These are the facts the design depends on, collected from Raspberry Pi documentation, forum answers and other bare-metal projects. Treat each as a claim to confirm on hardware in milestone 5; where the device tree disagrees, the device tree wins.

| Topic | Value | Source or status |
| --- | --- | --- |
| Boot files | `config.txt`, `kernel_2712.img` (fallback `kernel8.img`), `bcm2712-rpi-5-b.dtb` on a FAT partition; the bootloader lives in EEPROM | [config.txt docs](https://www.raspberrypi.com/documentation/computers/config_txt.html) |
| Load address | Image loaded at physical 0x200000 | [Urthr write-up](https://zenn.dev/smallkirby/articles/ea6ed480e51bd4?locale=en), [pi-dns-kernel](https://github.com/seanmcadam/pi-dns-kernel) |
| Entry state | EL2, device tree pointer in x0 | Standard arm64 boot protocol; verify |
| CPU | 4 x Cortex-A76; core number sits in MPIDR Aff1, Aff0 is 0 | Urthr write-up |
| Secondary cores | PSCI over SMC; `CPU_ON` target is `core << 8` | [forum thread](https://forums.raspberrypi.com/viewtopic.php?t=393981), Urthr write-up |
| Console UART | PL011 at 0x10\_7D00\_1000 on the 3-pin debug connector, 115200 8N1 | [forum thread](https://forums.raspberrypi.com/viewtopic.php?t=370966) |
| Header UART | RP1 UART0, PL011 at 0x1F\_0003\_0000 (corrected on the board, 10 Dec 2026: 0x1C\_0003\_0000, where the firmware maps RP1), GPIO14 TX (pin 8), GPIO15 RX (pin 10) | Same thread; needs the two config lines below |
| Address space | Peripherals sit far above 4 GiB, so the identity map must reach 0x1F\_xxxx\_xxxx | Follows from the two rows above |
| Framebuffer | VideoCore mailbox property interface, expected at 0x10\_7C01\_3880 | From memory; read the address from the DTB |
| SD controller | SDHCI at 0x10\_00FF\_F000 | pi-dns-kernel; verify in the DTB |
| Emulation | Upstream QEMU has no Pi 5 machine; out-of-tree models exist, such as [rpi5\_machine](https://github.com/hatter6822/rpi5_machine) | Use QEMU `virt` as the main emulated target |

Starting `config.txt`:

```
arm_64bit=1
kernel=kernel_2712.img
enable_uart=1
enable_rp1_uart=1
pciex4_reset=0
```

Since 10 Dec 2026 `sdcard/config.txt` also has `uart_2ndstage=0` and `os_check=0`, measured at 0.15 s of start-up (`docs/RPI5.md`). Since 11 Dec 2026 also `arm_freq=3000`, `initial_turbo=0` and `over_voltage_delta=50000`: the rate the image asks for when a fan turns, and the voltage that goes with it (`docs/DESIGN.md`, D15).

`enable_rp1_uart=1` makes the firmware set RP1 UART0 to 115200 bps, and `pciex4_reset=0` keeps the PCIe link to RP1 configured, so the header UART works without a PCIe driver. On first light, inherit the firmware's baud divisors on both UARTs; program them only after reading each UART's clock from the device tree.

## Architecture

The image is one flat binary with an arm64 Linux Image header, which the Pi firmware and QEMU `-kernel` both load and enter with the device tree pointer in x0. All addressing is PC-relative, so the image runs wherever it is loaded and carries no relocation code.

The repository mirrors upstream's Phase 02 directory, one file per concern:

```
boot.s        Image header, EL2 entry, BSS, page tables, vectors, CPU feature check
fdt.s         minimal device-tree reader: RAM, reservations, bootargs, initrd range
drivers.s     PL011 (two ports), generic timer, mailbox, PSCI reset and power-off
fbcon.s       80x25 text console on the mailbox framebuffer
font8x8.inc   public-domain glyphs, as upstream
runtime.s     model binding, arena, bootargs options
smp.s         PSCI core start, spin-barrier parallel-for
kernel.s      banner, asm-llm> REPL, slash commands, chat loop
serial.s      LLM port: framing and request loop
sd.s          polled SDHCI, reading only (gate G1, option B)
fat.s         model.asmbin from a FAT32 card, reading only
board.inc     assemble-time constants for BOARD=rpi5 or BOARD=virt
engine/       math.s  matmul.s  tokenizer.s  transformer.s  constants.inc
link.ld
sdcard/       config.txt, cmdline.txt
tests/        Linux test driver for the engine, kernel vectors, QEMU and hardware tests
tools/        llmserial.py, pi.py, mksd.sh, export_weights.py (upstream's exporter)
docs/         DESIGN.md, RPI5.md, CARD.md (the setup guide)
```

`board.inc` holds what differs between the two targets as constants: UART bases, PSCI conduit (`smc` on the Pi, `hvc` or `smc` on `virt`), core count, mailbox and SD addresses. The device tree supplies only what varies per boot: RAM ranges, reservations, bootargs and the initrd range.

The engine files assemble two ways, as upstream's `shared/` does: into the image, and into a Linux test program used only by `tests/`. The test driver's syscalls live in `tests/`, never in `engine/`.

Boot and run sequence:

1. `boot.s` sets up EL2, clears BSS, checks CPU features, builds the identity map and installs vectors.
2. `fdt.s` reads RAM ranges, reservations, bootargs and the initrd range.
3. `smp.s` starts cores 1 to 3 through PSCI.
4. `runtime.s` binds the model in place (initrd on QEMU; whatever gate G1 selects on the Pi) and carves the KV-cache arena.
5. `kernel.s` prints the banner, then polls both UARTs. A console line or an LLM-port frame becomes one generation, with tokens written back to the side that asked.

The engine serves one request at a time and holds one KV cache. Each interface owns the conversation while it is talking; a request from the other side resets the KV cache first and the console prints one line saying so. A request that arrives while the engine is busy gets a BUSY error.

## Serial LLM interface

The Pi exposes two serial ports with different jobs: the debug UART is the human console, and the header UART is the program-facing LLM port.

| Port | Connector | Adapter on the Spark | Role | Default |
| --- | --- | --- | --- | --- |
| Console | 3-pin debug connector | Raspberry Pi Debug Probe | Boot log and `asm-llm>` REPL | 115200 8N1 |
| LLM port | Header pins 8 (TX), 10 (RX), 6 (GND) | 3.3 V USB-TTL adapter | Framed protocol, or a second text REPL | 115200 8N1 |

Bootargs in `cmdline.txt` select the mode: `llm_port=frames` (default), `text` or `off`, and `llm_baud=N` for higher rates once tested.

**Messages.** In `frames` mode the port speaks a protocol of our own, kept to seven message types. Host to Pi: GENERATE (flags for reset and think, max tokens, temperature, top-p, seed, then the user text in UTF-8), CANCEL and PING. Pi to host: READY (protocol version, context length, threads), TOKEN (raw bytes of one token), DONE (stop reason, prompt and generated token counts, prefill and decode nanoseconds, context position) and ERROR (one code byte). The Pi applies the chat template; the host sends plain text. The exact byte layout is fixed in `docs/DESIGN.md` before any code.

**Framing.** A UART can drop or corrupt bytes, so the link must resynchronise by itself. Each message is one type byte, the body and a CRC-16, COBS-encoded and ended by a zero byte. A frame with a bad CRC is dropped and answered with ERROR; the receiver picks up again at the next zero byte. PING makes the Pi resend READY, so a host can attach at any time.

**Receive rule.** The platform runs with interrupts masked and polls everything. While the model computes, the port is polled about once per token, and a PL011 receive FIFO holds 32 bytes. The host therefore sends nothing but CANCEL while a request is in flight; GENERATE frames are accepted only when idle, when the loop polls tightly. Milestone 8 hardens this with RTS/CTS or an interrupt-fed receive ring.

**Host tool.** `tools/llmserial.py` (Python, pyserial) is the only host software: `chat`, `ask`, `bench` and `ping` against a serial device such as `/dev/ttyUSB0`, and the library the tests import.

**In QEMU.** A second `-serial` option should give `virt` a second PL011 on recent QEMU; verify this in M0. If it does not, test the LLM port by assembling with the console and LLM port swapped onto the single UART. Tests attach through a Unix socket.

## Milestones

Ten milestones, each ending in an acceptance check, a size report, and a stop for review. Milestones 0 to 4 need only the Spark; 5 onward need the Pi and a person at the bench.

### M0. Workstation, repository and oracle

- Confirm the host: `uname -m` reports `aarch64` on DGX OS or another Ubuntu-based Linux. Install with apt: `binutils`, `make`, `clang`, `lld`, `qemu-system-arm`, `qemu-user`, `python3-serial`, `python3-numpy`, `git`. The native tools target the Pi's architecture, so there is no cross toolchain and no container.
- Check that `/dev/kvm` exists and the user may open it. With KVM, QEMU runs the full model at near-native speed; without it, QEMU tests use TCG and the full-model QEMU run is dropped.
- Create the new repository. Clone upstream and jpr5 beside it as read-only references; neither is a submodule or a build input.
- Build jpr5's Linux engine natively with `A64_EXACT=1`, export Qwen3-0.6B to `.asmbin` v2 with upstream's exporter, and record reference output for upstream's five parity prompts plus input and output vectors for each numerical kernel.
- Assemble a ten-line hello image for `BOARD=virt` and see it print in QEMU.

Accept: references and vectors are stored under `tests/expected/`, and the hello image prints in QEMU on the Spark.

### M1. Design document, no code

- Write `docs/DESIGN.md`: the eight rules, register and naming conventions, macro policy, file map, memory map, a size estimate per file.
- Inventory every routine in upstream `shared/`: keep or drop, and which reference its A64 form is ported from.
- Fix the serial protocol's byte layout.

Accept: a person has reviewed the document before any assembly is written.

### M2. Engine port

- Port `math.s`, `matmul.s`, `tokenizer.s`, `transformer.s` routine by routine under rule 7. Each routine passes its kernel vectors before the next is started.
- Build the Linux test driver in `tests/` and run the whole engine natively on the Spark: synthetic models first, then the 614 MiB model.
- Run the same tests under `qemu-aarch64 -cpu cortex-a76`. The Spark's cores implement far more than the Pi's, so an instruction the Pi lacks must fault here, not on the bench.

Accept: the exact build is byte-identical to the references on all five prompts at 1 and 4 threads; the sdot build gives the same bytes at every thread count; `engine/` contains no syscall and nothing on the dropped list.

### M3. Bare metal on QEMU virt

- Write `boot.s`, `fdt.s`, `drivers.s`, `runtime.s`, `smp.s`, `kernel.s`. Boot with `-kernel` and `-initrd`.
- REPL as upstream: `/clear`, `/new`, `/reset`, `/think`, `/nothink`, `/bench`, `/help`, `/reboot`, `/halt`; multi-turn chat with a persistent KV cache, the `ctx=X/N` stats line and the automatic reset near the limit.
- Bootargs as upstream: `prompt=`, `max_tokens=`, `ctx=`, `threads=`, `think=`, `raw=`, `single_turn=`, `temp=`, `topp=`, `seed=`, `print_tokens=`, `shutdown=`.
- Run under TCG with `-cpu cortex-a76 -smp 4` at EL1 and EL2. If KVM is available, also run the full model with `-accel kvm -cpu host -smp 4`.

Accept: a scripted session matches the references at 1 and 4 cores, at EL1 and EL2.

### M4. LLM serial port in QEMU

- Write `serial.s` and `tools/llmserial.py`.
- Tests: READY and PING, generation equal to console output, cancel during prefill and decode, every error code, corrupted frames and resynchronisation, a fuzz pass.

Accept: the suite is green and a 1,000-request soak on a synthetic model shows no framing error.

### M5. First light on the Pi

- Stage the SD card with `tools/mksd.sh`. Print on the debug UART: exception level, MIDR, CNTFRQ, RAM ranges and reservations, bootargs, board revision.
- Start cores 1 to 3 with PSCI. Echo characters on both UARTs. Read the ARM clock rate through the mailbox.
- Run gate G1 (next section).

Accept: 4 of 4 cores online, both UARTs echo, and every row of the facts table is confirmed or corrected in `docs/RPI5.md`.

### M6. Model on the Pi

- Implement the loader G1 selected. Generate first tokens. Run the parity prompts with the exact build, then switch to the sdot build.

Accept: all five parity prompts are byte-identical to the references in the exact build on real hardware.

### M7. HDMI console

- Allocate a framebuffer through the mailbox. Write `fbcon.s` after upstream's: shadow cell buffer, repaint of changed cells only, 8x16 cells from the 8x8 font, 2x scale from 1280x800 up.
- Mirror console output to the screen; with no display, stay serial-only.
- (Done 10 Dec 2026. The Pi 5's firmware picks the display's size and gives 16-bit pixels only; `docs/RPI5.md` has the entry. Changed 11 Dec 2026: no shadow buffer and no repaint of changed cells only; text that moves up is painted again whole, in memory order, which measured less than half the cost on the Pi.)

Accept: a photo shows the boot banner and a chat turn on screen.

### M8. Performance and hardening

Started ahead of M7 on 10 Dec 2026, at Tim Ellis's word on the first rates from the board (14.9 tok/s prompt, 10.9 decode): "bit slow then. this needs to be properly optimised for this arm variant, its cache, its ram layout, neon and so on. everything."

- Print the CPU clock at boot and pin it at maximum (`force_turbo=1` or one mailbox request).
- Tune the one sdot kernel for the Cortex-A76: rows per pass, prefetch distance, 3 against 4 threads. Each experiment is an assemble-time constant; only the winner stays in the source.
- If another weight layout proves much faster, prefer an exporter option that writes the layout to the file. A copy made at boot is allowed since 9 Dec 2026 (rule 3's note) where it measures faster and says what it costs in start-up time and memory.
- Harden serial receive with RTS/CTS or an interrupt-fed ring, whichever costs fewer bytes. Run a 24-hour soak with an active cooler.

Accept: a tok/s table sits in `docs/RPI5.md`, and the soak shows zero framing errors and zero hangs.

### M9. Documentation and release

- Write `docs/RPI5.md` in upstream's README style: build, wiring, SD layout, commands, protocol, size breakdown, verified and not-verified lists.
- Package the SD files without the model, and open an issue upstream asking to be listed under Ecosystem.

Stretch goals, each a separate decision that says what its bytes buy: USB keyboard through RP1 xHCI; other Qwen3 sizes. The UART chainloader for development was decided on 9 Dec 2026 (Tim Ellis: "yes build the serial loader"): `tests/loader.s`, an image of its own for the bench card, no bytes in the shipped image (`docs/DESIGN.md`, D10).

## Risks and decision gates

The largest unknown is how 614 MiB of weights reach RAM on the Pi, so that question gets its own gate in milestone 5. Upstream and QEMU hand the model over as an initrd; the Pi firmware probably cannot at this size.

### Gate G1: model loading

| Option | New code | Assessment |
| --- | --- | --- |
| A. Firmware initramfs (`initramfs model.asmbin followkernel`) | None; same path as QEMU and as upstream's `-initrd` | The docs cap a ramdisk file at 180 MB on Pi 4 and later, and a Raspberry Pi engineer says boot files load into the first gigabyte ([docs](https://www.raspberrypi.com/documentation/computers/config_txt.html), [forum](https://forums.raspberrypi.com/viewtopic.php?t=371810)). Expect failure; the test takes under an hour. |
| B. `sd.s`: polled SDHCI plus read-only FAT32, in our own assembly | A few hundred lines, written fresh | Self-contained. The expected answer, and the largest single cost in bytes. |

**Decided on the board, 9 Dec 2026: option A.** The firmware loaded all 614 MiB as an initramfs in 27 s and the bytes arrived whole (`docs/RPI5.md`). `sd.s` is not written.

**Changed 10 Dec 2026 to option B** (Tim Ellis: "do the sd driver"; `docs/DESIGN.md`, D14). Those 27 s were most of the time from power to prompt. `sd.s` and `fat.s` read the file in 6.7 s, and `config.txt` loses its `initramfs` line.

Rule: test A. If it works, `sd.s` is never written. If it fails, write B; QEMU keeps model work moving meanwhile. U-Boot and community UEFI firmware could also load the file, but both put third-party code on the card and break rule 1, so they are not options.

### Other risks

| Risk | Mitigation |
| --- | --- |
| The engine port introduces a numerical bug | Per-routine kernel vectors, then whole-engine byte parity, all before bare metal (M2) |
| Size grows without buying anything | Size reported per file at every milestone; a change that adds bytes says what they buy |
| Ported code drags in its source's structure | Rule 7; the routine inventory in M1 names what is dropped before porting starts |
| One sdot kernel on file-layout weights is slow on the A76 | Measure in M8; a kernel of this board's own is allowed (rule 3's note) |
| UART receive overrun while the model computes | The receive rule in the protocol; then RTS/CTS or interrupt-fed receive in M8 |
| CPU clock after firmware hand-off is unknown without an OS governor | Read it through the mailbox, print it at boot, pin it at maximum |
| Firmware and TF-A occupy low RAM | Allocate only from device-tree `/memory` minus every reservation, never below the image end |
| C1 and D0 SoC steppings and EEPROM versions differ | Print board revision at boot; record EEPROM version with every hardware result |
| Thermal throttling under a 4-core load | Active cooler; log temperature in the soak if the mailbox exposes it |
| QEMU `virt` has no RP1, mailbox or SD controller | Those three are Pi-only code paths; keep them small and test them on hardware with captured logs |

## Working rules

Claude Code does everything that runs on the Spark and stops wherever hands on hardware are needed. Export this doc as Markdown to `docs/PLAN.md` in the new repository, then start Claude Code with: "Read docs/PLAN.md. Start at M0. Stop at every acceptance check and at anything that needs the bench."

Rules for Claude Code:

- The eight design rules outrank convenience. When a rule and a shortcut conflict, stop and ask; do not bend the rule.
- Target code is A64 assembly in GAS syntax that assembles with both GNU `as` and clang. Never use x18; keep `sp` 16-byte aligned. Host tools are Python 3 with pyserial and numpy.
- Assemble everything with `-march=armv8.2-a+dotprod`. A test that passes only on the Spark's own CPU proves nothing about the Pi; it counts once it passes under `-cpu cortex-a76`.
- Never copy a file from a reference repository into the tree. Port one routine at a time, rewritten to `docs/DESIGN.md`, with its origin credited in the file header and `NOTICE`.
- Add no option, abstraction or code path without a named user in this plan. Delete experiments once they are decided.
- Report stripped image size, per file, at the end of every milestone.
- Make targets: `make`, `make run` (QEMU), `make test`, `make test-hw PORT=... LLM_PORT=...`, `make size`.
- Read addresses and clocks from the device tree before trusting this plan. Where they differ, fix `board.inc` and correct `docs/RPI5.md`.
- Never write to a block device: no `dd`, `mkfs`, `wipefs` or `parted` on `/dev/sd*`, `/dev/mmcblk*` or `/dev/nvme*`. `tools/mksd.sh` only copies files into a mounted volume path passed by the user. (Set aside twice at Tim Ellis's word, each time for one device: `docs/DESIGN.md`, D18 and D21.)
- Never report a hardware result without the captured serial log saved under `tests/logs/`.
- Ask first before using `sudo`, adding a host dependency or downloading the model checkpoint.
- One commit per logical change; end each milestone with green tests and a short entry in `docs/RPI5.md`.

Bench tasks for the person:

- [ ] Gather a Pi 5 with 2 GB or more, active cooler, 27 W supply, microSD card, USB card reader, micro-HDMI cable, Raspberry Pi Debug Probe, a 3.3 V USB-TTL adapter and jumper wires.
- [ ] On any computer, update the Pi's EEPROM bootloader with Raspberry Pi Imager, then format the card once as FAT32 (an MBR or a GPT partition table; the model's file is read from the first partition).
- [ ] Wire the LLM port: adapter RX to pin 8, adapter TX to pin 10, ground to pin 6. Leave the adapter's power pin unconnected.
- [ ] Plug both serial adapters into the Spark and add the user to the `dialout` group.
- [ ] Give Claude Code the two stable device names under `/dev/serial/by-id/` and the path where the card mounts.
- [ ] Swap the card and power-cycle when asked; send a photo of the screen at M7.

## Sources

- [alesha-pro/llm.asm, 02-baremetal-os](https://github.com/alesha-pro/llm.asm/tree/main/02-baremetal-os): the project being ported; read from a clone on 30 Nov 2026.
- [jpr5/llm.asm](https://github.com/jpr5/llm.asm): A64 engine, bare-metal platform, worker protocol; read from a clone on 30 Nov 2026.
- [Raspberry Pi config.txt documentation](https://www.raspberrypi.com/documentation/computers/config_txt.html): kernel file names, `enable_rp1_uart`, `pciex4_reset`, initramfs and ramdisk limits.
- [Raspberry Pi forum: SWD and earlycon on the Pi 5](https://forums.raspberrypi.com/viewtopic.php?t=370966): both UART addresses.
- [Raspberry Pi forum: starting secondary cores on Pi 5 bare metal](https://forums.raspberrypi.com/viewtopic.php?t=393981): PSCI over SMC.
- [DIY OS on Raspberry Pi 5, part 4](https://zenn.dev/smallkirby/articles/ea6ed480e51bd4?locale=en): load address, MPIDR layout, PSCI `CPU_ON`.
- [Raspberry Pi forum: max initramfs size for the Pi 5](https://forums.raspberrypi.com/viewtopic.php?t=371810): first-gigabyte loading.
- [worproject/rpi5-uefi](https://github.com/worproject/rpi5-uefi), [seanmcadam/pi-dns-kernel](https://github.com/seanmcadam/pi-dns-kernel), [hatter6822/rpi5\_machine](https://github.com/hatter6822/rpi5_machine): UEFI status, SD controller address, QEMU model.

## Optional: a USB keyboard (planned 24 Dec 2026; the computer's half built that day on the branch `usb-kbd`, not run on a board)

Tim Ellis: "consider how optional usb keyboard support might work, e.g. compile in one locale to save space. optional so if its off there is no penalty for it existing." This is M9's stretch goal written out. It is an option, so it is an exception to rule 3, and it adds bytes, so it says what they buy (rule 2): `docs/DESIGN.md`, D35.

The plan as first written asked him three things. His answer, the same day: "US, UK, swedish, spanish. your choice on other two points. we can get this done, so plan it and execute it after q8 with head is done". So the layouts are `us`, `uk`, `se` and `es`; and the two points left to us, as chosen: the first cut is the card image only (`DISK=sd`), and a `KBD` image gets no row in the README's table, only a line in `docs/RPI5.md` as `DISPLAY=0` has. And on how it is done: "do it in a branch. my approval before merge. stats must prove no performance penalty with it off vs main and you must show me benchmarks then". The branch is `usb-kbd`, off main at the tag `no-kbd`. It is not merged until he says so, and before that he is shown two things: that every image built without `KBD` is byte for byte main's, and the boards' timings of an image built without it against main's.

What it buys: the Pi with a display and a keyboard is a whole machine. Today a line can only be typed over a serial adapter.

### Shape

- **A build option, off by default:** `make BOARD=rpi5 KBD=us` (or `uk`, `se`, `es`), beside `DISPLAY=` and `DISK=`. One layout is assembled in; there is no choice at run time and no second table in the image.
- **Off costs nothing:** `kbd.s` is linked only with `KBD`, and the two places outside it that know of a keyboard are under `.ifdef KBD` (`drivers.s`: one call, and a routine of five instructions). The check is the one used for every change: the list of sizes and CRCs of all images built without `KBD` is the same on main and on the branch, both built from nothing.
- **On moves nothing either:** all of `kbd.s` is in `.last`, linked last, and the one routine `drivers.s` gains is in `.last.kbd` behind that (`link.ld`). A `KBD` image is the image without it with 17 bytes changed (the size of its memory in three places, and one call in `con_line`), and the keyboard's bytes after its end. So no routine that was timed where it lies has moved.
- **Where it joins the console:** `con_line` in `drivers.s` asks two ports for a byte and returns when neither has one. With `KBD` the second ask goes through `rx3`, which asks the keyboard, `kbd_rx`, when that port has nothing. Nothing in `kernel.s` changes; `/reboot`, `/clear` and the rest work as typed text.
- **Polled, like everything else:** no interrupts. The controller asks the keyboard on the bus by itself; the CPU looks at the controller's event ring only while the console waits for a line. While a reply is written nothing looks, so the engine's loops are not touched. Whether a controller that runs and a keyboard that is asked cost a prompt or a reply anything is K4's to time.

### The USB side, as built

- The sockets are RP1's two xHCI controllers (`usb@200000`, `usb@300000`). What `usb.s` had of a controller (its start from nothing, commands, control transfers, the event ring, the cache) is now `xhci.inc`, which `usb.s` and `kbd.s` each include in their own text. An image has one of the two files, so it has that code once, and every `DISK=usb` image is the bytes it was.
- `kbd.s`: while there is no keyboard, ports 1 and 2 of both controllers are looked at twice a second. A port with something in it: its controller is started from nothing, the port reset, the device given a slot and an address (endpoint 0's packet 8 at low and full speed until the device's descriptor has said, 64 at high), its configuration read and walked for an interface of class 3, subclass 1, protocol 1 (a boot keyboard) and that interface's interrupt endpoint, the endpoint configured, SET_CONFIGURATION, SET_PROTOCOL (boot), SET_IDLE, and one transfer handed over. That is about a quarter of a second in which nothing else is polled.
- A device that is no boot keyboard, or one where any step gives up, is passed over without a word until its port has been empty. One keyboard at a time: the first found.
- A keyboard pulled out is seen at the next event, the controller is halted, and the ports are looked at again.
- **With `DISK=usb` or `DISK=nvme`:** not built. The Makefile refuses `KBD` there. With a drive on a controller the keyboard cannot start that controller from nothing, so that is K5's own piece of work.

### Keys to bytes, as built

- A boot keyboard's report is 8 bytes: the modifier bits and up to six key numbers. A key number that was not in the report before is a new key.
- **The layout** is `kbd/<name>.inc`: two tables of 54 bytes (key numbers 0x04 to 0x38 and ISO's extra key 0x64, plain and with Shift), and for `uk`, `se` and `es` a list of pairs for AltGr. 108 bytes for `us`, 113 for `uk`, 135 for `se` and for `es`, which have a list of their dead keys besides, 5 bytes.
- A character outside ASCII is a Latin-1 number in the table and goes to the console as two bytes of UTF-8; the euro sign is the one character of three. That code is assembled only for a layout that has such a character (76 bytes with the AltGr list's reading; `us` has neither). The screen's font is ASCII only, so such a letter is typed and sent to the model right but shown as the screen's mark for a character it has no glyph for.
- Enter gives a carriage return and Backspace what the serial console sends, so `con_line`'s editing is used as it is. The last key pressed repeats by the timer, after half a second and then 32 times a second (the keyboard does not repeat by itself).
- **With AltGr a key types what is printed on it, and no more.** `uk`: the euro sign on 4, the broken bar beside 1. `se`: @, the pound sign, $ and the euro sign on 2 to 5, { [ ] } on 7 to 0, the backslash on the plus key, the tilde on the diaeresis key, the bar beside the left Shift, the euro sign on E and the micro sign on M. `es`: the backslash beside 1, | @ # ~ on 1 to 4, the euro sign on 5 and E, the not sign on 6, [ ] on the two keys after P, { } on the two after N with a tilde. `us` has no AltGr: the right Alt changes nothing.
- **A dead key waits and joins the next letter** (`se` and `es`; `us` and `uk` have no dead keys and none of this in their images). `se`: the key beside Backspace is the acute accent, with Shift the grave; the key beside Enter the diaeresis, with Shift the circumflex, with AltGr the tilde. `es`: the key after P is the grave accent, with Shift the circumflex; the key after N with a tilde the acute accent, with Shift the diaeresis. Its tilde, AltGr with 4, is typed at once, as xkeyboard-config's `es` has it (Microsoft's has it dead; N with a tilde has a key of its own). The dead key types nothing. Then the next key that types a character: a letter the accent goes on, and that one letter is typed, small or capital (so á é í ó ú and ü in Spanish); Space, and the accent alone; Backspace, and nothing, the accent forgotten; any other, the same dead key too, and the accent and then that character, as a PC types it. A key that types nothing (Shift, Escape) leaves it waiting. The joined letter repeats when held; the dead key does not. The letters are Latin-1's: A, E, I, O and U with each of the five accents Latin-1 has them with, Y with the acute, the small y with the diaeresis, N with the tilde; 49 pairs on `se`, 43 on `es`. Built the same day as the rest, as part of the layouts he named: a Spanish layout that cannot type á is not one. He has not been asked.
- **Backspace takes one byte off the line,** which is `con_line`'s and not changed: after a letter outside ASCII, which is two bytes (the euro sign three), one Backspace leaves the letter's first byte in the line, with the letter gone from the screen; a second takes it, and wipes one place more on the screen than it should. So it is over the serial console in every image, for a terminal sends such a letter as UTF-8; the keyboard makes it easy to meet (å, ä, ö, ñ). `con_line` is in every image, so the cure in a `KBD` image alone is his to ask for: about 28 bytes behind the image's end and one call changed.
- Not looked at: Ctrl, the left Alt and the GUI keys, Caps Lock and its light, the arrow keys and everything else past key number 0x38, the number pad. Nothing is typed ahead while a reply is written: the first report of that time waits in the controller, the rest are never asked for.

### Cost, measured

| Build | The image |
| --- | --- |
| The card image, no `KBD` | 25,144 bytes, as on main |
| `KBD=us` | 27,928: 2,784 more |
| `KBD=uk` | 28,012: 2,868 more |
| `KBD=se`, `KBD=es` | 28,268: 3,124 more |

Of `KBD=us`'s 2,784: 20 are `rx3` in `drivers.s`; of `kbd.s`'s 2,764 the layout is 108, the controller's part from `xhci.inc` 1,064, and the keyboard's own 1,592 (the ports looked at and a device set up 848, the reports, the repeat and the queue 288, the event ring looked at 96, a key's bytes 60, and 300 for the entry and its endings, the transfer handed over and two requests). `uk` has 84 more than `us`: its list for AltGr 5, the code for that list and for characters outside ASCII 76, 3 of padding. `se` and `es` have 340 more: the list 27, the same 76, and for the dead keys 235 (the code 188, a table of seven letters by five accents 42, the layout's list 5), 2 of padding. In memory, not in the image: 48 KiB for the controller's structures.

### Steps

- **K1. A probe on the board.** `tests/kbprobe.s`, built by `make BOARD=rpi5 KBD=us kbprobe` and sent through the development loader: `kbd.s` as the image has it with no model behind it, saying what is in the ports, what was set up or where it gave up, every report and every byte. Accept: the reports of two different keyboards in each of the four sockets are in a log under `tests/logs/`. This settles what is not known: a low-speed device through our polled code, both controllers behind the one bridge, and what a port's register reads for such a device with its controller halted, as the firmware leaves it and as `kbd.s` does. **Run once, on the 8 GB board, 24 Dec 2026, with the one keyboard he has, in one socket** (`tests/logs/2026-12-24-pi5-8gb-kbprobe-ka1.log`; the entry in `docs/RPI5.md`). Settled: with a controller halted as the firmware leaves it a port's register shows what is in it; a full-speed device is addressed and read through this code, with endpoint 0's packet 64 where 8 was guessed; the second controller answers; SET_PROTOCOL and SET_IDLE answered by that keyboard; a held key repeats; a keyboard pulled out is seen. Not settled: a low-speed keyboard, the first controller and the other three sockets, a keyboard in at the start, a second plug into a socket whose controller this code has started and halted, a device that is no keyboard. The sockets, the start and the second plug go into K3's time at the board.
- **K2. Keys to bytes on the host.** `tests/keys.py` on `tests/kb.s`, in `make test`, natively and under `-cpu cortex-a76`: every key number with every set of modifiers, for each of the four layouts, against rows written as the keys are printed. **Done on the branch.**
- **K3. The option in the tree, `DISK=sd` first.** `KBD=`, `xhci.inc`, `kbd.s`, `con_line`'s third port. Accept: the suites green; every image without `KBD` the same bytes; on the board a line typed on the keyboard gives the reply the same line gives over serial (the image echoes what is typed to the serial console, so the log shows it). **The computer's half done on the branch**, with `kbd.s` run on QEMU's controllers (`make test-kbd`), which are not RP1's. The board's half is next: K1 found nothing in its way.
- **K4. Speed.** First what he asked to be shown before a merge: the branch's image built without `KBD` against main's on both boards, which are the same bytes, timed all the same. Then the seven prompts on a `KBD` image with a keyboard in, against the same image without `KBD`, display connected and not. Accept: the figures in `docs/RPI5.md`; if a running controller costs prompt or decode, the controller is stopped while a reply is written and started again after. Three states are timed, so that a difference has one cause: the build without `KBD`; the `KBD` build with no keyboard in, where no controller runs and the one difference is 48 KiB more of the image's own memory, so that the arena, with the model and the engine's buffers, starts 48 KiB higher, at the same place within a page; and the `KBD` build with a keyboard in, where one controller runs and asks the keyboard every millisecond or so, with no interrupt and nothing written to memory unless a key is pressed. **Not started.**
- **K5. The other disks.** `DISK=usb` and `DISK=nvme` with `KBD`. The 16 GB board starts from a stick and reads its model from it, so a keyboard there is this step. What it needs, as far as reading says: the Makefile's refusal lifted, and no new code. `usb.s` halts both controllers once the model is read and does not use the drive again (`disk_stop`), and `kbd.s` is first asked after that, so it can start a controller from nothing as it does now. A stick in a blue socket at SuperSpeed is on a controller's port 3, which is not looked at; a USB 2 stick is on port 1 or 2, is set up once as a device that is no keyboard, and is passed over. `nvme.s` is behind the other bridge and touches no USB controller. `xhci.inc`'s code is then in a `DISK=usb` image twice, 1,064 bytes of the keyboard's 2,764: one copy for both files would want the two files' ways of giving up told apart, in `KBD` images only, since an image without `KBD` stays the bytes it is. Then the list of sizes and CRCs again, the 17 bytes again for each disk, and the board: the stick and the keyboard on one controller and on two, and the timings. **Not started.**

### Not in the first cut

- A keyboard behind a hub, which includes keyboards with a hub inside and some docks: hub support is about another 0.6 to 0.8 KB and its own step. Such a keyboard is passed over.
- A keyboard that has no boot protocol. Nearly all have it; one that does not is passed over. Nothing is said on the console: a message would be bytes for a case the probe can show.
- Bluetooth. A wireless keyboard with its own USB receiver is a USB keyboard and should work if the receiver's keyboard interface is a boot keyboard.

Facts were read as references, nothing copied (rule 7): the xHCI specification, the HID 1.11 specification's boot protocol, the HID usage tables, and U-Boot's and Linux's drivers for what a low-speed device and an interrupt endpoint need.
