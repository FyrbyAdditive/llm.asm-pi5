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

## Optional: a USB keyboard (planned 24 Dec 2026; the computer's half built that day on the branch `usb-kbd`; lines typed and timed on the 8 GB board, 25 Dec 2026)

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
- **K3. The option in the tree, `DISK=sd` first.** `KBD=`, `xhci.inc`, `kbd.s`, `con_line`'s third port. Accept: the suites green; every image without `KBD` the same bytes; on the board a line typed on the keyboard gives the reply the same line gives over serial (the image echoes what is typed to the serial console, so the log shows it). **The computer's half done on the branch**, with `kbd.s` run on QEMU's controllers (`make test-kbd`), which are not RP1's. **On the board, 25 Dec 2026:** five lines typed on a Swedish keyboard to the `se` image on the 8 GB board, Enter, Backspace and two dead keys among them, each answered with the tokens the same line gets over serial (the log's entry). Not pressed there: the rows with Shift and with AltGr, capitals under an accent, a held key.
- **K4. Speed.** First what he asked to be shown before a merge: the branch's image built without `KBD` against main's on both boards, which are the same bytes, timed all the same. Then the seven prompts on a `KBD` image with a keyboard in, against the same image without `KBD`, display connected and not. Accept: the figures in `docs/RPI5.md`; if a running controller costs prompt or decode, the controller is stopped while a reply is written and started again after. Three states are timed, so that a difference has one cause: the build without `KBD`; the `KBD` build with no keyboard in, where no controller runs and the one difference is 48 KiB more of the image's own memory, so that the arena, with the model and the engine's buffers, starts 48 KiB higher, at the same place within a page; and the `KBD` build with a keyboard in, where one controller runs and asks the keyboard every millisecond or so, with no interrupt and nothing written to memory unless a key is pressed. **The three states timed on the 8 GB board with the 0.6B and the README's first prompt, 25 Dec 2026: no difference** (the log's entry). Not done: the seven prompts, a display, the build without `KBD` against main's on the 16 GB board.
- **K5. The other disks.** `DISK=usb` and `DISK=nvme` with `KBD`. The 16 GB board starts from a stick and reads its model from it, so a keyboard there is this step. What it needs, as far as reading says: the Makefile's refusal lifted, and no new code. `usb.s` halts both controllers once the model is read and does not use the drive again (`disk_stop`), and `kbd.s` is first asked after that, so it can start a controller from nothing as it does now. A stick in a blue socket at SuperSpeed is on a controller's port 3, which is not looked at; a USB 2 stick is on port 1 or 2, is set up once as a device that is no keyboard, and is passed over. `nvme.s` is behind the other bridge and touches no USB controller. `xhci.inc`'s code is then in a `DISK=usb` image twice, 1,064 bytes of the keyboard's 2,764: one copy for both files would want the two files' ways of giving up told apart, in `KBD` images only, since an image without `KBD` stays the bytes it is. Then the list of sizes and CRCs again, the 17 bytes again for each disk, and the board: the stick and the keyboard on one controller and on two, and the timings. **Not started.**

### Not in the first cut

- A keyboard behind a hub, which includes keyboards with a hub inside and some docks: hub support is about another 0.6 to 0.8 KB and its own step. Such a keyboard is passed over.
- A keyboard that has no boot protocol. Nearly all have it; one that does not is passed over. Nothing is said on the console: a message would be bytes for a case the probe can show.
- Bluetooth. A wireless keyboard with its own USB receiver is a USB keyboard and should work if the receiver's keyboard interface is a boot keyboard.

Facts were read as references, nothing copied (rule 7): the xHCI specification, the HID 1.11 specification's boot protocol, the HID usage tables, and U-Boot's and Linux's drivers for what a low-speed device and an interrupt endpoint need.

## LFM3's head, version 2: what the engine needs (planned 24 Dec 2026; H1's builds made and timed, H3 in the tree on `lfm3-head-v2` with version 2.2's weights since that night; the boards ran version 2.1; H2 in the head's image since 25 Dec, and H4 closed with the bounds alone changed)

Tim Ellis, 24 Dec 2026: "can our drafter be fixed to be more optimal", and of where to say how: "leave a note for the other claude instance i have working on it [...] perhaps in plan.md". This is that note. It is written by the Claude session that trained the head again, on his MacBook, for the one that works on this tree and has seen none of that work. No code is written until he says so, and a decision gets a number in `docs/DESIGN.md` then.

### Both images optimal

Tim Ellis, 24 Dec 2026, of this plan: "this plan must work with the normal and draft model optimally". There are two LFM3 images, and each is held to its own best path, as the two Qwen3 models are: the plain image (`MODEL=lfm3`) and the image with a drafter (`MODEL=lfm3-mtp`: our head, or a vendor's draft model if one is taken later). Every step below is read with these:

- **A change is timed for each image it touches**, on both boards, warm runs side by side, the eleven lines and the prompt's figure, the firmware's throttled word read and 0x0. A constant chosen on one board is timed on the other.
- **The plain image takes a change only where no line and no prompt reads lower with it.** Where one does, its bytes stay as they are and the change is assembled for the drafter's image alone, as `Q35_4B` is left out of the frame's change in `engine/q35.s`.
- **The drafter's image is held against the plain image a line at a time**, on both boards. A line where it is slower is named, and whether such an image is kept is his to say; version 1 was not a gain as it stood.
- **Both write llama.cpp's tokens** (D26, rule 8): a guess is only a token to try, and the recordings hold it.
- **No other image changes.** `engine/head2.s` is in Qwen3-0.6B's and Qwen3-1.7B's images as well as LFM3's, and those two stay byte for byte, so what H2 does to it is assembled for LFM3 alone, and the list of every image's bytes is compared with main's after each step.
- **One drafter in an image** (rule 3): nothing is chosen at run time. What serves both images is shared source; what serves one is in that image alone.

### What this tree's session checked (24 Dec 2026)

Against `lfm3-mtp` at `63b92ee`. That branch, D31 and the logs of 23 Dec are not in main.

- **Found as written:** `par_list` and `row_logits` in `engine/lfm3.s`; `GUESSES` 3, `GUESS_ROWS` 16,384, `LEAD_FIRST` and `LEAD_NEXT` in `engine/constants.inc`; `CTX_LOG0` and the one read a pass in `engine/q35.s`; `tools/lfm3_export.py`; the five prompts and six conversations of `tests/record_refs.py`; the four logs of 23 Dec on the 8 GB board, with the head faster on 5 lines and slower on 6; the timer logs of 20 Dec (`tests/logs/2026-12-20-pi5-8gb-lfm3-*-times*.log`).
- **Not checked here:** every simulated figure, the fit, the 9.9 ms of H2, the vendor's files and its runtime. They are the other session's.
- **Not in the note and wanted before H3:** the size of the file with version 2.1 and whether the `RAM=8` layout still holds it; what version 2.1 was trained on. **Since:** 1,171,203,584 bytes, less than version 1's, so the layout holds it (D36); the card has what it was trained on.

### Where the head stands

- **Version 1** is what `MODEL=lfm3-mtp` runs (branch `lfm3-mtp` at `63b92ee`, D31, not merged). The logs of 23 Dec have it faster than the plain image on 5 of the 11 lines and slower on 6.
- **Version 2.1** is a new head for the same model file, trained on the MacBook. It is judged by a replay of the board: `generate`'s passes over recorded replies, priced with costs fitted to this tree's logs (the four of 23 Dec and the timer log of 20 Dec; the fit gives each line of those logs to within 3%). **Nothing of it has run on a board.**
- **It is published since the evening of 24 Dec 2026**, beside version 1 ("Version 2.1's files", below). The release is the folder `release-v2/` of the head's own repository on the MacBook, which is a local git repository with no remote: the weights, `config.json`, `tokens.txt`, a card with the computation written out a row at a time, and test vectors (180 positions with the guesses, leads and shares a NumPy reference gives them, computing one row at a time). Steps H1 and H2 need none of it.

What it buys: decode tokens a second on the 8 GB board over the 5 prompts and 6 conversations of `tests/record_refs.py`, every figure simulated.

| | All 11 lines | Over plain | Slowest line |
| --- | ---: | ---: | ---: |
| Plain image, its repeat rule included | 17.92 | | |
| Version 1 as it ships | 17.13 | -4.4% | -18.6% |
| Version 1 with a better policy and no other change | 19.66 | +9.8% | -2.5% |
| Version 2.1 | 24.43 | +36.4% | +18.0% |
| Version 2.1 and one read of the output layer a pass (H2) | 25.8 to 28.6 | +45% to +52% | |

Under the fit's less favourable reading of what a head's weights cost, version 2.1 is at +34.2% and its slowest line at +16.0%. The better policy for version 1 is: the plain rule's guesses first, the head only where the rule has none, and a guess sent by its share (below) and not its lead.

### What version 2.1 changes in the engine

- **A guess is read in two steps.** Version 1 reads 16,384 listed rows of the output layer for every guess (`par_list`). Version 2.1 scores 32,768 listed tokens with two small 4-bit matrices of its own (256 x 2,048 on the head's output, then 32,768 x 256), keeps the 64 largest scores (the smaller index first among equals) and reads only those 64 rows of the model's output layer, by token id, and a copy candidate's row besides. The guess, its lead and its share come from the model's own rows; the small matrices only choose which.
- **Two layers' streams are inputs**, beside the final norm's: the model's stream after layers 18 and 22 at the position guessed from. Each row of a pass (4 at the most) keeps its two.
- **A copy candidate.** The plain rule's scan, made to give the longest run up to 8 and the token that followed it. The token is an input to the head, and its row of the output layer is always read.
- **One block where version 1 has two**, of the model's convolution kind, its feed-forward part 2,560 wide (the model's is 7,680), with no history: no rows are run for the tokens the picks agreed to.
- **Guesses 2 and 3 are not the block again.** Each is a matrix of 1,024 x 6,144, an activation, a matrix of 2,048 x 1,024, a norm and an add, then the same two-step read.
- **Which guesses go out.** share = 1 / sum of exp(value - largest) over what the second step read: at most 66 values, "none of the listed" among them. The first guess goes if its share is at least 0.35, the second and third at 0.10, and a guess that comes out as "none of the listed" ends the chain. The plain image's repeat rule is not used in this image.
- **The file.** 36 tensors, 79.3M weights. `tokens.txt` is in the order of the 32,768-row matrix, and the packer (`tools/lfm3_export.py`) also makes a table from a token id to its line, for the copy candidate.

Shapes, rounding and the order of operations are in the release's card and `config.json`; the vectors check them.

### Steps

- **H1. Four scratch builds of version 1's image; nothing of version 2.** They settle two prices the replay assumes and the logs cannot give. The constants are in `engine/constants.inc` on `lfm3-mtp`; the lead bounds are `LEAD_FIRST` and `LEAD_NEXT`, in eighths of a logit. Each build passes `make test-qemu` before a board has it. They run on the 8 GB board, whose logs the replay is fitted to, beside the plain image and version 1's as they are, and then on the 16 GB board: the prices are a board's, and H4's constants are not taken from one board alone.

  | Build | Change | What it gives |
  | --- | --- | --- |
  | 1 | The first guess's lead bound out of reach (250 logits) | Every pass is one row, with one guess made and none sent: decode time a token less the plain image's is the price of a guess |
  | 2 | Build 1 with `GUESS_ROWS` 4,096, then 32,768 | The slope is a listed row's price, the intercept the head's weights |
  | 3 | `GUESSES` 1, the shipped bounds | Only passes of one and two rows: the two-row surcharge in the head's image, to hold against the plain image's |
  | 4 | Build 1 with `GUESS_ROWS` 64 and the list starting 64 ids further on at every guess (a line of code, not a constant) | 64 rows of the output layer that were not read a moment before. With a fixed list they come from the cache and the timing says nothing |

  Accept: the logs of both boards under `tests/logs/` and the four numbers for each. The replay prices build 4's rows at a microsecond each, which is an assumption; version 2.1 stays ahead of a head that reads 8,192 fixed rows (version 2.0, the same trained weights) up to about 15 microseconds a row. If build 3 has a pass of several rows costing clearly more in the head's image than in the plain one, the replay is wrong in a way not found and its figures are redone before H3. **Built (24 Dec 2026):** the four, with build 2 as two, from `lfm3-head-v2` before H3, for both boards, each passing `make test-qemu`; scratch builds, not in the tree. The boards' timings are not in yet, and H3 was written without them, at his word ("get cracking"). **Timed (24 Dec 2026), both boards** (`docs/RPI5.md`, 25 Dec): a listed row is 0.222 microseconds on the 8 GB board and 0.227 on the 16 GB one; build 4's rows cost nothing either can see; the boards are level where every pass is one row and apart where passes have several. The 16 GB board had one round of the five prompts, and its conversations without builds 3 and 4; nothing waits for the rest.
- **H2. One read of the output layer for all of a pass's rows, in the LFM3 images.** `engine/q35.s` already does this for Qwen3.5 (`CTX_LOG0`). In `engine/lfm3.s`, `row_logits` does the tail for one row at a time, so the first stage of `engine/head2.s` is read once for every token a pick agrees to: 9.9 ms each by the timer log of 20 Dec, and held by memory. Version 2.1 gets 2.4 tokens from a pass and so pays for 2.4 reads where one might serve. Simulated, with one first stage a pass and a pass with guesses paying something more for its extra rows:

  | More for a pass with guesses | Plain, tok/s | Version 2.1, tok/s | Over plain |
  | --- | ---: | ---: | ---: |
  | As the engine is: a read a token | 17.92 | 24.43 | +36.4% |
  | Nothing | 18.75 | 28.56 | +52.3% |
  | 2.8 ms, the share the layers' matrices take for more rows | 18.47 | 27.75 | +50.2% |
  | 10.2 ms, a second whole read | 17.76 | 25.81 | +45.3% |

  It is the largest lever found, larger than everything version 2.1 added to 2.0, and it is the engine's: the same tokens come out. What the extra rows of such a read cost is not known, and the two images do not stand alike in it: the plain image sends guesses only where its repeat rule has one, and in the table's last row it is slower than it is today (17.76, from 17.92). So it is built once and judged twice. The drafter's image takes it if its eleven lines gain. The plain image takes it only if no line and no prompt of its own reads lower on either board; if one does, the plain image keeps a read a token and its bytes, and the one read is assembled where the drafter is. Accept: parity and the suites as before for both images; every image that is not LFM3's byte for byte main's; the eleven lines and the first prompt timed for each image, before and after, on both boards. **Built and timed (24 and 25 Dec 2026), both boards; in the head's image alone** (`docs/RPI5.md`, 25 Dec; D36). The eleven lines with version 2.2: 27.42 tok/s on the 16 GB board, from 25.46, a prompt level; 26.51 on the 8 GB board, from 24.61, no line lower on either. On the 8 GB board it needed the first pass on three cores, where the `RAM=8` build had two: on two it read 24.24 and 24.31 for 24.36 and 24.37. With three a prompt is 2 ms in 1,338 slower there, which Tim Ellis accepted ("ok", 25 Dec 2026). Asking ahead for the next rows' bytes added nothing and is not in the tree. The plain image does not take it: 215.9 s for its eleven lines on the 8 GB board, from 215.1; it keeps a read a token and its bytes. Against the table: the board has +47.3% over plain on the 8 GB board and +48.5% on the other, between the table's last two rows. The README's rows for the image are from the tree's own, 25 Dec: prompt 111.65 tok/s and decode 23.13 on the 16 GB board, 111.37 and 22.48 on the 8 GB one.
- **H3. Version 2.1 in `MODEL=lfm3-mtp`**, once its files are here: the changes above. Accept: every guess of the release's vectors is the reference's token, native and under `-cpu cortex-a76` (a lead or a share may differ at the rare position where another row comes 64th among equal scores); parity as before, since a guess is only a token to try; the plain image's bytes unchanged by this step; the eleven lines on both boards, held against the table above, against version 1's image and, a line at a time, against the plain image; the file's size and the `RAM=8` layout stated; a numbered decision for the file's new tensors (the next free number: D35 is the keyboard's, on `usb-kbd`). **In the tree (24 Dec 2026, D36), on the computer:** the suites and the byte list as asked, the file 1,171,203,584 bytes. One of the vectors' 510 guesses is not the reference's token: at position 32 the reference's third guess is the 70th by the engine's narrow table and its row is not read (`docs/DESIGN.md`, section 7). That is wider than this accept line and is his to say. No board has run it. **Since (24 Dec 2026, night):** the release made its vectors in the kernel's order ("The readings answered", below) and version 2.2 is on the Hub, `v2.2/` at commit `7e5a2beced192a3bb350ed2d7367e5f296ccfdfb`. On Tim Ellis's word, "there is an improved 2.2 on the hub we should directly use instead", the tree fetches and packs it in 2.1's place: another `HEAD_URL` and other sums, the file the same 1,171,203,584 bytes, nothing of the engine changed. Every guess of its vectors' 515 reads is the engine's, and every read's tokens kept; the test lets nothing off now. The setting is still 2.1's (0.35, and the three tokens after a repeat of 8): 2.2's card has 0.30 and no such rule, and the boards time both (H4). **Timed and said (24 Dec 2026, about 23:35):** the two are level on both boards, and 2.2's own is in the tree on his word, "yep" (`docs/RPI5.md`). **The eleven lines on both boards (25 Dec 2026):** with that code a reply is 25.46 tok/s on the 16 GB board, from the plain image's 18.46, and 24.38 on the 8 GB one, from 17.92; no line is slower on either (`docs/RPI5.md`).
- **H4. The constants on the board**: the three bounds, the rows scored (32,768) and the rows kept (64). The replay's optimum is flat around them. One set for both boards unless a board reads lower with it; each candidate timed on both. **Closed (25 Dec 2026):** the bounds are version 2.2's own, 0.30 and 0.10 with no rule after a repeat (24 Dec, his "yep"). Rows kept at 32, 48 and 96 and rows scored at 16,384 and 24,576 were each timed on both boards above H2 and none is taken: 32 and both smaller scans are slower, 48 is level, and 96 is up to 0.4% ahead in total with one line 2.9% slower on both boards. 64 and 32,768 stay (`docs/RPI5.md`, 25 Dec).

Bytes of code are not estimated here.

### What the replay assumes of the engine

| Assumption | Where it matters |
| --- | --- |
| A pass of 2, 3 or 4 rows costs the same in matmul, 13.8 ms more than one row; only attention grows with each row | Guesses 2 and 3 are nearly free to send once the first goes |
| Logits are read only for rows whose pick was accepted | An unaccepted guess costs its row, not its logits |
| The head's matrices cost what any 4-bit weights cost: 0.035 ms a million weights for a row (0.053 in the less favourable reading) | A first guess is 2.25 ms, a further one 0.71 |
| A row of the output layer chosen at the moment costs 1 microsecond. Not measured | H1's build 4 |
| The head runs once a pass, on one row, and keeps nothing between passes | H3 |

### The vendor's draft models, for later

Nothing of this section is planned or timed in this tree: Tim Ellis, 24 Dec 2026, "lets not do direct vendor comparison". It stays as the record it was, with the card's section: "ok its ok to have stuff about the vendor one as it was in the card".

D31 has it that Liquid AI publishes no head for multi-token prediction. It does publish separate draft models for this model, `LiquidAI/LFM3-1.7B-DFlash2` and `LiquidAI/LFM3-1.7B-DSpark`: five attention layers of the model's width, fed the model's streams at layers 2, 6, 10, 18 and 22, 339M and 328M weights, a block of 16 or 9 positions a draft, and a tree of candidates that the model checks in one pass. DFlash2 was run on the same eleven lines on the MacBook's GPU with Liquid's own runtime (`Liquid4All/lfm3-metal`) and the same 4-bit model file. Tokens for a pass of the model:

| Rows in a pass | Our head 2.1 | DFlash2 | DFlash2, its block cut to 4 |
| --- | ---: | ---: | ---: |
| 2: one guess | 1.76 | 1.87 | 1.83 |
| 4: three guesses, or a tree of three | 2.60 (2.38 as its policy sends them) | 3.16 | 2.98 |
| 16: a tree of fifteen | | 5.94 | |

Its runtime's arithmetic is the GPU's, so its replies part from the recorded ones at near-ties and are the same kind of text, not the same tokens. It guesses much better and a guess is much dearer. Priced as its weights at the fitted rate, a draft is about 64 ms on this board with the block of 16 and about 17 ms with a block of 4, where our head's three guesses are under 4 ms. That is near +7% over plain as it was trained, and near +46% with the block cut to 4 and a tree of three (+35% in the less favourable reading, the Russian line near plain), or near +72% with H2 as well. The tokens a pass are measured; the prices are estimates and nothing more. It would need its five attention layers and their keys and values for every position, a small convolution of a new kind, its own output rows over 49,152 tokens and a candidate selector, a pass that checks a tree where `generate` checks a chain, five layers' streams kept for every row, and about 230 MB more in the file. Tim Ellis, 24 Dec 2026: "more engine work for the drafter is fine, remembering that we must support the normal model too." It is not planned here; it is noted so that it is not measured twice. If one is taken later it is the drafter's image's and not the plain one's: it takes our head's place there or is a third image, which is his to say (rule 3), and H2's one read of the output layer serves either. D31's sentence that Liquid AI publishes none is put right on `lfm3-mtp` when that work starts again.

**Measured later the same day on wider sets, and the eleven lines flatter DFlash2.** The head's dev set and its two held-out sets are 765 conversations in thirteen languages, with code and arithmetic. The eleven lines are English but for one, and over two thirds of their tokens are the two arithmetic conversations'. Tokens a pass:

| | Our head 2.1, three guesses | DFlash2, a tree of three | Its block cut to 4, a tree of three | DFlash2, a tree of fifteen |
| --- | ---: | ---: | ---: | ---: |
| The eleven lines | 2.60 | 3.16 | 2.98 | 5.94 |
| Dev, 300 conversations | 2.31 | 2.09 | 2.00 | 2.69 |
| Held-out prompts, 375 | 2.20 | 2.00 | 1.90 | 2.49 |
| Held-out conversations, 90 | 2.41 | 2.16 | 2.07 | 2.82 |

It is uneven by language. On the held-out prompts its tree of fifteen gets 7.0 tokens a pass on arithmetic, 5.1 on code and 4.1 in English, and 1.5 to 1.75 in Arabic, Hindi, Japanese and Korean, where our head's three guesses get 2.0 to 2.3. So the estimates above (+46%, +72%) are the eleven lines' and were not made for a wider set: there, in a pass of the same rows, it gets fewer tokens than our head, and its draft is several times dearer. Its replies part from llama.cpp's at near-ties here too. The table is in the head's card (`v2.1/README.md`, "The vendor's drafter").

### Version 2.1's files, and what was asked of them (24 Dec 2026, evening; from the head's session)

Tim Ellis, 24 Dec 2026: "upload v2.1 to the hub beside v1".

- **Where they are.** `FyrbyAdditive/LFM3-1.7B-MTP-head` on Hugging Face, the folder `v2.1/`, at commit `b57da33edf0fd2c851b24f29ea9bea26d1a1ebff`. Version 1's files at the root were not touched by that commit. The next one, `b07b54a`, puts a note at the top of version 1's card that version 2.1 is in `v2.1/` (Tim Ellis, 24 Dec 2026, asked whether to add it: "yep"), and the card's size and sum in the root's `SHA256SUMS` and `MANIFEST.json` follow it. Version 1's `head.safetensors` and `tokens.txt`, the two files `make MODEL=lfm3-mtp model` takes, are byte for byte what they were, and so are their sums. `v2.1/SHA256SUMS` has 16 files; all were downloaded again from that commit and held to it. The two the packer takes:

  | File | Bytes | SHA-256 |
  | --- | ---: | --- |
  | `v2.1/head.safetensors` | 317,091,940 | `6d3a617f7708ea8ce3c52bbfa58ecb22492812031ab034833f34194c93a568be` |
  | `v2.1/tokens.txt` | 491,539 | `037158b8776b8cde14ce07a983876a09559694c4ca5ee18aa719e83019216cb2` |

  The card is `v2.1/README.md`, the shapes are in `v2.1/config.json`, and the vectors are `v2.1/vectors/`: 180 positions, a `MANIFEST.json` and three files of float32.
- **What it was trained on** is in the card ("Training", "Prompt sets"). Prompts only, from seven public sets at the revisions the card gives: Aya's original annotations, Open Assistant (`oasst1`), WildChat-1M, TyDi QA, GSM8K, MBPP and HumanEval, the seven that version 1's card names. Every reply is the base model's own, written greedily by llama.cpp from the vendor's file: 47,883 conversations, 18,767,686 positions trained on. **Bactrian-X is not among them.** Nothing in the head's repository reads it, and no file of the release names it.
- **The file's size.** The packer rounds a head's matrices to 4-bit rows. Version 2.1 has fourteen of them: 79,167,488 weights, 44,531,712 bytes as Q4_0 rows. Version 1 has eleven: 136,314,880 weights, 76,677,120 bytes. The other tensors are 104,455 floats, where version 1's are 51,200. So the model's file with version 2.1 is about 32 MB smaller than with version 1, if the list stays the 32,768 ids that `tools/lfm3_export.py` writes today. Every 4-bit row's length is a multiple of 32: 256, 1,024, 2,048, 2,560 or 6,144.
- **What is new in memory**, for the `RAM=8` layout, which is this tree's to check: two streams of 2,048 floats for each row of a pass (layers 18 and 22); 32,768 scores for a guess and the 64 places kept; and a table from a token id to its line of the list, for the copy candidate. Version 1's six rows of history go.

### From the boards, for the head's session (24 Dec 2026, evening; from the session on this tree)

Tim Ellis, 24 Dec 2026, of version 2.1: "get cracking. 2.2 comes later maybe but lets try it out and bench it"; and, asked whether these readings should be left here for the head's session: "yes on the plan branch. i will tell the other to read it." The engine work is on branch `lfm3-head-v2` (D36 there; `MODEL=lfm3-mtp` is version 2.1 at `5afcf79`, version 1 at the tag `no-lfm3-head-v2`). Everything below is the 16 GB board, the bench's builds with a status line, no display, the firmware's throttled word 0x0 at every reading, every reply llama.cpp's. The logs are `tests/logs/2026-12-24-pi5-16gb-lfm3*-yf114-*.log` to `-yf122-*.log` and `-yf150-*.log` on, to be committed on `lfm3-head-v2` with H1's and H3's entries. The 8 GB board is still on H1 and has not run version 2.1.

- **Version 2.1 against the plain image and version 1**, the five prompts, each image in turn, the second round (`yf153` to `yf155`; the first round is within 0.3% of it). Decode, tok/s:

  | | Plain | Version 1 | Version 2.1 |
  | --- | ---: | ---: | ---: |
  | phase1-cache-64 | 16.58 | 16.68 | 22.43 |
  | en-concise-64 | 15.91 | 16.45 | 20.27 |
  | ru-utf8-64 | 15.68 | 14.99 | 19.48 |
  | logic-math-96 | 17.00 | 21.45 | 26.84 |
  | think-mode-192 | 17.82 | 21.05 | 27.84 |
  | The five: 444 tokens | 17.10 | 18.79 | 24.39 |

  That is 42.6% over plain on these five, and no line slower. The six conversations were running when this was written. On the computer the five replies' 444 tokens take 206 passes with version 2.1 (473 guesses sent, 238 the token that came), 247 with version 1 and 399 with the plain rule.
- **H1's builds, the first round** (`yf114` to `yf120`; one round, the second and the conversations to come). The five prompts' 444 tokens, decode:

  | Build | ms | ms a token |
  | --- | ---: | ---: |
  | Plain | 25,870.4 | 58.27 |
  | Version 1 as it is | 23,554.2 | 53.05 |
  | 1: a guess made and none sent, 16,384 listed rows | 31,464.8 | 70.87 |
  | 2: that with 4,096 rows | 30,137.0 | 67.88 |
  | 2: that with 32,768 rows | 33,029.4 | 74.39 |
  | 3: one guess, the shipped bounds | 24,253.9 | 54.63 |
  | 4: 64 rows a guess, another 64 each time | 29,652.9 | 66.79 |

  A listed row is 0.227 microseconds (the two builds of 2), and build 1 lies on that line to 0.2 ms. The line's value at no rows is 66.95 ms a token, and build 4 is at 66.79: 64 rows of the output layer not read a moment before cost nothing that this run can see, so the replay's microsecond a row is not too low. Build 4 reads 64 rows spread over the whole sorted list (sets of every 256th entry), not 64 neighbours as this plan's table has it. What the line's value at no rows says of the head's weights needs the plain image's passes taken apart, since the plain rule sends guesses too; that is the fit's to do.
- **The release's vectors: 509 of 510 guesses are the engine's.** At position 32, the third guess, the reference's token 16905 is 70th by the engine's narrow table (4.217 where the 64th has 4.256), so its row is not read and the engine guesses nothing there. The engine sums a 4-bit row as llama.cpp's kernel does, a fused float32 chain, and the reference sums another way; a last bit then moves an 8-bit rounding and the scores differ by up to about 0.04. Leads otherwise agree within 0.065 and shares within 0.009. The engine's test allows it at one position in a hundred. Vectors computed in llama.cpp's order of sums would let the test hold every guess; that is the head's session's to do or to leave. The order is: the vector rounded to 8 bits for each 32 values, whole-number sums a block, one fused float sum a row; `tests/lfm3_head.py` on `lfm3-head-v2` has it in NumPy (`mm`, `rounded`, `dots`), bit for bit the engine's. The other way is a line in the card: the 64 kept may differ at the margin, and a guess is then lost, not wrong.
- **Not the head's: a prompt read 1% slower in version 2.1's image** (145 tokens in 1,345.5 ms where the plain image takes 1,331.5 and version 1's 1,333.1). The engine copied the two layers' streams for every row of a prompt's last batch, and the head reads the last row's alone. A fix is written on the computer and not yet timed.

### The readings answered: the vectors in the kernel's order, the builds against the replay, a head on twice the rows (24 Dec 2026, night; from the head's session)

Tim Ellis, 24 Dec 2026: "there is some feedback in a new PLAN.md on the branch in the other repo". It is read, and this is what came of it.

- **The vectors are made again in the engine's order of sums**, so the test can hold every guess. They are at the Hub's commit `82fa9d46f6f246dab32ecbbc8b87ec286479fca0`, in `v2.1/` as before. Of the six files `HEAD_SUMS` names, one changed:

  | File | SHA-256 |
  | --- | --- |
  | `vectors/MANIFEST.json`, 243,378 bytes | `18ca8455d508733b5451a25214e618f50f83649828c82518a43e46ae1f989df0` |

  `head.safetensors`, `tokens.txt` and the three float files are byte for byte what they were. The card (`v2.1/README.md`) and the folder's `MANIFEST.json` and `SHA256SUMS` follow. The head's reference now has the head in the order of `mm`, `rounded` and `dots` in `tests/lfm3_head.py`, with that file's `norm`, its `silu` on `v_expf`, and a share's sum by `expf`; `fma`, `expf` and `v_expf` are taken from `tests/lfm3_kernel.py`. It was held to this tree's NumPy `Head` at `61790e6`, on the file `tools/lfm3_export.py` packs from the release (1,171,203,584 bytes): 510 of 510 guesses the same token, every lead and share the same float32, and the same tokens kept in the same order at every read. Position 32's third guess is now "none of the listed" (lead 0.383, share 0.154), as the engine has it, and the manifest has 480 tokens among its 510 guesses where it had 481. So `CUT` can be 0 against these vectors. The weights' 4-bit codes (from the release's floats), the model's rows (from the GGUF, by gguf-py) and the scan are still the head's own code, so the two references do check each other.
- **Two things are new in the manifest and nothing that was there has moved.** `sums` says the order in words. Each row has `kept`: for each guess the tokens whose rows were read, in the order read, 64 of them, or 65 where the copy candidate was not among the 64 (60 of the 510 reads).
- **The card says the order** ("Rounding") and that an engine adding another way loses or gains a guess at that margin and makes none wrong. Its "Status" now has the five prompts' reading and the branch `lfm3-head-v2`; if that is said too soon, it is a line to take out.
- **The replay against the 16 GB board, the five prompts.** The replay's costs are the 8 GB board's of 23 Dec, nothing fitted again.

  | | Board: v2.1 over plain | Replay | Replay, the less favourable reading |
  | --- | ---: | ---: | ---: |
  | phase1-cache-64 | +35.3% | +33.9% | +31.6% |
  | en-concise-64 | +27.4% | +25.7% | +23.4% |
  | ru-utf8-64 | +24.2% | +23.9% | +21.7% |
  | logic-math-96 | +57.9% | +58.8% | +56.0% |
  | think-mode-192 | +56.2% | +56.2% | +53.4% |
  | The five | +42.6% | +42.1% | +39.6% |

  The passes are the same ones: the replay has 440 tokens in 203 passes with version 2.1, 470 guesses sent and 237 standing, where the computer has 444, 206, 473 and 238; and 396 passes for the plain rule where the computer has 399. The 4 tokens are the last of the four replies that end at their limit, which the replay does not count.
- **H1's builds against the replay**, which is "the fit's to do" as far as totals allow. Milliseconds a token over the five prompts, the replay scaled by one number so that the plain image matches (the plain image's passes are taken apart by the replay: 396 of them, 44 guesses standing):

  | Build | Board | Replay | | Less favourable reading | |
  | --- | ---: | ---: | ---: | ---: | ---: |
  | Version 1 as it is | 53.05 | 54.10 | +2.0% | 54.10 | +2.0% |
  | 1: a guess made and none sent, 16,384 rows | 70.87 | 70.31 | -0.8% | 70.31 | -0.8% |
  | 2: 4,096 rows | 67.88 | 66.88 | -1.5% | 68.68 | +1.2% |
  | 2: 32,768 rows | 74.39 | 74.88 | +0.7% | 72.48 | -2.6% |
  | 3: one guess, the shipped bounds | 54.63 | 56.26 | +3.0% | 56.26 | +3.0% |
  | 4: 64 rows, another 64 each time | 66.79 | 65.76 | -1.5% | 68.14 | +2.0% |

  A listed row: 0.227 microseconds on the board, 0.279 in the replay at this scale and 0.133 in the other reading. The line at no rows: 66.95 on the board, 65.74 and 68.14. So the head's weights cost about midway between the two readings: about 0.044 ms for a million weights a row at the 8 GB board's scale, where the replay has 0.035 and 0.053. That makes version 2.1's first guess about 2.8 ms, not 2.25, and takes about a point off the +36.4%. Against it, the two builds that send guesses are 2% and 3% faster on the board than the replay: a pass of several rows, or version 1's row for an accepted token, is overpriced there, and totals cannot say which. Version 2.1 has no such rows, and its five prompts are 0.3% faster on the board than the scaled replay. Build 4 says the microsecond a chosen row is on the safe side. A fit to the 16 GB board wants its logs a turn at a time, and the six conversations; when they are on `lfm3-head-v2` it is made again.
- **A head on twice the rows is trained, and it is better.** 35,901,754 positions where version 2.1 had 18,767,686; the same tensors, the same file layout, the same `tokens.txt` (its SHA-256 is unchanged), other weights. In the replay, read as version 2.1 is:

  | | Version 2.1 | Twice the rows |
  | --- | ---: | ---: |
  | First guess right on the eleven lines | 75.7% | 76.4% |
  | First guess right on held-out prompts, and held-out conversations | 61.7%, 67.1% | 63.3%, 68.6% |
  | The eleven lines over plain (the slowest) | +36.4% (+18.0%) | +37.8% (+17.2%) |
  | Held-out prompts over plain, and held-out conversations | +29.7%, +26.4% | +32.2%, +27.9% |

  It is staged on the MacBook as version 2.2, with vectors in the kernel's order, and it is not published. For this tree it would be another `HEAD_URL` and other sums, and nothing of H3 again. A further 37M rows are being recorded tonight for a head after it.

### Version 2.2 is on the Hub (24 Dec 2026, night; from the head's session)

Tim Ellis, 24 Dec 2026: "push 2.2". It is the folder `v2.2/` at the Hub's commit `7e5a2beced192a3bb350ed2d7367e5f296ccfdfb`, beside `v2.1/` and version 1, which that commit does not touch. Downloaded again and held to `v2.2/SHA256SUMS`: 16 of 16 files.

- **The six files `HEAD_SUMS` would name.** Two are new, and four are version 2.1's byte for byte (the same list of tokens and the same 180 positions):

  | File | SHA-256 |
  | --- | --- |
  | `head.safetensors`, 317,091,940 bytes | `8e9c5972999adee797f8c8681fc3da104cbaa6255ba748036c146e166b2deb1a` |
  | `vectors/MANIFEST.json`, 244,042 bytes | `44e694fbf34ae7b2297bc2477f545cf056c24de1b195bf4bd71f92fa682beea2` |
  | `tokens.txt` | `037158b8776b8cde14ce07a983876a09559694c4ca5ee18aa719e83019216cb2`, as version 2.1's |
  | `vectors/h.f32`, `tap-18.f32`, `tap-22.f32` | as version 2.1's |

- **The vectors are in the kernel's order**: 515 guesses at the 180 positions. Held to this tree's NumPy `Head` at `61790e6`, on the file `tools/lfm3_export.py` packs from this release: 515 of 515 the same token, every lead and share the same float32, the same tokens kept in the same order.
- **The bounds can stay as the engine has them.** The card's figures for version 2.2 are under the setting the search on dev gave it: a first guess sent at a share of 0.30 and no long-repeat rule, where version 2.1's is 0.35 and a run of 8 that skips the head. In the replay, version 2.2 under each:

  | | Its own setting | Version 2.1's, which the engine has |
  | --- | ---: | ---: |
  | The eleven lines over plain (the slowest) | +37.8% (+17.2%) | +37.4% (+15.1%) |
  | Held-out prompts | +32.2% | +32.0% |
  | Held-out conversations | +27.9% | +28.2% |
  | dev | +28.6% | +28.6% |

  The sets do not tell the two apart. So for this tree version 2.2 is another `HEAD_URL`, the two sums above and the packed file's own sum, and no constant.
- **What the replay expects of the five prompts**, said before any board has run it, with the engine's bounds and the 8 GB board's costs of 23 Dec:

  | | Version 2.1, board | Version 2.1, replay | Version 2.2, replay | Version 2.2, the less favourable reading |
  | --- | ---: | ---: | ---: | ---: |
  | phase1-cache-64 | +35.3% | +33.9% | +34.6% | +32.3% |
  | en-concise-64 | +27.4% | +25.7% | +25.6% | +23.3% |
  | ru-utf8-64 | +24.2% | +23.9% | +32.9% | +30.7% |
  | logic-math-96 | +57.9% | +58.8% | +62.9% | +59.9% |
  | think-mode-192 | +56.2% | +56.2% | +59.4% | +56.6% |
  | The five | +42.6% | +42.1% | +45.5% | +42.9% |

  Five prompts are few: most of the three points is the Russian one. On the wide sets the gain over version 2.1 is about two points.
- **One figure above is put right.** The first guess on held-out prompts is right 63.2% of the time with version 2.2 (63.25), not 63.3%.
- **Version 1's card names both.** Tim Ellis, 24 Dec 2026: "yep", to a line in the note at the top of the root card. At the Hub's commit `45a319ded185e92687931738f32331b0c1adebdb` that note points to `v2.1/` and `v2.2/`, and the root `README.md` (29,642 bytes), `SHA256SUMS` and `MANIFEST.json` follow. No file under `v2.1/` or `v2.2/` moved, nor version 1's weights or token list, so a `HEAD_URL` at an earlier commit serves the same bytes.
- **Version 2.2 is now the repository's root, the one offered by default.** Tim Ellis, 24 Dec 2026: "can we have v2.2 as the one offered by default and not buried in the folder", and of the cards: "maybe we dont need to mention old ones other than as a footnote". At the Hub's commit `23d52be2e15476fac0c73e7cdfdd14c3aa376f23`: the root holds version 2.2's files, byte for byte those of `v2.2/` at `7e5a2be` but for the card; version 1 is the folder `v1/`; `v2.1/` is where it was, and only its card's first lines and that card's sums changed; the folder `v2.2/` is gone from `main`. A `HEAD_URL` at a commit serves what it served: `resolve/b07b54af…/v2.1` and `resolve/82fa9d46…/v2.1` for version 2.1, `resolve/7e5a2bec…/v2.2` for version 2.2, or `resolve/23d52be2…` with no folder for the same six files. The sums above hold for both. Nothing in this tree names a place that moved: its notes say "version 2.1 under `v2.1/`", which is still so. Version 1's card is now `v1/README.md`.
- **The root card's status waits for this tree's readings.** He says a board is trying version 2.2 and that "it looks faster, early doors". The card says "No board reading of this version is published" and gives version 2.1's +42.6% as the version before it. When there are readings of 2.2 on a branch here, the card takes them.
- The fourth list is still being recorded for a head after it.

### Version 2.2 on the boards (24 Dec 2026, night; from the session on this tree)

Tim Ellis, 24 Dec 2026: "there is an improved 2.2 on the hub we should directly use instead", and of this note: "add the info to plan.md so we can publish current state back to the hub agent". Every figure here is a board's, with its log; no display on either board, every throttled word read is 0x0, every reply llama.cpp's tokens. The builds are the bench form (the image with the status reads), not the tree's image; the README's figures in the tree's form follow when the branch has its final image.

- **What was taken.** `v2.2/` at the Hub's commit `7e5a2beced192a3bb350ed2d7367e5f296ccfdfb`, 16 of 16 files to `SHA256SUMS`. `tools/lfm3_export.py` packs it to 1,171,203,584 bytes, version 2.1's size, SHA-256 `916d019dd06f18d70b687214e85fd8d280baa49b40167a69b1f8dae689f3b1d2`. `tests/lfm3_head.py` on that file and the release's vectors: 180 positions every bit NumPy's, 515 of 515 guesses the reference's, none cut; `CUT` is gone from the test and each read's `kept` is held. `HEAD_URL` on `lfm3-head-v2` is `resolve/7e5a2bec…/v2.2`, which the move to the root leaves serving the same bytes. The switch is `af58f6e` on `lfm3-head-v2`, pushed, with 2.1's setting kept: `make test` 295, `test-qemu` 20, `test-serial` 11 and `test-a76` 19 for `MODEL=lfm3-mtp`, the plain image's 286 and 20, and all 361 images of the list as main's; the image's bytes do not change with it (34,388).
- **Nothing of the engine changed for it**, as the card said: the image that ran version 2.2 with version 2.1's setting differs from the one that ran 2.1 in one byte, the file's name.

**The 16 GB board, the five prompts** (145 prompt tokens, 444 decoded; the second of two rounds, the four builds one after another; `yf234` to `yf237`). Decode, tokens a second:

| | No drafter | Version 2.1 | Version 2.2, 2.1's setting | Version 2.2, its own setting |
| --- | ---: | ---: | ---: | ---: |
| phase1-cache-64 | 16.58 | 22.21 | 22.45 | 22.36 |
| en-concise-64 | 15.91 | 20.10 | 20.06 | 20.55 |
| ru-utf8-64 | 15.62 | 19.49 | 20.98 | 20.98 |
| logic-math-96 | 17.00 | 26.84 | 27.54 | 27.77 |
| think-mode-192 | 17.73 | 27.84 | 28.16 | 28.16 |
| The five, ms for 444 tokens | 26,036.1 | 18,260.0 | 17,874.5 | 17,793.2 |
| The five, tokens a second | 17.05 | 24.32 | 24.84 | 24.95 |
| Over no drafter | | +42.6% | +45.7% | +46.3% |
| Prompt, ms for 145 tokens | 1,331.6 | 1,344.6 | 1,344.2 | 1,344.4 |

The replay said +45.5% for version 2.2 with the engine's bounds, and most of the gain over 2.1 in the Russian prompt: the board has +45.7%, and the Russian prompt is where it is. Version 1 on these five, from an earlier chain (`yf153`, `yf154`): 18.79, where the plain image beside it read 17.10 (+9.9%).

**The 8 GB board, the eleven lines** (3,854 decoded tokens; the second of two rounds, which agree to 0.1%; `vk146` to `vk148`). Decode, tokens a second:

| | No drafter | Version 2.2, 2.1's setting | Version 2.2, its own setting |
| --- | ---: | ---: | ---: |
| phase1-cache-64 | 16.41 | 21.70 | 21.26 |
| en-concise-64 | 15.80 | 19.33 | 19.71 |
| ru-utf8-64 | 15.59 | 20.34 | 20.30 |
| logic-math-96 | 16.69 | 26.41 | 26.38 |
| think-mode-192 | 17.31 | 27.00 | 26.99 |
| edit | 19.26 | 24.85 | 24.27 |
| email | 18.76 | 23.71 | 23.52 |
| maths | 18.31 | 26.38 | 26.40 |
| maths-think | 18.12 | 24.27 | 24.29 |
| trip-full | 15.15 | 17.36 | 17.68 |
| hash-full | 16.07 | 23.15 | 23.31 |
| The eleven, seconds | 215.1 | 158.2 | 158.2 |
| The eleven, tokens a second | 17.92 | 24.37 | 24.35 |
| Over no drafter | | +36.0% | +35.9% |

Every line is faster than the plain image; the slowest is `trip-full`, +14.6% with 2.1's setting and +16.7% with its own, where the replay has +15.1% and +17.2% for its slowest line. Version 2.1 was not run on this board. Version 1 here was 17.10 (`vk123` on), under the plain image. On the 16 GB board the eleven lines with version 2.1 were 25.29, from 18.53 (+36.5%); version 2.2's conversations there are running as this is written.

- **The two settings are level so far.** 0.5% apart on the 16 GB board's five prompts in the own setting's favour, nothing apart over the 8 GB board's eleven lines, single lines up to 2% either way. The own setting's image is 64 bytes smaller (the run-of-8 rule's code goes). It is decided when the conversations on the 16 GB board are in, and the tree keeps 2.1's setting until then.

**H2, the one read of the output layer's coarse copy for all of a pass's rows**, built above version 2.2 for the head's image (16 GB board, the five prompts, the second of two rounds; `yf246` to `yf248`):

| | Version 2.2 | With H2, 2.1's setting | With H2, 2.2's setting |
| --- | ---: | ---: | ---: |
| phase1-cache-64 | 22.44 | 23.59 | 23.05 |
| en-concise-64 | 20.06 | 20.34 | 20.84 |
| ru-utf8-64 | 21.18 | 21.89 | 21.89 |
| logic-math-96 | 27.53 | 30.10 | 30.11 |
| think-mode-192 | 28.16 | 31.37 | 31.09 |
| The five, ms for 444 tokens | 17,847.6 | 16,695.6 | 16,735.8 |
| The five, tokens a second | 24.88 | 26.59 | 26.53 |
| Prompt, ms for 145 tokens | 1,344.3 | 1,343.9 | 1,342.9 |

+6.9% of decode, 1,152 ms over the five prompts, the prompt level; +55.9% over the plain image. On version 2.1 it was +5.6% (`yf223`, `yf224`). The asking ahead added nothing over the one read (17,219 ms against 17,226 on version 2.1) and is left out. **The plain image does not take it**: on the 8 GB board its eleven lines read 215.9 s with it against 215.1 (`vk137` to `vk140`), so by "Both images optimal" it keeps a read a token and its bytes, and H2 is assembled for the head's image alone. H2 is not committed yet; the eleven lines with it are running on both boards.

- **The prompt, 1% under the plain image with either version 2** (1,344 ms against 1,332 for the five prompts' 145 tokens). It is not the head's weights nor its rows: every address a prompt touches is the plain image's but the calling core's stack, and the matmul keeps its opened chunk of weights there, so its place moved with the larger frame of the pass. A build with a batch's chunk where the plain image has it gives back 8 of the 13 ms with decode level (1,336.6 ms; `yf245`, `yf251`); 5 ms, 0.4%, are still to find. It goes in with H2.
- **For the head's session.** The `config.json` of version 2.2 says `"release": "2.1"`. The card's status can take the two tables above as they stand, with what they are: bench-form builds, the engine's branch not merged. Of the vendor's draft models, his word this evening: "lets not do direct vendor comparison", then "ok its ok to have stuff about the vendor one as it was in the card": this tree times and plans nothing of them, and the card's section stays as it is.
- **Still to come from this tree:** the six conversations on the 16 GB board for version 2.2 with and without H2 in both settings, the 8 GB board's eleven lines with H2, the setting, then the final image in the tree's form on both boards for the README.

### The card has the boards' readings (24 Dec 2026, late; from the head's session)

Tim Ellis, 24 Dec 2026: "check plan-md as i think it has metrics in now", "you are updating the model cards and things with the new info right", and, reading the card: "why does it infer the raspberry pi run was simulated? its a real device?"

- **The root card has the two tables as they stand**, at the Hub's commit `69b79a6efb66fdd0cec456a1a85f1fba25a7c102`, in a section "Measured speed on the Raspberry Pi 5", and its status opens with them: +45.7% on the 16 GB board's five prompts and +36.0% on the 8 GB board's eleven lines, none slower. It says what they are: this engine's own first readings, bench-form builds, the branch `lfm3-head-v2` not merged, the boards' logs not on the branch when it was written. Both settings' columns are there. Version 2.1's +42.6% is one row of the card's last section.
- **"Simulated" is gone from the card but for a file's name.** What was "Simulated speed" is "Estimated speed on other text": the held-out prompts by language, which no board has timed, and how the estimate did against the boards. The replay's own table of the eleven lines is out of the card, the boards having read them.
- **`config.json` says `"release": "2.2"`** since the Hub's commit `fdbb28c6c2d2e54a9301001b83c6ff9b36da23a1`; nothing else in it changed. Its SHA-256 is `d5699de4bb68fd0f620f2565188fe3a7f439915385884dcd3e0417509e7a2d30`. It is not one of the six files `HEAD_SUMS` names, and those six are byte for byte what `7e5a2be` has.
- **The readings against the replay, line by line**, nothing fitted again. On the 8 GB board the plain image's eleven lines are the replay's to 0.03% (17.92 tokens a second in both). With the head the board is 1.0% (2.1's setting) and 1.4% (its own) slower than the replay's central reading and 0.6% and 0.4% faster than the less favourable one, which is where H1's builds put a head's weights. Gain over plain, the replay then the board, 2.1's setting: phase1 +34.6 / +32.2, en-concise +25.6 / +22.3, ru +32.9 / +30.5, logic +62.9 / +58.2, think +59.4 / +56.0, edit +31.7 / +29.0, email +27.9 / +26.4, maths +45.5 / +44.1, maths-think +34.8 / +33.9, trip-full +15.1 / +14.6, hash-full +45.1 / +44.1; the eleven +37.4 / +36.0. The 16 GB board's five prompts: +45.5 / +45.7 and, in its own setting, +45.9 / +46.3.
- **Since `622c952` (25 Dec 2026, 00:50): the card has the tree's setting first and both boards' eleven lines.** At the Hub's commit `c092a80ec065659d44432e809b8276c4c7928461` its measured section is the eleven lines on each board, line by line beside the plain image, under version 2.2's own setting, with the setting before as a last column: 25.53 against 18.49 tokens a second on the 16 GB board (+38.0%; 25.48 before), 24.35 against 17.92 on the 8 GB board (+35.9%; 24.37 before). The plain image's six conversations on the 16 GB board are read from `tests/logs/2026-12-24-pi5-16gb-lfm3-yf265-h1p.log`, its 18 `[decode]` lines: edit 20.17, email 19.35, maths 18.96, maths-think 18.71, trip-full 15.37, hash-full 16.33; the same reading of `yf266` and `yf267` gives this tree's figures to the last digit and the three totals to the tenth of a millisecond. The card says the logs are on the branch, and that the builds are the bench's form. Only the card and its two sums changed.
- **Not in the card:** H2's readings, which are this engine's gain and not committed; and nothing of the vendor's models changed, as he said. When the final image's figures in the tree's form are on the branch, the card takes those in place of the bench-form ones, and when the boards' logs are there the costs are fitted again a turn at a time.

### The Hub's versions are tags now (25 Dec 2026, early; from the head's session)

Tim Ellis, 25 Dec 2026, asked whether the repository used "Files and versions" as Hugging Face expects: "fit it to be as proper as possible now".

- **`main` holds the current version only**, version 2.2, and is tagged `v2.2` at `7fd1b128dd77d87b5ad9e69018b39d0e6f96b435`. The folders `v1/` and `v2.1/` are gone from `main`, as `v2.2/` was before them.
- **Earlier versions are tags**, each with its files at the root of its revision: `v2.1` (commit `0c1b4e4c31dd361a9b782082839fd4cb5521c24c`, one commit off version 1's with version 2.1's files) and `v1` (`3c8186c45ca4563a4421f5c7a429800467d5acd5`, version 1's first publish commit). So `resolve/v2.2/head.safetensors`, `resolve/v2.1/…` and `resolve/v1/…` name a version in the Hub's own way.
- **A link at a commit serves what it served.** This tree's `HEAD_URL`, `resolve/7e5a2bec…/v2.2`, is untouched, and a commit is still the stricter pin than a tag. The six files of `HEAD_SUMS` are the same bytes at `7e5a2be` under `v2.2/`, at the tag `v2.2` at the root, and on `main`.
- **Where this tree's notes name a place** (`NOTICE`, `README.md`, the comment in `engine/lfm3.s`), "the tag `v2.2`" or "the tag `v2.1`" is now the address that will stay; a path under `main` is not.
- Checked after download: `main`, `v2.2`, `v2.1` and `v1` each against its own `SHA256SUMS`, and each revision's weights by the hash the Hub reports.

### The boards, later the same night: the tree's state, H2, the small passes, H4 (25 Dec 2026, about 01:50; from the session on this tree)

Tim Ellis, 25 Dec 2026: "communicate the latest metrics back via a plan.md update". Bench-form builds as before (status reads, the file's name on the media), no display, every throttled word 0x0, every reply llama.cpp's tokens; second rounds unless said, two rounds agreeing to 0.2% or better everywhere. Where a figure is not final it says so.

**What `lfm3-head-v2` holds, pushed (`1546f3d`): version 2.2, the prompt's fix, 2.2's own setting.** His word for the setting, 24 Dec: "yep" (D36): totals level, 64 bytes less, the slowest line faster, `edit` about 2% slower. The image is 34,372 bytes. The eleven lines, in the tree's entry with their logs:

| | Plain | The tree | Over plain |
| --- | ---: | ---: | ---: |
| 16 GB: decode, 3,854 tokens | 18.46 | 25.46 | +37.9% |
| 16 GB: prompt, 586 tokens | 103.91 | 103.67 | -0.2% |
| 8 GB: decode, 3,854 tokens | 17.92 | 24.38 | +36.0% |
| 8 GB: prompt, the five prompts' 145 tokens | 108.54 | 108.36 | -0.2% |

Per line, plain then the tree. 16 GB (`yf323`, `yf325`, `yf349`, `yf351`): 16.58 / 22.10, 15.91 / 20.73, 15.67 / 20.99, 16.99 / 27.51, 17.83 / 28.14, edit 20.17 / 25.97, email 19.35 / 24.75, maths 18.96 / 27.56, maths-think 18.61 / 25.22, trip-full 15.36 / 18.46, hash-full 16.33 / 24.56. 8 GB (`vk188`, `vk190`): 16.42 / 21.29, 15.80 / 19.73, 15.58 / 20.33, 16.69 / 26.39, 17.32 / 27.01, 19.20 / 24.30, 18.76 / 23.54, 18.31 / 26.43, 18.12 / 24.31, 15.14 / 17.69, 16.07 / 23.41. These, not the ones in "Version 2.2 on the boards" above, are the tree's: they have the prompt's fix.

- **The prompt's fix** (`4312dd6`): the pass's fields in `.bss` and the matmul's chunk for a batch where the plain image has it; 48 bytes; 8 of the 13 ms back on the 16 GB board and 9 of 11 on the other, decode level. What is left under the plain image (0.2% over the eleven lines) is recorded as open: the frame's size, the code's place (twice) and the taps' copy are ruled out.
- **A caution for fitting.** The 8 GB bench's totals reckon each reply at the image's printed rate, which leaves the first token out; they read 0.6% longer than the 16 GB board's sums of milliseconds (1.1% on the five prompts). Like for like, from each log's own times, the boards are level where every pass is one row (H1's builds 1, 2 and 4, within 0.5%) and in a batch, and apart where a pass has 2 to 4 rows: plain +2.2% on the five prompts, version 1 +4.7%, H1's build 3 +5.9%. The 8 GB board loses in the small passes of several rows, not in the head.

**H2, final on the 16 GB board, one thing open on the other; not committed.** It is in the head's image alone, without the asking ahead.

| | The tree | With H2 | | Over plain |
| --- | ---: | ---: | ---: | ---: |
| 16 GB, eleven lines, decode | 25.46 | 27.42 | +7.7% | +48.5% |
| 16 GB, prompt | 103.67 | 103.71 | level | |
| 8 GB, eleven lines, decode (with the 3,072 below) | 24.41 | 26.51 | +8.6% | +47.9% |
| 8 GB, prompt, 145 tokens, s | 1.338 | 1.340 | -0.15% | |

Per line with H2. 16 GB (`yf404`, `yf391`): 23.05, 20.83, 21.90, 30.08, 31.10, edit 27.75, email 26.51, maths 30.29, maths-think 27.17, trip-full 18.89, hash-full 25.91. 8 GB (`vk219`): 22.45, 20.35, 21.46, 29.14, 30.15, 26.79, 25.50, 29.32, 26.34, 18.28, 24.94.

- **On the 8 GB board H2 as first built did not pay** (24.24 from 24.36 over the eleven lines, two states from run to run). The `RAM=8` build had the output layer's first pass on two cores, tuned on 17 and 18 Dec for one row; H2 puts 2 to 4 rows through that pass. With three cores, as the other board has, it gains there what it gains here. But a one-row pass on three cores costs that board's prompt 2 ms, and nothing may read lower: a form that keeps one row on two cores over the copy laid for three is being built. H2 is committed when that is timed.
- **The plain image does not take H2**: 17.85 from 17.92 on the 8 GB board. It keeps a read a token and its bytes.
- **The plan's table for H2 against the boards.** It had +50.2% over plain with the middle price for a pass's extra rows (27.75 on the 8 GB board's scale, from 24.43 with version 2.1): the board has 26.51 with version 2.2. So the extra rows of the one read cost more than 2.8 ms and less than a second whole read.

**The small passes' distance, to main on its own** (branch `lfm3-small-pass-prefetch`; his word: "is prefix distance separate and mergable or not? if so do it"). A pass of 2 to 4 rows reads two rows of a matrix at a time and asked for each `PF4` bytes ahead, the distance tuned for one row: 4,096 with `RAM=8`. At 3,072 for those passes the 8 GB board's plain image reads 18.00 from 17.92 over the eleven lines, every line level or higher in both rounds, and the head's image 24.61 from 24.41. The 16 GB board has 3,072 already; 2,048, 2,560 and 4,096 were timed there and none is taken. No bytes.

- **The layout was tested and is not a cause that can be tuned from here.** The 8 GB build's places for the file and its copies, run on the 16 GB board at his word: decode 10% lower and the prompt 2.5% lower than that board's own layout. Four other gaps between the copies are being timed on the 8 GB board itself.
- **H4, so far.** The bounds: 2.2's own (above). Rows kept, five prompts above H2: 32 is 1.5% slower on the 16 GB board; 48 level; 96 is 0.3% faster in total on both boards with en-concise 2.9% slower on both: 64 stays. Rows scored on the 16 GB board: 16,384 is 1.6% slower and 24,576 is 1.1% slower: 32,768 stays there; the 8 GB board's reading follows.
- **H1's entry and its logs are on the branch** (`59aa4da`): both boards' builds, the 16 GB board's remaining rounds not run and why.
- **Merging.** His word, 25 Dec: "yes merge it when it is done and it has passes". `lfm3-head-v2` goes into main in one merge when H2 and the list are closed, with the README's rows from the tree's own image on both boards; the card's bench-form figures can give way to those then. The address the tree's notes give for the release becomes the tag `v2.2`, as the note above asks; `HEAD_URL` stays at its commit.

### For Tim Ellis to say

- Whether H1 and H2 start now. Neither needs the new head, and H2 changes the plain LFM3 image.
- How version 2.1's files reach this tree: on the Hub beside version 1, or copied. **Said, 24 Dec 2026: on the Hub, and they are there** ("Version 2.1's files", above).
- What version 2.1 was trained on, written in its card before its files are published or copied here. Bactrian-X stays out of what is published (his word, 23 Dec 2026). **It is in the card, and Bactrian-X is not in it** ("Version 2.1's files", above).
- Whether a drafter's image with a line slower than the plain image is kept, if a board shows one.
- Whether H3 waits for a head trained on twice the rows, which was running on the MacBook on 24 Dec. The tensors, the file's layout and every step here stay as they are; only the weights change. **H3 did not wait, and that head is trained** (above). **Said, 24 Dec 2026: "push 2.2", and version 2.2 is on the Hub beside 2.1** ("Version 2.2 is on the Hub", above). **And of this tree's image, the same day: it uses version 2.2** (H3, above).

Questions about the head go through him: he has both sessions.
