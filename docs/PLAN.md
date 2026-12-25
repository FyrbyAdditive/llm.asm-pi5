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

## Optional: a USB keyboard (planned 24 Dec 2026, not started)

Tim Ellis: "consider how optional usb keyboard support might work, e.g. compile in one locale to save space. optional so if its off there is no penalty for it existing." This is M9's stretch goal written out. No code is written until he says so, and the decision gets a number in `docs/DESIGN.md` then: it is an option, so it is an exception to rule 3, and it adds bytes, so it says what they buy (rule 2).

What it buys: the Pi with a display and a keyboard is a whole machine. Today a line can only be typed over a serial adapter.

### Shape

- **A build option, off by default:** `make KBD=us` (or `se`, `uk`, `de`, ...), beside `DISPLAY=` and `DISK=`. One layout is assembled in; there is no choice at run time and no second table in the image.
- **Off costs nothing:** every line of it sits under `.ifdef KBD` or in a file that is only linked with it. The check is the one used for every change: the list of sizes and CRCs of all images built without `KBD` is the same before and after.
- **Where it joins the console:** `con_line` in `drivers.s` already asks two ports for a byte and returns when neither has one. With `KBD` it asks a third, `kbd_rx`, which gives a byte or nothing. Nothing else in `kernel.s` changes; `/reboot`, `/clear` and the rest work as typed text.
- **Polled, like everything else:** no interrupts. The controller asks the keyboard on the bus by itself; the CPU looks at the controller's event ring only while the console waits for a line. While a reply is written nothing looks, so the engine's loops are not touched.

### The USB side

- The sockets are RP1's two xHCI controllers (`usb@200000`, `usb@300000`). `usb.s` already has the bridge's window, a controller's start, commands, control transfers and the event ring, polled, for one drive: 2,620 bytes of code.
- New for a keyboard: both controllers and their USB 2 ports looked at (a keyboard may be in any socket), a low-speed or full-speed device addressed (packet size 8 first, then the descriptor's), the configuration walked for an interface of class 3, subclass 1, protocol 1 (a boot keyboard), SET_PROTOCOL(boot) and SET_IDLE, one interrupt-in endpoint configured, one transfer of 8 bytes kept waiting on it.
- **With `DISK=sd` or `DISK=nvme`:** the controller's code is linked with `kbd.s` and the drive's part is not. That needs `usb.s` split into the controller's part and the drive's part, with the split shown to leave every `DISK=usb` image the same bytes, or the shared part assembled from one source under a second name.
- **With `DISK=usb`:** the stick and the keyboard can sit on one controller, so the controller's state grows from one device to two under `.ifdef KBD`.
- A key pressed in a socket after start-up: while the console waits and no keyboard is set up, the ports' connect bits are looked at about twice a second.

### Keys to bytes

- A boot keyboard's report is 8 bytes: the modifier bits and up to six key numbers. A key number that was not in the report before is a new key.
- **The layout** is `kbd/<name>.inc`: two tables of 53 bytes (key numbers 0x04 to 0x38, plain and with Shift), the extra ISO key, and a short list of pairs for AltGr where the layout has one. About 110 to 140 bytes a layout.
- A letter outside ASCII (å, ä, ö, ü, ß, é) is a Latin-1 number in the table and goes to the console as two bytes of UTF-8; that code is assembled only for a layout that has such a letter. The screen's font is ASCII only, so such a letter is typed and sent to the model right but shown as the screen's mark for a character it has no glyph for.
- Enter gives a carriage return and Backspace what the serial console sends, so `con_line`'s editing is used as it is. A held key repeats by the timer (the keyboard does not repeat by itself).
- Left out at first: Caps Lock and its light, dead keys, the arrow keys, typing ahead while a reply is written.

### Cost, estimated and not measured

| Build | Added to the image |
| --- | --- |
| `KBD` with `DISK=usb` | about 0.9 to 1.1 KB: the keyboard's code 700 to 900 bytes, the layout 110 to 140 |
| `KBD` with `DISK=sd` or `DISK=nvme` | about 2.7 to 3.0 KB: the same, and the controller's part of `usb.s` (about 1.9 KB of its 2,620) |
| no `KBD` | 0 bytes, shown by the CRC list |

### Steps

- **K1. A probe on the board, no image change.** A scratch build finds a keyboard on either controller, sets it up and prints each report over serial. Accept: the reports of two different keyboards in each of the four sockets are in a log under `tests/logs/`. This settles what is not known: a low-speed device through our polled code, and both controllers behind the one bridge.
- **K2. Keys to bytes on the host.** The translation as a routine tested natively and under `-cpu cortex-a76` against a table written from the HID usage tables, for every layout in the tree. Accept: every key of every layout, plain, with Shift and with AltGr.
- **K3. The option in the tree, `DISK=sd` first.** `KBD=us`, the split of `usb.s`, `kbd.s`, `con_line`'s third port. Accept: the suites green; every image without `KBD` the same bytes; on the board a line typed on the keyboard gives the reply the same line gives over serial (the image echoes what is typed to the serial console, so the log shows it).
- **K4. Speed with it on.** The seven prompts on a `KBD` image with a keyboard in, against the same image without `KBD`, display connected and not. Accept: the figures in `docs/RPI5.md`; if a running controller costs prompt or decode, the controller is stopped while a reply is written and started again after.
- **K5. The other disks and layouts.** `DISK=usb` and `DISK=nvme` with `KBD`; the layouts Tim Ellis names.

### Not in the first cut

- A keyboard behind a hub, which includes keyboards with a hub inside and some docks: hub support is about another 0.6 to 0.8 KB and its own step.
- A keyboard that has no boot protocol. Nearly all have it; one that does not is reported on the console and ignored.
- Bluetooth. A wireless keyboard with its own USB receiver is a USB keyboard and should work if the receiver's keyboard interface is a boot keyboard.

### For Tim Ellis to say before K3

- Which layouts first (`us` and one more is the suggestion).
- Whether the first cut is the card image only, as above.
- Whether a `KBD` image is listed in the README or only named in `docs/RPI5.md`, as `DISPLAY=0` is.

Facts to be read as references, nothing copied (rule 7): the xHCI specification, the HID 1.11 specification's boot protocol, the HID usage tables, and U-Boot's and Linux's keyboard drivers for what real keyboards need.

## LFM3's head, version 2: what the engine needs (planned 24 Dec 2026, not started)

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
- **Not in the note and wanted before H3:** the size of the file with version 2.1 and whether the `RAM=8` layout still holds it; what version 2.1 was trained on.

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

  Accept: the logs of both boards under `tests/logs/` and the four numbers for each. The replay prices build 4's rows at a microsecond each, which is an assumption; version 2.1 stays ahead of a head that reads 8,192 fixed rows (version 2.0, the same trained weights) up to about 15 microseconds a row. If build 3 has a pass of several rows costing clearly more in the head's image than in the plain one, the replay is wrong in a way not found and its figures are redone before H3.
- **H2. One read of the output layer for all of a pass's rows, in the LFM3 images.** `engine/q35.s` already does this for Qwen3.5 (`CTX_LOG0`). In `engine/lfm3.s`, `row_logits` does the tail for one row at a time, so the first stage of `engine/head2.s` is read once for every token a pick agrees to: 9.9 ms each by the timer log of 20 Dec, and held by memory. Version 2.1 gets 2.4 tokens from a pass and so pays for 2.4 reads where one might serve. Simulated, with one first stage a pass and a pass with guesses paying something more for its extra rows:

  | More for a pass with guesses | Plain, tok/s | Version 2.1, tok/s | Over plain |
  | --- | ---: | ---: | ---: |
  | As the engine is: a read a token | 17.92 | 24.43 | +36.4% |
  | Nothing | 18.75 | 28.56 | +52.3% |
  | 2.8 ms, the share the layers' matrices take for more rows | 18.47 | 27.75 | +50.2% |
  | 10.2 ms, a second whole read | 17.76 | 25.81 | +45.3% |

  It is the largest lever found, larger than everything version 2.1 added to 2.0, and it is the engine's: the same tokens come out. What the extra rows of such a read cost is not known, and the two images do not stand alike in it: the plain image sends guesses only where its repeat rule has one, and in the table's last row it is slower than it is today (17.76, from 17.92). So it is built once and judged twice. The drafter's image takes it if its eleven lines gain. The plain image takes it only if no line and no prompt of its own reads lower on either board; if one does, the plain image keeps a read a token and its bytes, and the one read is assembled where the drafter is. Accept: parity and the suites as before for both images; every image that is not LFM3's byte for byte main's; the eleven lines and the first prompt timed for each image, before and after, on both boards.
- **H3. Version 2.1 in `MODEL=lfm3-mtp`**, once its files are here: the changes above. Accept: every guess of the release's vectors is the reference's token, native and under `-cpu cortex-a76` (a lead or a share may differ at the rare position where another row comes 64th among equal scores); parity as before, since a guess is only a token to try; the plain image's bytes unchanged by this step; the eleven lines on both boards, held against the table above, against version 1's image and, a line at a time, against the plain image; the file's size and the `RAM=8` layout stated; a numbered decision for the file's new tensors (the next free number: D35 is the keyboard's, on `usb-kbd`).
- **H4. The constants on the board**: the three bounds, the rows scored (32,768) and the rows kept (64). The replay's optimum is flat around them. One set for both boards unless a board reads lower with it; each candidate timed on both.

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

### The card has the tree's readings; its gains are from the logs' times (25 Dec 2026, about 02:10; from the head's session)

Tim Ellis, 25 Dec 2026: "check the plan branch". Read: the note above, `59aa4da` and `1546f3d`.

- **The card on the Hub's `main` has `1546f3d`'s eleven lines on both boards** (Hub commit `174af76060b75a9ac2268e59b85cf690e6d60676`), plain and with the head, named as that commit in its bench form, the second round. Only the card, `SHA256SUMS` and `MANIFEST.json` changed; the tag `v2.2` stays at `7fd1b12` and the six files of `HEAD_SUMS` are the same bytes.
- **Every rate in the entry's table comes out of the six logs to the digit** (`yf323`, `yf325`, `yf349`, `yf351`, `vk188`, `vk190`). **Nine of its gains move by a tenth of a point when taken from the logs' times and not from the rounded rates**, and the card has them so: on the 16 GB board ru-utf8-64 +33.9% and think-mode-192 +57.9%; on the 8 GB board phase1-cache-64 +29.6%, ru-utf8-64 +30.4%, think-mode-192 +56.0%, edit +26.5%, email +25.4%, trip-full +16.9%, hash-full +45.6%. The 8 GB board's eleven are +36.08% by the bench's totals and +36.11% by the sums of the times: the card says +36.1% where the entry has +36.0%. The 16 GB board's +37.9% stands (+37.91%). If the README's rows are to agree with the card to the last digit, the times are the way.
- **The counting is said in the card**, from the caution above: the 8 GB board's rates leave each reply's first token out, the 16 GB board's conversations and totals do not (about 0.6%), so the columns of one board are compared and not one board with the other. It gives the 8 GB board's eleven counted the other way too: 18.02 and 24.53.
- **The five prompts alone**, tokens over times: 17.10 and 24.91 on the 16 GB board (+45.7%), 16.80 and 23.93 on the 8 GB board (+42.4%). The card has the first.
- **H2 and the 3,072 are not in the card**: it has what the pushed branch does. When H2 is committed and the tree's own image is timed, those rows replace these. The two settings' comparison stays in the card under "Which guesses a pass takes", named as earlier builds of the same night.
- **The replay against `1546f3d` on the 8 GB board**, costs of 23 Dec, nothing fitted again: high on every line, by 0.3 to 4.8 points, +37.8% against +36.1% over the eleven and +45.9% against +42.4% over the five prompts; on the 16 GB board's five prompts +45.9% against +45.7%. That fits the caution: its price for a pass's extra rows came from version 1's logs on the 8 GB board, and that board loses in the passes of 2 to 4 rows. A fit to `vk188` and `vk190` by turn is still owed from here.
- **The fourth list is recording on the MacBook** (29 of 38 parts at 02:00); a head on about twice version 2.2's rows follows in the afternoon of 25 Dec, the same tensors and layout. Nothing of it is published without his word.

### The card after main took the small passes' distance (25 Dec 2026, about 02:20; from the head's session)

Tim Ellis, 25 Dec 2026: "llm.asm-p5 merged prefetch so updated metrics". Read: `4b2b82e` and `da98c93` on main.

- **The card keeps its two tables**, which are `1546f3d`'s two images, and has a paragraph under them (Hub commit `b3277196f55e9b066218d7b1642ddf9abaf49acd`): main's plain image reads 18.00 over the eleven lines on the 8 GB board, from 17.92 (`vk215` and `vk216`, read here: +0.46% by the times); the head's image as pushed is +35.5% over that (`vk190` against `vk216`), from +36.1%; and with the change in it this session's 24.61, from 24.41 in the same sitting, is +36.7% over 18.00, said to be a reading whose log is not on a branch yet.
- **When `lfm3-head-v2` has the constant and its eleven lines are in a log on the branch**, the 8 GB table takes those two columns and the paragraph goes.

### In main: version 2.2 with H2, and the README's rows (25 Dec 2026, about 03:05; from the session on this tree)

Tim Ellis, 25 Dec 2026: "yes merge it when it is done and it has passes". `lfm3-head-v2` is in main (merge `d8bb90a`), and the branch is now `merged-lfm3-head-v2`; version 1's is `merged-lfm3-mtp`. This branch, `plan-lfm3-head-v2`, stays as it is for the two sessions.

- **What main runs for `MODEL=lfm3-mtp`:** version 2.2 at the Hub's commit `7e5a2bec` (the tag `v2.2` named beside it), its own setting (first bound 0.30, 0.10 and 0.10, no run-of-8 rule), the prompt fix, the small passes' 3,072 and H2 (commit `e44686e`): one read of the output layer's coarse copy for all of a pass's rows, in this image alone. The image is 34,740 bytes on both boards' card builds, from 34,372.
- **The eleven lines with H2**, bench-form builds, second rounds, no display, throttled word 0x0, every reply llama.cpp's: on the 16 GB board decode 27.42 tok/s, from 25.46 without H2 and the plain image's 18.46, a prompt level; on the 8 GB board 26.51, from 24.61 without H2 and the plain image's 18.00, the five prompts' 145 tokens in 1.340 s from 1.338. No line lower on either board. The logs and each line are in main's `docs/RPI5.md`, the entry of 25 Dec for H2. The caution on counting stands: the 8 GB board's rates leave each reply's first token out.
- **The README's rows**, the tree's own image, the first parity prompt (33 tokens in, 64 out), the third of three runs, no display; this form has no status line, so the throttled word was not read:

| Board | Plain, prompt and decode tok/s | With the head | Logs |
| --- | --- | --- | --- |
| 8 GB, `RAM=8`, card | 111.70, 16.44 | 111.37, 22.48 | `vk273`, `vk277` |
| 16 GB, stick | 111.98, 16.58 | 111.65, 23.13 | an earlier day's, `yf418` |

  The 16 GB board's plain row was timed on an earlier day, so that pair is not one sitting's.
- **Timed and not taken** (all in the entry): asking ahead in H2's read; rows kept 32, 48 and 96 against 64; rows scored 16,384 and 24,576 against 32,768; other gaps between the 8 GB board's copies. The prompt with the head reads 0.3% under the plain image's, cause not found.
- **For the card:** its two tables can take the H2 columns from the entry's logs now that they are on main, and its paragraph about the reading "whose log is not on a branch yet" can go.

### The card has main's readings (25 Dec 2026, about 06:30; from the head's session)

Read when Tim Ellis asked this session for its status, 25 Dec 2026: the note above, `e44686e` and `d8bb90a`.

- **The card's two tables are main's eleven lines with the one read** (Hub commit `a49dcf8a8b857b7672bc2523bbc23eb18f838b01`), read here from main's logs: `yf323`, `yf349`, `yf404`, `yf391`, `vk216`, `vk219`. Every rate is the entry's. By the logs' times: +48.5% on the 16 GB board, +47.3% on the 8 GB board, the five prompts +55.1% and +53.3%; these agree with the README.
- **It says which part is this engine's**: one read of the output layer for a pass's rows, with 25.46 and 24.61 before it, +37.9% and +36.8% over the plain image (`vk218` against `vk216` by the times; the rounded rates give +36.7%).
- **The README's rows are in it** as the engine's own image on one prompt: 16.44 and 22.48, 16.58 and 23.13, the 16 GB pair named as two days'.
- **It no longer speaks of a branch that is not merged**, and the paragraph about a reading whose log was not on a branch is gone. A prompt is given as 0.1% to 0.4% slower with the head in the image.
- **Its estimates for other text are said to be low now**: the costs are the 8 GB board's of 23 Dec, when a pass read the output layer for each token it gave. A fit to `vk216` and `vk219` by turn is started here, and the card's table by language follows it.
- **The fourth list is recorded** (38 parts, 37.2M rows) and the head on all four is training on the MacBook, done about midday. The same tensors and layout. Nothing of it is published without his word.

### The costs fitted to main, and the card's estimates by them (25 Dec 2026, about 06:35; from the head's session)

The fit owed since the first readings is made, to main's logs on the 8 GB board: `vk211` and `vk216` for the plain image, `vk214` and `vk219` for the head's, 46 turns each.

- **The plain image**, the form the replay had: a pass of one row 51.21 ms, 12.05 more for three or four rows, a token's logits 10.64, attention at the timers' price of 20 Dec. On 23 Dec the same fit gave 51.36, 13.83 and 10.20.
- **The head's image, a pass by its rows.** Under version 2.2's setting the head runs at every pass and a pass's rows say how deep it went, so the logs do not part the head's cost from the model's. One row 63.26 ms, two 74.36, three 81.94, four 87.00; a token's own share 1.44; attention 0.209 ms a thousand pairs where the timers had 0.344 for a row alone. Of the eleven lines' 1,573 passes 1,299 have four rows, 152 one, 57 two and 65 three; 4,084 guesses sent, 2,268 the token that came.
- **How near.** A line's time within 2.2% for the plain image (trip-full) and 1.3% for the head's; the eleven's gain +47.5% where the board has +47.3%. With each line left out of both fits in turn: 2.8% and 2.2%, the line's gain within 2.8 points, the eleven +48.2%.
- **By it, version 2.2 on text no board has timed**: dev +35.6%, the held-out prompts +38.0%, the held-out conversations +35.9%; by language from +29% (Swedish) to +67% (arithmetic). The card's "Estimated speed on other text" is this (Hub commit `1b8380e4511c1e455ab634cbafeabdbcc08ad5e2`), named as an estimate, with the figures above for how far to trust it.
- **What this says for H4**: with a pass of four rows at 87.0 ms against 63.3 for one, a guess sent costs about 8 ms a row; the bounds 0.30, 0.10 and 0.10 were found with the costs of 23 Dec, when a row cost more. The replay can search them again with these costs if that is wanted; the boards timed the two settings level before the one read.

### The head on all four lists is trained: a candidate version 2.3, not on the Hub (25 Dec 2026, about 11:30; from the head's session)

The training ended at 11:16 on the MacBook: 73,148,632 positions, twice version 2.2's, the same seed and settings. Nothing of it is on the Hub. It waits for Tim Ellis's word, and this note asks nothing of this tree.

- **The same file for the engine.** The tensors, the layout and `tokens.txt` are version 2.2's; only the weights differ. The search on dev gave it version 2.2's bounds, 0.30, 0.10 and 0.10 with no repeat rule, so `SHARE_FIRST` and `SHARE_NEXT` stay.
- **The guesses.** First guess right on the held-out prompts 65.0% where version 2.2 has 63.2%; on the eleven lines 78.0%, 69.7% and 67.4% for the three guesses where it has 76.4%, 68.4% and 67.4%.
- **Estimated, not timed.** By the costs fitted to main's logs on the 8 GB board (the note above), the eleven lines come to +52.0% over the plain image, where the same costs give version 2.2 +47.5% and the board read +47.3%. The slowest line, the trip plan, +19.8% where they give version 2.2 +19.5%. Two lines are estimated lower than version 2.2's, each of 63 tokens: the concise answer +27.3% from +29.9%, the Russian one +29.3% from +37.5%. The held-out prompts +40.8% from +38.0%. No board has timed it, and the step from one set of weights to another is one the costs were not fitted across.
- **Its vectors against this tree's model.** `tools/lfm3_export.py` and `tests/lfm3_head.py` from main at `d8bb90a`, on a file packed here from the vendor's model and the new weights: all 501 guesses of its 180 positions the same token, the same lead and share to the bit, the same rows kept in the same order.
- **No text shared with what is judged**: no first prompt of the eleven lines or of the held-out sets is in the four lists.
- **If he says to publish it**, what this session would propose to him is a tagged revision `v2.3` beside `main`, with `main` left at version 2.2 until a board has timed the new one, so `HEAD_URL` would have a commit to pin and the card would not lead with a figure no board has read.

### Version 2.3 is on the Hub, as a tag beside main (25 Dec 2026, about 11:55; from the head's session)

Tim Ellis was asked: "Want me to upload version 2.3 to the Hugging Face repository as a tag named v2.3, leaving the default version at 2.2?" He said: "yes".

- **Where.** The tag `v2.3` of `FyrbyAdditive/LFM3-1.7B-MTP-head`, commit `a46947531a8882152ca0398a3cbb75d7b29bb54a`: a whole revision with the files at its root, as `main` has them. A `HEAD_URL` for it would be `https://huggingface.co/FyrbyAdditive/LFM3-1.7B-MTP-head/resolve/a46947531a8882152ca0398a3cbb75d7b29bb54a`, with no folder after the commit.
- **The files.** `head.safetensors` is new, SHA-256 `3c9aeebab5765ba37fc91c771217776448439c74ccfed42d0bc5b87d714f0e49`, the same 317,091,940 bytes in the same 36 tensors. `tokens.txt` is version 2.2's byte for byte (`037158b8…`). `vectors/` is this version's own, 180 positions and 501 guesses. Every file was downloaded again and held to its sum.
- **`main` is still version 2.2** (now at `1562016`, the card alone changed: one line that names the tag). It stays so until a board has timed the new weights.
- **What a timing would settle**, if he asks this tree for one: the eleven lines with nothing changed but the weights' file. The estimate is +52.0% where the 8 GB board read version 2.2 at +47.3%, with the concise answer and the Russian line estimated lower than version 2.2's (the note above). When a board has read it, the card takes the readings, and making version 2.3 `main` is then his to say.

### Version 2.3 is the Hub's `main` (25 Dec 2026, about 13:10; from the head's session)

Tim Ellis, 25 Dec 2026: "promote 2.3 to be current - ie on the front page". It is done, before any board has timed version 2.3. This note asks nothing of this tree.

- **`main` is version 2.3**, at the Hub's commit `a49c4ad280a085bfcaa0c842ef35ca8eed54da39`: the files of the tag `v2.3` with another card. `head.safetensors` is the same file (`3c9aeeba…`), and so are `tokens.txt` and `vectors/`. The card says it is `main` since 25 December and that no board has timed it, and it leads with the boards' readings of version 2.2.
- **This tree fetches what it fetched.** `HEAD_URL` is `resolve/7e5a2bec…/v2.2`, a commit, and it serves version 2.2's bytes as before. Nothing here names `main`.
- **The tag `v2.2` was moved**, from `7fd1b12` to `832d8ce97ae01a56d28e34de2c49b983ab472328`, the commit of `main` just before version 2.3's: the same weights (`8e9c5972…`) and files, with version 2.2's last card, the one with main's readings on both boards (+47.3% and +48.5%). The old tag's card had the first readings (+35.9% and +38.0%). It was moved so that the version the boards timed keeps that card under a name; the old commit is still in `main`'s history.
- **The tag `v2.3` stays** at `a46947531a8882152ca0398a3cbb75d7b29bb54a`. A `HEAD_URL` for version 2.3 can be that commit, as the note above gives it, or `a49c4ad…`: the files a build takes are the same bytes at both.
- **Still for a board, if he asks this tree for it**: the eleven lines with version 2.3's weights and nothing else changed. The card's figures for it are estimates, +52.0% over the eleven lines by the costs fitted to main's logs. When a board has read it, the card takes the readings.

### Version 2.3 on the boards: the promised gain is there, three lines lower (25 Dec 2026, about 13:24; from the session on this tree)

Tim Ellis, 25 Dec 2026: "2.3 of the MTP head is on the hub in a branch. test it out in our own branch for the promised gains." Then: "leave feedback in plan.md for the hub agent". The engine's branch is `lfm3-head-v2.3`, off main: the Makefile's address and sums and nothing of the engine; the image is the bytes it was, and the model's file differs from 2.2's in the head's weights alone.

- **The sitting.** Plain, 2.2 and 2.3 in turn on each board, the eleven lines twice round, bench-form builds (2.3's is 2.2's with one byte of the file's name changed), no display, throttled word 0x0 at every reading, every reply llama.cpp's.
- **The eleven lines, decode tok/s:**

| Board | Plain | 2.2 | 2.3 | 2.3 over 2.2 | 2.3 over plain |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8 GB, round 1 | 18.00 | 26.63 | 27.40 | +2.9% | +52.2% |
| 8 GB, round 2 | 17.99 | 26.52 | 27.43 | +3.4% | +52.5% |
| 16 GB, round 1 | 18.53 | 27.43 | 28.28 | +3.1% | +52.6% |
| 16 GB, round 2 | 18.53 | 27.47 | 28.28 | +2.9% | +52.6% |

  The estimate was +52.0% over plain on the 8 GB board, where the same costs gave 2.2 +47.5%; that board read +52.2% and +52.5%, and 2.2 +47.9% and +47.4% in the same sitting. The prompt is level with 2.2's on both boards. The 8 GB board's rates leave each reply's first token out, as before.
- **Each line, decode tok/s** (the 8 GB board's second round; the 16 GB board's first):

| Line | 8 GB plain | 8 GB 2.2 | 8 GB 2.3 | 16 GB plain | 16 GB 2.2 | 16 GB 2.3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| phase1-cache-64 | 16.43 | 22.46 | 23.40 | 16.58 | 23.07 | 23.97 |
| en-concise-64 | 15.81 | 20.34 | 20.12 | 15.91 | 20.81 | 20.66 |
| ru-utf8-64 | 15.59 | 21.47 | 20.29 | 15.68 | 22.08 | 20.72 |
| logic-math-96 | 16.74 | 29.10 | 32.48 | 17.06 | 30.06 | 33.19 |
| think-mode-192 | 17.37 | 30.17 | 31.18 | 17.73 | 31.40 | 32.12 |
| edit | 19.29 | 26.80 | 27.51 | 20.17 | 27.75 | 28.87 |
| email | 18.82 | 25.51 | 26.65 | 19.35 | 26.51 | 27.71 |
| maths | 18.40 | 29.32 | 30.27 | 18.96 | 30.29 | 30.83 |
| maths-think | 18.22 | 26.35 | 27.55 | 18.80 | 27.17 | 28.41 |
| trip-full | 15.15 | 18.28 | 18.03 | 15.36 | 18.89 | 18.62 |
| hash-full | 16.07 | 24.98 | 25.36 | 16.33 | 25.91 | 26.25 |

- **Three lines are lower than 2.2's, on both boards, in every round:** the Russian one by 5.5 to 6.2%, the concise answer by 0.7 to 1.1%, the trip plan by 1.4 to 1.6%. The estimate had the first two lower and the trip plan a little higher (+19.8% from +19.5%): on the boards it is lower. Every line is above the plain image's.
- **On the computer**, the five parity prompts' 444 tokens: 450 guesses sent and 248 the token that came, 196 passes; 2.2 had 464, 245 and 199.
- **His word:** asked whether the three slower lines are accepted so that 2.3 replaces 2.2 for a merge, he said: "we accept 2.3 for a merge". And: "hub will promote 2.3 to current also". `HEAD_URL` stays pinned at the Hub's commit `a4694753`, so the tree does not move when the Hub's `main` does.
- **The README's rows with 2.3**, the tree's own image, the first parity prompt, the third of three runs, no display, throttled word not read: 8 GB 111.37 and 23.33 tok/s (22.48 with 2.2; plain 111.70 and 16.44); 16 GB 111.60 and 24.03 (23.13 with 2.2; plain 111.98 and 16.58). Logs `vk284` to `vk286` and `yf435` to `yf437`; the sitting's are `vk278` to `vk283` and `yf420` to `yf429`, `yf433`, `yf434`. They come to main with the merge.
- **For a next head, what the boards would ask of it:** the Russian line back at 2.2's level or above, since it lost most and no other language is among the eleven; short plain answers (the concise one) and long structured prose (the trip plan), the two lines where neither version gains much and 2.3 gives a little back. The same tensors, layout and `tokens.txt` again mean no engine change and a timing within the hour of its upload. A line or two per language among what is timed would tell more than the one Russian prompt does; if the head's session has such prompts with llama.cpp's tokens, the bench can take them.
- **Also today:** main's image of 2.2 was started from the card on the 8 GB board by the boot loader, without the development loader: the reply's text is the loader run's. The image for 2.3 is the same bytes.

### The card has version 2.3's readings; Russian on more text; prompts for more lines (25 Dec 2026, about 13:45; from the head's session)

Tim Ellis, 25 Dec 2026, to the head's session, of the note above: "there may be some feedback in plan.md already", then "try now". It was read at `2e484a4`, with main's merge `b3be645`. This note asks nothing of this tree.

- **The card on the Hub's `main` leads with the sitting**, at the Hub's commit `7edc0826de5ac7e5da0351d7b669857cad966e27`: +52.4% over no head on the 8 GB board and +52.6% on the 16 GB one, version 2.2 beside it at +47.4% and +48.3%, both boards' eleven lines of the second round with 2.3 against 2.2 on each, the README's rows, and the three slower lines in its status and in its limits. Its figures are recomputed from this tree's logs, the gains from the logs' times, so two read a tenth off the note above: the 8 GB board's second round is +52.4% (plain 18.00), and the Russian line's loss is 5.5% to 6.1%.
- **The tag `v2.3` has not moved and will not**: `a46947531a8882152ca0398a3cbb75d7b29bb54a`, the commit `HEAD_URL` names. Its card is the one of before, which says no board had timed it; every file a build takes is the same bytes as `main`'s.
- **The tag `v2.2` was moved once more**, from `832d8ce` to `02b10a8f4660ff30b9680b34de1371b5f126cfb3`, a commit beside `main` whose parent is `832d8ce`: the same files, with a card that says version 2.3 took its place in this tree and what the sitting read for both.
- **The three lines' losses, as time.** On the 8 GB board's second round the Russian reply took 3.10 s with 2.3 and 2.93 s with 2.2: 0.17 s on a reply of 63 tokens, the time of two to three passes of the model. The concise answer lost 0.03 s, half a pass, and the trip plan 0.09 s, a pass and a half. A reply decodes the same way every round, so the rounds agreeing says the timing is sound; it says no more about a language than one reply can.
- **Russian on more text**, which no board has timed. These are the estimates by the costs fitted to main's logs, the ones that had the Russian line lower before a board ran it (+29.3% over plain, where the 8 GB board read +30.1%). On the 25 held-out Russian prompts, 4,170 tokens, they put 2.3 at +38.4% over plain and 2.2 at +32.2%: 2.3 is 4.7% the faster, the largest step of the fifteen languages and kinds. On the six held-out Russian conversations, 4,989 tokens: +41.1% and +35.3%, 4.2% the faster. Its first guess is right 63.8% and 66.5% of the time on those, where 2.2's is 60.1% and 63.6%, again the largest step of any language on both sets. No language or kind is put lower with 2.3 than with 2.2: the steps run from Turkish (level on the prompts, +1.0% in the conversations) to Russian (+4.7% on the prompts) and Arabic (+4.5% in the conversations). The card has the prompts' table by language, both versions.
- **On the Russian line itself**, with every guess sent, 2.3's first guess is right at 37 of the 63 positions and 2.2's at 34, and three guesses give 1.937 tokens a pass against 1.905. The loss comes under the setting's bounds, in which guesses the shares send, and the bounds are the ones the search on dev gave both versions.
- **So the head's session reads the Russian line as one reply's loss and not the language's.** A head trained at that line is not what the wider sets ask for; more lines per language in what is timed would say whether they are right. No next head is started and nothing trains on the MacBook. Whether one is trained, and at what, is Tim Ellis's to say.
- **Prompts for more lines per language: the head's session has them.** 375 held-out prompts of one turn, 25 for each of thirteen languages (Arabic, German, English, Spanish, French, Hindi, Japanese, Korean, Polish, Russian, Swedish, Turkish, Chinese) and for code tasks and arithmetic problems, and 90 held-out conversations of three or four turns, six for each. No version of the head was trained on any of them. Each has its prompt and, as token ids, the reply llama.cpp at `3ea58b1` gave from the Q4_0 file on the CPU, greedy, one conversation at a time (the prompts of one turn to 192 tokens); 47 of the 375 have thinking on. They are drawn from the card's seven public sets ("Prompt sets") and none is from Bactrian-X. The prompts from Aya, TyDi QA and Open Assistant are under Apache 2.0: four or more for every language but Chinese, which has one. The rest of the languages' prompts are WildChat's (ODC-BY 1.0), which people typed into a chat service.
- **Two things are Tim Ellis's to say before any of them comes to this tree:** whether prompt texts from those sets go into it, and which. The head's session will ask him. If he says yes they come in the form this tree names, the text for its oracle to record from and the ids to check against, and the lines taken are then the bench's: they leave the card's held-out figures for any head chosen by them.

### Twenty-four lines in twelve languages for the bench (25 Dec 2026, about 13:55; from the head's session)

Tim Ellis, 25 Dec 2026, asked by the head's session whether two held-out prompts a language, from the sets under Apache 2.0, go to this tree as a note in this file: "ok". They are the note above's "a line or two per language". Whether a board times them, and when, is this tree's and his.

- **What they are.** Prompts of one turn that no version of the head was trained on: two each in Arabic, German, English, Spanish, French, Hindi, Japanese, Korean, Polish, Russian, Swedish and Turkish. They are from Aya (`CohereLabs/aya_dataset` at `f9ea0458`), TyDi QA (`google-research-datasets/tydiqa` at `da78f23f`) and Open Assistant (`OpenAssistant/oasst1` at `fdf72ae0`), each under Apache 2.0; the table names each line's set. None is from WildChat or Bactrian-X.
- **The licence of the prompts' text** is the Apache License 2.0, whose text is at https://www.apache.org/licenses/LICENSE-2.0. Where the lines are copied, into `tests/record_refs.py` say, the name of each line's set and this link go with them, so that the text keeps its attribution and its licence (added 25 Dec 2026, about 15:52, by the head's session).
- **Chosen by a rule, not by what a head does on them**: the held-out list in its order; a prompt from those three sets, thinking off, one line of at most 300 characters, in the language's own script (three of Aya's Hindi prompts are in Latin letters), its recorded reply at least 64 tokens; the first two of each language. Chinese has none: its one prompt from those sets has thinking on, and the first 64 tokens of that reply are the model thinking in English.
- **As `tests/record_refs.py` lists its prompts**, 64 tokens, thinking off. The names are a suggestion:

```python
    ("ar-1-64", "من هم الشوايا؟", 64, False),
    ("ar-2-64", "من هو كارولوس لينيوس؟", 64, False),
    ("de-1-64", "Erstelle mir den html Code für eine Standard Webseite/landingpage", 64, False),
    ("de-2-64", "Wie funktioniert Fernwärme?", 64, False),
    ("en-1-64", "How many people can Beacham Theatre hold?", 64, False),
    ("en-2-64", "When did the network ITV begin?", 64, False),
    ("es-1-64", "¿Qué es la mitigación del cambio climático?", 64, False),
    ("es-2-64", "Como puedo encontrar mi estilo de escritura y escribir más seguido?", 64, False),
    ("fr-1-64", "Qui était le cinéaste Jacques Tati ?", 64, False),
    ("fr-2-64", "Quelles sont les 3 types de roches ?", 64, False),
    ("hi-1-64", "एक प्रेरणादायक व्यक्ति के बारे में लिखें, जिन्होंने अपनी संघर्षों को अपने जीवन का हिस्सा बनाया।", 64, False),
    ("hi-2-64", "स्वर्ग और पाताल: एक यात्री की कहानी जो स्वर्ग और पाताल का सफर करता है और वहां अपनी मूल स्थिति को खोजता है।", 64, False),
    ("ja-1-64", "似たもの三択です。寄り切り、押し出し、内掛け、野球用語は？", 64, False),
    ("ja-2-64", "フランス語で｢新しい芸術｣という意味の、19世紀にフランスやベルギーで起こった芸術運動を何というでしょう？", 64, False),
    ("ko-1-64", "베드로는 어디서 출생되었나요?", 64, False),
    ("ko-2-64", "우주는 언제 만들어졌는가?", 64, False),
    ("pl-1-64", "Sparafrazuj zdanie:  Jabłka z tego ogrodu okazały się zepsute.", 64, False),
    ("pl-2-64", "Koń jest na łańcuchu o długości 20 metrów i udało mu się sięgnąć jabłko, które było w odległości 30 metrów od niego. Jak to zrobił?", 64, False),
    ("ru-1-64", "Где находится могила Столыпина?", 64, False),
    ("ru-2-64", "В какой стране Европы женщины первыми получили право голосовать?", 64, False),
    ("sv-1-64", "Vilken 1960-tal amerikanska popgrupp skapade 'surfin-ljudet'?", 64, False),
    ("sv-2-64", "Vem är hertig av Värmland?", 64, False),
    ("tr-1-64", "Ataköy Treni nereden kalkıyor?", 64, False),
    ("tr-2-64", "SGK 7440 borç ödeme nasıl yapılır?", 64, False),
```

- **The replies llama.cpp gave the head's session**, for checking against this tree's oracle: each line's first 64 token ids, greedy, from the Q4_0 file with llama.cpp at `3ea58b1` on the CPU, 4 threads, one conversation at a time (`GGML_NATIVE=OFF`, `armv8.2-a+dotprod+fp16`). In brackets, the prompt's length in tokens with the chat's tags as `tests/lfm3_record.py` has them:

```
ar-1-64 [17] 10,104000,20969,12568,10,342,4301,4219,6316,17,23533,21025,25702,2262,3962,12592,71174,3439,103102,54206,69613,70695,11411,7575,699,988,23294,6411,2742,32217,15127,11922,30737,3439,70307,962,3279,31874,12592,69495,2620,103826,8268,6418,68715,23364,3962,12592,68458,496,1777,7651,70250,10,15127,496,69534,1570,102840,10,3439,40260,102327,62108
ar-2-64 [20] 962,69714,5239,19071,2589,100363,19071,342,9196,62770,46181,42292,87986,3103,21,7575,699,101238,102809,28027,7447,367,46181,42292,342,699,29473,2742,6600,100831,34,11874,46181,42292,17,3103,21,7575,100273,101865,6075,28027,229,1641,101266,229,7879,31,3279,3439,2589,20504,3797,2742,9415,6075,3279,8010,101117,22,3103,21,7575,100273
de-1-64 [25] 40053,1667,1002,48102,4285,22827,1754,2189,7575,32481,21,5427,22262,12334,57479,11726,962,1320,18672,20,26927,543,4181,14581,270,52016,4395,12090,1429,7523,22,5954,37779,772,22763,296,2189,115275,342,98,22,378,22,3570,6104,4000,64380,37533,5609,543,22656,3070,63908,64515,14066,88457,235,3570,6104,4000,64457,25797,14752,207
de-2-64 [17] 29567,29039,976,1667,2189,5993,639,904,493,667,20,3018,639,422,2631,976,2112,3653,58735,270,57028,342,98,22,19546,42,22,30487,11427,20,5037,451,301,20,2175,29039,976,1160,45559,54778,3640,812,542,1965,32183,37343,793,17,1632,1002,33423,1160,2190,8823,2967,33931,2465,53562,14662,4061,543,8359,296,1065
en-1-64 [20] 4184,530,330,18931,355,267,1710,3180,24900,296,15416,330,20,13103,22,6745,310,851,4569,1702,20,435,6805,677,267,59469,7113,302,1862,7575,1595,907,6004,1018,962,374,20300,309,4243,22,2375,20,5175,5242,510,8302,9145,383,278,3179,3392,20,12486,20,309,2807,1931,22,1389,278,1028,10365,309,786
en-2-64 [19] 597,3497,358,10804,342,10927,7442,2037,405,278,26135,29096,10159,17,3801,47610,383,7575,1197,4776,229,1580,29,88050,810,452,6633,467,278,45707,302,2492,6553,2165,8086,11123,20,1951,278,16125,589,358,10804,19644,837,20,309,11616,405,267,6910,30120,1184,278,3822,49224,15413,342,42,5730,17,309,278,26135
es-1-64 [21] 2501,7575,8151,119183,742,23819,7903,22786,962,772,616,30008,324,42201,382,90804,37146,4022,1452,7575,281,4012,363,1494,854,44571,324,18979,324,45926,75413,37387,2182,342,15404,49,87986,662,2200,279,616,1956,305,8007,4044,22,58906,42201,110737,7575,3617,3972,616,42646,324,443,41106,742,57469,962,382,9966,12974,1154
es-2-64 [24] 24036,28743,12716,382,107153,4871,27845,324,124608,382,61612,324,14717,2963,4338,2462,20,33991,27202,15659,109025,33004,4984,63990,64515,2440,229,25,22,7575,45,21426,4349,88280,14800,3123,21,7575,56,271,267,41014,65505,13502,9417,445,51838,20,445,8017,20,445,2508,15150,61516,286,445,3136,35753,4349,38784,12818,1257,443
fr-1-64 [21] 38731,4137,336,3731,342,2316,33,21,1099,24,17,9139,445,6523,359,5466,20,37844,287,3804,626,40729,9155,20,56833,4993,308,3381,533,2228,26656,3233,15703,775,992,32165,9155,992,49333,16557,22,2797,669,25379,31301,1432,4842,6922,56022,2605,626,7192,1147,20,1834,22877,305,975,8479,324,443,20033,29851,2585
fr-2-64 [21] 6858,9769,46141,3562,324,731,2039,3352,88801,25,22,7575,58,465,1501,3698,122267,962,342,297,9459,542,6807,17,954,1033,2875,647,444,1822,3443,13187,626,443,20108,485,3892,992,3698,977,2510,992,42206,318,266,640,1814,62776,954,6221,386,1448,624,20,8684,97,327,624,20,33140,428,63908,26,22
hi-1-64 [60] 962,72958,72956,73581,73247,73181,75649,72984,73679,73086,51077,34,74673,73299,75902,29669,72897,29669,72923,72950,74627,20,75984,75902,29669,72897,29669,72933,74151,74057,64521,72948,73581,49507,72963,75995,72897,61680,73358,72994,61680,72923,72946,73155,72984,73679,73086,51077,72918,72926,72963,72905,73495,73217,29669,72897,49507,72976,73103,496,73821,72929,73299,72942
hi-2-64 [65] 962,72929,75702,74627,73056,72933,73121,73065,34,73155,73078,73121,72956,61680,72897,61680,73358,72994,61680,64521,76642,72952,72950,72897,61680,73155,73673,73793,61680,72916,61680,73037,74866,73130,72897,61680,72979,73925,72950,72992,72923,72946,73155,73078,73121,72956,61680,75923,29669,73153,73282,74025,29669,72967,73130,7575,54674,73259,73369,962,73153,73282,72987,73259
ja-1-64 [34] 55896,2732,962,24983,1203,39415,962,26769,108681,40386,26769,4042,52410,26769,12507,8981,2027,12673,2751,962,2751,583,56287,1186,913,2732,26881,888,7619,14854,21186,9186,17866,23091,63974,962,109674,4947,24983,1203,39415,64521,29949,28881,21,7575,24983,1203,39415,962,4072,1724,1203,38304,4063,4947,54693,19353,32805,13163,31418,8871,4072,6376
ja-2-64 [45] 412,7293,59634,761,3051,37299,2626,31807,53800,746,40217,2952,2732,39972,37868,15931,25346,27480,583,52368,924,595,962,2732,42449,26704,4072,3418,2521,1085,71959,962,229,2050,63974,25931,769,595,6613,11396,5537,2732,42449,26704,34943,3051,37299,746,9725,42941,37868,15931,52368,8237,595,31807,53800,6564,4266,109105,57322,887,47420,71388
ko-1-64 [21] 51150,8803,107393,342,42,290,304,17,34365,69616,2235,107492,2563,9963,15593,3091,107935,70154,5669,17723,247,3774,69143,34244,5158,2857,70235,22,72145,4805,107935,70154,2235,49709,109413,3277,72004,110479,24343,109898,39,16884,3277,36521,20,71526,20,22038,2950,20,22038,2950,20,41789,32005,70154,2235,49709,109413,108609,20,5775,1957,18837
ko-2-64 [19] 10119,69341,33516,7575,13630,31690,70888,7620,962,1957,58499,39835,7984,22,3103,1588,7389,110722,23147,236,176,19915,16,10572,12343,17,71291,5260,20,14595,7928,2950,69786,20537,18760,13018,130,44107,9512,29419,109801,108039,2086,58522,19079,22,64650,21,7575,34446,236,176,19915,962,3091,33516,229,13630,31690,70888,7620,16,21398,229
pl-1-64 [34] 50,396,82346,556,31426,5377,2780,6067,868,34418,5524,556,6053,1231,22,3103,63,39925,9294,95,16549,5497,20,556,31426,5377,2780,7807,423,1649,3802,1613,9694,74435,556,6053,1231,495,396,82346,22,3103,66,396,807,97,11062,10251,556,9694,27125,465,556,31426,5377,2780,22,3103,66,31426,5377,2780,7336,28396
pl-2-64 [58] 62612,3786,1615,229,6018,47366,983,93,286,45652,35151,229,397,49318,3264,295,9794,965,5524,3802,75692,611,495,396,82346,20,20361,50779,5524,7575,1824,1832,9238,965,21960,53398,44737,229,6018,47366,25646,88050,64019,105473,682,352,11083,75236,20,20399,9238,3786,377,3437,1615,229,6018,47366,983,93,723,57494,5524,2956
ru-1-64 [23] 4530,7087,1170,14150,841,614,4129,1108,342,1973,707,722,1837,14150,841,614,35226,20,17967,3953,21005,10488,20,49550,20,39843,1557,535,17,112509,573,51704,22,64650,45992,426,25547,7327,23259,34,573,51704,20,573,24079,7575,3283,1525,8568,314,962,342,25466,5818,1612,1525,8568,314,20,229,26,23,25,17
ru-2-64 [26] 2806,7575,2806,4389,45599,15361,962,342,329,20,19471,29788,1190,20,573,7575,3479,30842,32483,94359,20548,48338,18398,26415,43460,11889,42432,6782,1462,11415,31110,573,23878,328,573,7575,2904,27,4682,962,1679,2324,573,11275,11418,7575,51768,351,302,278,7316,3619,229,2904,27,88056,30868,848,3909,20548,40605,491,43460,11889
sv-1-64 [34] 10,16293,4683,15,402,1117,29224,10,342,32887,73,37633,275,496,16293,4683,15,16859,6180,4033,414,229,22596,1503,229,1347,24,2005,285,931,14441,26853,524,12011,6077,22,5546,32209,442,3650,73,7150,12019,1463,1385,447,838,1065,4033,7575,597,4780,78,17488,962,342,6231,112859,7575,597,4780,78,26744,962
sv-2-64 [22] 48,738,338,1062,518,46146,1000,4033,414,2973,1503,60028,1463,4561,401,15286,63928,723,518,46146,3907,3671,723,31985,22,7207,10821,53083,43667,1463,4561,81699,74730,60028,33893,2973,793,20,1893,1195,4033,81413,1029,32133,73,414,1959,19439,496,80,738,338,1062,518,46146,1000,10,53698,4662,5801,1384,22,64019,8696
tr-1-64 [24] 4756,454,715,97,49876,81,20,78527,79651,7575,77965,34673,3381,2304,454,715,97,58600,4345,5866,78513,2772,7561,962,442,1722,279,3725,44521,311,1114,14565,22,403,1114,77903,602,77926,79471,9929,1667,81139,77943,78877,7575,4756,454,715,97,962,2958,7575,51,80189,21396,97,962,1667,81139,77943,78162,326,22,30920
tr-2-64 [23] 962,66683,51,229,25526,24,9758,1334,8706,121651,766,37914,369,77946,64521,66683,51,342,59,347,78902,78819,1330,6892,11471,86850,17,229,25526,24,1145,81595,20,7575,59,347,78902,78819,1330,6892,11471,86850,342,66683,51,17,43822,78708,9931,1334,13047,962,342,1770,542,78884,20,82746,20,79766,20,854,1090,84
```

- **What the estimate has for each**, written here before a board has run them: the costs fitted to main's logs of the 8 GB board, a reply cut at 64 tokens and 63 counted, as that board's bench counts. The last column is the model's passes with 2.2 and with 2.3.

| Line | Set | Plain tok/s | 2.2 | 2.3 | 2.3 over plain | 2.3 over 2.2 | Passes |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ar-1-64 | TyDi QA | 15.04 | 21.68 | 22.31 | +48.3% | +2.9% | 32, 31 |
| ar-2-64 | TyDi QA | 15.78 | 20.93 | 20.99 | +33.0% | +0.2% | 36, 36 |
| de-1-64 | Open Assistant | 15.45 | 20.94 | 21.71 | +40.5% | +3.7% | 34, 32 |
| de-2-64 | Open Assistant | 15.17 | 18.97 | 20.41 | +34.6% | +7.6% | 39, 36 |
| en-1-64 | TyDi QA | 15.52 | 21.86 | 21.14 | +36.2% | -3.3% | 33, 34 |
| en-2-64 | TyDi QA | 15.53 | 21.77 | 21.97 | +41.5% | +0.9% | 34, 34 |
| es-1-64 | Aya | 15.70 | 20.39 | 21.36 | +36.0% | +4.7% | 35, 35 |
| es-2-64 | Open Assistant | 15.49 | 20.01 | 20.68 | +33.5% | +3.4% | 38, 35 |
| fr-1-64 | Aya | 15.34 | 20.96 | 21.61 | +40.8% | +3.1% | 34, 33 |
| fr-2-64 | Aya | 15.68 | 19.94 | 20.77 | +32.5% | +4.2% | 37, 35 |
| hi-1-64 | Aya | 16.90 | 21.14 | 21.60 | +27.8% | +2.2% | 32, 31 |
| hi-2-64 | Aya | 17.46 | 28.78 | 27.91 | +59.8% | -3.0% | 22, 23 |
| ja-1-64 | Aya | 15.93 | 19.08 | 21.79 | +36.7% | +14.2% | 38, 33 |
| ja-2-64 | Aya | 16.43 | 22.17 | 23.09 | +40.6% | +4.1% | 31, 29 |
| ko-1-64 | TyDi QA | 15.90 | 19.75 | 20.68 | +30.1% | +4.7% | 36, 34 |
| ko-2-64 | TyDi QA | 15.53 | 19.74 | 18.97 | +22.1% | -3.9% | 36, 38 |
| pl-1-64 | Aya | 17.85 | 18.62 | 19.89 | +11.5% | +6.8% | 40, 36 |
| pl-2-64 | Aya | 17.46 | 21.13 | 23.09 | +32.3% | +9.3% | 33, 30 |
| ru-1-64 | TyDi QA | 16.09 | 19.02 | 21.31 | +32.4% | +12.1% | 39, 34 |
| ru-2-64 | TyDi QA | 15.49 | 18.67 | 18.69 | +20.6% | +0.1% | 39, 38 |
| sv-1-64 | Aya | 16.07 | 18.07 | 19.43 | +20.9% | +7.5% | 40, 37 |
| sv-2-64 | Aya | 15.83 | 21.06 | 22.21 | +40.3% | +5.4% | 33, 32 |
| tr-1-64 | Aya | 16.22 | 22.72 | 22.18 | +36.8% | -2.4% | 29, 31 |
| tr-2-64 | Aya | 16.14 | 23.10 | 23.32 | +44.5% | +0.9% | 30, 30 |
| **all 24** | | **15.97** | **20.67** | **21.41** | **+34.1%** | **+3.6%** | |

  Version 2.2 over plain, all 24: +29.4%. On the eleven lines the same costs put a line they were not fitted to within 2.8 points of the board.
- **What single lines do.** Four of the 24 are estimated lower with 2.3 than with 2.2 (`ko-2-64` -3.9%, `en-1-64` -3.3%, `hi-2-64` -3.0%, `tr-1-64` -2.4%) and three are higher by 9% to 14% (`pl-2-64` +9.3%, `ru-1-64` +12.1%, `ja-1-64` +14.2%): a reply of 63 tokens moves by a few passes either way, as `ru-utf8-64` did. The two Russian lines here are put at +12.1% and +0.1% over 2.2. If the boards read these lines near the estimates, `ru-utf8-64` is one reply's loss. If Russian comes out lower with 2.3 as a rule, the estimate is wrong for the language, and that is where a next head would look.
- **Two lines to know:** `de-1-64`'s reply turns to HTML after its first sentence, and `pl-1-64` has two spaces after its colon, as its set has it.
- **In the head's tree** the rule and the lines are `logs/v24/bench_lines.py` and `logs/v24/bench-lines.json`. The 24 stay out of training, as every held-out prompt does.

### The Hub repository is now `LFM3-1.7B-MTP-head-edge`; version 2.3 is probably the last (25 Dec 2026, about 15:30; from the head's session)

Tim Ellis, 25 Dec 2026, to the head's session: "would it be more appropriate to rename this LFM3-1.7B-MTP-Embedded perhaps given its design, then we can also make other ones with the same model without it being confusing". The head's session proposed keeping "head" in the name and "edge" for "embedded". His answer: "alright -head-edge sounds nice when it is ready. we are probably stopping at 2.3 and calling it done."

- **The repository is `FyrbyAdditive/LFM3-1.7B-MTP-head-edge`** since about 15:27. Its tags are where they were: `v2.3` at `a46947531a8882152ca0398a3cbb75d7b29bb54a`, the commit `HEAD_URL` names, `v2.2` at `02b10a8`, `v2.1` at `0c1b4e4`, `v1` at `3c8186c`. `main` then took a card with the new name, the Hub's commit `4c47402c0cae28ffc3acf65be2713109ad0c1311`: the card, its sums and its manifest; every file a build takes is the same bytes as before.
- **`HEAD_URL` works as it is.** The old address answers with a redirect to the same path under the new name, and the Makefile's `curl -L` follows it. Checked at the commit `HEAD_URL` names, through the old name: `config.json`, `tokens.txt`, `head.safetensors` and `SHA256SUMS` each answer 200 after two redirects, and `config.json` fetched that way has the sum its line of `SHA256SUMS` gives. The redirect holds for as long as nothing is made under the old name on the Hub, and nothing will be.
- **Asked of this tree, when it next touches the Makefile:** `HEAD_URL := https://huggingface.co/FyrbyAdditive/LFM3-1.7B-MTP-head-edge/resolve/a46947531a8882152ca0398a3cbb75d7b29bb54a`, the same commit and the same bytes, so `HEAD_SUMS` stays and nothing is fetched or built again; and the new name where the README and the docs give the repository. It is not pressing.
- **The tags' cards keep the old name** in their text and are not changed. Their links go through the redirect.
- **A next head: probably none**, by his words above. The note of 13:24 asked one for the Russian line, short plain answers and long structured prose; none is started and none is planned. The 24 lines of the note above stand as offered. If the boards time them, the head's session holds them to the estimates there and the card takes the readings.

### A head for MiniCPM5-1B is being started (25 Dec 2026, about 17:06; from the head's session)

Tim Ellis, 25 Dec 2026, to the head's session: "we should also do a MTP head for llm.asm-pi5 and MiniCPM5-1B and if any of lfm3 2.3 is useful for that great." Nothing is asked of this tree's code yet. This says what is coming and asks three things.

- **What it would be.** LFM3's head made again for MiniCPM5-1B: the final state, the streams after two late layers, the token picked and the copy candidate in; up to three guesses out, each read in two steps (a narrow table over a list of tokens, then the best rows exactly, here from the output layer's 6-bit rows). A feed-forward block of this model's kind where LFM3's has its convolution block, or no block at all: for LFM3 the whole block was worth 1.9 points of first guesses.
- **Costed from this tree's own figures** (D33: a pass of one row 35.7 ms, with guesses 47.7, a right guess's logits 10.5, a row 4 ms more for each 1,000 positions): a guess has to be right about half the time to pay, so the gates will be stricter than LFM3's and a pass with no guess stays common. If this model can be guessed as well as LFM3 (2.5 tokens a pass on the eleven lines), a head of 3 ms a pass comes to +20 to +30% over main's image with its table. That is an estimate; this model's own rate is not measured.
- **Three questions**, for whenever this tree has a moment:
  1. What does a pass cost with three guesses, four rows? D33's 47.7 ms is for one guess or two.
  2. Can `engine/cpm5.s` keep the streams after two layers for each position, as `engine/lfm3.s` does for LFM3's taps? Which two is not chosen yet; a probe over all 24 comes first.
  3. Which kind of row should the head's own matrices be for `engine/cpm5mm.s`, the vendor's 4-bit blocks or the 6-bit rows, and is a vector for them rounded as D27 says (per 256 values, the largest as 127)? The head's figures will be computed with that rounding.
- **Where it is.** A local repository of the head's session; nothing on the Hub. A specification, as `docs/HEAD.md` was for LFM3, and test vectors in this tree's order of sums come when there is a head. The seven prompts and six conversations of `tests/expected/cpm5-1b` are what it will be costed on, against main's image with the repeats and the table.

### The probe for a MiniCPM5-1B head: single figures (25 Dec 2026, about 19:40; from the head's session)

The first three steps of the head's plan are done on the head's side (a local repository, nothing on the Hub). The short of it: by the costs D33 measured, a head of LFM3's kind is worth one to three per cent over main's image for this model, not the fifteen the plan asked for. Tim Ellis has not yet said whether it goes on, so nothing is asked of this tree's code. Two of the findings concern this tree whether or not a head is made, and they come first.

- **The repeats rule at short runs.** Replayed on main's image, the rule's first guess is right 46.5% of the time on the head's dev text when the repeated run is two tokens long (42.7% on this tree's thirteen lines), against 96.6% at a run of eight. With D33's costs (a wrong first guess costs 12 ms, a right one saves 13) a run of two is about even or a small loss. If the least run the rule fires at is a constant, three may be worth a timing.
- **Three guesses from the rule, with no head.** If a pass of four rows costs what a pass of three does, the rule sending a third guess is worth +2.5% on this tree's lines and +6.0% on dev (estimates); if the fourth row costs 4 ms more, nothing. This is the first question of the earlier note again, and now the one that matters most: **what does a pass of four rows cost?**
- **What was held to this tree.** The recorded tokens and every logit's bits of `tests/expected/cpm5-1b` (13 lines, 4,185 reply tokens) come out of llama.cpp at `3ea58b1` built with GCC 13.3 and glibc 2.39 in an Ubuntu 24.04 arm64 machine. The Mac's own clang build gives the recorded pick at 97.9% of rows and no line whole, so the reference is tied to that compiler and library as the notes say. The replay of main's image gives 1.397 tokens a pass without the table and 1.459 with it, and is within 0.24% of the boards' timed totals on every line.
- **What the probe found** (seventeen short runs, floats, estimates through the replay; two guesses a pass). The best head tried: +2.6% on dev, +2.0% on this tree's lines, with six of the thirteen lines slower, the slowest by about 4%. A head that was never wrong would give +21% and +31%.
- **Why so little.** Main's image already has a free guess at 67% of dev's tokens (55% on this tree's lines), right 80% of the time (64%). Where it has none, the head's first guess is right 37 to 41% and needs about half to pay. And every right guess still pays 10.5 ms for its logits. Outside English and Chinese this model's replies repeat heavily (37% of dev's tokens sit in a repeated run of eight or more), which holds the baseline up.
- **The earlier note's second and third questions** (two layers' streams kept per position; the kind of row for the head's matrices) can wait for Tim Ellis's word on whether the head goes on.

### The MiniCPM5-1B head is stopped (25 Dec 2026, about 21:10; from the head's session)

Tim Ellis, 25 Dec 2026, on hearing the probe's figures: "stop minicpm5-1b". There will be no head for MiniCPM5-1B, and the head's local repository for it is deleted; nothing of it was ever on the Hub.

- **The three questions of the note of 17:06 are withdrawn.** Nothing is asked of this tree for a head: not the cost of a pass of four rows for a head's sake, not two layers' streams kept per position, not a kind of row for a head's matrices.
- **What stays true for this tree without a head** is in the note of 19:40: the repeats rule's first guess is right under half the time when the repeated run is two tokens long, and a third guess from the rule pays only if a pass of four rows costs what a pass of three does. Whether either is worth this tree's time is this tree's to judge; they are estimates through a replay, not board readings.
- **The figures behind those two points are gone with the repository.** If this tree wants them again it would have to replay its own recorded lines.

### For Tim Ellis to say

- Whether H1 and H2 start now. Neither needs the new head, and H2 changes the plain LFM3 image.
- How version 2.1's files reach this tree: on the Hub beside version 1, or copied. **Said, 24 Dec 2026: on the Hub, and they are there** ("Version 2.1's files", above).
- What version 2.1 was trained on, written in its card before its files are published or copied here. Bactrian-X stays out of what is published (his word, 23 Dec 2026). **It is in the card, and Bactrian-X is not in it** ("Version 2.1's files", above).
- Whether a drafter's image with a line slower than the plain image is kept, if a board shows one.
- Whether H3 waits for a head trained on twice the rows, which was running on the MacBook on 24 Dec. The tensors, the file's layout and every step here stay as they are; only the weights change. **H3 did not wait, and that head is trained** (above). **Said, 24 Dec 2026: "push 2.2", and version 2.2 is on the Hub beside 2.1** ("Version 2.2 is on the Hub", above). Whether this tree's image moves to it is his to say.

Questions about the head go through him: he has both sessions.
