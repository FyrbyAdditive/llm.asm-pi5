# llm.asm-pi: Qwen3 on a bare Raspberry Pi 5, in 25 KB of A64 assembly

For the Raspberry Pi 5 with **8 GB or 16 GB** of memory. A card, a USB stick or an SSD that boots a Raspberry Pi 5 (BCM2712, four Cortex-A76 cores) straight into a chat with **Qwen/Qwen3-0.6B**, or as a second image **Qwen/Qwen3-1.7B**. There is **no operating system on it: no Linux, no C, no libc**. It is a port of [alesha-pro/llm.asm, 02-baremetal-os](https://github.com/alesha-pro/llm.asm/tree/main/02-baremetal-os), by Alexey Fateev, to this board, by way of the A64 engine in [jpr5/llm.asm](https://github.com/jpr5/llm.asm), by Jordan Ritter. MIT licence: `LICENSE` carries this project's copyright notice and upstream's, and `NOTICE` says what came from where.

- **25,144 bytes** of code and constants in the 0.6B's image, 27,960 in the 1.7B's, with 2.09 and 5.18 MiB of zeroed data beside them. Per file under [Size](#size).
- **164.89 tok/s** reading a prompt and **28.18 tok/s** writing the reply with Qwen3-0.6B; **55.22** and **15.65** with Qwen3-1.7B. On four cores at 2.9 GHz, on the 16 GB board; the 8 GB board's 166.74 and 27.83, 55.54 and 14.93, and the tables, are under [Speed](#speed).
- **8.4 seconds** from a restart to the `asm-llm>` prompt with the model on an SSD, 10.65 from a USB stick, about 12 from a card.
- **Three ways in**: a chat prompt on the debug serial port, the same text on a monitor, and a second serial port that carries a framed protocol for programs, with a Python client.
- **Checked against a reference engine.** Every image gives jpr5/llm.asm's tokens on upstream's five parity prompts and on six recorded conversations, in QEMU and on the board, for both models.

Four things to know before anything else:

- Everything here was built and tuned on **one board**, the 16 GB one. An 8 GB board starts the 0.6B card and passes the eleven checks with it (17 Dec 2026). The 1.7B has an image for each board: `make BOARD=rpi5 MODEL=1.7b RAM=8` is the 8 GB one (18 Dec 2026; `docs/DESIGN.md`, D20), which has passed the eleven checks there through the development loader and has been started from its card by the boot loader (20 Dec 2026). LFM3-1.7B has the two as well (`MODEL=lfm3 RAM=8`; D24), and each has also been started from its card by the boot loader (20 Dec 2026). That board writes a reply 1 to 2% slower with the 0.6B and 3 to 5% slower with the 1.7B, and within half a percent as fast with LFM3.
- The Pi's **boot loader** has to be Raspberry Pi's release of 4 Aug 2026 or later, or a reply now and then comes 5% slower. [CARD.md](CARD.md) has the check.
- With a fan, the card runs the cores at **2.9 GHz with 0.05 V added**, where Raspberry Pi's rate is 2.4 GHz. The bench's board hung three times in two days at that rate and the cause is not known. See [The card](#the-card).
- The boot loader is Raspberry Pi's, in the board, not ours. The image starts where a Linux kernel would.

Other documents: `docs/PLAN.md` is the plan and the eight design rules; `docs/DESIGN.md` is the design, the decisions D1 to D21 and the protocol's bytes; the [Log](#log) at the end of this file is what was done and measured, day by day, each entry naming its serial log under `tests/logs/`.

## What you need

For the board:

- A Raspberry Pi 5 with 8 GB or 16 GB, its 27 W supply and a heat sink. The bench's has 16 GB; the 1.7B's and LFM3's images for 8 GB are built with `RAM=8`. Nothing has run on a board with less.
- A microSD card of 1 GB or more, FAT32; or a USB stick; or an NVMe drive on the PCIe connector. Each has an image of its own.
- A Raspberry Pi Debug Probe, or another 3.3 V serial adapter for the 3-pin debug connector, at 115,200 baud. A second adapter for the header if the port for programs is wanted.
- A four-wire fan on the Pi's fan connector, if the cores are to run at 2.9 GHz. Without one they run at 2.4 GHz.
- Optional: a monitor on HDMI0.

For building:

- An aarch64 Linux host. The Makefile uses the host's own `as`, `ld` and `objcopy`. The QEMU targets use KVM. Built with GNU binutils 2.42, clang 18.1.3 and QEMU 8.2.2 on Ubuntu 24.04.

  ```bash
  sudo apt install git make binutils clang qemu-system-arm qemu-user python3-numpy python3-serial curl
  ```

- The model. It is not in this repository. `make model` fetches the Qwen3-0.6B checkpoint from Hugging Face (1.5 GB, at a fixed revision), runs upstream's exporter on it (cloned into `build/upstream` at a fixed commit; it needs numpy) and checks the result: `models/qwen3-0.6b-q8_0.asmbin`, 614 MiB, SHA-256 `14dc92c18dfd4182be6627558f716b9e7c5ebf9bc657b0ff700304e5a6502796`. `make MODEL=1.7b model` does the same for Qwen3-1.7B with the exporter in jpr5/llm.asm, as Q4_K rows: `models/qwen3-1.7b-q4_k.asmbin`, 1,081 MiB, SHA-256 `0a7b480ed5d06cbdbb157b6825a875184e998a436e7a888b3a85668e96ad3cf8`. Both exports give the same bytes every time, and the recorded replies in `tests/expected/` belong to them.
- For a card only: Raspberry Pi's device tree, which is not in this repository either. `make parts` fetches it. See [The card](#the-card).

Someone who only wants a working card should follow [CARD.md](CARD.md).

## Build

```bash
make BOARD=rpi5             # the board's image, build/rpi5/image.img
make BOARD=rpi5 size        # its bytes, per file
make                        # the same program for QEMU's virt machine, build/virt/image.img
```

`make BOARD=rpi5` ends with:

```text
25144 build/rpi5/image.img
```

Every file is assembled twice, with GNU `as` and with clang, and the build stops if the two give different bytes. The image is one flat binary with an arm64 Linux Image header and no relocations.

Building needs nothing but the tools. The tests need more: the model (`make model`), and for `make test` the kernel test vectors, files recorded from the reference engine (jpr5/llm.asm, exact build) that are not in the repository; `tests/expected/kernels/MANIFEST.json` holds their hashes. A fresh clone therefore builds the images and runs `make test-qemu` and `make test-serial`, but stops in `make test` until those vectors are recorded again.

| Variable | Values | What it builds |
| --- | --- | --- |
| `BOARD` | `virt` (default) | The image for QEMU's `virt` machine: console on its one UART, the model as an initrd |
| | `virt-llm` | The same with that UART as the port for programs; the protocol tests run on it |
| | `rpi5` | The board's image |
| `MODEL` | `0.6b` (default) | Qwen3-0.6B, Q8_0 |
| | `1.7b` | Qwen3-1.7B with Q4_K layers (D17): a second image, with a second kernel in it, and tests of its own |
| | `4b` | Qwen3-4B, the Qwen team's Q4_K_M weights (D30): on MiniCPM5's engine, held to llama.cpp. Run on the 16 GB board through the loader (23 Dec 2026), and with `RAM=8` on the 8 GB one (the same day); nothing in it tuned yet |
| `DISK` | `sd` (default) | With `BOARD=rpi5`: the model read from the card slot |
| | `usb` | From a USB drive. No card reader in the image |
| | `nvme` | From an NVMe drive on the PCIe connector. No card reader in the image |
| `DISPLAY` | `0` | With `BOARD=rpi5`: no screen in the image, and the firmware's display channels stopped |
| `KBD` | `us`, `uk`, `se`, `es` | With `BOARD=rpi5` and the card: a USB keyboard to type on as well, with that one layout (D35). Left out by default. On the branch `usb-kbd`; on the 8 GB board lines typed with `se`, and no cost seen in a prompt or a reply (25 Dec 2026) |
| `EXACT` | `1` | The verification kernel: upstream's arithmetic in its simplest form, which the shipped kernel is held to. Slower; never on a card |

Each choice is made when the image is built; an image selects nothing while it runs. The images and their sizes are under [Size](#size).

## Run it in QEMU

```bash
make run
make run ARGS='prompt="Explain how a CPU cache works in 3 concise sentences." max_tokens=64 shutdown=1'
```

The first is a chat at `asm-llm>` under KVM with four cores; Ctrl-A X leaves QEMU. The second runs one prompt and powers off:

```text
==============================================================
  llm.asm-pi | Qwen3 on bare metal, pure A64 assembly
  cores : 4 online of 4
  arena : 966 MiB
  model : 613 MiB, 28 layers, ctx=2048
==============================================================
A CPU cache is a small amount of memory used to store frequently accessed data and instructions. It helps speed up processing by storing data that is likely to be used again. The cache is organized in a way that allows it to quickly retrieve data from memory when needed.
[prefill] 25 tok in 53.58 ms (466.56 tok/s)
[decode]  53 tok in 963.66 ms (53.96 tok/s, cores=4) ctx=80/2048
```

Those rates are the development machine's (Cortex-X925 cores), not the board's. `make MODEL=1.7b run` is the larger model.

The port for programs, in QEMU, is a Unix socket:

```bash
make BOARD=virt-llm
qemu-system-aarch64 -M virt -accel kvm -cpu host -smp 4 -m 4G -display none \
  -kernel build/virt-llm/image.img -initrd models/qwen3-0.6b-q8_0.asmbin \
  -serial unix:/tmp/llm.sock,server=on,wait=off &
python3 tools/llmserial.py unix:/tmp/llm.sock chat
```

## Run it on the board

### The card

`make model`, `make parts` and `make BOARD=rpi5 card CARD=...` put seven files on a FAT32 card (eight for LFM3, whose card has that model's sheet and Liquid AI's licence, D25): the image as `kernel_2712.img`, `config.txt`, `cmdline.txt`, Raspberry Pi's device tree, the model, and a sheet and the licence for whoever is handed the card (D19). There is no operating system on it and no card image to write. [CARD.md](CARD.md) is the steps. [CARD-INTERNALS.md](CARD-INTERNALS.md) is what they fetch and check, the card's files, how it boots, the settings outside Raspberry Pi's figures, the boot loader settings for a faster start, and the licences of what is on it.

A USB stick or an NVMe SSD takes the same seven files, with the image built for it (`DISK=usb`, `DISK=nvme`), and the card slot stays empty.

The card runs this board's fast settings, by decision (Tim Ellis, 11 and 13 Dec 2026): with a fan turning, the cores at 2,900 MHz with 0.05 V added. Without a fan, or with one that has stopped, the image keeps to Raspberry Pi's 2,400 MHz.

### Wiring

| Where | To the adapter | Port |
| --- | --- | --- |
| The 3-pin debug connector, between the two micro-HDMI sockets | A Raspberry Pi Debug Probe's cable | Console: 115,200 baud, 8N1, no flow control |
| Header pin 6, ground | GND | For programs |
| Header pin 8, transmit | RX | For programs: 115,200 baud, 8N1, no flow control |
| Header pin 10, receive | TX | For programs |

The header is at 3.3 V; leave the adapter's power pins unconnected. The port for programs has run on these pins on the 8 GB board (20 Dec 2026). At power-on the Pi's firmware prints a line of its own on them first (`RP1_UART` and a number), and the image's READY follows with no zero byte between: a program that reads from power-on takes that READY as a damaged frame, and sends PING. `llm_port=off` in `cmdline.txt` leaves the pins alone.

### First boot

Card in, console adapter connected (`picocom -b 115200 /dev/ttyACM0`), power on. The model is read before anything is printed, then:

```text
==============================================================
  llm.asm-pi | Qwen3 on bare metal, pure A64 assembly
  cores : 4 online of 4
  clock : 2900 MHz
  arena : 6954 MiB
  model : 1081 MiB, 28 layers, ctx=2048
==============================================================

asm-llm> /bench
A CPU cache is a small, fast memory used to store frequently accessed data. It reduces the time between the CPU and main memory, improving performance. The cache is organized into levels, with the fastest level being the least deep.
[prefill] 25 tok in 461.88 ms (54.13 tok/s)
[decode]  46 tok in 3104.82 ms (14.49 tok/s, cores=4) ctx=73/2048
```

That is the board's own output, the 1.7B image started from the SSD, from `tests/logs/2026-12-16-pi5-nvme-p1-soak.log`. The 0.6B's banner reads `model : 613 MiB`. The `clock :` line is 2400 MHz when no fan turns.

A monitor shows the same text. It has to be connected and on its input when the Pi is powered. Typing is on the serial line only, unless the image is built with a USB keyboard (`KBD`, under [Build](#build)), which is on a branch and has not run on a board.

## The console

A chat with a memory: each turn is added to the conversation, and only the new text is read. After each reply two lines give the prompt's and the reply's speed and how much of the context is used (`ctx=73/2048`). When the context is nearly full, the console says `[chat] context full, starting over` and starts a new conversation.

Type a message and press Enter, or a command:

| Command | What it does |
| --- | --- |
| `/clear`, `/new`, `/reset` | Start a new conversation |
| `/think` | Let the model reason in `<think>...</think>` before it answers |
| `/nothink` | Turn that off (the default) |
| `/bench` | Start a new conversation and run a fixed prompt: "Explain how a CPU cache works in 3 concise sentences." |
| `/bigger`, `/smaller` | The screen's text a size larger or smaller; the screen is cleared. Not in an image built with `DISPLAY=0` |
| `/reboot` | Restart. The board starts again from its card, stick or drive |
| `/halt` | Stop. After it, it is safe to cut the power |
| `/help` | List the commands |

Upstream's `/more`, `/quit` and its reset by Ctrl-R are not here (D6): a reply cut at `max_tokens` is closed, and the conversation goes on from there.

### Settings

Settings are words of `key=value` on the image's command line. On the card that is the one line of `cmdline.txt`; in QEMU it is `ARGS='...'` to `make run`. The Pi reads the file when it starts, so power it again after a change. The card ships with `threads=4`. Words the image does not know are ignored.

| Setting | Default | Meaning |
| --- | --- | --- |
| `prompt="..."` | none | Asks this first, before the `asm-llm>` prompt. Inside the quotes write `\"` for a quote and `\\` for a backslash |
| `max_tokens=N` | 128 | The longest reply, in tokens |
| `ctx=N` | 2048 | The conversation's room, in tokens. When it is nearly full the conversation starts again, and says so |
| `threads=N` | all cores | Cores used |
| `think=1` | off | Starts with thinking on, as `/think` does |
| `temp=X` | 0 | 0 takes the likeliest token every time, so the same question gets the same reply. Above 0 the reply varies |
| `topp=X` | 0.95 | With `temp` above 0: only the likeliest tokens that together make up this share are drawn from |
| `seed=N` | 42 | With `temp` above 0: the same seed gives the same replies |
| `single_turn=1` | off | Every question starts a new conversation |
| `raw=1` | off | The text goes to the model as typed, without the chat's framing |
| `print_tokens=1` | off | Prints the token numbers of each question and reply |
| `shutdown=1` | off | Halts after the reply to `prompt=` |
| `llm_port=frames`, `text` or `off` | `frames` | The second serial port, on the 40-pin header: `frames` for programs ([the protocol](#the-protocol)), `text` for a second console, `off` to leave it alone. Not yet tried on the Pi's header pins |
| `llm_baud=N` | 115200 | That port's speed |
| `scale=N` | by the display | The screen's text at N times the font's size, 1 to 8. From 3 up there are fewer columns and lines: as many as fit. `/bigger` and `/smaller` at the prompt change it while it runs, and clear the screen. Not in an image built with `DISPLAY=0` |

For example: `threads=4 max_tokens=256 temp=0.7`.

On the board, the card's own `cmdline.txt` has been booted; `raw=1`, `single_turn=1` and sampling have been run through the loader against the same lines in QEMU (14 Dec 2026); `llm_baud=` at four rates.

## The port for programs

The second serial port (RP1's UART0, header pins 8 and 10, 115,200 baud) does not speak text. It carries frames with a checksum, so that a program can send a request, read the reply token by token, cancel it, and know from the counts and times at the end what happened.

### The client

`tools/llmserial.py` is a command and a library. It needs pyserial for a real port.

```bash
python3 tools/llmserial.py /dev/ttyUSB0 ping
python3 tools/llmserial.py /dev/ttyUSB0 ask "What is a cache?"
python3 tools/llmserial.py /dev/ttyUSB0 chat       # /clear starts over; Ctrl-C stops a reply
python3 tools/llmserial.py /dev/ttyUSB0 bench
```

Options: `--max-tokens`, `--temp`, `--top-p`, `--seed`, `--think`, `--baud`. In QEMU, on the development machine:

```text
$ python3 tools/llmserial.py unix:/tmp/llm.sock ping
READY: protocol 1, 4 threads, context 2048
$ python3 tools/llmserial.py unix:/tmp/llm.sock --max-tokens 64 bench
A CPU cache is a small amount of memory used to store frequently accessed data and instructions. It helps speed up processing by storing data that is likely to be used again. The cache is organized in a way that allows it to quickly retrieve data from memory when needed.
[end of turn] prefill 25 tok 460.17 tok/s, decode 53 tok 53.25 tok/s, ctx 80
```

As a library, with `tools/` on Python's path:

```python
from llmserial import LLM

with LLM("/dev/ttyUSB0") as llm:
    r = llm.generate("Hello", max_tokens=64, reset=True,
                     on_token=lambda b: print(b.decode(errors="replace"), end="", flush=True))
    print(r.reason, r.prompt_tokens, r.gen_tokens, r.position)    # r.text is the reply's bytes
```

`on_token` may call `llm.cancel()`. A refused request raises `ProtocolError` with the board's error code.

### The protocol

In short; `docs/DESIGN.md`, section 9, fixes every byte, and the client is 300 lines of Python.

A frame is a type byte, a body of 0 to 2,043 bytes and a CRC-32 (zlib's) of the two, least significant byte first, all COBS-encoded and ended by a zero byte:

```text
wire = COBS( type | body | crc32 ) 0x00
```

| Type | Name | Direction | Body |
| --- | --- | --- | --- |
| `0x01` | GENERATE | To the board | 16 bytes of flags and sampler settings, then the user's text, 1 to 2,027 bytes of UTF-8. The board adds the chat template |
| `0x02` | CANCEL | To the board | Empty |
| `0x03` | PING | To the board | Empty |
| `0x81` | READY | From the board | Protocol version, threads, context length. Sent at power-on and in answer to PING |
| `0x82` | TOKEN | From the board | One token's bytes. A token may end inside a UTF-8 character |
| `0x83` | DONE | From the board | 24 bytes: why it stopped, prompt and reply token counts, context position, prompt and reply times in nanoseconds |
| `0x84` | ERROR | From the board | One byte: 1 BAD_FRAME, 2 BAD_TYPE, 3 BAD_BODY, 4 BUSY, 5 CONTEXT_FULL |

```text
power-on            board: READY
PING                board: READY
GENERATE            board: TOKEN* DONE              or  board: ERROR
GENERATE, CANCEL    board: TOKEN* DONE(cancelled)
```

- Every GENERATE is answered by exactly one DONE or one ERROR.
- While a reply is being written the board acts on CANCEL only. Any other frame is answered BUSY, in the middle of the TOKEN stream, and the reply runs on to its DONE.
- The port does not start a new conversation by itself when the context fills, as the console does: it answers CONTEXT_FULL, and the program sends the request again with the reset flag.
- There is one model and one conversation. When a request comes from the other port than the one before, the conversation is reset first, and the console prints a line saying so.
- A damaged frame is answered BAD_FRAME and dropped; the next zero byte starts a clean one.
- Everything is polled: the UART holds 32 bytes and is looked at once a forward pass while a reply is written. So a program sends nothing but CANCEL until it has its DONE. If more arrives than the UART holds, the board says so with BAD_FRAME at once, and the program starts its next frame with a zero byte. There is no flow control.

No existing program speaks this protocol; a bridge to an HTTP interface would be a project of its own.

## How it works

The engine is upstream's, routine by routine, rewritten in A64 to this project's conventions; the platform under it is written fresh for this board, one file per concern as upstream has it. About 9,400 lines of assembly in all.

- **Boot (`boot.s`, `link.ld`).** The firmware enters at EL2 with the device tree's address. The image drops to EL1, clears its data, checks that the cores have the instructions the engine uses, maps memory one to one in large blocks, turns the caches on and installs exception vectors that print the fault and stop. Interrupts stay masked for the life of the image.
- **Device tree (`fdt.s`).** RAM, reservations, the cores, the firmware's call method and the settings all come from the device tree the firmware hands over, not from constants.
- **Memory (`runtime.s`).** Working memory is carved from the largest free range of RAM by a pointer that only moves up. The weights are copied three times at start, 2 GiB apart, so that each core reads a copy of its own (D11): four cores reading one copy get about half of what the memory gives.
- **Cores (`smp.s`).** The other three cores are started through the firmware (PSCI) and wait for jobs: a job is published, every core takes its share, and the boot core waits for the last. Idle cores sleep.
- **Drivers (`drivers.s`).** Two PL011 UARTs, the timer, the firmware's mailbox, reset and the watchdog. Everything is polled.
- **The model's file (`sd.s`, `usb.s` or `nvme.s`, and `fat.s`).** One driver in an image, each written here and reading only: the card slot at 1.8 V and 200 MHz, a USB drive on one of RP1's xHCI controllers, or an NVMe drive behind the PCIe bridge. `fat.s` finds `model.asmbin` in a FAT32 partition and reads it in runs of clusters. The drive is stopped once the model is in RAM (D14).
- **Fan and clock (`fan.s`).** Once a second: the watchdog fed, the fan's speed set by the chip's temperature, and the cores' rate by whether the fan turns (D15). An image that hangs is reset within 16 seconds.
- **Screen (`fbcon.s`, `font8x8.inc`).** Characters drawn on the frame buffer the firmware gives, 16 bits a pixel, at a size that follows the display. Left out by `DISPLAY=0`.
- **Keyboard (`kbd.s`, `xhci.inc`, `kbd/`), only with `KBD`.** A USB keyboard in one of the board's sockets, read by the controller and looked at while the console waits for a line; the keys' characters from the one layout the image was built with. Not in an image built without it.
- **Engine (`engine/`).** `math.s`, `tokenizer.s` and `transformer.s` are upstream's routines; the exponential is laid out for the Cortex-A76, several vectors a call (D16). `matmul.s` is one `sdot` kernel for Q8_0 rows, with a loop that takes a prompt's vectors two at a time over weights held in the L1 cache (D13). `matmul4.s`, in the 1.7B's image only, is the same for Q4_K rows (D17). `head2.s` (D12) finds the likeliest token in two passes over the 151,936-row output layer, a coarse one over all rows and the kernel's own over the few that could win, so the token is the one the kernel alone would give. A prompt goes through the layers up to 48 tokens at a time.
- **Chat (`kernel.s`) and the port (`serial.s`).** One generation loop serves both: it is given the text, the sampler's settings, where to write tokens and what to poll for a stop.

None of the additions changes a token: every image is held to the reference engine's output (rule 8).

## Speed

On the board, one Raspberry Pi 5 with 16 GB: four cores at 2,900 MHz with a fan, no display attached, each image sent through the development loader. The 0.6B is the USB image with the model read from the stick (`tests/logs/2026-12-15-pi5-q8-t7-hw.log`); the 1.7B is the card's image (`tests/logs/2026-12-15-pi5-q4k-b2-hw.log`). The prompts are upstream's five parity prompts; every token in every run is the reference engine's.

| Prompt | Tokens in | 0.6B prompt, tok/s | 0.6B decode, tok/s | 1.7B prompt, tok/s | 1.7B decode, tok/s |
| --- | --- | --- | --- | --- | --- |
| phase1-cache-64 | 34 | 164.89 | 28.18 | 55.22 | 15.65 |
| en-concise-64, which is `/bench` | 25 | 161.82 | 25.80 | 54.23 | 14.46 |
| ru-utf8-64 | 33 | 164.16 | 26.71 | 54.95 | 14.91 |
| logic-math-96 | 39 | 164.48 | 26.70 | 55.28 | 16.05 |
| think-mode-192 | 18 | 157.35 | 26.39 | 52.09 | 15.88 |

LFM3-1.7B (`MODEL=lfm3`; D22, with llama.cpp's arithmetic, D26) on the same board, no display: the image sent through the loader, built to read the card's `lfm3.asmbin` and the tree's in every other byte, the model read from the card, a warm run (`tests/logs/2026-12-21-pi5-16gb-lfm3-w6-all.log`, the image of 32,104 bytes, with the table of the convolutions' places; the image before it, of 31,960 bytes with `madn`, gave 111.99 and 16.58 for the first row, `tests/logs/2026-12-21-pi5-16gb-lfm3-p5-all.log`, and the one before that 111.95 and 16.59, `tests/logs/2026-12-20-pi5-16gb-lfm3-q1-five-warm.log`). The prompts are the same five in that model's own tokens; every token is llama.cpp's. The image before D26 gave 99.42 and 16.27 for the first row, with replies of its own (`tests/logs/2026-12-19-pi5-16gb-lfm3-d1-hw.log`). A decoded token's matmuls are on two cores and with its guesses on three, its attention is the pool's, and the copies' places and the distance a reply's rows are asked for ahead are this board's, each timed on it (the log's entries of 18, 19 and 20 Dec 2026).

| Prompt | Tokens in | LFM3 prompt, tok/s | LFM3 decode, tok/s |
| --- | --- | --- | --- |
| phase1-cache-64 | 33 | 111.98 | 16.58 |
| en-concise-64, which is `/bench` | 23 | 106.24 | 15.91 |
| ru-utf8-64 | 33 | 112.25 | 15.68 |
| logic-math-96 | 38 | 111.52 | 17.01 |
| think-mode-192 | 18 | 97.21 | 17.75 |

The same on the other board, a Raspberry Pi 5 with 8 GB: the same clock and a fan, its HDMI in a KVM that is not switched to it, each image sent through the development loader on its card. The 0.6B is the card's image, the one image for both boards (`tests/logs/2026-12-17-pi5-8gb-c3-hw.log`); the 1.7B is the image built with `RAM=8` (`tests/logs/2026-12-18-pi5-8gb-i1-ram8-hw.log`). Every token is the reference engine's here too.

| Prompt | Tokens in | 0.6B prompt, tok/s | 0.6B decode, tok/s | 1.7B prompt, tok/s | 1.7B decode, tok/s |
| --- | --- | --- | --- | --- | --- |
| phase1-cache-64 | 34 | 166.74 | 27.83 | 55.54 | 14.93 |
| en-concise-64, which is `/bench` | 25 | 163.72 | 25.56 | 54.55 | 13.78 |
| ru-utf8-64 | 33 | 166.14 | 26.38 | 55.29 | 14.34 |
| logic-math-96 | 39 | 166.57 | 26.25 | 55.68 | 15.53 |
| think-mode-192 | 18 | 159.22 | 25.91 | 52.47 | 15.30 |

Against the 16 GB board, prompt for prompt: a prompt is read 1.1 to 1.3% faster with the 0.6B and 0.6 to 0.7% faster with the 1.7B; the reply is written 0.9 to 1.8% slower with the 0.6B and 3.2 to 4.7% slower with the 1.7B. Three things it is not, each timed on the 8 GB board with the 1.7B (18 Dec 2026, the log's entry): where the `RAM=8` image puts the model (the 16 GB image's spacing with the two copies that fit there is no faster, and nor is a wider one), the screen (the image built with `DISPLAY=0` decodes the same), and the number of cores a decoded token gets (two is the best of one to four there, and is what `RAM=8` builds). What is left is the board. Its memory is another part (64 Gbit in two ranks, where the 16 GB board's is 128 Gbit), and why it gives less is not known: the scratch probe that measured it has not run on the 16 GB board. The 16 GB board's 1.7B image on the 8 GB board makes no copies and decodes at 9.14.

LFM3-1.7B on the 8 GB board, the image built with `RAM=8` (D24), with llama.cpp's arithmetic (D26), sent through the loader on its card, the model read from the card, no display (`tests/logs/2026-12-21-pi5-8gb-lfm3-n6-all.log`, the image of 31,960 bytes, with `madn`); every token is llama.cpp's. The image before D26 gave 99.82 and 16.22 for the first row, with replies of its own (`tests/logs/2026-12-19-pi5-8gb-lfm3-c1-hw.log`; the log's entry of 20 Dec 2026 has the eleven checks side by side). Prompt for prompt this board reads 0.3 to 0.8% slower than the 16 GB one and writes the reply 0.6 to 2.3% slower.

| Prompt | Tokens in | LFM3 prompt, tok/s | LFM3 decode, tok/s |
| --- | --- | --- | --- |
| phase1-cache-64 | 33 | 111.66 | 16.42 |
| en-concise-64, which is `/bench` | 23 | 105.73 | 15.79 |
| ru-utf8-64 | 33 | 111.88 | 15.58 |
| logic-math-96 | 38 | 111.16 | 16.76 |
| think-mode-192 | 18 | 96.44 | 17.34 |

MiniCPM5-1B and MiniCPM5-2B (`MODEL=cpm5-1b`, `cpm5-2b`; D27) on the 8 GB board, each the image built with `RAM=8`, sent through the loader on its card, the model read from the card, no display (`tests/logs/2026-12-21-pi5-8gb-cpm5-1b-m7-all.log`, `tests/logs/2026-12-21-pi5-8gb-cpm5-2b-m8-all.log`); every token is llama.cpp's. The 2B's image was built to read `cpm2b.asmbin`, since the bench's card holds both files, and is the tree's in every other byte. On the branch `cpm5-ngram` the 1B's columns are its image with the table of likely next tokens (D33): 29,724 bytes, built to read `cpm1s.asmbin` and the tree's in every other byte, the second of its two runs on 24 Dec 2026 (`tests/logs/2026-12-24-pi5-8gb-cpm5-1b-vk48-g3a.log`); main's image, in the run before it, read and wrote the first prompt at 198.58 and 28.97 (`-vk47-g1a.log`). The prompts are the same five in this model's tokens and one of its own, with numbers. A reply is bound by the bytes a token reads, 570 MB for the 1B and 1,406 MB for the 2B, at what this board's memory gives.

| Prompt | Tokens in | 1B prompt, tok/s | 1B decode, tok/s | 2B prompt, tok/s | 2B decode, tok/s |
| --- | --- | --- | --- | --- | --- |
| phase1-cache-64 | 34 | 198.62 | 28.99 | 72.45 | 11.41 |
| en-concise-64, which is `/bench` | 25 | 191.68 | 27.38 | 70.53 | 11.25 |
| ru-utf8-64 | 32 | 204.80 | 28.81 | 75.29 | 11.39 |
| logic-math-96 | 40 | 209.94 | 28.43 | 76.55 | 11.32 |
| think-mode-192 | 19 | 178.93 | 29.56 | 66.69 | 11.56 |
| numbers-48 | 54, the 2B 50 | 202.24 | 27.59 | 71.97 | 11.24 |

On the 16 GB board, the tree's images of 29,500 bytes the same way, no display (`tests/logs/2026-12-21-pi5-16gb-cpm5-1b-h1-all.log`, `tests/logs/2026-12-21-pi5-16gb-cpm5-2b-h2-all.log`); every token is llama.cpp's. On the branch `cpm5-ngram` the 1B's columns are its image for a stick with the table (D33): 31,548 bytes, built to read `cpm1s.asmbin` on the bench's stick and the tree's in every other byte, the second of its two runs on 24 Dec 2026 (`tests/logs/2026-12-24-pi5-16gb-cpm5-1b-yf37-n3t.log`); main's image for a stick, in the run before it: 197.88 and 28.95 (`-yf36-c1t.log`).

| Prompt | Tokens in | 1B prompt, tok/s | 1B decode, tok/s | 2B prompt, tok/s | 2B decode, tok/s |
| --- | --- | --- | --- | --- | --- |
| phase1-cache-64 | 34 | 197.85 | 28.95 | 72.13 | 11.41 |
| en-concise-64, which is `/bench` | 25 | 190.88 | 27.37 | 70.24 | 11.24 |
| ru-utf8-64 | 32 | 203.96 | 28.74 | 75.02 | 11.39 |
| logic-math-96 | 40 | 208.98 | 28.36 | 76.26 | 11.33 |
| think-mode-192 | 19 | 178.05 | 29.46 | 66.33 | 11.56 |
| numbers-48 | 54, the 2B 50 | 201.42 | 27.57 | 71.61 | 11.24 |

Qwen3.5-0.8B, -2B and -4B (`MODEL=q35-0.8b`, `q35-2b`, `q35-4b`; D28) and each with the head for multi-token prediction (`MODEL=q35-0.8b-mtp`, `q35-2b-mtp`, `q35-4b-mtp`; D29), on the 16 GB board (23 Dec 2026): each the tree's `DISK=usb` image built to read its file's name, sent through the loader, the model read from a stick, no display connected, the firmware's throttled word 0x0 before the set and after it (`tests/logs/2026-12-23-pi5-16gb-q35-0.8b-ya3-rd08.log`, `-q35-0.8b-mtp-ya4-rd08m.log`, `-q35-2b-ya5-rd2b.log`, `-q35-2b-mtp-ya6-rd2bm.log`, `-q35-4b-ya7-rd4b.log`, `-q35-4b-mtp-ya8-rd4bm.log`); every token is llama.cpp's for its file. The 0.8B's and the 2B's four columns of this first table are of 24 Dec 2026, each the second of its two runs beside main's image: the two plain ones the images with a core's frame on a line of 64 bytes (`tests/logs/2026-12-24-pi5-16gb-q35-0.8b-yf41-tf08.log`, `-q35-2b-yf49-tf2b.log`), and the two with the head the images that read a guess's listed rows two ahead besides, the 0.8B's with its 6-bit rows opened 8,192 weights at a time (the branch `q35-list-chunk`; `-q35-0.8b-mtp-yf109-tl08m.log`, `-q35-2b-mtp-yf113-tl2bm.log`); these images cannot read the throttled word, and the bench's images that day read 0x0 at every reading. The conversations and the languages below are the images' of 23 Dec; what the listed rows change in a language's reply is in the log's entry of 24 Dec 2026. A file with the head is another file than the plain one and writes other replies, so the columns compare tokens a second. The prompts are the same five in this model's tokens, the one with numbers, and one of 711 tokens typed at the console. Prompt and decode, tok/s:

| Prompt | Tokens in | 0.8B | 0.8B with the head | 2B | 2B with the head | 4B | 4B with the head |
| --- | --- | --- | --- | --- | --- | --- | --- |
| phase1-cache-64 | 34 | 180.85 / 21.67 | 176.00 / 29.75 | 85.64 / 10.34 | 82.72 / 12.47 | 34.62 / 4.74 | 33.49 / 6.57 |
| en-concise-64, which is `/bench` | 25 | 164.88 / 20.25 | 162.01 / 26.38 | 79.62 / 10.34 | 77.07 / 13.14 | 32.82 / 4.58 | 31.62 / 6.57 |
| ru-utf8-64 | 31 | 178.34 / 20.20 | 172.74 / 23.38 | 85.48 / 10.27 | 82.37 / 12.58 | 34.62 / 4.67 | 33.44 / 5.50 |
| logic-math-96 | 39 | 188.95 / 21.31 | 182.34 / 31.08 | 89.22 / 10.45 | 86.26 / 15.90 | 36.05 / 4.58 | 34.90 / 8.11 |
| think-mode-192 | 20 | 156.56 / 22.57 | 153.94 / 36.11 | 76.29 / 10.93 | 73.82 / 18.15 | 31.58 / 4.88 | 30.47 / 8.22 |
| numbers-48 | 69 | 198.48 / 23.24 | 191.65 / 35.96 | 93.36 / 10.82 | 89.13 / 18.22 | 37.07 / 4.84 | 35.66 / 9.09 |
| long-prompt-32 | 711 | 210.72 / 19.57 | 200.94 / 29.26 | 99.83 / 10.27 | 94.64 / 11.91 | 38.76 / 4.44 | 37.16 / 6.53 |

The six conversations, decode over all turns, tok/s:

| Conversation | 0.8B | 0.8B with the head | 2B | 2B with the head | 4B | 4B with the head |
| --- | --- | --- | --- | --- | --- | --- |
| edit, 4 turns | 22.98 | 30.94 | 11.30 | 15.85 | 4.90 | 7.15 |
| email, 4 turns | 25.39 | 32.95 | 12.24 | 17.28 | 5.35 | 7.42 |
| maths, 4 turns | 23.01 | 34.76 | 11.38 | 17.83 | 4.94 | 8.29 |
| maths-think, 4 turns | 23.97 | 34.20 | 11.53 | 18.20 | 5.06 | 8.25 |
| trip-full, 1 turn | 20.65 | 28.78 | 10.57 | 13.36 | 4.74 | 6.74 |
| hash-full, 1 turn | 20.47 | 28.84 | 10.41 | 14.07 | 4.63 | 7.00 |

A sentence in each of fourteen languages with a reply of 96 tokens, decode, tok/s, the same six images on the same day, every token llama.cpp's and the throttled word 0x0 before the set and after it (`tests/logs/2026-12-23-pi5-16gb-q35-0.8b-yb1-rd08.log`, `-q35-0.8b-mtp-yb2-rd08m.log`, `-q35-2b-yb3-rd2b.log`, `-q35-2b-mtp-yb4-rd2bm.log`, `-q35-4b-yb5-rd4b.log`, `-q35-4b-mtp-yb6-rd4bm.log`; these prompts are not in the tree's tests). The head guesses worse in some languages than in others, and where it guesses badly a reply is slower than the plain image's:

| Prompt's language | 0.8B | 0.8B with the head | 2B | 2B with the head | 4B | 4B with the head |
| --- | --- | --- | --- | --- | --- | --- |
| Swedish | 20.52 | 21.81 | 10.56 | 10.94 | 4.66 | 5.45 |
| German | 20.32 | 20.85 | 10.56 | 10.22 | 4.68 | 5.29 |
| French | 20.54 | 27.98 | 10.51 | 11.97 | 4.54 | 5.92 |
| Spanish | 20.74 | 22.41 | 10.45 | 11.25 | 4.64 | 5.43 |
| Polish | 21.77 | 20.05 | 10.63 | 10.18 | 4.68 | 5.07 |
| Russian | 20.50 | 20.56 | 10.49 | 11.91 | 4.62 | 6.23 |
| Chinese | 20.29 | 20.94 | 10.56 | 11.95 | 4.62 | 6.35 |
| Japanese | 21.16 | 22.75 | 10.52 | 10.80 | 4.62 | 5.23 |
| Korean | 20.74 | 23.15 | 10.71 | 13.14 | 4.66 | 5.55 |
| Arabic | 20.89 | 23.91 | 10.76 | 13.13 | 4.66 | 6.53 |
| Hindi | 22.37 | 24.76 | 10.79 | 12.39 | 4.68 | 6.15 |
| Turkish | 20.55 | 21.22 | 10.40 | 10.96 | 4.56 | 5.34 |
| English | 20.41 | 24.09 | 10.49 | 12.36 | 4.60 | 6.23 |
| English, code | 20.56 | 28.26 | 10.46 | 18.58 | 4.62 | 8.13 |

The same six on the 8 GB board (23 Dec 2026): each the tree's `RAM=8` image for a card built to read its file's name on the bench's card, started by a power cycle, sent over the header's pins to a loader on the card, the prompts over the port for programs, no display connected (`tests/logs/2026-12-23-pi5-8gb-q35-0.8b-vf1-tree.log`, `-q35-0.8b-mtp-vf2-tree.log`, `-q35-2b-vf3-tree.log`, `-q35-2b-mtp-vf4-tree.log`, `-q35-4b-vf5-tree.log`, `-q35-4b-mtp-vf6-tree.log`); every token is llama.cpp's for its file. The 0.8B's and the 2B's four columns of the prompts are of 24 Dec 2026, each the second of its two runs beside main's image and each start a `/reboot` typed at the image's console: the two plain ones the images with a core's frame on a line of 64 bytes (`tests/logs/2026-12-24-pi5-8gb-q35-0.8b-vk52-tf08.log`, `-q35-2b-vk60-tf2b.log`), and the two with the head the images that read a guess's listed rows two ahead besides, the 0.8B's with its 6-bit rows opened 8,192 weights at a time (the branch `q35-list-chunk`; `-q35-0.8b-mtp-vk118-tl08m.log`, `-q35-2b-mtp-vk122-tl2bm.log`); the conversations are the images' of 23 Dec. Prompt and decode, tok/s:

| Prompt, 8 GB | Tokens in | 0.8B | 0.8B with the head | 2B | 2B with the head | 4B | 4B with the head |
| --- | --- | --- | --- | --- | --- | --- | --- |
| phase1-cache-64 | 34 | 181.28 / 21.88 | 175.07 / 29.94 | 86.48 / 10.38 | 82.68 / 12.38 | 34.86 / 4.50 | 33.60 / 6.27 |
| en-concise-64, which is `/bench` | 25 | 165.75 / 20.44 | 159.81 / 26.59 | 79.98 / 10.38 | 76.69 / 13.06 | 32.84 / 4.35 | 31.53 / 6.27 |
| ru-utf8-64 | 31 | 179.03 / 20.41 | 172.33 / 23.52 | 85.90 / 10.30 | 82.22 / 12.48 | 34.64 / 4.43 | 33.38 / 5.08 |
| logic-math-96 | 39 | 189.27 / 21.51 | 182.14 / 31.20 | 90.15 / 10.48 | 86.49 / 15.80 | 36.16 / 4.37 | 34.82 / 7.79 |
| think-mode-192 | 20 | 156.87 / 22.78 | 152.12 / 36.32 | 76.48 / 10.94 | 73.70 / 18.03 | 31.44 / 4.66 | 30.40 / 7.86 |
| numbers-48 | 69 | 199.50 / 23.46 | 191.25 / 36.19 | 93.70 / 10.85 | 89.05 / 18.12 | 37.17 / 4.61 | 35.61 / 8.78 |
| long-prompt-32 | 711 | 211.88 / 19.75 | 201.86 / 29.49 | 100.54 / 10.31 | 94.73 / 11.82 | 38.95 / 4.22 | 37.22 / 6.28 |

| Conversation, 8 GB, decode | 0.8B | 0.8B with the head | 2B | 2B with the head | 4B | 4B with the head |
| --- | --- | --- | --- | --- | --- | --- |
| edit, 4 turns | 23.04 | 30.89 | 11.25 | 15.63 | 4.65 | 6.79 |
| email, 4 turns | 25.39 | 32.78 | 12.15 | 17.03 | 5.06 | 7.03 |
| maths, 4 turns | 23.11 | 34.81 | 11.33 | 17.62 | 4.71 | 7.92 |
| maths-think, 4 turns | 24.13 | 34.32 | 11.49 | 18.01 | 4.84 | 7.92 |

None of the six has started from a card or through the boot loader on either board.

Qwen3.5-0.8B on unsloth's 8-bit file (D32) on the 8 GB board (24 Dec 2026): the tree's `RAM=8` image for a card built to read its file's name on the bench's card and the tree's in every other byte, sent over the header's pins through the bench image's restart, the prompts over the port for programs, no display connected (`tests/logs/2026-12-24-pi5-8gb-q35-0.8b-q8-vi80-q8t.log`). Prompt and decode, tok/s; the 4-bit file's column is the table's above. This image cannot read the firmware's throttled word; the bench's images run before it that night read 0x0 at every reading.

| Prompt, 8 GB | Tokens in | 0.8B, Q8_0 | 0.8B, Q4_K_M |
| --- | --- | --- | --- |
| phase1-cache-64 | 34 | 174.81 / 15.10 | 181.28 / 21.88 |
| en-concise-64, which is `/bench` | 25 | 155.18 / 14.42 | 165.75 / 20.44 |
| ru-utf8-64 | 31 | 172.94 / 14.37 | 179.03 / 20.41 |
| logic-math-96 | 39 | 183.00 / 14.58 | 189.27 / 21.51 |
| think-mode-192 | 20 | 147.17 / 16.36 | 156.87 / 22.78 |
| numbers-48 | 69 | 192.57 / 14.69 | 199.50 / 23.46 |
| long-prompt-32 | 711 | 208.09 / 14.01 | 211.88 / 19.75 |

The same on the 16 GB board (24 Dec 2026): the tree's image for a stick built to read its file's name on the bench's stick and the tree's in every other byte, sent through the development loader, the second of two runs, no display connected (`tests/logs/2026-12-24-pi5-16gb-q35-0.8b-q8-yf4-q8t.log`). The bench's image with the status line, run before and between, read the throttled word 0x0 at each of 52 readings.

| Prompt, 16 GB | Tokens in | 0.8B, Q8_0 | 0.8B, Q4_K_M |
| --- | --- | --- | --- |
| phase1-cache-64 | 34 | 174.45 / 15.04 | 180.85 / 21.67 |
| en-concise-64, which is `/bench` | 25 | 153.64 / 14.38 | 164.88 / 20.25 |
| ru-utf8-64 | 31 | 171.54 / 14.31 | 178.34 / 20.20 |
| logic-math-96 | 39 | 182.04 / 14.47 | 188.95 / 21.31 |
| think-mode-192 | 20 | 145.66 / 16.26 | 156.56 / 22.57 |
| numbers-48 | 69 | 190.81 / 14.62 | 198.48 / 23.24 |
| long-prompt-32 | 711 | 206.75 / 13.94 | 210.72 / 19.57 |

The same file with the head (`MODEL=q35-0.8b-mtp-q8`; D34) beside the image without it, on both boards (24 Dec 2026). Each image is the tree's, for a stick on the 16 GB board and with `RAM=8` for a card on the 8 GB, built to read its file's name on the bench's stick or card and the tree's in every other byte; the image without the head ran first and the one with it next, through the loader, no display connected (`tests/logs/2026-12-24-pi5-16gb-q35-0.8b-q8-yf32-q8t.log`, `tests/logs/2026-12-24-pi5-16gb-q35-0.8b-mtp-q8-yf33-m8t.log`; `tests/logs/2026-12-24-pi5-8gb-q35-0.8b-q8-vk43-j1a.log`, `tests/logs/2026-12-24-pi5-8gb-q35-0.8b-mtp-q8-vk44-j2a.log`). Prompt and decode, tok/s. The replies are the same tokens with the head and without. These images cannot read the firmware's throttled word; the bench's images, run before them in the same sitting, read 0x0 at each of 152 readings on the 16 GB board and 128 on the 8 GB.

| Prompt | Tokens in | 16 GB, Q8_0 | 16 GB, Q8_0 with the head | 8 GB, Q8_0 | 8 GB, Q8_0 with the head |
| --- | --- | --- | --- | --- | --- |
| phase1-cache-64 | 34 | 174.51 / 15.04 | 169.87 / 19.89 | 174.94 / 15.12 | 171.51 / 20.02 |
| en-concise-64, which is `/bench` | 25 | 153.90 / 14.37 | 150.62 / 18.73 | 155.29 / 14.42 | 152.22 / 18.89 |
| ru-utf8-64 | 31 | 170.98 / 14.29 | 167.51 / 14.80 | 172.64 / 14.36 | 169.20 / 14.89 |
| logic-math-96 | 39 | 181.73 / 14.47 | 177.51 / 25.40 | 182.52 / 14.58 | 178.44 / 25.66 |
| think-mode-192 | 20 | 145.58 / 16.19 | 143.22 / 27.83 | 147.48 / 16.36 | 144.53 / 28.14 |
| numbers-48 | 69 | 190.72 / 14.62 | 185.49 / 25.90 | 192.10 / 14.70 | 187.12 / 26.17 |
| long-prompt-32 | 711 | 206.88 / 13.97 | 198.95 / 18.10 | 208.18 / 14.02 | 200.21 / 18.20 |

The six conversations with the bench's images, which have a status line or frames besides (`yf30`, `yf31`, `vk15`, `vk16`, each the second of its two runs). Decode over a conversation's turns, tok/s, each turn's first token not counted, as in the image's own figure:

| Conversation, decode | Turns | 16 GB, Q8_0 | 16 GB, Q8_0 with the head | 8 GB, Q8_0 | 8 GB, Q8_0 with the head |
| --- | --- | --- | --- | --- | --- |
| edit | 4 | 16.14 | 22.52 | 16.25 | 22.69 |
| email | 4 | 16.45 | 22.28 | 16.55 | 22.36 |
| maths | 4 | 15.55 | 25.45 | 15.66 | 25.82 |
| maths-think | 4 | 17.43 | 26.32 | 17.55 | 26.53 |
| trip-full | 1 | 14.78 | 18.98 | 14.86 | 19.11 |
| hash-full | 1 | 14.43 | 20.80 | 14.48 | 20.95 |

The figures quoted elsewhere are the first row's. No other engine has been timed on either board: a like-for-like run of llama.cpp under Linux, as the Radxa fork has, is not done.

Where the model is read from changes the start, not the rates:

| The model read from | Rate | Qwen3-0.6B read in | `/reboot` to the prompt, 0.6B | The same, 1.7B |
| --- | --- | --- | --- | --- |
| A microSD card | 94 MiB/s | 6.7 s | about 12 s | Not timed |
| A USB stick in a blue socket | 179 MiB/s | 3.4 s | 10.65 s | 13.35 s |
| An NVMe SSD | 354 MiB/s | 1.7 s | 8.4 s | 10.1 s |

What moves the rates on one board:

- **The clock.** Without a fan the cores run at 2,400 MHz: the first prompt at 128 tok/s and decode at 23.3, measured on 10 Dec 2026, before most of the work below.
- **A display.** One that is attached costs 1.8% of decode while the firmware shows its frame, drawn on or not. An image built with `DISPLAY=0` stops the firmware's display channels and does not pay it.
- **Heat.** Decode has two speeds by the board's temperature, a step of 1.3% on the 0.6B (12 Dec 2026) and of 2.3% on the 1.7B under steady work (16 Dec 2026). It is most likely the memory's refresh rate; not shown.
- **The context.** A reply late in a long conversation is slower: the longest recorded conversation, to a context of 1,700, decodes at 20.40 tok/s on the 0.6B (13 Dec 2026).

How it got there, from 14.9 and 10.9 tok/s on 10 Dec 2026:

On the Pi 5, 4 cores at 2,400 MHz (10 Dec 2026; the log entries below have each step): 122 to 129 tok/s for a prompt, 22.8 to 23.3 decode, 18.4 over a 1000-token reply. With a fan on the board's connector the image asks for 3,000 MHz (11 Dec 2026; D15): the first parity prompt goes from 128 tok/s prompt and 23.3 decode to 150 and 25.9. With `g_xq` and the arena's start at fixed addresses (12 Dec 2026): 150 and 26.3. With the last layer's unread work left out of a prompt (12 Dec 2026): 153 and 26.2. With the next tokens guessed from the conversation (13 Dec 2026): 153 and 27.9, and 19.9 to 34.4 over whole conversations that were 18.1 to 24.6. At 2,900 MHz, what the card asks for from 13 Dec 2026 because the board does not hold 3,000: 149.65 and 27.95. With the exponential rewritten for the A76 (13 Dec 2026; D16): 150.13 and 28.06, and the longest recorded conversation 20.34 from 19.77. With the rotation made once a position, softmax's largest in two running maxima, the four-vector exponential's upper clamp gone and the sampler's two loops in NEON (13 Dec 2026): 150.45 and 28.10, the longest conversation 20.40, and a sampled reply 22.76 from 22.64. The kernels pinned as well gave 150.42 and 28.13 in one run; the pin lowers the prompt's rate (150.41 against 150.59 over four runs each) and is not in. The tokeniser, which runs before a prompt's clock starts, takes at most 0.42 ms a request where it took 7.2 (13 Dec 2026); the rates are as they were. With the sampler's two sums passing sixteen probabilities at a time (13 Dec 2026): a sampled reply 22.81 from 22.76, the rest as it was. With a batch too large for the L1 cache taken in tiles (14 Dec 2026): 150.90 and 28.09, and a prompt of 345 tokens in 2,515 ms where it took 2,521. With a batch asking for its next chunk of weights while it uses this one, and the tiles out again (14 Dec 2026): 164.40 and 28.09, and the prompt of 345 tokens in 2,360 ms. With the output layer's first pass on three cores (15 Dec 2026): 164.69 and 28.17. With the pair loop's second vector first (15 Dec 2026): 164.89 and 28.18. For orientation only, the image under KVM on the development machine decodes at roughly 90 to 115 tok/s on 4 cores and 23 tok/s on 1.

### Possible later improvements that keep the output

From reading other implementations on 12 Dec 2026, at Tim Ellis's word ("research other transformers implementations for easy performance win optimisations that do not come at a loss of quality"): the llama.cpp family, decoding methods that give the same tokens, other Arm runtimes, and what is published on the Pi 5's memory. The gains are the sources', not measured here, unless said. None is built except where a log entry says so.

| Idea | From | What it could give | What it needs |
| --- | --- | --- | --- |
| The last layer's attention and feed-forward left out for prompt tokens, whose results nothing reads; only their keys and values are kept | Ours, from the survey of chat loops | About 2% of a prompt by the profile's shares | Built on 12 Dec 2026 (the log's entry): 2.3% of a prompt for 52 bytes. Tim Ellis: "a potentially quick win to start with" |
| The next tokens guessed by copying from the conversation and checked in the same pass: a guess that is right is a token for a batch row's price | Prompt lookup decoding; llama.cpp's `lookup`; CopySpec | Counted beforehand on the model's own replies at 7 ms a guessed token, which was not measured: the five parity prompts 0.99 to 1.05 times, an essay of 1,500 tokens, which repeats itself, 1.28 | Built on 13 Dec 2026 (the log's entry): two guesses a pass, 192 bytes. Decode on the first parity prompt 26.24 to 27.95 tok/s; a conversation that revises what was said, up to 24.62 to 34.41 |
| The tokeniser's merge loop made near-linear: the text cut where no merge can cross (a table of byte pairs made at start from the merge table), or each pair's rank kept beside the tokens | Ours and the survey of 13 Dec 2026; tiktoken keeps ranks; all others split the text first | At most 7 ms a request: the longest request the image takes (2,027 bytes) is tokenised in 7.2 ms before a prefill of 4.3 s, a one-line question in 25 us. Ranks kept: 0.56 ms, measured (the log's entry). The cut: 0.045 ms, measured in a scratch image on 14 Dec 2026 | Built on 13 Dec 2026 with the ranks kept (the log's entry): 172 bytes and 32,800 of BSS. The longest request 0.42 ms for 7.2, a console line's most 0.12 for 1.56; the tokens are the same, and no rate is lower. The cut was built and timed outside the tree on 14 Dec 2026 and rejected the same day: the last row of the rejected table, and the log's entry |
| A prompt's batch taken sixteen vectors at a time for the layers 2,048 and 3,072 wide, whose 48 vectors do not fit L1 beside a chunk of weights | Ours, from the counters of 13 Dec 2026; the cache blocking of BLIS and OpenBLAS | On the bench with weights in the cache, 16 vectors against 48: 5% fewer cycles at 2,048 wide, 3.5% at 3,072, 1.4% at 1,024. Those layers are about a third of the weights, so about 1.5% of a prompt's matmuls at best; from memory 16 at a time is slower (18.56 against 17.90), so the rows would have to be tiled as well | Built 14 Dec 2026, with tiles of 48 KiB of vectors (14 to 20 of them) through 256 KiB of rows, and only for a batch of more than 64 KiB: 0.2 to 0.6% off a prompt of more than 20 tokens, 256 bytes. A batch that fits goes as before. The log's entry. Taken out the same day with the row below: with that in, the tiles gained nothing |
| The next chunk of weights asked for while a batch uses this one: each pair of vectors, at each row, prefetches its share of the next chunk into L2, so the first vectors to use it do not wait for memory | Ours, from the sweeps of 14 Dec 2026 | Not known beforehand: asking for a whole chunk at once gave 0.2% | Built 14 Dec 2026 (the log's entry): a loop of its own for a batch of four vectors or more, and chunks of 16 KiB from 20 vectors. The first parity prompt 150.74 to 164.40 tok/s, decode 28.08 and 28.09; 44 bytes fewer than the tiles it replaces. A token's path is the instructions it was |
| The exponential rewritten for this core, bit for bit the same on all 2^32 inputs: constants loaded as whole registers where `ld1r` takes a vector operation each, the rounding to k by adding and taking off 1.5 x 2^23 where `frintn` and `fcvtns` are two operations each on one pipe, `fmaxnm` and `fminnm` for the clamps, the polynomial's steps without their register copies; four vectors a call, and two | Ours, from the A76's optimisation guide and the bench of 13 Dec 2026; Arm's routines load constants this way, XNNPACK and MLAS round this way, XNNPACK takes four vectors a turn | Measured before it was built: SiLU and softmax 40 to 63% fewer cycles on the bench by form | Built on 13 Dec 2026 (D16, the log's entry): 896 bytes. The five prompts 0.4 to 1.2% faster, their decode 0.4 to 0.7%; the longest conversation 19.77 to 20.34 tok/s |
| The rotation's cosines and sines once a position, where `rope_cs` worked them out again in each of the 28 layers | candle (once at load); ggml recomputes as we did | By the bench's 2,100 to 2,600 cycles a call: 0.3 to 0.4% of a prompt token, under 0.1% of a decoded one | Built on 13 Dec 2026 (the log's entry): a table by position made at `model_init`, 48 bytes and 1 MiB of the arena. Decode on the first parity prompt 28.06 to 28.10, the longest conversation 20.32 to 20.40; a prompt within what one run differs from the next |
| The sampler's two scalar loops over the vocabulary in NEON: the logits times 1/temp four at a time, and the largest probability found as `softmax` finds its largest | Ours | Measured on the bench with the exponential above: `sample_top_p` 1.96M cycles a token for 3.63M, 0.68 ms for 1.25. Only replies with `temp` above 0 | Built on 13 Dec 2026 (the log's entry): 80 bytes. `sample_top_p` 1.89M cycles for 2.57M; a sampled reply's decode 22.69 to 22.78 tok/s, its 256 tokens the oracle's. Its two sums as well on 13 Dec 2026 (the log's entry): past every sixteen probabilities none of which is kept, 100 bytes linked last; 0.88M cycles for 1.28M with few tokens kept, a sampled reply 22.76 to 22.81 |
| A second running maximum in `softmax`'s scan for its largest, which is one chain of `fmax` two cycles a vector | ONNX Runtime's MLAS (four) | By count about 250 cycles of a softmax of 1,024, which is 3,840 since the exponential was rewritten: about 0.1% of a decoded token at a context of 1,700 | Built on 13 Dec 2026 (the log's entry): 32 bytes. A softmax of 1,024 3,615 cycles for 3,836, one of 32 six cycles slower; the longest conversation 20.40 to 20.43. The largest is the same value however it is found; the scan's fallback for a NaN stays |
| The exponential without its clamps where it is called: SiLU and softmax only ever give it values of zero or less | MLAS leaves the upper clamp out for the same reason | By count 2 of 19 vector operations and 4 cycles of a chain of 44 | Built on 13 Dec 2026 for the upper clamp of `expf16` (the log's entry): 4 bytes fewer. The lower clamp has to stay, since a cleared lane's polynomial must still be finite to give +0; and a softmax with a NaN among its values can have x - max above zero, so it goes by eights through `expf8`, which keeps both. A softmax of 1,024 3,449 cycles for 3,615; in whole images within what one run differs from the next |

*Looked at and left.* The pair kernel's weight scales converted to floats once a chunk for all the batch's pairs, which is exact: built as a scratch on 13 Dec 2026 and timed in whole images; it gains 0.6 to 2.5% on prompts of 34 and 39 tokens, nothing on one of 18, and loses 1.3 to 4.3% of decode, because a decoded token and its two guesses are one pair; kept to two pairs or more it is 112 bytes for -0.9 to +1.5% of a prompt, the log's entry. Five other orders of the pair kernel's instructions, its loop aligned, its constants loaded singly: all slower or the same, the same entry. The four settings of the core not tried on 10 Dec (`CA_UCLEAN_EVICT_EN`, `CA_EVICT_DIS`, `TLD_PRED_DIS`, `PFT_LS` 2): tried on 13 Dec 2026, none faster and two slower, the log's entry. Decode by a better kernel or a memory setting: Arm measures 13.78 GB/s for one thread on a Pi 5 and the image reads at 13.6; llama.cpp's best decode there is 22.6 tok/s on a model of 0.5B, where the image does 26 on 0.6B. Only fewer bytes a token would help. Guess-and-check with trees of guesses, with layers left out for the guess, or with a second model: a guessed token costs too much on this board. The build with the screen stopping the scaler's channel for the HDMI port with nothing on it (640 x 480, enabled by the firmware beside the monitor's): looked at again on 16 Dec 2026 and not built. It was timed on 12 Dec 2026 with a display attached, the channel's control word written from a scratch image's prompt and read back not enabled (`tests/logs/2026-12-12-pi5-display-cost.log`): decode of the same 160 tokens in 6,416.59, 6,417.34, 6,415.25 and 6,417.94 ms with it off, and 6,416.53, 6,417.05 and 6,415.54 before and 6,417.52, 6,417.62 and 6,416.51 after with it on; the monitor's channel off gave 6,303.25. A frame of that size read sixty times a second would be 37 MB/s and about 17 ms of those; it is not there, so the channel reads no frame, or none that costs (which, not looked at). The code would be bytes that buy nothing, and it would have to tell the monitor's channel from the empty port's, which is the other way round with the monitor on HDMI1, a port never tried here. The decode line's `cores=4` in the 1.7B image, where three cores take a token's rows: looked at on 16 Dec 2026 and left. It prints the pool's size, which is what the banner gives and what a prompt uses; the 0.6B's line has said 4 since its output layer's first pass went to three cores. Any other number would be wrong for part of the turn, and the bytes would buy nothing. The SDRAM bank layout: measured on 10 Dec 2026. The firmware's notes say it sets the SDRAM's refresh by the memory's temperature (since 2024-02-08), which fits the two speeds of decode found on 12 Dec 2026; that those are this is still inferred.

### Possible later improvements that wait for a decision

| Idea | What it could give | What it costs | What it needs |
| --- | --- | --- | --- |
| MiniCPM5's 6-bit batch kernel with the four quarters of a 256 written out, not looped (`rows6x4` in `engine/cpm5mm.s`); the branch `k6-written-out` (`282b591`) has it | 8.4 cycles for 128 weights where the loop has 8.6. On the 16 GB board with the 1B, before 21 Dec 2026's two later changes: prompt 195.02 for 194.16, decode 28.91 for 28.94 | 752 bytes: both models' images 30,252 for 29,500 | Tim Ellis's word; on 21 Dec 2026, "save the 6 bit kernel idea somewhere we can come back to it". Then its timing on the tree as it is, both models on both boards: in only if the prompt gains and decode is not lower. Every bit is the tree's, and both models' suites pass on the branch (the log's entry) |

The coarser first pass of the output layer was counted on 14 Dec 2026 and moved to the rejected list below.

### Build-time options, not built

Asked for by Tim Ellis on 14 Dec 2026: "add a new section for build time options: 1) possibility to completely disable or enable display. note that we must test each for performance however after that. 2) possibility to tune context size". The second was dropped the same day, told that `ctx=` on the card's command line already sets it when the image starts ("ok we can drop the context size thing if its in the command line"). The first is not started. Three more were added the same day, of where the model is read from: "1) supports SD booting only 2) supports USB booting only 3) supports PCIE booting only. this will mean we can support each of these options as users want optimally". For USB and PCIe the image reads the drive with a driver of its own, not through the firmware's load: "write our own driver or it will be terrible" (Tim Ellis, the same day). A USB or PCIe build has no SD reader in it: "if possible, unless needed for reconfiguration, sd should not be enabled in usb or pcie booting builds for performance" (the same day). Each is a choice made when the image is built, so the image that ships still selects nothing while it runs (rule 3); Tim Ellis is the user rule 3 asks an option to have.

| Option | As it is today | What is known | What it needs |
| --- | --- | --- | --- |
| The display built in or left out | Built on the branch `display` (14 Dec 2026): `make BOARD=rpi5 DISPLAY=0` is 23,220 bytes for 25,076 with the screen and its sizes. With no display attached all three images decode the first parity prompt at 28.09. A display that is attached costs 1.8% of decode while the firmware shows its frame, drawn on or not; the build without the screen stops the firmware's display channels when it starts (`fb_off`, 64 bytes) and decodes at 28.09 with a display attached, where it gave 27.59 (the log's entries). Before it, the Pi image always had `fbcon.s` (1,500 bytes) and looked for a display when it started | A display that is there costs 1.5% of decode with nothing drawn and the drawing 0.2 to 0.3% more (11 Dec 2026, the log's entry). With the driver left out the code after it lies elsewhere, and rates move by tenths of a percent with where the kernels lie | Both builds timed on the board with the same test, prompt and decode, before either is called done ("we must test each for performance however after that"); each build through the suites |
| The model read from the SD card only | What the image is today: `sd.s` (840 bytes with the stop of 14 Dec 2026) and `fat.s` (492), linked for the Pi | 643 MB in 6.74 s, 94 MiB/s (10 Dec 2026, the log's entry) | Nothing to build. It becomes one of three once another exists |
| The model read from a USB drive only | Built on the branch `storage` (14 Dec 2026): `make BOARD=rpi5 DISK=usb`, 26,484 bytes. One stick tried: the model in 3.4 s (179 MiB/s; the card 94), the eleven checks ok, prompt 164.41 and decode 28.08 (the log's entry). In a USB 2 socket the same stick reads at 38 MiB/s (16.1 s) and the eleven checks are ok, 164.33 and 28.08. With the start-up files on the stick and no card in the board, the board starts from the stick: the eleven checks ok through the loader, and the image itself as `kernel_2712.img` comes to its prompt and answers as from the card (the log's entries). Before it the image could not read a USB drive | It needs a driver for RP1's xHCI controller and USB mass storage, polled, in place of `sd.s`; `fat.s` stays. Its size and speed are not known. The firmware loading the model, as it did before 10 Dec 2026 (the tag `firmware-load`, 31 s from a card), is ruled out | The driver; the time from power to the prompt; the suites, and prompt and decode timed on that build |
| The model read from a drive on the PCIe connector only (read here as NVMe) | Built (15 Dec 2026): `make BOARD=rpi5 DISK=nvme`, 26,512 bytes. One drive tried, behind an adapter's switch: the model in 1.7 s (354 MiB/s; the stick 179, the card 94), the eleven checks ok through the loader, prompt 164.98 and decode 28.21 (the log's entry). Before it the driver had never met a drive | The firmware's load is ruled out here too. With the card and the stick out the board starts from the SSD and answers (15 Dec 2026, the log's entry). The 1.7B NVMe image, 29,392 bytes: the eleven checks ok through the loader, 55.12 and 15.68, and the board starts with it from the SSD alone (16 Dec 2026) | Nothing more to build |
| The 1.7B's image for the Pi 5 with 8 GB | Built (18 Dec 2026; D20): `make BOARD=rpi5 MODEL=1.7b RAM=8`, 27,960 bytes, three of them not the 16 GB image's. The model from 1 GiB, a copy every 1.5 GiB, a decoded token on two cores | On the 8 GB board, through the loader: the eleven checks ok, prompt 55.54 and decode 14.93, where the 16 GB image makes no copies there and gives 54.22 and 9.14 (the log's entry) | Started from a card on that board (20 Dec 2026, the log's entry). With `DISK=usb` (29,784 bytes) started from a stick on that board, its replies read through the port for programs (20 Dec 2026, the log's entry). With `DISK=nvme` it builds (29,392 bytes) and has not run |
| A USB keyboard, with one layout | Built on the branch `usb-kbd` (24 Dec 2026; D35), the computer's half: `make BOARD=rpi5 KBD=us` (or `uk`, `se`, `es`) is 27,928 bytes for the card image's 25,144 (`uk` 28,012, `se` and `es` 28,268, with dead keys that join). Without `KBD` every image is main's, byte for byte | On the computer: each layout's every key, and the driver on QEMU's xHCI controllers, which are not RP1's (the log's entries). On the 8 GB board: the probe, with one keyboard in one socket, found, read and pulled out; five lines typed to the `se` image, each answered as over serial; the build without it, with it and no keyboard, and with a keyboard in, timed level (25 Dec 2026) | The keyboard in at the start, in the other sockets, and put in twice; the rows with Shift and AltGr on a board; a key that went on repeating after the keyboard was pulled out; the 16 GB board, a display, the other prompts (`docs/PLAN.md`, K3 to K5) |

### Rejected: improvements that change the arithmetic or the output

Rejected by Tim Ellis on 14 Dec 2026: "all the 'waiting on your decision' list change the math i believe, keep them documented but as rejected for that reason". None is to be built or brought up again as open; the table stays as the record of what each was and what it would have changed. Rule 8 stands as it is: the tokens are the oracle's. Six were rejected; of the two that change no arithmetic and were put back, the coarser first pass is in the section above and the split into words is the last row here, rejected again "for now": it gains no speed, and whether replies to indented text are better with it is not measured. D4 stands. The last row was put here on the same day ("we remove the interleaved-rows branch and move this into rejected list"): it changes no arithmetic by itself, and gains only with the row above it. The tokeniser's cut form is the row after the split into words, put here on the same day ("'The tokeniser's cut form' move this to the rejected list"): it changes neither the arithmetic nor the tokens, and nothing of it is in the tree. The two halves of the placement row came here on 14 Dec 2026, timed and with nothing to give: "move the two kernel placement things to the rejected list if it is not applied and there is no benefit". They change no output. A fixed opening's state read from the drive, the one idea of a survey of how others use a drive beside RAM while a model runs (14 Dec 2026, `llm.asm-refs/ssd-hybrid/NOTES.md`, outside the tree; nothing in it makes a token faster for a model that is all in RAM), was on the list that waits for a decision for an hour ("'Prompt state kept on the drive' sounds interesting though? add to list for further consideration") and then: "reject the fixed system prompt idea for now". The coarser first pass of the output layer, which changes no output, came here the same day once it was counted and shown to lose: asked "Move the coarser first pass to the rejected list?", "yes".

Recorded from 10 Dec 2026 at Tim Ellis's word; none was started. Decode on this board is held by memory (the log's "where the time goes now"), so most of these read fewer bytes for a token.

| Idea | What it could give | Effect on the output |
| --- | --- | --- |
| Keys and values kept as 16-bit floats | Half of attention's reads: 3.4 ms of 43 at a context near 115, and about a third of a token's bytes at a context of 1,000, which is why a long reply runs at 18 tok/s and not 23 | Small. Each stored value is rounded to 11 bits, finer than the int8 weights' own rounding, but a near-tie between two tokens can fall the other way, and in a long reply everything after it differs. The parity prompts would no longer be bound to match the oracle. To be measured first: how many of the five prompts and of the 1000-token reply's tokens stay the same |
| Row-scaled weights (the Radxa fork's D11): the layers' weights rounded a second time to one scale a row, with a kernel of their own | Not measured on this board. A row without its blocks' scales is 6% fewer bytes, and its kernel has no float work in a block | The largest of the three. Every matmul of every layer changes; blocks of small weights lose the most |
| The kernel's sums as llama.cpp's `vec_dot_q8_0_q8_0`: a block's products added as integers, one conversion and one multiply-add a block where there are eight lanes of each | A loop of that mix of operations alone, on the bench: 22.17 cycles for 128 weights and two vectors against 30.50 for the kernel's own mix, so about 27% off a prompt's matmuls. Decode nothing: it waits for memory. The arithmetic itself is not written (13 Dec 2026, the log's entry) | The integer sums are exact; what changes is where the floats round, so every matmul differs in its last bits and a near-tie can fall the other way. The tokens would no longer be bound to the oracle's, which is rule 8's test, unless the oracle is rebuilt the same way |
| The exponential as other libraries have it: degree 5 in two halves (Arm's routines, llama.cpp, XNNPACK), no clamp, or a reciprocal estimate for SiLU's divide | Little once ours is rewritten: a loop of Arm's shape with wrong constants, timing only, is 9 to 14% under the exact two-vector one on the bench (13 Dec 2026, the log's entry), which is 0.1 to 0.3% of a token | Every SiLU and every attention weight differs in its last bits. Not worth a rule |
| A prompt kernel on rows laid four side by side (llama.cpp's `ggml_gemm_q8_0_4x4_q8_0`) | Less than nothing with the oracle's arithmetic: timed on the bench on 13 Dec 2026, 17.2 and 17.8 cycles for 128 weights and a vector against the kernel's 16.8, in the cache, which is its best case (the log's entry). llama.cpp's gain from the layout comes with the block's sums of the row above | None by itself. It would need a second layout of the weights or a pass over them at boot, which is rule 3's question. The probes were in the branch `interleaved-rows` (commit f54f001), deleted on 14 Dec 2026 |
| The split into words before merging, which the model's `tokenizer.json` has and D4 left out | Nothing in speed that counts (pieces are short, so merging is near-linear) | The prompt's tokens change wherever spaces run together or meet punctuation: in 2 KB of indented Python at 49 places (`'    ', 'out'` becomes `'   ', ' out'`, as the model was trained), in 2 KB of this document's prose at 2, in the tests' prompts and conversations nowhere (13 Dec 2026, the log's entry). The replies to such prompts would differ from the oracle's without it. jpr5's is 7.7 KB with its Unicode tables |
| The tokeniser's cut form: the text cut wherever two neighbouring bytes end no merge's left token and start its right, from a table of 65,536 byte pairs made at start from the merge table | The longest request the image takes (2,027 bytes) tokenised in 0.045 ms where the built form with ranks kept takes 0.42; 1,023 bytes in 0.02 for 0.12; 128 bytes in 2.5 us for 4.1. Against a prefill of 4.3 s for that request, nothing a user sees. It costs 6.6 ms once at start, 228 bytes of image, 64 KiB of BSS and a call from `model_init` | None: the same tokens as the built form on 400,000 texts on the host and on the bench's texts on the board (14 Dec 2026, the log's entry). Timed in a scratch image only |
| The engine's code at a fixed place: the code after `engine/math.s` pinned in its 64-byte line, or the whole engine linked straight after `boot.s` so that it lies at the same place in every image (ours, found on 13 Dec 2026 while timing the exponential) | Not applied. Pinned with a `.balign 64` and three `nop`s at the head of `matmul.s`'s code, in twice and out (13 Dec 2026, the log's three entries): decode 0.07 to 0.1% better and the prompt 0.12% worse; 92 bytes before the kernels cost a prompt 0.17 to 0.45% whatever padding followed them, which is why code is added in `.late`. Linked at one place with every routine where it was in its line (14 Dec 2026, the log's entry): the first parity prompt 0.14% slower in each of three rounds, the longest 0.15%, one 0.09% faster, decode level, for 12 bytes | None |
| Each hot routine (`rows`, `rows2`, `dot2_f32`, `saxpy2_f32`) at its own place in a 64-byte line | Nothing. On the kernel bench (14 Dec 2026, the log's entry) no place is better than the one each has; some are 0.7 to 4% worse | None |
| After the merge of `display` and `storage`, the engine's code alone put back where it was before: `fb_init`, `down` and two instructions of `/bigger`, 256 bytes, linked behind the engine in a section of their own (ours, 14 Dec 2026) | Nothing. The merge put 256 bytes of screen code before the engine and the first parity prompt read 164.12, 164.02 and 164.30 tok/s where the image before it read 164.19, 164.64 and 164.64, decode level. With every routine of the engine at its old address again, the eleven checks in three rounds: 164.18, 164.33 and 164.11 against 164.40, 164.34 and 164.48, decode level (logs `-place-e1-before.log` to `-place-e3-stop.log`). Rejected by Tim Ellis on 14 Dec 2026 ("sounds like first placement fix should be in the rejected list"); not in the tree. The engine's constants and its late code, which the merge also moved, were a separate trial and not rejected with it: putting those back as well did not restore the prompt either, and what did is in the tree (the log's entry "what the merge cost a prompt") | None |
| A fixed opening's keys and values made beforehand on a host and read from the drive at start, in place of computing them (llama.cpp's prompt cache files, CachedAttention, LMCache) | Only for an opening that is the same at every start, and the image has none: no system prompt, and `prompt=` is whatever the card says. By arithmetic, not measured: a token's keys and values are 229,376 bytes, so an opening of 345 tokens is 79 MB, 0.8 s from the card at 94 MiB/s and 0.4 s from the stick at 179, where computing it takes 2.36 s. Once a start; nothing for decode or for any later prompt | None if the file holds what the image would compute, bit for bit, which a test can check. It needs a host tool that writes the file, a third kind of file on the drive (rule 1 names what the card holds), and a decision that there is a fixed opening at all |
| A coarser first pass of the output layer: codes of fewer than 4 bits in the coarse copy (D12) | Less than nothing. Counted on 14 Dec 2026 at Tim Ellis's word (the log's entry), on the 470 decode steps of the five parity prompts: the tree's 4-bit codes leave a median of 60 rows for the exact pass, 3-bit codes 57,499 and 2-bit codes all 151,936, and no mix of them under 85,000. The limit on a row's error nearly doubles with each bit taken off, and at 3 bits it no longer tells the largest logit from the rest. Not built: every coarser coding reads more memory a token than it saves | None. Every row that could hold the largest logit is still computed by the kernel, so a greedy pick is the same token |

### Discarded

Decided by Tim Ellis, 10 Dec 2026. The measurements are in the log entry on the EL3 stage.

| Option | What it gave | Why not |
| --- | --- | --- |
| Ship our EL3 stage (`tests/el3.s`) to set the L2 stride prefetch distance to 34 lines | Decode +0.4%, prompt 0 to -0.2% | "this optimisation is almost pointless": a third file of ours on the card and EL3 to keep right, for 0.4%. The stage stays a bench tool |
| The core's max-power throttle off (`MXP_EN`), which the firmware turns on | Nothing: two prompts, decode and the 196-token prompt the same to the second decimal with it off | "leave it on": it costs nothing here and is the board maker's limit on peak power. It only ever slows the vector and load-store units; it does not power anything down |

## Size

Bytes of code and constants per file in the `BOARD=rpi5` images, on 16 Dec 2026 (`make BOARD=rpi5 size`, and with `MODEL=1.7b`). The rule is that the image is as small as it can be while giving the best performance without losing quality, with no fixed limit, and that a change which adds bytes says what they buy. For scale, upstream's x86 image is 27,164 bytes.

| File | Qwen3-0.6B | Qwen3-1.7B | LFM3-1.7B |
| --- | --- | --- | --- |
| `boot.s` | 900 | 900 | 900 |
| `fdt.s` | 1,053 | 1,053 | 1,053 |
| `drivers.s` | 992 | 992 | 992 |
| `runtime.s` | 1,112 | 1,112 | 1,112 |
| `smp.s` | 1,120 | 1,160 | 1,408 |
| `kernel.s` | 3,613 | 3,633 | 3,690 |
| `serial.s` | 876 | 876 | 876 |
| `sd.s` | 840 | 840 | 840 |
| `fat.s` | 492 | 492 | 492 |
| `fbcon.s` and the font | 1,716 | 1,716 | 1,716 |
| `fan.s` | 312 | 312 | 312 |
| `engine/math.s` | 3,300 | 3,300 | 2,256 |
| `engine/matmul.s` | 2,872 | 2,924 | |
| `engine/matmul4.s` | | 2,716 | |
| `engine/lfm3mm.s` | | | 3,312 |
| `engine/lfm3x.s` | | | 4,704 |
| `engine/lfm3out.s` | | | 1,092 |
| `engine/head2.s` | 2,952 | 2,952 | 2,968 |
| `engine/tokenizer.s` | 608 | 608 | 1,528 |
| `engine/transformer.s` | 2,276 | 2,296 |  |
| `engine/lfm3.s` | | | 2,804 |
| **Image** | **25,144** | **27,960** | **32,104** |

The LFM3-1.7B column is of 21 Dec 2026 (`MODEL=lfm3`; D22, D23 for its kernel, D26 for llama.cpp's arithmetic); before D26 its image was 29,624, and with D26 32,200 until attention's `madn` took 236 from `engine/lfm3x.s` (21 Dec 2026), then 31,960 until `engine/lfm3.s` gave a turn that begins again the convolutions' inputs it had (144 more, 2,804 from 2,660; 21 Dec 2026). The files add up to 110 bytes less than the 0.6B's image, 78 less than the 1.7B's and 53 less than LFM3's: the rest is where sections are aligned. The zeroed data is 2,190,216 bytes more for the 0.6B and 5,434,504 for the 1.7B, none of it in the file.

| Image | Qwen3-0.6B | Qwen3-1.7B | LFM3-1.7B |
| --- | --- | --- | --- |
| `BOARD=rpi5`, the card | 25,144 | 27,960 | 32,104 |
| `DISPLAY=0` | 23,296 | 26,112 | 30,240 |
| `DISK=usb` | 26,904 | 29,784 | 33,928 |
| `DISK=nvme` | 26,512 | 29,392 | 33,536 |
| `DISK=usb DISPLAY=0` | 25,056 | 27,936 | 32,064 |
| `DISK=nvme DISPLAY=0` | 24,664 | 27,544 | 31,672 |
| `RAM=8`, the card | | 27,960 | 32,104 |
| `BOARD=virt` | 21,172 | 24,052 | 28,196 |

What the larger additions are for, each a numbered decision in `docs/DESIGN.md` with what it measured: the card reader and FAT (D14, 1,332 bytes) for a start that is 24 seconds shorter than the firmware's load; the two-stage output layer (D12, 2,952) for decode; the pair loop in `matmul.s` (D13) for prompts; the exponential in two forms (D16) for both; the fan and the clock (D15, 312) for 2.9 GHz; the USB driver (1,760 more than the card's) and the NVMe driver (1,368 more) for a faster read of the model; `matmul4.s` (D17, 2,716) for the 1.7B.

The image for Qwen3-1.7B (D17) is 2,816 bytes more than the 0.6B's for a card, with or without the screen, and 2,880 more in the other forms: `engine/matmul4.s` 2,716, the block sums in `matmul.s` 52, `smp.s` 40, `kernel.s` 20, `transformer.s` 20. That is 2,848; where the sections are aligned takes 32 back in the card's forms and adds 32 in the others. They buy the 4-bit rows; the 0.6B image has none of them.

The image for LFM3-1.7B (D22) was, before D26, 1,664 bytes more than the Qwen3-1.7B's for a card: `engine/lfm3.s` is 988 more than the `engine/transformer.s` it stands in for (two kinds of layer, the gates, the window, a second rotation, 40 for the feed-forward's job, and 224 for a batch's steps on every core), the tokenizer 916 more (the split into pieces, which that model's tokens need), `kernel.s` 53 (the conversation's first token, and its texts), `engine/matmul.s` 12 (the vector written a second time for a batch), `smp.s` 272 (a decoded token's matmuls on two cores, 12; a batch's activation in the feed-forward's matmul job, 244, for 3.6% of a prompt; a batch's steps as a job, 16), and `engine/lfm3mm.s` 696 less than the `engine/matmul4.s` it stands in for (D23: a sum of integers for each 32 weights, and nothing to unpack; and since the file is in the kernel's order, 18 Dec 2026, nothing to turn). That is 1,545; where the sections are aligned adds 119. They buy another model; neither Qwen image has a byte of them.

With llama.cpp's arithmetic (D26) that image is 2,576 bytes more again, 32,200: `engine/lfm3x.s` 4,940 (llama.cpp's two exponentials; its norm, activation and rotation; attention in its three forms, with the cache as 16-bit floats) and `engine/lfm3out.s` 1,092 (the embedding's rows, the output layer's 8-bit vector and its rows) are new; `engine/lfm3mm.s` is 1,292 more (436 for llama.cpp's 8-bit form of the vector, a scale for each 32 values, and a row's sum as one chain in its order; 856 for what the 8 GB board timed fastest with those sums, 20 Dec 2026: four vectors written together so that a lane of a dot product is a vector, two rows a pass, and two to four vectors on the rows as they lie, for a prompt read at 111.65 tok/s where the chain alone read it at 87.42), `engine/head2.s` 16 more and `kernel.s` 4 more; `engine/matmul.s` is out of that image (2,936 less), `engine/math.s` 1,044 less (its norm, activation and rotation are not assembled), `engine/lfm3.s` 624 less and `smp.s` 24 less. That is 2,716, of which where the sections are aligned takes 140 back. They buy llama.cpp's own numbers, every logit; the Qwen images have none of them and are the same bytes as before.

The images for MiniCPM5 (D27, 21 Dec 2026) are 29,500 bytes for the 1B and for the 2B, as a card's and with `RAM=8` alike: 2,604 less than LFM3's. Per file, where LFM3's column differs: `smp.s` 1,300, `kernel.s` 3,674, `engine/cpm5mm.s` 5,792 where `engine/lfm3mm.s` is 3,312, `engine/lfm3x.s` 4,592, `engine/tokenizer.s` 1,564 (the 2B's 1,572), `engine/cpm5.s` 1,984 where `engine/lfm3.s` is 2,804, and no `engine/head2.s` (2,968) or `engine/lfm3out.s` (1,092). The kernel's 2,480 more buy the second kind of row, the vendor's 6-bit ones, in each of its three forms, the minima a Q4_K row has, and the embedding's rows and the rotation, which LFM3 has in other files. The 2B's tokenizer is 8 more, its cut before a number, which the sections' alignment takes up. (They were 29,868 and 29,884 until the last entry of 21 Dec 2026.)

The images for Qwen3.5 (D28, 21 Dec 2026) are 35,880 bytes for the 0.8B, the 2B and the 4B, as a card's and with `RAM=8` alike: 6,380 more than MiniCPM5's. Per file, where MiniCPM5's differs: `smp.s` 1,328, `kernel.s` 3,612, `engine/cpm5mm.s` 7,472 where MiniCPM5's is 5,792, `engine/lfm3x.s` 6,292 where it is 4,592, `engine/tokenizer.s` 1,400, `engine/q35.s` 3,568 where `engine/cpm5.s` is 1,984, and `engine/q35x.s` 1,580. They buy a second kind of layer with its states (the 1,584 and the 1,580), the 5-bit rows in each of the kernel's three forms (1,680), and attention over heads of 256 with a gate (1,700: the sums of a head written out for that length, which is to be looked at again when a board times it). The other forms: 34,032 with `DISPLAY=0`, 37,640 for `DISK=usb` and 37,248 for `DISK=nvme` (35,792 and 35,400 without the screen), 31,908 for `BOARD=virt`. Since the two states (22 Dec 2026) each is 224 more, `engine/q35.s` 3,792: 36,104 as a card's, 37,864 for `DISK=usb`, 37,472 for `DISK=nvme`. Since a pass's buffers are laid about the line of RAM's addresses (23 Dec 2026) each is 144 more, `engine/q35.s` 3,936: 36,248 as a card's, 38,008 for `DISK=usb`, 37,616 for `DISK=nvme`, 34,400 with `DISPLAY=0`. Since a core's frame begins on a line of 64 bytes (24 Dec 2026) the 0.8B's and the 2B's are 16 more, `engine/q35.s` 3,956 (20 bytes, 4 of which the sections' alignment had to spare): 36,264 as a card's, 38,024 for `DISK=usb`, 37,632 for `DISK=nvme`, 34,416 with `DISPLAY=0`, 32,292 for `BOARD=virt`. The 4B's is as it was.

The images for Qwen3.5 with the head (D29, 22 Dec 2026; the branch `q35-mtp`) are 36,984 bytes for the 2B and for the 4B, as a card's and with `RAM=8` alike: 1,104 more than the plain ones'. Per file, where those differ: `engine/q35.s` 4,444 where it is 3,568 (the head's rows, its guesses, every row on through the last layer, a pass's logits in one read), `engine/q35x.s` 1,808 where it is 1,580 (rows of floats, and the head's first matrix on a pass's rows where the plain images have 8-bit rows on one vector), `smp.s` 1,348 (a job more) and `kernel.s` 3,616 (the head's guesses for the conversation's). With `DISK=usb` 38,808, with `DISK=nvme` 38,352, with `DISPLAY=0` 35,136. Since the guesses were tuned (22 Dec 2026) there are three, the 0.8B's with them, of 38,136 bytes, 2,032 more than the plain ones': `engine/q35.s` 5,188, `engine/cpm5mm.s` 7,824 where the plain images' is 7,472, `smp.s` 1,368; 39,896 with `DISK=usb`, 39,504 with `DISK=nvme`. With the 144 of 23 Dec 2026, `engine/q35.s` 5,332: 38,280, 40,040 with `DISK=usb`, 39,648 with `DISK=nvme`, 36,368 with `DISPLAY=0`. With the frame on a line (24 Dec 2026) the 0.8B's and the 2B's have `engine/q35.s` 5,352 and are 16 more: 38,296, 40,056 with `DISK=usb`, 39,664 with `DISK=nvme`, 36,384 with `DISPLAY=0`; the 4B's is as it was. With a guess's listed rows read two ahead (24 Dec 2026; the branch `q35-list-chunk`) the 0.8B's and the 2B's have `engine/cpm5mm.s` 8,304, the 6-bit kernel for one vector written out a second time for a listed row, and `engine/q35.s` 5,520, and are 656 more: 38,952, 40,712 with `DISK=usb`, 40,320 with `DISK=nvme`, 37,040 with `DISPLAY=0`; the 4B's is as it was again, 38,280: timed on the 8 GB board the 656 bought it 0.2% of its replies' time with two replies slower, and it is left without them. What the bytes buy is in the log's entries of those days: each model writes faster with the head than without, and reads a prompt slower.

The image for Qwen3-4B (D30, 22 Dec 2026) is 29,164 bytes as a card's, 1,204 more than the 1.7B's and 336 fewer than MiniCPM5's, whose files it is: `engine/cpm5mm.s` 5,568, `engine/lfm3x.s` 4,676, `engine/cpm5.s` 2,060, `engine/tokenizer.s` 1,368, `kernel.s` 3,612. With `RAM=8` it is 29,244: `engine/cpm5.s` 2,128, with the rule for the line of RAM's addresses (the log's entry "Qwen3-4B on the 8 GB board", 23 Dec 2026). The log's entry of 22 Dec 2026 has the rest.

The image for Qwen3.5-0.8B on unsloth's 8-bit file (D32, 23 Dec 2026; the branch `qwen35-q8`) is 30,184 bytes as a card's and with `RAM=8` alike, 6,064 fewer than the 4-bit file's 36,248; 31,960 for a stick, 31,568 for the NVMe drive, 28,336 without the screen. Per file, where the 4-bit image differs: `engine/q35q8.s` 1,936 where `engine/cpm5mm.s` is 7,472, `engine/q35x.s` 1,196 where it is 1,580 (no `q8_rows`), `engine/q35.s` 3,860 where it is 3,936, `smp.s` 1,312 where it is 1,328, `kernel.s` 3,613 where it is 3,612 (a character of the file's version).

The image for that file with the head (`MODEL=q35-0.8b-mtp-q8`, D32 and D34, 24 Dec 2026; the branch `qwen35-q8-mtp`) is 31,496 bytes as a card's and with `RAM=8` alike, 1,312 more than without the head and 6,784 fewer than the 4-bit file's with it (38,280); 33,288 for a stick, 32,880 for the NVMe drive, 29,648 without the screen. Per file, where the image without the head differs: `engine/q35.s` 5,144 where it is 3,860 (the head's rows, its guesses, a decoded token's pass with every row's logits), `smp.s` 1,332 where it is 1,312 (`par_gl`), `kernel.s` 3,617 where it is 3,613 (`generate` with `head_n`). `engine/q35q8.s` is the same 1,936 and `engine/q35x.s` the same 1,196: nothing of the 4-bit head images' `f32_rows`, `q8v` and `q8_dots`. (Since the frame on a line of 64 bytes, 24 Dec 2026, which the two 8-bit images do not have, the 4-bit file's image is 36,264 and 38,296 with the head, and its `engine/q35.s` 3,956 and 5,352.)

With a USB keyboard (`KBD`, D35, 24 Dec 2026; the branch `usb-kbd`) the card image for Qwen3-0.6B is 27,928 bytes with the `us` layout, 2,784 more; 28,012 with `uk`; 28,268 with `se` or `es`. Per file: `kbd.s` 2,764 (the layout's two tables 108, the controller's code from `xhci.inc` 1,064, the keyboard's own 1,592), and `drivers.s` 1,012 where it is 992, for `rx3`. `uk`, `se` and `es` have a list for AltGr (5, 27 and 27 bytes) and 76 bytes of code for it and for characters outside ASCII. `se` and `es` have 235 more for their dead keys: the code 188, a table of letters and accents 42, the layout's list 5; their `kbd.s` is 3,104. The first 25,144 bytes of each are the image without it but for 17: the size of its memory in three places (48 KiB more, the controller's structures) and one call in `con_line`. No image built without `KBD` has a byte of it.

The design's estimates, made before the code, are in `docs/DESIGN.md`, section 11; they are not limits (rule 2).

## Verified

All comparisons are byte for byte against the oracle: jpr5/llm.asm@251f38d, exact build, on Qwen3-0.6B Q8_0 exported with upstream's exporter (`.asmbin` SHA-256 `14dc92c1...2796`).

| What | How | Result |
| --- | --- | --- |
| 19 engine routines | Kernel vectors, natively and under `qemu-aarch64 -cpu cortex-a76` | Match |
| Engine as a Linux program, five parity prompts | Verification kernel at 1 and 4 threads; shipped `sdot` kernel at 1, 2, 3, 4, 8 threads | Match |
| The same under an emulated Cortex-A76 | Both kernels, 4 threads | Match |
| Image in QEMU under KVM, five prompts from bootargs | 1 and 4 cores; one prompt at 7 cores | Match |
| Image in QEMU under KVM, console session | Two reference prompts with `/clear` and `/think` between, a follow-up turn, `/halt` | Match; conversation continues |
| Image with the verification kernel, under KVM | Five prompts and the session, 4 cores | Match |
| Image under an emulated Cortex-A76 (`-cpu cortex-a76`), entered at EL1 and at EL2 | Five prompts at 4 cores at each level; one prompt at 1 core at each level; the console session at EL2 | Match |
| Sampling (`temp=0.7 topp=0.9 seed=7`) | Image under KVM against the oracle, 40 tokens | Same tokens |
| Failure paths | No model; 1 GiB of RAM | Stops with a message |
| **Image on a Raspberry Pi 5**, five parity prompts from bootargs, 4 cores (`tests/hw.py`, 10 Dec 2026) | Verification kernel, then the shipped `sdot` kernel; prompt tokens, reply bytes and reply tokens | Match, all ten |
| LLM port, five parity prompts through `tools/llmserial.py` | `virt-llm` image under KVM, 4 cores | TOKEN bytes and DONE counts match the oracle |
| LLM port protocol | READY and PING; follow-up turn, reset flag, default `max_tokens`, seeded sampling; CANCEL in decode and in prefill; 5 kinds of bad frame, 6 bad types, 6 bad bodies, BUSY, CONTEXT_FULL, stop reason 3; the port taking the model from the console | Pass |
| The same protocol checks on an emulated Cortex-A76 | Shorter fuzz (40 + 40 rounds) and soak (20 requests) | Pass |
| LLM port resynchronisation | Zeros, garbage, a cut frame, each of the 280 single-bit flips of a GENERATE frame | Only BAD_FRAME comes back; the next frame is served |
| LLM port fuzz | 400 rounds of random bytes; 400 random well-formed frames checked against a model of the protocol, including wild sampler settings | Pass |
| LLM port soak | 1,000 requests on the real model, 156 s | No framing error in either direction; replies repeat exactly |
| `llm_port=text`, `llm_port=off` | `virt-llm` image | The console REPL on the port matches the oracle; off sends nothing |
| **LLM port protocol on a Raspberry Pi 5**, over a wire (12 Dec 2026) | The image with its LLM port on the debug connector's UART (a scratch build; three wires, 115200): the whole of `tests/protocol.py`, then 5,000 requests in 28 minutes | Pass; no framing error in either direction; replies repeat exactly |
| Bytes lost by the Pi's UART (12 Dec 2026) | 300 replies with 40 to 2,059 bytes sent into each, a CANCEL after half of them | Every loss answered with BAD_FRAME within 3 tokens; every reply whole, or cancelled within 3 tokens of the bytes' end where a CANCEL followed; the port in step after each |
| Idle receive on the Pi at 115,200, 230,400, 460,800 and 921,600 baud (`llm_baud=`, 12 Dec 2026) | 600 frames of the largest size, 2,050 bytes, at each rate | All whole |
| LLM port protocol on the Pi, the tree of 14 Dec 2026, at four rates | The same scratch build of `f259930`: the whole of `tests/protocol.py` at 115,200 and at 921,600; its ready, parity, turns, cancel, host and lost checks at 460,800 and 230,400 | Pass at each; 1,000 requests in 314 s and in 309 s, no framing error |
| **LLM port protocol on the header's pins** (pins 6, 8 and 10 of the 8 GB board, 20 Dec 2026) | The tree's images as they are, started by the boot loader, `cmdline.txt` with `threads=4 max_tokens=5`, the bench's one adapter on the header and no console: the pins' bytes from power-on, the whole of `tests/protocol.py --port`, then `tools/llmserial.py bench` twice. LFM3 (`RAM=8`) from the card; Qwen3-1.7B (`RAM=8 DISK=usb`) from a stick, the card out | Pass with each: the five prompts the oracle's, 1,000 requests with no framing error, the lost-bytes check as on the debug connector's UART. The power-on READY comes whole, straight after a line of the firmware's with no zero between (`tests/logs/2026-12-20-pi5-8gb-lfm3-v2-header-port.log`, `-v3-stick-1.7b-header-port.log`) |
| Console on the Pi: the session, sampling, `raw=1`, `single_turn=1` (14 Dec 2026) | The card's image through the loader, lines typed at its prompt: seven cases, 14 turns, 1,061 reply tokens, each against the `virt` image under KVM with the same bootargs and lines; the session's two reference prompts against the oracle as well | Same prompt tokens, reply bytes and reply tokens |
| The exception handler's line on the Pi (14 Dec 2026) | A scratch image whose `/help` reads an address that is not mapped | `esr`, `elr` and `far` as they should be; the watchdog's reset 21.3 s later |
| The 1.7B image's Q4_K kernel and quantiser (`make MODEL=1.7b test`, 14 Dec 2026; D17) | The oracle's vectors, recorded with its exact build: 255 cases of `matmul_q4k_range`, natively and under an emulated Cortex-A76, and 300 of the quantiser with its block sums | Byte for byte |
| The 1.7B engine and image (14 Dec 2026), against the oracle on Qwen3-1.7B Q4_K (`.asmbin` v4, SHA-256 `0a7b480e...3cf8`) | The five prompts at 1, 2, 3, 4 and 8 threads; a prompt in one batch against a token at a time; the image under KVM at 1, 4 and 7 cores, its console session and the six conversations | Every token the oracle's |
| **The same on a Raspberry Pi 5** (`tests/hw.py` with `REFS=1.7b`, 14 Dec 2026) | The five prompts and the six conversations, the image sent through the loader, the model read from the stick; 4 cores at 2.9 GHz | Match, all eleven (`tests/logs/2026-12-14-pi5-q4k-m9-hw.log`) |
| Image in QEMU, six conversations typed turn by turn (`tests/expected/chat/`, 13 Dec 2026) | Under KVM at 4 cores, all six; under an emulated Cortex-A76 entered at EL2, two of them. 2,665 reply tokens, replies that repeat what was said, two ending at the context's end | Every turn's tokens are those of the oracle's `--chat` |
| **The same six on a Raspberry Pi 5** (`tests/hw.py`, 13 Dec 2026) | After the five prompts, at 2.9 GHz (a build that asks for it, and the card's own setting) and at 3.0 GHz; the verification kernel at 3.0 | Match. At 3.0 GHz one run in eleven of the longest gave a wrong token: the rate, not the image (the log's entry) |
| The Pi 5's arithmetic at a rate (`tests/passes.py`, 13 Dec 2026) | One pass of three rows and its logits 2,000 times after each turn, every number against the first time's | 2.4 GHz: 0 differences in 16,000 passes. 2.8: 0 in 8,000. 2.9: 0 in 32,000. 3.0: 17, 142 and 8 in 8,000. The same image under KVM: 0 in 24,000 |
| **The image that reads an NVMe drive, on a Raspberry Pi 5** (`make BOARD=rpi5 DISK=nvme`, `tests/hw.py`, 15 Dec 2026) | The five prompts and the six conversations, the image sent through the loader, the model read from the bench's SSD behind its adapter's switch; 4 cores at 2.9 GHz | Match, all eleven (`tests/logs/2026-12-15-pi5-nvme-c1-hw.log`) |
| **The 1.7B image that reads an NVMe drive, on a Raspberry Pi 5** (`make BOARD=rpi5 DISK=nvme MODEL=1.7b`, `tests/hw.py` with `REFS=1.7b`, 16 Dec 2026) | The five prompts and the six conversations, the image sent through the loader, the model read from the bench's SSD; 4 cores at 2.9 GHz | Match, all eleven (`tests/logs/2026-12-16-pi5-nvme-g1-hw.log`) |
| **The LFM3-1.7B image for the Pi 5 with 8 GB, before llama.cpp's arithmetic (D26)** (`make BOARD=rpi5 MODEL=lfm3 RAM=8`, `tests/hw.py` with `REFS=lfm3`, 19 Dec 2026; D24) | The five prompts and the six conversations, the image sent through the loader, the model read from the card; the 8 GB board, 4 cores at 2.9 GHz. Against that model's own recordings | Match, all eleven (`tests/logs/2026-12-19-pi5-8gb-lfm3-c1-hw.log`; with the copies 1.5 GiB apart, `tests/logs/2026-12-18-pi5-8gb-lfm3-q1-hw.log`; before a batch's steps went to every core, `-p1-hw.log`; with the file and kernel before `.asmbin` v6, `-b1-ram8-hw.log`) |
| **The LFM3-1.7B images started by the boot loader, before llama.cpp's arithmetic (D26)** (a scratch script at the console, 19 and 20 Dec 2026) | The image as the card's or the stick's `kernel_2712.img`, no loader between, `cmdline.txt` with `max_tokens=300 print_tokens=1`: `/bench` twice and the conversations `edit`, `email` and `maths` with a `/reboot` before each. The 16 GB board from its card and from a stick in a USB 3 socket with the card out, the 8 GB board's `RAM=8` image from its card. Against that model's own recordings | Match, every turn (`tests/logs/2026-12-19-pi5-16gb-lfm3-e1-card.log`, `tests/logs/2026-12-20-pi5-16gb-lfm3-f2-stick.log`, `tests/logs/2026-12-20-pi5-8gb-lfm3-g1-card.log`; the 8 GB board's card as `make ... card` writes it, `tests/logs/2026-12-20-pi5-8gb-lfm3-h1-makecard.log`; with a display, `/bench` only, `tests/logs/2026-12-20-pi5-16gb-lfm3-e4-screen.log` and `tests/logs/2026-12-20-pi5-8gb-lfm3-i1-screen.log`) |
| **The LFM3-1.7B image on a Raspberry Pi 5, before llama.cpp's arithmetic (D26)** (`make MODEL=lfm3`, `tests/hw.py` with `REFS=lfm3`, 19 Dec 2026; D22, D23) | The five prompts and the six conversations (3,403 reply tokens, 1,703 positions in the longest), the image sent through the loader, the model read from the card; the 16 GB board, 4 cores at 2.9 GHz. Against that model's own recordings, there being no oracle | Match, all eleven (`tests/logs/2026-12-19-pi5-16gb-lfm3-d1-hw.log`; with the file and kernel of before `.asmbin` v6, `tests/logs/2026-12-18-pi5-16gb-lfm3-s1-hw.log`; before the activation went into the feed-forward's job, `-p1-hw.log`; with a decoded token on three cores, `-p2-hw.log`; with the kernel before D23 and its recordings, `-a3-hw.log`) |
| LFM3-1.7B with llama.cpp's arithmetic (`make MODEL=lfm3 test`, `test-qemu`, `test-serial`, `test-a76`, 20 Dec 2026; D26). On the computer, no board | Against llama.cpp (ggml-org/llama.cpp@3ea58b1, CPU, GCC 13.3 for the Cortex-A76's instructions, 4 threads) on the vendor's Q4_0 file. Every logit of the five prompts at 1, 3 and 4 threads (445 sets of 128,000 at each) and of the six conversations (3,819 sets, to position 1,700); the five prompts' tokens at 1, 2, 3, 4 and 8 threads; the image under KVM at 1, 4 and 7 cores, its console session and the six conversations (3,410 reply tokens); 144 cases of its routines against a model of llama.cpp's arithmetic, and the prompts' logits, under an emulated Cortex-A76 as well | Every bit llama.cpp's (`tests/logs/2026-12-20-host-lfm3-oracle.log`; after the tuning on the board, `tests/logs/2026-12-20-host-lfm3-tuned.log`) |
| **LFM3-1.7B with llama.cpp's arithmetic on the Pi 5 with 8 GB** (`make BOARD=rpi5 MODEL=lfm3 RAM=8`, `tests/hw.py` with `REFS=lfm3`, 20 Dec 2026; D26) | The five prompts and the six conversations, the image sent through the loader, the model's v7 file read from the card; the 8 GB board, 4 cores at 2.9 GHz, no display. Against llama.cpp's recordings | Match, all eleven (`tests/logs/2026-12-20-pi5-8gb-lfm3-m1-hw.log`; as first committed, the first prompt, `-j2-oracle.log`; with 21 Dec 2026's `madn`, all eleven, `tests/logs/2026-12-21-pi5-8gb-lfm3-n6-all.log`) |
| **LFM3-1.7B with llama.cpp's arithmetic on the Pi 5 with 16 GB** (`make BOARD=rpi5 MODEL=lfm3`, `tests/hw.py` with `REFS=lfm3`, 20 Dec 2026; D26) | The five prompts and the six conversations, the image sent through the loader, the model's v7 file read from the card; the 16 GB board, 4 cores at 2.9 GHz, no display. Against llama.cpp's recordings | Match, all eleven (`tests/logs/2026-12-20-pi5-16gb-lfm3-o1-hw.log`; with 21 Dec 2026's `madn`, all eleven, `tests/logs/2026-12-21-pi5-16gb-lfm3-p5-all.log`) |
| **The LFM3-1.7B images with llama.cpp's arithmetic started by the boot loader** (a scratch script at the console, 20 Dec 2026; D26) | The image as the card's or the stick's `kernel_2712.img`, no loader between, `cmdline.txt` as a card has it (`threads=4`): the banner, then `/bench` twice, the reply's text against llama.cpp's recording. Each board from its card, with a display after a `/reboot`, and from a stick in a USB 3 socket with the card out; the 8 GB board's images are the `RAM=8` ones. With no tokens printed it is the text that is compared. Then the 8 GB board from its card with `max_tokens=300 print_tokens=1` in `cmdline.txt`: `/bench` twice and three conversations typed (edit, email, maths), a `/reboot` before each, the tokens compared | The recording's text, every time (`tests/logs/2026-12-20-pi5-16gb-lfm3-r1-card.log`, `-r2-screen.log`, `-r3-stick.log`, `tests/logs/2026-12-20-pi5-8gb-lfm3-s1-card.log`, `-s2-screen.log`, `-s3-stick.log`); llama.cpp's tokens in every typed turn (`-t1-card-chats.log`) |
| **The Qwen3-1.7B image for the Pi 5 with 8 GB started by the boot loader** (`make BOARD=rpi5 MODEL=1.7b RAM=8`, a scratch script at the console, 20 Dec 2026; D20) | The image the eleven checks passed with through the loader (27,960 bytes) as the card's `kernel_2712.img`, no loader between, the model's file on the card, `cmdline.txt` with `max_tokens=300 print_tokens=1`, no display: the banner, `/bench` twice and three conversations typed (edit, email, maths), a `/reboot` before each, the tokens compared | The reference's tokens in every turn (`tests/logs/2026-12-20-pi5-8gb-u1-card-1.7b.log`) |
| MiniCPM5-1B and MiniCPM5-2B (`make MODEL=cpm5-1b test`, `test-qemu`, and with `MODEL=cpm5-2b`, 21 Dec 2026; D27). On the computer, no board | Against llama.cpp (D26's build) on the vendor's files: seven prompts' bytes and tokens at 1, 2, 3, 4 and 8 threads; every logit of the prompts at 1, 3 and 4 threads and of the six conversations to their last turn; the image under KVM, the prompts as boots, the session, the conversations typed, the two refusals; the model's routines against NumPy, natively and on an emulated Cortex-A76 | Match: 300 and 24 checks for each model |
| MiniCPM5-1B and MiniCPM5-2B: the port for programs and an emulated Cortex-A76 (`make MODEL=cpm5-1b test-serial`, `test-a76`, and with `MODEL=cpm5-2b`, 21 Dec 2026). On the computer, no board | The port's protocol on the image under KVM with these models' recordings: the seven prompts, follow-up turns, cancel in a prompt and in a reply, bad frames, resync, 800 rounds of fuzz, 1,000 requests in a row, a full context, the text mode and the port off. The seven prompts at 4 threads on `qemu-aarch64 -cpu cortex-a76`: bytes, tokens and every logit against llama.cpp | Match: 11 and 14 checks for each model (`tests/logs/2026-12-21-host-cpm5-serial-a76.log`) |
| Qwen3.5-0.8B, -2B and -4B (`make MODEL=q35-0.8b test`, `test-qemu`, and with `MODEL=q35-2b`, `q35-4b`, 21 Dec 2026; D28). On the computer, no board | Against llama.cpp (D26's build) on unsloth's Q4_K_M files: seven prompts' bytes and tokens at 1, 2, 3, 4 and 8 threads; every logit of the prompts at 1, 3 and 4 threads and of the six conversations to their last turn; two conversations again with two prompts taken back; the image under KVM, the prompts as boots, the session, the conversations typed, the two refusals (the 4B's file goes into QEMU in parts: 8.2 reads no initrd over 2 GiB); the models' routines against NumPy, natively and on an emulated Cortex-A76; the seven prompts' tokens and logits on an emulated Cortex-A76 (`test-a76`) | Match: 312 and 24 checks for each model (`tests/logs/2026-12-21-host-q35.log`), and 14 for each on the emulated core (`tests/logs/2026-12-21-host-q35-a76.log`); with the changes of 23 Dec 2026 316 and 24 for each, 18 on the emulated core and 11 on the port for programs (`tests/logs/2026-12-23-host-q35-suites.log`); with a core's frame on a line of 64 bytes (24 Dec 2026) the 0.8B's and the 2B's the same four counts again (`tests/logs/2026-12-24-host-q35-frame.log`) |
| Qwen3.5-0.8B: the port for programs (`make MODEL=q35-0.8b test-serial`, 21 Dec 2026). On the computer, no board | The port's protocol on the image under KVM with this model's recordings, as MiniCPM5's row has it | Match: 11 checks (the same log) |
| LFM3-1.7B with the table of the convolutions' places, for a turn that begins again (`make MODEL=lfm3 test`, `test-qemu`, `test-serial`, 21 Dec 2026). On the computer | D26's checks, and two conversations again with two prompts taken back, one of 7 tokens before the first turn and one of 130 before the last: the same logits as without them | Match: 282, 20 and 11 checks, and a prompt of 0 to 130 tokens taken back before a conversation's last turn leaves its logits (`tests/logs/2026-12-21-host-lfm3-places.log`); before the fix the two new checks failed, and a prompt of 11 tokens or more taken back changed the logits after it (`tests/logs/2026-12-21-host-lfm3-turn-again.log`, which is of the fix's first form) |
| The same image on the 16 GB board (21 Dec 2026): sent through the loader on its card, built to read the card's `lfm3.asmbin` and the tree's in every other byte, the model read from the card | The eleven checks: five prompts and six conversations, the tokens against llama.cpp's | Match, every token (`tests/logs/2026-12-21-pi5-16gb-lfm3-w6-all.log`); timed against the image before the fix in "Speed" and the log's entry |
| **MiniCPM5-1B and MiniCPM5-2B on the Pi 5 with 8 GB** (`make BOARD=rpi5 MODEL=cpm5-1b RAM=8`, `tests/hw.py` with `REFS=cpm5-1b`, and the 2B's, 21 Dec 2026; D27) | Six prompts and the six conversations, the image sent through the loader, the model read from the card; 4 cores at 2.9 GHz | Match, all twelve for each model (`tests/logs/2026-12-21-pi5-8gb-cpm5-1b-m7-all.log`, `2026-12-21-pi5-8gb-cpm5-2b-m8-all.log`; the images before the three changes of 21 Dec 2026 in `-1b-f2-all.log` and `-2b-b1-all.log`). The loader's shim cannot pass the prompt of 712 tokens: typed at the console it gives the 1B llama.cpp's tokens (`-1b-m2-final-long.log`) |
| **MiniCPM5-1B and MiniCPM5-2B on the Pi 5 with 16 GB** (`make BOARD=rpi5 MODEL=cpm5-1b`, `tests/hw.py` with `REFS=cpm5-1b`, and the 2B's, 21 Dec 2026; D27) | Six prompts and the six conversations, the image sent through the loader, the model read from the card, no display; 4 cores at 2.9 GHz | Match, all twelve for each model (`tests/logs/2026-12-21-pi5-16gb-cpm5-1b-h1-all.log`, `2026-12-21-pi5-16gb-cpm5-2b-h2-all.log`). The prompt of 712 tokens typed at the console there gives llama.cpp's tokens too (`-1b-g31-final-long.log`, `-2b-g34-final-long.log`) |
| **The MiniCPM5 images started by the boot loader on the Pi 5 with 8 GB** (`RAM=8`, and `RAM=8 DISK=usb`; a scratch script at the console, 21 Dec 2026; D27) | Each image as the card's or the stick's `kernel_2712.img`, no loader between: `/bench` twice, then three conversations of four turns typed after a `/reboot` each | llama.cpp's tokens in every turn, both models, from the card and from the stick; the rates as through the loader (`tests/logs/2026-12-21-pi5-8gb-cpm5-1b-g1-stick.log`, `-1b-g2-card.log`, `-2b-c1-stick.log`, `-2b-c2-card.log`) |
| LFM3 and MiniCPM5: the tokenizer against llama.cpp's beyond the prompts (22 Dec 2026). On the computer | Four texts' ids recorded from llama.cpp for each of the six llama.cpp models and compared by `tests/parity.py`: the ideographs of Unicode 15.1 before an apostrophe, pairs of rank 2^18 and above, marks and numbers, what follows an apostrophe. And 1,500 random texts each for LFM3 and both MiniCPM5 against llama.cpp's tokenizer (a scratch script) | Match: the texts in each model's `make test`, and none of the 1,500 differs (`tests/logs/2026-12-22-host-tokenizer-classes.log`) |
| The new LFM3 and MiniCPM5 files, and LFM3's image with a rank of 19 bits, on the 16 GB board (21 Dec 2026) | Five prompts and a conversation, the tokens against llama.cpp's, through the loader from the stick, before and after in turn, twice round | Match, every token, in all fourteen runs (`tests/logs/2026-12-21-pi5-16gb-lfm3-ta1-cl_o.log` to `-ta6-cl_x.log`, `-cpm5-1b-tb1-c1_o.log` to `-tb4-c1_n.log`, `-cpm5-2b-tc1-c2_o.log` to `-tc4-c2_n.log`); the rates in the log's entry |
| **Qwen3.5-0.8B, -2B and -4B on the Pi 5 with 16 GB** (`make BOARD=rpi5 MODEL=q35-0.8b DISK=usb`, `tests/hw.py` with `REFS=q35-0.8b`, and the 2B's and the 4B's, 22 Dec 2026; D28) | Seven prompts and the six conversations, each image built to read its file's name on the stick and the tree's in every other byte, sent through the loader, the model read from the stick; 4 cores at 2.9 GHz, no display connected. The prompt of 711 tokens typed at the console. First with four states, then again with two | Match, all thirteen for each model, both times (`tests/logs/2026-12-22-pi5-16gb-q35-0.8b-y2-all.log`, `-2b-y2-all.log`, `-4b-y2-all.log`; with two states `-q35-0.8b-ua1-qn08-all.log`, `-q35-2b-ua3-qn2b-all.log`, `-q35-4b-ua5-qn4b-all.log`; again with the changes of 23 Dec 2026 `tests/logs/2026-12-23-pi5-16gb-q35-0.8b-ya3-rd08.log`, `-q35-2b-ya5-rd2b.log`, `-q35-4b-ya7-rd4b.log`; with a core's frame on a line of 64 bytes, 24 Dec 2026, the 0.8B's and the 2B's seven prompts, twice each, main's image before each run: `tests/logs/2026-12-24-pi5-16gb-q35-0.8b-yf38-tb08.log` to `-yf41-tf08.log` and `-q35-2b-yf46-tb2b.log` to `-yf49-tf2b.log`) |
| Qwen3.5-0.8B, -2B and -4B with the head (`make MODEL=q35-2b-mtp test`, `test-qemu`, `test-a76`, `test-serial`, and with `MODEL=q35-0.8b-mtp`, `q35-4b-mtp`, 22 Dec 2026; D29; the branch `q35-mtp`). On the computer, no board | Against llama.cpp (D26's build) on unsloth's MTP files, greedy, without its draft: Qwen3.5's checks, the reply decoded a token with the head's guesses a pass, so every row of every pass is held to llama.cpp's logits; the image under KVM, the prompts as boots, the session, the conversations typed; the seven prompts on an emulated Cortex-A76; the port for programs. Of the head, which has no oracle: that half its guesses over the prompts are the token that came, and its routines against NumPy | Match: 319, 24, 19 and 11 checks for each of the three; 1,490 of the 0.8B's 2,090 guesses, 1,485 of the 2B's 2,095 and 1,620 of the 4B's 2,150 are the token that came (`tests/logs/2026-12-22-host-q35-two-states.log`; the first images' `tests/logs/2026-12-22-host-q35-mtp.log`; with the changes of 23 Dec 2026 the same four counts for each, `tests/logs/2026-12-23-host-q35-suites.log`; with a core's frame on a line of 64 bytes, 24 Dec 2026, the same four for the 0.8B's and the 2B's, `tests/logs/2026-12-24-host-q35-frame.log`; with a guess's listed rows two ahead and the 0.8B's chunk of 8,192, 24 Dec 2026, the branch `q35-list-chunk`, the same four for the 0.8B's and the 2B's, the 0.8B's kernel test without the six batches on 6-bit rows 6,144 wide, and of the 361 images built from main and from the branch the 309 that are not these two models' the same bytes, `tests/logs/2026-12-24-host-q35-list-chunk.log`) |
| **Qwen3.5-0.8B, -2B and -4B with the head on the Pi 5 with 16 GB** (`make BOARD=rpi5 MODEL=q35-2b-mtp DISK=usb`, `tests/hw.py` with `REFS=q35-2b-mtp`, and the 0.8B's and the 4B's, 22 Dec 2026; D29) | Seven prompts and the six conversations, each image built to read its file's name on the stick and the tree's in every other byte, sent through the loader; 4 cores at 2.9 GHz, no display connected. Before it, the 2B's first image with the head, five prompts and a conversation, twice | Match, all thirteen for each, every token llama.cpp's (`tests/logs/2026-12-22-pi5-16gb-q35-0.8b-mtp-ua2-fa08-all.log`, `-q35-2b-mtp-ua4-fa2b-all.log`, `-q35-4b-mtp-ua6-fa4b-all.log`; the first image `-q35-2b-mtp-ma2-qc2.log`, `-mtp-ma4-qc2.log`; again with the changes of 23 Dec 2026 `tests/logs/2026-12-23-pi5-16gb-q35-0.8b-mtp-ya4-rd08m.log`, `-q35-2b-mtp-ya6-rd2bm.log`, `-q35-4b-mtp-ya8-rd4bm.log`; with a core's frame on a line of 64 bytes, 24 Dec 2026, the 0.8B's and the 2B's seven prompts, twice each, main's image before each run: `tests/logs/2026-12-24-pi5-16gb-q35-0.8b-mtp-yf42-tb08m.log` to `-yf45-tf08m.log` and `-q35-2b-mtp-yf50-tb2bm.log` to `-yf53-tf2bm.log`; with a guess's listed rows two ahead and the 0.8B's chunk of 8,192, 24 Dec 2026, the branch `q35-list-chunk`, the same again, `-q35-0.8b-mtp-yf106-tm08m.log` to `-yf109-tl08m.log` and `-q35-2b-mtp-yf110-tm2bm.log` to `-yf113-tl2bm.log`, and with the bench's status builds of that code, of each of its parts alone and of the code before, the seven prompts, fourteen languages and six conversations, `-q35-0.8b-mtp-yf74-j16-b08m.log` to `-q35-2b-mtp-yf105-j16-p2bm.log`); the rates against the plain images' under Speed |
| **Qwen3.5's six images on the Pi 5 with 8 GB** (`make BOARD=rpi5 MODEL=q35-0.8b RAM=8` and the five others', 23 Dec 2026; D28, D29) | Seven prompts and four conversations (edit, email, maths, maths-think) over the port for programs, each image built to read its file's name on the bench's card and the tree's in every other byte, started by a power cycle and sent over the header's pins to a loader on the card; 4 cores at 2.9 GHz, no display connected | Match, all eleven for each of the six, every token llama.cpp's (`tests/logs/2026-12-23-pi5-8gb-q35-0.8b-vf1-tree.log`, `-q35-0.8b-mtp-vf2-tree.log`, `-q35-2b-vf3-tree.log`, `-q35-2b-mtp-vf4-tree.log`, `-q35-4b-vf5-tree.log`, `-q35-4b-mtp-vf6-tree.log`); with a core's frame on a line of 64 bytes, 24 Dec 2026, the seven prompts of the 0.8B's and the 2B's four images, twice each, main's image before each run and each start a `/reboot` typed at the console (`tests/logs/2026-12-24-pi5-8gb-q35-0.8b-vk49-tb08.log` to `-q35-2b-mtp-vk64-tf2bm.log`); with a guess's listed rows two ahead and the 0.8B's chunk of 8,192, 24 Dec 2026, the branch `q35-list-chunk`, the seven prompts of the 0.8B's and the 2B's images with the head, twice each the same way (`tests/logs/2026-12-24-pi5-8gb-q35-0.8b-mtp-vk115-tm08m.log` to `-q35-2b-mtp-vk122-tl2bm.log`), and with the bench's builds of that code, of each of its parts alone and of the code before, which have the restart and status frames besides, the seven prompts, fourteen languages and six conversations (`-q35-0.8b-mtp-vk65-j8-b08m.log` to `-q35-4b-mtp-vk114-j8-p4bm.log`) |
| **Qwen3-4B, on the computer** (`make MODEL=4b test`, `test-qemu`, `test-serial`, `test-a76`, 22 Dec 2026; D30) | Against llama.cpp (D26's build) on the Qwen team's file: eight prompts' bytes and tokens at 1, 2, 3, 4 and 8 threads; every logit of the prompts at 1, 3 and 4 threads and of the six conversations to their last turn; the image under KVM, the prompts as boots, the session, the conversations typed, the two refusals; the port's protocol; the eight prompts on an emulated Cortex-A76; the routines against NumPy, natively and on an emulated Cortex-A76 | Match: 308, 26, 11 and 16 checks (`tests/logs/2026-12-22-host-4b.log`); on the tree merged into main, 23 Dec 2026, 310, 26, 11 and 16 (`tests/logs/2026-12-23-host-4b-8gb-suites.log`, `-host-4b-merge-suites.log`) |
| Qwen3.5-0.8B on unsloth's 8-bit file (`make MODEL=q35-0.8b-q8 test`, `test-qemu`, `test-serial`, `test-a76`, 23 Dec 2026; D32; the branch `qwen35-q8`). On the computer, no board | Against llama.cpp (D26's build) on unsloth's `Qwen3.5-0.8B-Q8_0.gguf`, greedy: seven prompts' bytes and tokens at 1, 2, 3, 4 and 8 threads; every logit of the prompts at 1, 3 and 4 threads (560 sets) and of the six conversations to their last turn (4,106 sets); two conversations again with two prompts taken back; the image under KVM, the prompts as boots, the session, the conversations typed, the two refusals; the port for programs; the 8-bit rows and the vector against NumPy, natively and on an emulated Cortex-A76; the seven prompts' tokens and logits on an emulated Cortex-A76. The 300 other images, built from main's tree and from this one: the same bytes, each. The exporter on the six other Qwen3.5 files: each its sum | Match: 310, 24, 11 and 18 checks (`tests/logs/2026-12-23-host-q35-q8.log`); with the constants of 24 Dec 2026 the same four counts, and the 300 other images the same bytes again (`tests/logs/2026-12-24-host-q35-q8.log`) |
| Qwen3.5-0.8B on unsloth's 8-bit file with the head (`make MODEL=q35-0.8b-mtp-q8 test`, `test-qemu`, `test-serial`, `test-a76`, 24 Dec 2026; D32; the branch `qwen35-q8-mtp`). On the computer, no board | Against llama.cpp (D26's build) on the `Qwen3.5-0.8B-Q8_0.gguf` of unsloth's `Qwen3.5-0.8B-MTP-GGUF`, greedy, without its draft, the reply decoded a token with the head's guesses a pass: seven prompts' bytes and tokens at 1, 2, 3, 4 and 8 threads; every logit of the prompts at 1, 3 and 4 threads (560 sets) and of the six conversations to their last turn (4,106 sets); two conversations again with two prompts taken back; that half the head's guesses are the token that came; the image under KVM, the prompts as boots, the session, the conversations typed, the two refusals; the port for programs; the 8-bit rows and the vector against NumPy, natively and on an emulated Cortex-A76; the seven prompts' tokens and logits on an emulated Cortex-A76. The 326 other images, built from main's tree and from this one: the same bytes, each. The exporter on the seven other Qwen3.5 files: each its sum | Match: 311, 24, 11 and 19 checks; 1,515 of 2,125 guesses the token that came (`tests/logs/2026-12-24-host-q35-q8-mtp.log`); after main was merged in, the same four counts and the same guesses, and the 326 other images main's bytes again (`tests/logs/2026-12-24-host-q35-q8-mtp-merge.log`) |
| **Qwen3.5-0.8B on unsloth's 8-bit file on the Pi 5 with 8 GB** (`make BOARD=rpi5 MODEL=q35-0.8b-q8 RAM=8`, 23 and 24 Dec 2026; D32) | The seven prompts with the tree's image, built to read its file's name on the bench's card and the tree's in every other byte, sent over the header's pins through the bench image's restart. Before it 75 runs of the seven prompts and two of the six conversations with the bench's images, which have the restart and status frames besides: the image as first built and with one constant or two changed. 4 cores at 2.9 GHz, no display connected | Match: every reply's tokens llama.cpp's in each run; the throttled word 0x0 at every reading of the bench's images (`tests/logs/2026-12-24-pi5-8gb-q35-0.8b-q8-vi80-q8t.log`; the bench's, `tests/logs/2026-12-23-pi5-8gb-q35-0.8b-q8-vi1-q8s.log` to `tests/logs/2026-12-24-pi5-8gb-q35-0.8b-q8-vi79-v8-qp37c8.log`) |
| **Qwen3.5-0.8B on unsloth's 8-bit file on the Pi 5 with 16 GB** (`make BOARD=rpi5 MODEL=q35-0.8b-q8 DISK=usb`, 24 Dec 2026; D32) | The seven prompts twice with the tree's image for a stick, built to read its file's name on the bench's stick and the tree's in every other byte, and twice with the bench's image, which has the status line besides; the six conversations once with the bench's. Through the development loader, 4 cores at 2.9 GHz, no display connected | Match: every reply's tokens llama.cpp's in each run; the throttled word 0x0 at each of 52 readings of the bench's image (`tests/logs/2026-12-24-pi5-16gb-q35-0.8b-q8-yf1-q8s.log` to `tests/logs/2026-12-24-pi5-16gb-q35-0.8b-q8-yf5-q8s.log`) |
| **Qwen3.5-0.8B on unsloth's 8-bit file with the head on the Pi 5 with 8 GB** (`make BOARD=rpi5 MODEL=q35-0.8b-mtp-q8 RAM=8`, 24 Dec 2026; D34) | The seven prompts twice with the tree's image, built to read its file's name on the bench's card and the tree's in every other byte, each start a `/reboot` typed at the image's console; twice with the bench's image, which has the restart and status frames besides, and the six conversations twice with that. The image without the head before each run, the same way. Sent over the header's pins to the loader on the card, 4 cores at 2.9 GHz, no display connected | Match: every reply llama.cpp's in each run, and so the image without the head's; the throttled word 0x0 at each of 128 readings of the bench's images (`tests/logs/2026-12-24-pi5-8gb-q35-0.8b-q8-vk9-j1s.log` to `tests/logs/2026-12-24-pi5-8gb-q35-0.8b-mtp-q8-vk16-j2s.log`; the tree's, `tests/logs/2026-12-24-pi5-8gb-q35-0.8b-q8-vk41-j1a.log` to `tests/logs/2026-12-24-pi5-8gb-q35-0.8b-mtp-q8-vk44-j2a.log`) |
| **Qwen3.5-0.8B on unsloth's 8-bit file with the head on the Pi 5 with 16 GB** (`make BOARD=rpi5 MODEL=q35-0.8b-mtp-q8 DISK=usb`, 24 Dec 2026; D34) | The seven prompts once with the tree's image for a stick, built to read its file's name on the bench's stick and the tree's in every other byte, and twice with the bench's image, which has the status line besides; the six conversations twice with the bench's. The image without the head before each run, the same way. Through the development loader, 4 cores at 2.9 GHz, no display connected | Match: every reply's tokens llama.cpp's in each run, and so the image without the head's; the throttled word 0x0 at each of 152 readings of the bench's images (`tests/logs/2026-12-24-pi5-16gb-q35-0.8b-q8-yf24-q8s.log` to `tests/logs/2026-12-24-pi5-16gb-q35-0.8b-mtp-q8-yf31-m8s.log`; the tree's, `tests/logs/2026-12-24-pi5-16gb-q35-0.8b-q8-yf32-q8t.log` and `tests/logs/2026-12-24-pi5-16gb-q35-0.8b-mtp-q8-yf33-m8t.log`) |
| **Qwen3-4B on the 16 GB board** (23 Dec 2026; `tests/logs/2026-12-23-pi5-16gb-4b-za1-q34u.log`, `-za2-q34u-all.log`, `-za3-q34u-long.log`) | The `DISK=usb` image built to read `qw34b.asmbin`, through the loader, the file on a USB stick, no display, 2,900 MHz, four threads: the eight prompts' tokens and bytes and the six conversations' tokens, llama.cpp's. The long prompt with the bench driver of the branch `q35-mtp` (the log's entry) |
| **Qwen3-4B on the 8 GB board** (23 Dec 2026; `tests/logs/2026-12-23-pi5-8gb-4b-vg5-q48a.log` to `-vg10-q48t.log`) | The `RAM=8` image built to read `qw34b.asmbin`, through the header-pin loader, the file on a card, no display, 2,900 MHz, four threads: the eight prompts' bytes in five runs and the six conversations' tokens and text, llama.cpp's. Four of the runs and the conversations with the bench's restart and status frames (192 bytes more); the firmware's throttled word 0x0 at 59 of 60 readings (the log's entry) |
| MiniCPM5-1B's table of likely next tokens (`make MODEL=cpm5-1b test`, `test-qemu`, `test-serial`, `test-a76`, 24 Dec 2026; D33; the branch `cpm5-ngram`). On the computer, no board | With the model's file of 448 entries: MiniCPM5's recordings as above, run with the table's guesses taken; the lookup against a model of it in Python, natively and on an emulated Cortex-A76; the file's table against its text; the guesses a reply's passes take against Python's count | Match: 357, 24, 11 and 19 checks, each exit 0. 178 images built from this tree and from main's: 164 the same, and the 14 that are MiniCPM5-1B's the bytes the branch had with its first table (`tests/logs/2026-12-24-host-cpm5-1b-ngram-448.log`) |
| **MiniCPM5-1B's table of likely next tokens on the Pi 5 with 16 GB and with 8 GB** (24 Dec 2026; D33; the branch `cpm5-ngram`) | The seven prompts and the six conversations, main's image and the branch's in turn, twice round, with the first table of 4,211 entries and then with the 448: the bench's builds with a status line, and for the seven prompts the tree's own images, built to read the file's name and the tree's in every other byte. The 16 GB board through the development loader with the model on its stick, the 8 GB board with `RAM=8` and the model on its card; 4 cores at 2.9 GHz, no display connected | Match: on the 16 GB board every reply's tokens the recordings' (242 replies); on the 8 GB board the seven prompts' text the recordings' (84 replies) and the conversations' turns llama.cpp's by the bench's check; the throttled word zero at every reading of the bench's builds (`tests/logs/2026-12-24-pi5-16gb-cpm5-1b-yf6-c1s.log` to `-yf23-n3s.log` and `-yf34-c1t.log` to `-yf37-n3t.log`; `tests/logs/2026-12-24-pi5-8gb-cpm5-1b-vj2-g1s.log` to `-vj9-g2s.log`, `-vk1-g1s.log` to `-vk8-g3s.log` and `-vk45-g1a.log` to `-vk48-g3a.log`) |

## Not verified
- A USB keyboard (D35, `KBD=us`, `uk`, `se`, `es`; the branch `usb-kbd`, 24 Dec 2026): on a board its probe once, on the 8 GB board, with one keyboard put into one socket while the probe ran (a full-speed keyboard on the second controller's first port, found, set up, read and seen pulled out), and the `se` image on that board, 25 Dec 2026: five lines typed on a Swedish keyboard, each answered as the same line is over serial. A key went on repeating there when the keyboard was pulled out, for some seconds, and why is not found. Not pressed on a board: the rows with Shift and with AltGr, capitals under an accent. Not met: a low-speed keyboard and a high-speed one; the first controller and the other three sockets; a keyboard in at the start; a second plug into a socket, which needs the port's register to show a device once `kbd.s` has started its controller and halted it again; a device that is no keyboard; a second keyboard. Timed on the 8 GB board only, the 0.6B and the README's first prompt: the build without `KBD`, the `se` build with no keyboard and with one in, no difference (25 Dec 2026). Not timed: the other prompts, a display, the 16 GB board, another model. The layouts and their dead keys are held against the keys as printed and against xkeyboard-config's, on the computer: the keys pressed on the board were a, l, x, Shift, Enter and Backspace, with the `us` layout.
- Qwen3.5-0.8B on unsloth's 8-bit file with the head (D32 and D34, `MODEL=q35-0.8b-mtp-q8`): on both boards it has run through the loader (24 Dec 2026) and been started by the boot loader, from the card on the 8 GB board and from the stick on the 16 GB (25 Dec 2026): not from a card on the 16 GB board, and not with a display or a drive. No constant is timed for it on either board: three guesses a pass, their leads and the 32,000 rows a guess is read from are the 4-bit head images'; `CHUNK8` and `PF8` are the image without the head's, the 8 GB board's; a decoded token with one guess goes through the batch's kernel and a guess's listed row through the kernel for one vector, neither timed against another way; nor the cores a decoded token's matmuls take and where a pass's buffers lie. It is timed on the seven prompts and the six conversations and not by language, where the 4-bit head images are slower than their plain ones in some. The 8 GB board's copies were not read back: that they are made is taken from its rates, which are the 16 GB board's. The head itself has no oracle, as in D29.
- Qwen3.5-0.8B on unsloth's 8-bit file (D32): on both boards it has run through the loader (24 Dec 2026) and been started by the boot loader, from the card on the 8 GB board and from the stick on the 16 GB (25 Dec 2026): not from a card on the 16 GB board, and not with a display or a drive. On the 16 GB board its two constants are the 8 GB board's, run and not timed against others there, and its copies are as MiniCPM5-1B's. The cores a decoded token's matmuls take and where a pass's buffers lie are not timed for it on either board.
- MiniCPM5-1B's image with the table of likely next tokens (D33; the branch `cpm5-ngram`): it has run through a loader on both boards (24 Dec 2026) and been started by the boot loader from the stick on the 16 GB board (25 Dec 2026): not started by the boot loader on the 8 GB board, and not with a display or a drive. The six conversations were timed with the bench's builds, which have a status line, and not with the tree's own image.

- The image for LFM3-1.7B with our head (`MODEL=lfm3-mtp`; the head's version 2.3 since 25 Dec 2026 and 2.2 from 24 Dec, D36) as the tree builds it: it has run the five prompts on both boards through the development loader, the file's name changed, with each version's file (25 Dec 2026), and the boot loader started it from a card on the 8 GB board with version 2.2's file and from the stick on the 16 GB board with version 2.3's, both that day; not from a card with version 2.3's, not from a card on the 16 GB board, not with a display, and the eleven lines' figures are the bench's builds'. Version 2.1's weights and then 2.2's ran on both boards that evening and night in the bench's scratch builds (the entries of 24 Dec 2026). The two bounds on a guess's share are version 2.2's card's, timed level with version 2.1's on both boards (24 Dec 2026); the 32,768 rows scored and the 64 read are the cards', and both boards timed others beside them and kept them (25 Dec 2026); the one read of the output layer for a pass's rows is in this image since that day, the bench's builds of it timed on both boards; `make MODEL=lfm3-mtp model`'s fetch of the head's files from the Hub has not been run, the files were at hand. With version 1 (D31, 23 Dec 2026) scratch builds of the `RAM=8` image ran on the 8 GB board through the bench's loader, five prompts and six conversations, every token the plain image's, and were not an overall gain; the plan's four builds of that image (H1) are made, and timed on both boards on 24 Dec 2026 by the bench (the entry of 25 Dec 2026).
- Qwen3-4B (D30): a start from a card on the 16 GB board, and a display (the boot loader has started it from the card on the 8 GB board and from the stick on the 16 GB, 25 Dec 2026); each constant the log's entries call a first guess, none timed but the 8 GB board's rule for the line (23 Dec 2026). The `RAM=8` image against the Qwen3-1.7B way, or with two cores on each copy: not written. Its long prompt's 35.80 tok/s (the log's entry of 23 Dec 2026) is of a scratch build with a line of the board's state, not of the tree's image.
- The images for Qwen3.5 with the head (D29, 22 Dec 2026): each of the three has run on both boards through a loader, the model read from a stick on the 16 GB board and from a card on the 8 GB one (there seven prompts and four conversations with the tree's image; trip-full and hash-full on scratch builds of its code only). Each has been started by the boot loader, from the card on the 8 GB board and from the stick on the 16 GB (25 Dec 2026): none from a card on the 16 GB board, with a display or from a drive. How many guesses a pass takes and the bounds a guess is sent by were picked on the 16 GB board and are not swept on the other. The head has no oracle: what its guesses should be is held by nothing but how often they are right. Whether a file with the head writes better or worse replies than the plain file is not measured. Another rule for the guesses, faster over a sample and slower on some replies, is timed and not in (the log, 23 Dec 2026). The listed rows read two ahead (24 Dec 2026; the branch `q35-list-chunk`): `gl_range` has no kernel test of its own, and what holds it is the recordings' tokens; the conversations and the languages are timed with the bench's builds of its code and not with the tree's images; the 4B's image is without it, timed on the 8 GB board alone; and on the 16 GB board the 2B's reply to one of the fourteen languages' prompts, the English one, is 0.3% slower with it in both rounds, which the 8 GB board does not show and nothing explains.
- The images for Qwen3.5-0.8B, -2B and -4B (D28, 21 Dec 2026) on a board: each has run on both boards through a loader and given llama.cpp's tokens for its seven prompts and its conversations (the 8 GB board, 23 Dec 2026: four of the six conversations with the tree's image). Each has been started by the boot loader, from the card on the 8 GB board and from the stick on the 16 GB (25 Dec 2026): none from a card on the 16 GB board, with a display or from a drive. Why one load in three of the plain 0.8B on the 8 GB board decodes 0.6% lower than the others is not found; both boards and the other images have such runs too (the log, 24 Dec 2026). Nor is it found which instruction under `each_range`'s frame is slow from one place in four of a line of 64 bytes, or why the 2B with the frame placed has two levels on the 16 GB board. Timed and not in (the log, 23 Dec 2026): a part of the 4B's file a third time on the 8 GB board, and the 0.8B's 6-bit rows 8,192 at a time with the head (on the branch `q35-list-chunk` since 24 Dec 2026, with the kernel test narrowed for that image). `make MODEL=q35-4b run` cannot start with QEMU 8.2, which reads no initrd over 2 GiB (`tests/qemu.py` gives it the file in parts).
- The image for LFM3-1.7B with the table of the convolutions' places (21 Dec 2026): it has run through the loader on the 16 GB board, the eleven checks. Not on the 8 GB board, whose speeds in "Speed" and in the README are of the image before it; not started by the boot loader on either; and no prompt has been stopped on a board with it: that is held on the computer. What follows here is of the image before it too.
- The images for MiniCPM5-1B and MiniCPM5-2B (D27, 21 Dec 2026) from a card on the 16 GB board and from an SSD: the boot loader has started them there from the stick (25 Dec 2026, the tree's images of that day), and on the 8 GB board from a card and from a stick (21 Dec 2026). Those starts on the 8 GB board were of the images before the three changes of 21 Dec 2026 (the two-row 6-bit kernel, the one quantising job and the 1B's step, attention's `madn`); the images since have run on that board through the loader only. `DISK=nvme` and `DISPLAY=0` builds of them, and the port for programs on a board's pins (its suite passes on the computer).
- The image for LFM3-1.7B since attention's `madn` (21 Dec 2026) started by the boot loader on either board: it has run through the loader on both, the eleven checks on each; what follows here is of the image before it.
- The image for LFM3-1.7B as it is since llama.cpp's arithmetic (D26, 20 Dec 2026) on any board but the bench's two, and from an SSD: it has been started by the boot loader from a card and from a stick on both, with a screen on both (20 Dec 2026), with `/bench` typed at its console and the reply's text compared, and on the 8 GB board from its card with three conversations typed and the tokens compared; either image with `DISPLAY=0`, and a conversation typed on the 16 GB board, are not run (the image before D26 had three conversations typed, the rows above that say "before"). Its port for programs has run on the 8 GB board's header (20 Dec 2026), not on the 16 GB board's. The places of its three copies and the distance a reply's rows are asked for ahead were timed on each board with the image before D26 (19 Dec 2026), and on the 8 GB board the cores for a reply; the address of its one vector's values was chosen on the 8 GB board alone. Its oracle is one build of llama.cpp (D26): another compiler, C library or count of threads was not compared.
- The image for Qwen3-1.7B (`MODEL=1.7b`, 14 Dec 2026; D17) on any board but the bench's, 16 GB, and started by the boot loader from anything but the stick and the bench's SSD (16 Dec 2026): from a card it has run through the loader only (15 Dec 2026). On a board with 8 GB the third copy of its weights would end past the RAM, and as `mem_copies` is written none is then made: 9.14 tok/s there (17 Dec 2026). That board's image is `RAM=8` (18 Dec 2026; D20): on one 8 GB board it has run through the loader and been started by the boot loader from a card and, as `DISK=usb`, from a stick (20 Dec 2026; from the stick no console was wired and its replies were read through the port for programs), and not from an SSD. Where `g_xq` lies for this model was looked for on this board only (15 Dec 2026, the log's entry). Three cores for a decoded token is this board's figure at 2.9 GHz, from 14 Dec 2026: it was taken with `threads=`, which moves every job, and before the decode changes of 15 Dec. Two cores for the token's rows with the rest on four, which is the best on the 8 GB board, is 5% slower than three on the 16 GB board (18 Dec 2026, the log's second entry of that day): three is qualified there with the code as it is. The `RAM=8` image on the 16 GB board is slower at both and the board powered itself off in its fourth prompt, which is not shown to be the image's doing; it has not been sent there again.
- The fan and the clock above 2.4 GHz on any board, fan or supply but the bench's. 3.0 GHz with 0.05 V added was taken for what this board's chip holds (11 Dec 2026). It is not: the same pass done twice gives different numbers there every minute or so, and once a wrong token (13 Dec 2026, the log's entry). 2.9 GHz gave none in 32,000 passes, which is one evening in one room, and is what `sdcard/config.txt` asks for from 13 Dec 2026. Another board may hold less, and what goes wrong is wrong tokens with nothing to show it. The longest run is an hour, in a room at about 20 C in the open air. A fan that stops while the image runs takes the rate down with it (12 Dec 2026), seen with the fan stopped from software; its plug pulled with the power on has not been tried, and what RP1 counts on an open pin is known only from starts without a fan (0). Three hangs at 3.0 GHz in a night, cause not known, each ended only by the power: the image of 11 Dec in the middle of a generation after some 90 boots at 3.0 GHz, the hour's soak among them (`tests/logs/2026-12-11-pi5-place-hang.log`); a scratch image with a display, at its first generation (`2026-12-12-pi5-display-hang.log`); and the same scratch image after the serial adapter was pulled and put back while it generated. The two scratch images fed the probe's watchdog and were not reset by it, which is not explained either.
- That the board holds 2.9 GHz through a day of prompts: it hung twice on 14 Dec 2026, each time in a prompt's prefill, in about 170 boots and 1,100 prompts of that day (the log's entry). The cause is not known. It hung once more on 15 Dec 2026, about 25 tokens into a reply of the 1.7B image, in 328 boots of that day (the log's entry); the watchdog did not end it. The six stops of the evening of 16 Dec 2026 are not of this kind: the board was on another power supply, and on its own again it answered (the log's entries). Whether the supply was already changed at the hangs of 14 and 15 Dec is not known; at the one of 15 Dec the light was red, as it was that evening. On the original supply it then went through 100 restarts and 800 prompts in 67 minutes with no stop (the log's entry). It powered itself off once more on 18 Dec 2026, on Raspberry Pi's own supply, its light red, in a prompt of the `RAM=8` image (the log's entry). And once more that afternoon, its light red again, in a prompt of a scratch LFM3 image after some 70 runs without a stop; the watchdog did not end it, and 14 runs of the same code after the power cycle had no stop (the log's entry). Tim Ellis, asked whether the supply or its cable had changed: "no it didnt". So a red light is not always another supply, and the cause of these two is not known.
- The watchdog (12 Dec 2026) against a hang that was not made on purpose. The two it has ended were an endless loop and a trap. On the night before, two scratch images that fed the same watchdog hung and were not reset, so there is a kind of hang it does not end, or did not then. `fatal` has not been run on the board: the write that turns the watchdog off has, from a scratch command. A hang before the model is loaded is not covered.
- That the two speeds of decode (12 Dec 2026, 1.3% apart, by the board's temperature) are the memory's refresh: inferred from how they behave, not read from the memory. What a heat sink or moving air on the memory chip would do has not been tried. The 1.7B image shows a step of 2.3% under steady work, back to the fast speed after each restart (16 Dec 2026, the log's entry): taken for the same thing, not shown to be.
- The addresses of `g_xq` and of the arena's start (12 Dec 2026) on any board but the bench's, at any rate but 3.0 and 2.4 GHz, and for a reply longer than 320 tokens. They were found by measuring, on a 16 GB board; why they are the fast ones is not known.
- On the Raspberry Pi 5: the LLM port's protocol has run on the header UART's pins on the 8 GB board only (20 Dec 2026), with LFM3 and Qwen3-1.7B, at 115,200 baud, with no console wired beside it: not on the 16 GB board, not with the 0.6B, not at another rate, and `llm_port=text` and `off` not on the pins. The firmware prints a line of its own on those pins before the image runs (`RP1_UART 0000001c00030000`; `enable_rp1_uart=1`, boot loader 2026/12/02), and the power-on READY follows it with no zero byte between, so a program that reads from power-on takes that READY as a damaged frame; the image is not changed for it. The failure paths (`fatal`: no model, too little RAM) have only run in QEMU: on the board they halt with the watchdog off, and the board stays down until its power is cycled.
- More than 7 cores, and a core that fails to start.
- That a USB stick sleeps once its controller is halted (`disk_stop`, 14 Dec 2026): the controller's halt was read back, the stick's current was not measured.
- `nvme.s` (15 Dec 2026) with anything but the bench's one drive and adapter: an SK hynix NVMe 1.3 drive of 512 GB behind the ASMedia switch of a Pimoroni NVMe Base Duo. A drive with no switch before it (the walk's short way) has only been assembled; so has a drive in the adapter's other socket, two drives, a drive with blocks of 4,096 bytes (refused, by the code), and no drive at all. The files copied to an NVMe drive from a computer, as `docs/CARD.md` now says: the bench's were written from the Pi (D18).
- `fb_off` (the image built with `DISPLAY=0`, 14 Dec 2026) on a Raspberry Pi 5 whose scaler is not version 0x54: it does nothing there and the attached display's 1.8% stays. The older chip has the same registers at other addresses, known from Linux, and no such board was here. That the firmware never starts a channel again in a long session: they were read as off for 30 s, and decode says so for the five minutes the checks take. A display of another size, or one on HDMI1.
- The screen on anything but the bench's monitor (1920 x 1080, HDMI0, behind a KVM switch): the size without doubling (below 1280 x 800) has only run in the host test, HDMI1 not at all. A display has to be there when the board starts; one that comes later is not looked for. The time from power to the prompt with a display. A display costs 1.8% of decode at 3.0 GHz, which is its frame read out of memory (12 Dec 2026); nothing is done about it.
- The card reader (`sd.s`, `fat.s`) on cards other than the two tried (both 64 GB, UHS-I: a GPT, and an MBR laid out as cards are sold, 11 Dec 2026); a card of 32 GB or less has only been read in the host test. A card put in after the slot was empty is not read until a reset (11 Dec 2026): the host takes the card's bus power away and `sd.s` does not give it back. Nothing in the image waits for a card, so nothing was added. After a read error `fat_load` tries once more (11 Dec 2026): seen on the board with reads cut short by hand, not with an error of the card's own.
- The exception handler's output in a test of the suites: it printed correctly for a bug during M4, and on the board from a scratch image (14 Dec 2026, a data abort).
- Two UARTs at once: QEMU 8.2.2 has one, so the console and the LLM port have only run in separate images. `llm_baud=` sets divisors that QEMU ignores (on the Pi's debug UART three rates above the default have carried frames to the idle image, 12 Dec 2026, and the suite's generations, 14 Dec 2026). The Pi's LLM UART (RP1) will also need its pins and clock set up in M5.
- The plan's 24-hour soak of the LLM port: the longest is 5,000 requests in 28 minutes, twice (12 Dec 2026). Line noise: every damaged frame so far was damaged on purpose by the test, or by the UART's 32 bytes.
- `raw=1` and `single_turn=1` against the oracle, and in the suites beyond a smoke run: on the board they give what the same sources give under KVM (14 Dec 2026, two and three lines, and two with both set).
- The LFM3 and MiniCPM5 files of 22 Dec 2026, and LFM3's image with a rank of 19 bits, on the 8 GB board and from a card: checked and timed on the 16 GB board from the stick only.

## Milestones

Milestones 0 to 4 were done in QEMU before a board was here. The first power-on of the Pi was on 9 Dec 2026.

| | Milestone | State |
| --- | --- | --- |
| M0 | Workstation, repository, oracle | Done |
| M1 | Design document | Reviewed 30 Nov 2026 |
| M2 | Engine port | Done |
| M3 | Bare metal on QEMU `virt` | Done |
| M4 | LLM serial port in QEMU | Done; reviewed 12 Dec 2026 |
| M5 | First light on the Pi | Booted, 4 of 4 cores, gate G1 decided for the firmware's initramfs (changed in M8: the image reads the card), the facts table corrected. Open: an echo seen on the header UART's pins |
| M6 | Model on the Pi | Done: the five parity prompts match the oracle on the board, in both builds |
| M8 | Performance and hardening | Started ahead of M7 at Tim Ellis's word (10 Dec 2026). So far: 122 to 129 tok/s prompt (a 196-token one 121), 22.8 to 23.3 decode (from 14.9 and 10.9); the model read from the card in 6.7 s, where the firmware took 31: a reset to the prompt in about 12.3 s, from 38, and power to the prompt 12.4 s with the board's boot loader settings of `docs/CARD-INTERNALS.md`, "A faster start" (about 18 s without). With a fan (11 Dec 2026) the cores run at 3.0 GHz: 150 tok/s prompt and 25.9 decode on the first parity prompt, where 2.4 GHz gives 128 and 23.3; with the vector and the arena at fixed addresses (12 Dec 2026) 150 and 26.3 |
| M7 | HDMI console | Done (10 Dec 2026): the banner and a chat turn on a 1920 x 1080 monitor, photographed; text moving up, photographed. Done after M8 was started, at Tim Ellis's word. The drawing rewritten 11 Dec 2026 (all the text painted again in memory order when it moves up), and seen on the monitor |
| M9 | Documentation and release | Documentation: this guide, the root `README.md`, `LICENSE`, [CARD.md](CARD.md) cut to four steps, [CARD-INTERNALS.md](CARD-INTERNALS.md), and `make model`, `make parts` and `make card` (16 Dec 2026, in the form of the Radxa fork's, at Tim Ellis's word). No card image is published: users fill the card themselves. Release: not done; the issue upstream is not opened |

## Log

**M0.** Oracle built, model exported, references and kernel vectors recorded, hello image booted in QEMU. Found: QEMU 8.2.2 `virt` has one PL011; PSCI is `hvc` when entered at EL1 and `smc` at EL2.

**M1.** `docs/DESIGN.md` reviewed. D1 to D8 accepted; D9 added: cores are discovered from the device tree and started as upstream does.

**M2.** Engine ported: `math.s`, `matmul.s`, `tokenizer.s`, `transformer.s`, and the pool half of `smp.s`. The shipped `sdot` kernel gives the same bytes as the verification kernel on the real model.

**M3.** Platform written: `boot.s`, `fdt.s`, `drivers.s`, `runtime.s`, bring-up in `smp.s`, `kernel.s`. First boot under KVM came up with 4 of 4 cores and the oracle's tokens.

**M4.** `serial.s` and `tools/llmserial.py` written; the chat turn in `kernel.s` became `generate`, one loop for both ports. The protocol suite (`make test-serial`) passed on its first full run. Two things were settled beyond the design as reviewed: an ERROR can arrive in the middle of a TOKEN stream (for a frame the host should not have sent), and a request cancelled during prefill leaves the conversation untouched. The soak ran on the real model, not a synthetic one: 1,000 requests take under three minutes.

**Rule 2 reworded (9 Dec 2026).** Decided by Tim Ellis while working on the Radxa ZERO 3W fork of this tree, and brought here at his word: the image is "as minimal as possible to enable optimum performance without losing quality". The 40 KB budget and the per-file lines are gone from `docs/PLAN.md`, `docs/DESIGN.md`, this file and `make size`; the per-file figures stay as estimates. No code changed.

**Per-device arithmetic (9 Dec 2026).** Decided by Tim Ellis: "we are doing per-device optimisations, so our own kernel for this build is fine". Rule 3 keeps one board and one model format, and the shipped image's arithmetic may be the Pi 5's own. The Radxa fork's speed work (the batched prompt, the row kernel, the two-stage output layer, row-scaled weights) is a candidate for M8, each piece measured on the Cortex-A76 and decided with its bytes and its effect on the replies. It is not in this tree.

**Back from the Radxa fork; ready for the bench (9 Dec 2026).** No hardware run.

*What the fork changed in the files the two trees share, sorted.* Brought here: the protocol suite over a real wire (`tests/protocol.py --port DEV [--baud N]`, for a Pi already at its prompt with `threads=4 max_tokens=5`), and the case that failed on the Radxa's wire before its receive was hardened, the largest GENERATE sent during a generation. In QEMU, which drops no byte, this tree passes it. Not brought: the speed work (above); the interrupt-fed receive (below); a `/memory` node without an address in its name and RAM that lies where devices are mapped, both the Radxa's, neither the Pi's by its device tree.

*The facts table against the device tree.* `bcm2712-rpi-5-b.dtb` from raspberrypi/firmware at `c9b4ab934a90` (2 Dec 2026), SHA-256 `5dc2627a...6945`, kept outside the repository. Hardware has not confirmed any of it.

| Fact in the plan | Device tree |
| --- | --- |
| Console PL011 at `0x10_7D00_1000` | `/soc@107c000000/serial@7d001000`, the bus at `0x10_0000_0000`: agrees. `stdout-path` is this port at 115200. Its clock is fixed at 9,216,000 Hz |
| Header UART, RP1 UART0 at `0x1F_0003_0000` | `rp1/serial@30000` at `0xc0_4003_0000`, RP1 at PCI address 0, PCI memory at `0x1F_0000_0000`: agrees. The node is `disabled` in the file and its clock is one of RP1's own, with no rate given: 48 MHz stays a claim |
| PSCI over SMC, `CPU_ON` target `core << 8` | `method = "smc"`; the cores' `reg` are 0, `0x100`, `0x200`, `0x300`: agrees |
| Mailbox at `0x10_7C01_3880` | `mailbox@7c013880`: agrees |
| SD controller at `0x10_00FF_F000` | `mmc@fff000`, alias `mmc0`: agrees |
| RAM | `/memory@0` holds a placeholder (640 MiB); the firmware writes the real ranges. `atf@0` reserves the first 512 KiB |

*For M8's receive hardening.* The interrupt controller is a GIC-400, not the GICv3 of the Radxa and of the QEMU tests there, and the header UART's interrupt is RP1's, which reaches the cores as a PCIe message. The fork's ring would need both written again. The same UART has hardware flow control on GPIO 16 (CTS, pin 36) and GPIO 17 (RTS, pin 11): two more wires and a few register writes. The plan asks for whichever costs fewer bytes, and by this reading that is RTS/CTS.

*For the card.* `sdcard/config.txt` (the plan's five lines), `sdcard/cmdline.txt` (`threads=4`) and `tools/mksd.sh MOUNTPOINT DTB [MODEL]`, which copies the image as `kernel_2712.img`, the two text files, the device tree and optionally the model into a mounted volume, and refuses a path that is not a mount point. `make BOARD=rpi5` builds, 12,948 bytes: the image has no Pi-only code yet, and M5's first-light prints are still to write.

**The first-light probe; one card for both boards (9 Dec 2026).** No hardware run yet.

*The probe.* `tests/probe.s`, built by `make BOARD=rpi5 probe` (5,336 bytes), is linked behind the image's own `boot.s`, `fdt.s`, `drivers.s`, `runtime.s` and `smp.s` in place of the program. It prints the level entered at, MIDR, the counter's rate, where the image and the device tree lie, RAM, the ranges to avoid, the arena, bootargs, the initrd and its CRC-32, and the cores PSCI started; on the Pi also the firmware's answers through the mailbox (firmware and board revision, memory, temperature, the ARM clock set, measured and its limits) and both UARTs' registers as the firmware left them, from which the header UART's clock follows. Then it makes the header UART a second console and echoes; `m ADDR` reads four words, `r` resets. For it `boot.s` hands `kernel_main` the level it was entered at, in a register `el1` already loaded: no bytes, the image is still 12,948. It is not part of the image and goes when the bench no longer needs it.

In QEMU: entered at EL2 on an emulated Cortex-A76 and at EL1 under KVM, 4 of 4 cores, the initrd's CRC-32 `2e1495b4` equal to the model file's, echo, `m` and `r` as written. The mailbox and the RP1 reads exist only in the Pi build and have run nowhere.

*The card.* The Radxa fork's test card is not reflashed: its one FAT32 partition already holds `model.asmbin`, byte for byte this tree's model, and 15 MiB were free. `tools/mksd.sh` added `kernel_2712.img` (the probe), `config.txt`, `cmdline.txt` and `bcm2712-rpi-5-b.dtb` beside the Radxa's files, which are untouched. Whether the Pi's boot loader reads a GPT card is not in Raspberry Pi's documentation as read; the first power-on answers it.

*Gate G1, option A, in the first boot.* `config.txt` carries `initramfs model.asmbin followkernel`. If the firmware loads 614 MiB and names it in the device tree, the probe's CRC-32 says whether it arrived whole.

*Logging.* `tools/console.py PORT LOG CMDFILE`, the fork's bench console without its U-Boot handling, at 115,200 baud.

**First power-on (9 Dec 2026).** Log: `tests/logs/2026-12-09-pi5-first-power-on.log`. Raspberry Pi 5, board revision `e04171` (16 GB), boot loader `2bb2ae64` of 10 Mar 2025, BL31 v2.6-240-gfc45bc492. The card as staged above; the probe as committed in `70134af`.

| Fact | On the board |
| --- | --- |
| The Radxa fork's GPT card | The boot loader reads it: one FAT32 partition, `config.txt` found |
| Entry | `kernel_2712.img` loaded at `0x200000`, entered at EL2 behind BL31, the device tree (`0x08a42400`) in `x0` |
| Cores | MIDR `0x414fd0b1` (Cortex-A76 r4p1); PSCI over SMC; 4 of 4 online |
| Counter | 54,000,000 Hz |
| RAM | Three ranges: 0 to `0x3fc00000`, 1 to 4 GiB, 4 to 16 GiB. The arena takes the last, 12 GiB |
| Gate G1, option A | **Works.** The firmware loaded `model.asmbin` to `0x08a56000`, all 643,469,504 bytes, CRC-32 `2e1495b4` as the file's. It took 26.7 s (23 MiB/s, the card at 50 MHz); the probe's first line came 41 s after power-on |
| Bootargs | The firmware's own eleven words, then ours (`threads=4`); none of theirs is a key of ours |
| Console PL011 at `0x10_7D00_1000` | Confirmed. Divisor 24 at 115200: its clock is 44,236,800 Hz, not the 9,216,000 Hz of the tree on the card. The image keeps the firmware's divisor, so nothing changes |
| Mailbox at `0x10_7C01_3880` | Confirmed, with the buffer's physical address as it is. Board revision `e04171`; ARM memory 0 to `0x3fc00000`; 24.1 C; ARM clock: 1,500,000,000 Hz as set, 2,400,033,792 measured, limits 1.5 and 2.4 GHz |
| Header UART, RP1 UART0 at `0x1F_0003_0000` | **Does not answer.** Every register reads `0xdeadbeef`, with `enable_rp1_uart=1` and `pciex4_reset=0` in `config.txt` |

Two things to look at in the mailbox: the first request sent (firmware revision) came back with nothing written, and "board model" came back with the firmware's error bit.

The probe then hung: it made the header UART a second console and waited for that UART to take a character, which a register reading `0xdeadbeef` never reports. The probe now leaves a UART that reads so alone, and has `w ADDR VALUE` and `u` for bringing it up by hand.

**The development loader (9 Dec 2026).** D10 in `docs/DESIGN.md`. `tests/loader.s`, 456 bytes, built by `make BOARD=rpi5 loader`; `tools/console.py` sends an image with `!load FILE`. In QEMU on an emulated Cortex-A76 entered at EL2: the probe sent and run, reset, then the image sent and at its prompt with the model, 4 cores. Not yet on the board.

**The loader on the board; the header UART found; first tokens (10 Dec 2026).** Log: `tests/logs/2026-12-09-pi5-loader.log`.

*The loader.* On the card as `kernel_2712.img`. It took the probe (8,280 bytes) and the image over the debug cable and each started as from the firmware, 2 MiB higher. `r` in the probe resets through PSCI and the board is back at the loader 41 s later, so a new image needs no hand on the board.

*The mailbox, corrected.* Answers were sometimes read as the request unchanged (once the first, once the first three). A load run ahead of the wait loop had brought the buffer's line back into the cache before the firmware wrote to it. The probe now drops the line again after the answer arrives, and every request is answered: firmware revision `67cf1d0d`. "Board model" is refused by this firmware (`0x80000001`).

*The header UART, corrected.* With `pciex4_reset=0` the bridge to RP1 is as the boot loader left it: its window maps PCI `0x8000_0000` at `0x1C_0000_0000`, where Linux, by the device tree, would put RP1 at `0x1F_0000_0000`. The bridge answers a read outside the window with `0xdeaddead`. At `0x1C_0000_0000`: RP1's chip ID `0x20001927`; UART0 at `0x1C_0003_0000` with a PL011's ID, set to 115200 by a divisor of 27 8/64, so its clock is 50 MHz and not the plan's 48; GPIO 14 and 15 already switched to it. `board.inc` now has both. The probe made it a second console. Not yet done: an echo seen on its pins (the one cable is on the debug connector).

*First tokens.* The image as built (12,948 bytes, the reference `sdot` kernel), sent through the loader: banner with 4 of 4 cores, a 12,288 MiB arena and the model. `/bench` answered in sensible English: prompt 25 tokens at 14.68 tok/s, reply 53 tokens at 10.46 tok/s on 4 cores. Nothing is tuned and the reply is not yet compared with the oracle. The firmware reports the cores' clock as 1.5 GHz set and 2.4 GHz measured.

*The probe* now reports a trap and goes on, and sets the board's watchdog (16 s, fed while it waits) so that a hang ends in a reset. The watchdog has not yet had to fire.

**M6: parity on the board (10 Dec 2026).** Logs: `tests/logs/2026-12-10-pi5-parity-exact.log` and `-sdot.log`. Board and firmware as at the first power-on; a heat sink, no fan; the firmware read 40 to 41 C at each boot.

*Bootargs over the cable.* `tests/shim.s` (200 bytes, built with the loader) is sent in front of an image: it writes the wanted bootargs over the end of the device tree's own, moves the image 2 MiB up and enters it. `tests/hw.py` drives a run per prompt as `tests/qemu.py` does a boot: reset to the loader, send shim, bootargs and image, compare the console with the reference. In QEMU under KVM all five prompts pass through it. KVM also caught what emulation had let through: the shim's first form loaded eight bytes at an unaligned address, which faults with the MMU off.

*Result.* All five prompts, at 4 threads, byte for byte the oracle's prompt tokens, reply text and reply tokens: first the verification build (13,108 bytes), then the shipped image (12,948 bytes).

| Prompt | Verification build, prompt and decode tok/s | Shipped build |
| --- | --- | --- |
| phase1-cache-64 | 14.94, 10.95 | 14.82, 10.87 |
| en-concise-64 | 14.93, 10.83 | 14.82, 10.74 |
| ru-utf8-64 | 14.95, 10.95 | 14.87, 10.87 |
| logic-math-96 | 14.93, 10.81 | 14.85, 10.73 |
| think-mode-192 | 14.90, 10.65 | 14.86, 10.57 |

The two kernels run at the same rate, so the arithmetic of the dot product is not what holds the rate down. Nothing is tuned yet.

**Performance is next (10 Dec 2026).** Tim Ellis, on these rates: "bit slow then. this needs to be properly optimised for this arm variant, its cache, its ram layout, neon and so on. everything." M8's performance work starts now, ahead of M7.

**M8: the clock, and what holds the rate down (10 Dec 2026).** Logs: `tests/logs/2026-12-10-pi5-measure.log` (the probe), `2026-12-10-pi5-clock.log` (the image). The probe gained `c` (the boot core's clock from a timed chain of additions), `b BASE GAP LEN N` (N cores each reading LEN bytes, GAP apart), `f HZ` and `t`.

*The clock.* The cores run at 2,400 MHz for the first 60 s after power-on and at 1,500 MHz from then on: the firmware's `initial_turbo`, which leaves the rest to an operating system's governor. One mailbox request (set clock rate, the ARM clock, 2.4 GHz) brings 2,400 MHz back. The image now asks the firmware for the ARM clock's limit and sets it, at boot, and the banner shows the result (`clock : 2400 MHz`). `mbox` moved from the probe to `drivers.s`. Cost: 240 bytes, Pi build only (13,188). The five parity prompts match with it, at the rates of the first runs, which had all fallen inside the first minute.

*Memory, one core.* A core reading 64 MiB with 64-byte loads: 13.6 GiB/s at 2,400 MHz, 10.2 GiB/s at 1,500 MHz.

*Memory, more cores.* All at 2,400 MHz, the total of all streams:

| Streams | GiB/s |
| --- | --- |
| 1 | 13.6 |
| 2, 3, 4, each 128 MiB after the last | 10.5, 8.4, 7.3 |
| 2, 128 MiB plus 4 KiB to 2 MiB apart (ten gaps) | 10.6 to 10.7, no pattern |
| 2, 3, 4, each 1 GiB after the last | 10.7, 11.3, 10.9 |
| 4, each 2 GiB after the last (4, 6, 8, 10 GiB) | 13.6 |
| 2 and 3, each 4 GiB after the last | 13.7, 13.6 |

So the memory gives 13.6 GiB/s in all, to one stream or to several, as long as no two streams lie in the same 2 GiB of addresses (counted from an even GiB); streams that share 2 GiB get in each other's way, four of them down to 7.3. The image's four cores read their quarters of each matrix a few MiB apart: a decode step reads about 635 MB of weights and runs at 10.9 tok/s, 6.4 GiB/s. That is the limit the image is at now, at either clock (decode was 10.46 tok/s at 1,500 MHz), and the arithmetic is not: the verification kernel runs at the same rate.

Measured after the clock had fallen, every pair of streams gave 10.2 GiB/s wherever they lay; those lines of the log are not in the table.

*Next.* Each core its own copy of the weights, 2 GiB from the next.

**M8: each core its own copy of the weights (10 Dec 2026).** Log: `tests/logs/2026-12-10-pi5-copies.log`.

At boot `mem_copies` (`runtime.s`) copies the model three times, the first 2 GiB after the firmware's and so on (`COPIES`, `COPY_GAP` in `board.inc`), and keeps the arena off the copies. In a matmul thread `t` of 1 to 3 takes its rows from copy `t` (`g_gap`, six instructions in the pool's `share`); thread 0, the embedding and the norms read the firmware's. The arithmetic and the order of everything are as they were.

| On the board, 4 cores, 2,400 MHz | Before | With the copies |
| --- | --- | --- |
| Prompt, tok/s (five prompts) | 14.82 to 14.88 | 26.91 to 27.12 |
| Decode, tok/s | 10.59 to 10.88 | 18.45 to 19.37 |
| Parity prompts against the oracle | Match | Match, all five |

Decode now reads about 11.4 GiB/s of weights, of the 13.6 the memory gives.

*What it costs.* 312 bytes of image (13,500 for the Pi). 1.84 GiB of RAM: the arena is 9,488 MiB where it was 12,288. Start-up: not timed by itself; a whole run (send, boot, the prompt) is shorter by what the generation gained less about 0.3 s.

*Where it does not apply.* If a copy would not lie in free RAM, none is made and every core reads the firmware's, as before. That is every Pi 5 with 4 GB or less. The 2 GiB figure is measured on this one 16 GB board; an 8 GB board would make the copies and has not been measured.

*In QEMU* the copies follow the model 640 MiB apart, so the same code runs in every test; the tests give QEMU 4 GiB where they gave 2. `make test`, `test-qemu` and `test-serial` pass.

*Next, in the order of what they should give.* The output layer in two stages (a decode step then reads about a quarter less); the prompt in batches (one pass over the weights for many tokens, which the memory no longer bounds); then the kernel itself for the Cortex-A76.

**M8: the prompt in batches (10 Dec 2026).** Log: `tests/logs/2026-12-10-pi5-batch8.log`.

The Radxa fork's `forward_n`, as it stood there at `501a1a1`, brought over whole: up to eight prompt tokens go through the layers together, each matrix is read once, 8 KiB of rows at a time, and every token's vector uses the rows while they are in the L1 cache. Each token's arithmetic is unchanged. The change applied to this tree as it was, but for one place in the pool where the copies' six instructions sit.

| On the board, 4 cores, 2,400 MHz | Before | In batches of 8 |
| --- | --- | --- |
| Prompt, tok/s (five prompts, 18 to 39 tokens) | 26.91 to 27.12 | 79.80 to 87.18 |
| Decode, tok/s | 18.45 to 19.37 | 18.42 to 19.34 |
| Parity prompts against the oracle | Match | Match, all five |

Cost: 624 bytes (the Pi image is 14,124). `make test`, `test-qemu` and `test-serial` pass. The batch size and the 8 KiB are the Cortex-A55's from the fork, not yet tried otherwise here.

**M8: the batch at 32 (10 Dec 2026).** Log: `tests/logs/2026-12-10-pi5-batch-sweep.log`. Two prompts of 34 and 39 tokens, tok/s for the prompt:

| Batch, rows at a time | 34 tokens | 39 tokens |
| --- | --- | --- |
| 8, 8 KiB | 83.43 | 87.18 |
| 16, 8 KiB | 88.67 | 91.94 |
| 32, 8 KiB (kept) | 90.40 | 93.95 |
| 32, 16 KiB | 90.78 | 93.80 |
| 32, 32 KiB | 90.38 | 92.84 |

Decode and the replies were the same in every run. The batch is 32; the rows stay 8 KiB at a time, since more made no difference. Neither moves the rate much: in batches the prompt is no longer held by memory (it reads under 2 GiB/s of weights) but by the kernel's arithmetic, about 4 weights a cycle a core where `sdot` alone could do several times that. The kernel for the Cortex-A76 is the next piece. `make test`, `test-qemu` and `test-serial` pass at 32.

**M8: the kernel for the Cortex-A76 (10 Dec 2026).** Logs: `tests/logs/2026-12-10-pi5-threads.log`, `-pi5-kbench.log`, `-pi5-kernel.log`, `-pi5-kernel-a76.log`. Every form below gives the oracle's bytes; the kernel vectors pass natively and under `-cpu cortex-a76`.

Where the time was, from the same image on 1, 2 and 4 cores (tok/s):

| Cores | Prompt | Decode |
| --- | --- | --- |
| 1 | 28.0 | 18.4 |
| 2 | 53.5 | 20.0 |
| 4 | 92 | 19.3 |

Decode does not scale: one core already takes weights from memory at the rate all four share (13.6 GiB/s), so decode gains only from reading fewer bytes. The prompt scales, so its limit is the kernel's arithmetic.

`tests/kbench.s` (`make BOARD=rpi5 kbench`, `tests/kbench.py`) times `matmul_range` alone on one core, and sixteen of one instruction in a loop. On this core, cycles for sixteen:

| Instruction | Cycles | |
| --- | --- | --- |
| `sdot`, `fsub`, `fmla`, `fmul`, `add`, `mov` | 8 | two a cycle |
| `scvtf` of four lanes, `fcvtl` | 32 | one in two cycles, on one pipe |
| `movi #0` | 5 | free |
| `ldr q` | 8 | two a cycle |
| `ldp q, q` | 22.4 | 1.4 cycles each |
| `ld1` of two, of four registers | 16, 32 | two registers a cycle |
| `dup` from a general register | 16 | |

The kernel converted eight times for 128 weights: 16 cycles of the one pipe. Now each `sdot` adds onto the bits of 1.5 x 2^23, which reads as that float plus the sum, and one `fsub` leaves the float `scvtf` gave. The loads are `ldr` and `ld1`, and a group's eight `fmla` follow its four blocks. Cycles for 128 weights, one core:

| Case | Before | After |
| --- | --- | --- |
| K 1024, in the cache, one vector | 22.9 | 19.4 |
| K 3072, in the cache, one vector | 21.3 | 17.8 |
| K 1024, in the cache, 32 vectors | 22.4 | 19.3 |
| K 1024, from memory, one vector | 23.8 | 22.6 |
| K 1024, from memory, 32 vectors | 23.2 | 20.2 |

Loads with nothing else take 10.4; what is left above that is 26 loads and 27 vector operations a group and some 20 cycles a row for the sums. Tried and dropped, none faster: the start value by `mov`, by `dup`, by `movi` and an integer `add`; `ld1` for the weights; no prefetch (decode from memory 32 cycles, not 23); the vectors packed K + K/8 bytes apart in `g_xq` is kept, it costs nothing and showed no gain.

On the board, 4 cores: prompt 98.0 to 106.2 tok/s (was 90 to 94), decode 18.6 to 19.6; one core 32.1 (was 28.0). The five parity prompts match. `make test`, `test-qemu`, `test-serial` pass. Image 14,124 to 14,332 bytes: 160 in `matmul.o`, 64 of them the start values.

The bench image hung the board once: it asked for the reset before reading the device tree, so PSCI went by `hvc` and not `smc`. It now reads the tree first, and a trap or 16 s in one line resets the board.

**M8: SiLU and the quantising on every core (10 Dec 2026).** Log: `tests/logs/2026-12-10-pi5-silu-quant.log`. From the Radxa fork (its commit ace5c3c): each is a job for the pool, where it ran on the calling core alone; `quant_x` takes a range of blocks. The arithmetic per value is unchanged. Prompt 102.2 to 111.2 tok/s (was 98.0 to 106.2), decode 18.8 to 19.8 (was 18.6 to 19.6); the five parity prompts match; all three suites pass. Image 14,332 to 14,396 bytes.

**M8: attention walks the cache once for a kv head's query heads (10 Dec 2026).** Log: `tests/logs/2026-12-10-pi5-attn-walk.log`. From the Radxa fork (its commit 6dc8329): the pool splits attention by kv head and the two query heads that share it take each position together. Each head's arithmetic and order are unchanged. The five parity prompts match, decode 19.4 to 20.2 tok/s (was 18.8 to 19.8). A 1000-token reply, the same tokens from both images: 15.57 tok/s against 13.23. All three suites pass. Image 14,396 to 14,460 bytes.

A long reply is still a quarter slower than a short one: at position 500 a token reads some 110 MB of keys and values on top of 635 MB of weights.

**M8: the output layer in two stages (10 Dec 2026).** Log: `tests/logs/2026-12-10-pi5-head2.log`. Decision D12, at Tim Ellis's word. `engine/head2.s` is the Radxa fork's (its commit b31683d), with `matmul_list` and `dequant_x` written for this kernel. What is this board's: each core's share of the coarse copy lies 2 GiB after the last, as its copy of the weights does. `mem_copies` takes the room wanted after each copy, 87 MiB here, and puts the first after the model, past anything in the way (in QEMU the device tree is there); `g_room` tells `model_init` where. Where the copies do not fit the coarse copy comes from the arena in one piece.

| | Prompt tok/s | Decode tok/s |
| --- | --- | --- |
| Before, five prompts | 103.4 to 111.8 | 19.4 to 20.2 |
| Two stages | 105.0 to 113.9 | 21.5 to 22.2 |

The five parity prompts match. `make test` (with `tests/head2.py`: 126 cases against the kernel's logits, both kernels, natively and under `-cpu cortex-a76`), `test-qemu` and `test-serial` pass; QEMU with 4 GiB makes the copies and rooms, with 3 GiB neither, the same tokens. Arena on the board 9,405 MiB. Image 14,460 to 18,172 bytes: `head2.o` 2,952, `smp.o` +224, `matmul.o` +212, `runtime.o` +152, `transformer.o` +88, `kernel.o` +60.

The same image by cores, one prompt: 1 core 21.3 tok/s decode, 2 cores 23.2, 3 cores 22.8, 4 cores 22.0. Decode is the memory's rate; more cores than two add nothing to it and cost a little.

`tests/protocol.py`'s BUSY check was a race that faster decode exposed (the generation it interrupts now runs 200 tokens, not 40); it failed 3 times in 12 before this change too.

**M8: a single vector's rows on the calling core (10 Dec 2026).** Log: `tests/logs/2026-12-10-pi5-one-threads.log`. One core takes weights from memory at the rate the four share, so a decoded token's matmuls gain nothing from the pool. Tried as a limit in `share`, one prompt of 96 and one of 192 tokens, decode tok/s: all four cores 22.02 and 21.54, three 22.44 and 21.94, two 22.72 and 22.26, one 22.73 and 22.28. The same limit on the quantising of a single vector changed nothing (22.64 and 22.16) and was dropped. Kept as the plain form: `par_matmul` calls `matmul_range` itself when there is one vector. Five prompts: decode 22.3 to 22.9 tok/s (was 21.5 to 22.2), prompt 105.4 to 113.8; they match. A 1000-token reply 17.02 tok/s (15.57 before the two-stage output layer), the same tokens. All three suites pass. Image 18,172 bytes still (`smp.o` +28, taken up by alignment).

With all its other jobs still on four cores the image decodes at 23.1 tok/s when only two or three cores are started (`threads=2`, `3`), so the fourth core costs about 2% somewhere. Not found yet.

**M8: idle cores sleep in wfe (10 Dec 2026).** Log: `tests/logs/2026-12-10-pi5-wfe.log`. From the Radxa fork (its commit 1740c1e): a worker with no job waits in `wfe`; `run` and `smp_stop` send `sev` after bumping the generation. Run with Tim Ellis at the board, since a lost wake-up would have hung it: none was. Five prompts match, decode 22.3 to 22.9 tok/s and prompt 105.3 to 113.9, as before; a 1000-token reply 17.01 tok/s, the same tokens. With a single token's matmuls on one core the other three now sleep through most of a decode step. All three suites pass (QEMU cannot show a lost wake-up: it does not sleep in `wfe`). Image 18,172 bytes.

**M8: a single token's attention on the calling core (10 Dec 2026).** Log: `tests/logs/2026-12-10-pi5-attn-one.log`. The keys and values of every head lie together in the arena, inside one 2 GiB, where four cores reading get about half of what one does (D11's measurement), and a long reply's attention is those reads. `par_attn` takes the number of tokens in the forward pass: one, and the calling core does every head; a batch, and the pool does, since there it is arithmetic.

| | Prompt tok/s | Decode tok/s | 1000-token reply |
| --- | --- | --- | --- |
| The pool, always (before) | 105.3 to 113.9 | 22.3 to 22.9 | 17.01 |
| The calling core, always | 108.4, 110.4 (two prompts; they were 112.1, 112.5) | 23.15, 22.73 | 18.11 |
| The calling core for one token (kept) | 105.4 to 114.3 | 22.8 to 23.3 | 18.12 |

The five parity prompts match and the long reply's tokens are the same. All three suites pass. Image 18,172 to 18,236 bytes.

**M8: the row's sums in line (10 Dec 2026).** Logs: `tests/logs/2026-12-10-pi5-kbench.log`, `-pi5-rows-inline.log`. `rows` called three small routines a row (clear, sum, NaN sign). In line, with the NaN sign by `csel`: K 1024 in the cache 19.3 to 18.8 cycles for 128 weights, about 6 cycles a row; K 3072 17.8 to 17.7. Five prompts: 106.2 to 115.2 tok/s (was 105.4 to 114.3), decode as before; they match. `matmul.o` +64 bytes, image 18,300.

**M8: attention in blocks of positions, a batch at a time (10 Dec 2026).** Logs: `tests/logs/2026-12-10-pi5-batch-sweep2.log`, `-pi5-long-prompt.log`, `-pi5-attn-blocks.log`. The five parity prompts are 34 to 39 tokens. A typed one of 196 tokens (after a first turn, positions 33 to 228) ran at 86 tok/s where they ran at 108 to 115, and the extra time for a token did not fall with cores:

| Cores | 39 tokens, ms a token | 196 tokens, ms a token | Extra |
| --- | --- | --- | --- |
| 1 | 30.6 | 33.4 | 2.8 |
| 2 | 15.7 | 17.4 | 1.7 |
| 4 | 8.8 | 11.7 | 2.8 |

Attention was done a token at a time, and each token walked the whole layer's keys and values: 8 KiB a position, 1.9 MiB at 229 positions, more than a core's 512 KiB and about all of the shared 2 MiB. A batch of 32 pulled that through the caches 32 times a layer, from memory inside one 2 GiB, where four cores get half of what one does. Now `attn_range` takes the batch's tokens as one job and walks a kv head's cache 32 positions (16 KiB) at a time, doing every token's scores on the block before the next block, then the softmaxes, then the outputs the same way. The sums are in the same order for every token, so nothing changes in the arithmetic.

| On the board, 4 cores | Before | In blocks |
| --- | --- | --- |
| 196 tokens typed, prompt tok/s | 85.81 | 108.56 |
| Five prompts, prompt tok/s | 106.2 to 115.2 | 107.6 to 116.6 |
| Five prompts, decode tok/s | 22.8 to 23.3 | 22.7 to 23.2 |

The replies are the same tokens. Batch size, tried again first with the same long prompt: 32, 48 and 64 gave 85.81, 85.97 and 86.14 tok/s; 40 and more helped the 34- and 39-token prompts (115.9 from 107.8 and 113.2) only because they then fit one pass, so the batch stays 32. A device-tree prompt cannot be longer than the firmware's own bootargs (the shim prints `!`), so the long one is typed at the chat prompt. All three suites pass. `transformer.o` +76 bytes, `smp.o` +8 (the token count through the pool); image 18,364.

**M8: a prompt split evenly over its passes; the batch at 48 (10 Dec 2026).** Logs: `tests/logs/2026-12-10-pi5-batch-sweep3.log`, `-pi5-even-split.log`. A pass of a few tokens still reads all the weights, about 40 ms where a token in a full pass costs 8.5: at 32 a 34-token prompt went 32 + 2 and lost 22 ms to the 2. `forward_n` now takes an even share of what is left for each pass (34 is 17 + 17). Prompt tok/s on the board, 4 cores:

| Batch | 34 tokens | 33 tokens | 39 tokens | 196 typed |
| --- | --- | --- | --- | --- |
| 32, as before | 109.29 | 107.63 | 115.59 | 108.56 |
| 32, even | 115.81 | 115.64 | 116.20 | 108.91 |
| 48, even (kept) | 117.58 | 117.71 | 117.67 | 109.29 |
| 64, even | 117.77 | | 117.82 | 108.82 |
| 48 and 64 uneven, for comparison | 117.65, 117.68 | | 117.94, 117.89 | 108.61, 107.50 |

Decode and the replies were the same in every run. All three suites pass at 48. `transformer.o` +16 bytes, taken up by alignment: image 18,364 still; the batch itself is no bytes of image, 55 KiB more of quantised vectors in .bss and 16 more rows in the arena.

**M8: attention's arithmetic two heads at a time (10 Dec 2026).** Logs: `tests/logs/2026-12-10-pi5-kbench.log`, `-pi5-attn-pairs.log`. On the bench a 128-float `dot_f32` took 53.4 cycles and a `saxpy_f32` 51.0, so a position cost a pair of query heads about 210 cycles plus the calls. The saxpy was at what the core's two load and store address units allow (four loads and two stores for eight floats); the dot product loaded each row of k once for each head. Replaced by two kernels that take a block of positions for the two query heads of a kv head:

- `dot2_f32`: a row of k is loaded once for both heads; each dot product keeps upstream's eight accumulators and order of sums. 69.1 cycles a position for the two heads (was 107).
- `saxpy2_f32`: 32 floats of each head's output stay in registers while the block's rows are added, so a row costs loads and multiply-adds and no stores; an element still takes the rows in order. 34.4 cycles a position for the two (was 102).

Both pass the oracle's 500 cases each (`tests/kt.s` gives both heads the same input). `model_init` refuses a model whose query heads to a kv head are an odd number.

| On the board, 4 cores | Before | Two heads at a time |
| --- | --- | --- |
| 196 tokens typed, prompt tok/s | 109.29 | 110.90 |
| The same after an 800-token reply (context 1,669 at the end) | 62.25 | 68.83 |
| 1000-token reply, tok/s | 17.94 | 18.28 |
| Five prompts, prompt and decode tok/s | 114.1 to 117.7, 22.7 to 23.2 | 113.7 to 117.3, 22.8 to 23.3 |

The replies are the same tokens in every case. Tried on top and dropped: `ld1` of two registers with post-index for the dot product's loads (80 cycles a position, not 69); `prfm` ahead in both kernels (the 1000-token reply 17.41, short decode 22.6 from 23.3); blocks of 8 and of 128 positions (the 1000-token reply 17.84 and 17.79, against 18.28 at 32). A decoded token's attention at a long context now waits on its keys and values from memory, 8 KiB a position in each layer; the prompt's at context 1,600 is still about 40% of its time, part of it the softmax. All three suites pass. `matmul.o` +384 bytes, `transformer.o` +8; image 18,748.

**M8: where the time goes now (10 Dec 2026).** Logs: `tests/logs/2026-12-10-pi5-profile.log`, `-pi5-kbench.log`. A build with a timer read after each part of `forward_n` (not kept), 4 cores. Milliseconds a token:

| Part | Decode, 192 tokens to context 212 | Prompt, 38 tokens | Prompt, 196 tokens at 33 to 228 |
| --- | --- | --- | --- |
| q, k, v matmul | 9.2 | 2.0 | 2.1 |
| Norms, rotation, cache write (one core) | 0.1 | 0.2 | 0.2 |
| Attention | 3.4 | 0.3 | 1.1 |
| Output matmul | 4.6 | 1.1 | 1.1 |
| Gate and up matmul | 13.7 | 3.0 | 3.2 |
| SiLU | 0.2 | 0.2 | 0.2 |
| Down matmul | 7.0 | 1.5 | 1.6 |
| Output layer | 6.9 | | |

The prompt columns have three single-token passes taken out at the decode column's rates (the reply's one token and the turn's end go through the layers too); the long prompt's are as measured, about 0.6 ms a token high for the same reason.

- **Decode is the memory.** Each matmul reads its weights at 13.4 to 13.7 GB/s, which is what one core gets from this board's memory, and four cores get no more (D11). The output layer's 6.9 ms is its 86 MB coarse copy at about that rate. Attention's 3.4 ms at a context near 115 is the layers' keys and values, 26 MB, come back from memory for every token, since 600 MB of weights pass through the caches between two visits to a layer. Exact Q8 decode can gain only by reading fewer bytes: a coarser first pass of the output layer, or keys and values in fewer bits. Neither is tried; both change a format, and the second the arithmetic.
- **The prompt is the kernel.** The four matmuls are 89% of a short prompt, at 20.7 to 22.0 cycles for 128 weights and a vector across the four cores, where one core on the bench takes 19.7 from memory. The kernel's 26 vector operations a group are 13.5 cycles at two a cycle; it runs at about 16 plus the row's sums. Timing probes on the bench (wrong results, timing only), cycles for 128 weights, K 1024 and K 3072 in the cache, then a batch from memory: as kept 18.9, 17.7, 19.7; with no weight loads at all 17.8, 16.7, 18.1; with no loads of the float bits 17.5, 16.6, 18.3; with no prefetch 18.4, 17.3, 19.3 (and one vector from memory 32.4 against 22.6). So a kernel that shared the weight loads between two vectors would gain 3 to 4%, for a second path through the hottest code. Not built.
- What is left outside the matmuls in a prompt is about 0.6 ms a token of 8.5.

**M8: the prompt's parts outside the matmuls: tried, nothing kept (10 Dec 2026).** Logs: `tests/logs/2026-12-10-pi5-serial-parts.log`, `-pi5-exp8.log`, and the timing builds' runs added to `-pi5-profile.log`. The 0.6 ms a token above, taken apart with the timing build. Each row is one change on the image as kept; the 196-token typed prompt ran at 110.8 to 110.9 tok/s before, the five prompts at 113.7 to 117.3.

| Change | The part, ms a token (before) | 196-token prompt, tok/s | Five prompts, tok/s |
| --- | --- | --- | --- |
| Norms, rotation and cache write as a job a token; SiLU as one job for the batch | 0.24 (0.22) | 110.14 | 114.0 to 117.2 |
| Gate and up as jobs of their own, each core's SiLU on the values it wrote | SiLU 0.14 (0.17) | 110.37 | 113.4 to 116.8 |
| `dc zva` on a cache row before it is written | 0.26 | 110.22 | 114.0 to 117.3 |
| q, k and v as jobs of their own, the norms and rotation by head on the core that wrote them | 0.18 on 1 core, 0.15 on 2, 0.18 on 4 | 110.20 | 112.9 to 116.6 |
| `prfm pstl1keep` one position ahead of the cache write | 0.24 | 109.71 | 113.9 to 117.2 |
| The cache's rows one row apart from head to head | 0.21 | 110.74, 110.82 | 114.2 to 117.4 |
| The exponential for two vectors of four at a call, in SiLU and softmax | | 110.56, 110.70 (110.86, 110.84 the same hour) | 114.2 to 117.8 |

None is a gain that can be told from the run-to-run spread, so none is kept. What they showed:

- The norms, rotation and cache write are about 14,000 cycles a token and layer on one core: `rope_cs` 2,200, the 24 head norms 8,300, the rotation 1,600, the copy into the cache 3,200. Given to the pool by head, four cores took 13,700 cycles for it and spent 52,600 between them. Without the cache write it is 6,700 cycles on four cores and 8,600 on one: half the time is the stores into the key and value caches, and those do not divide between cores, zeroed, prefetched or moved apart.
- SiLU is not waiting on its exponential: the core already runs successive ones side by side. The two-vector form cost 128 bytes for nothing.

The image is as it was, 18,748 bytes.

**M8: a batch's rows two vectors at a time (10 Dec 2026).** Logs: `tests/logs/2026-12-10-pi5-kbench.log`, `-pi5-matmul-pairs.log`. The kernel the probes above pointed at. `rows2` takes a chunk's rows for two of the batch's vectors at once: each block of weights is loaded once and each group's scales converted once for both (`fcvtl` is one in two cycles here, like `scvtf`), and there is no prefetch. Each vector's operations and their order are `rows`' own, so the bytes are the same. An odd vector goes through `rows` first, which brings the chunk in with its prefetch; a single vector (decode) and a K not in whole 128s take `rows` as before. It needs v8 to v15 for the second vector's sums; `matmul_range` saves them. A second loop for the one arithmetic: D13.

On the bench, one core, cycles for 128 weights and a vector:

| | K 1024, 2048, 3072 in the cache, 32 vectors | K 1024, 3072 from memory, 32 vectors | One vector: in the cache (two sizes), from memory |
| --- | --- | --- | --- |
| Before | 18.8, 18.5, 18.9 | 19.7, 19.8 | 18.9, 17.7, 22.6 |
| Pairs (kept) | 16.8, 16.8, 17.1 | 17.7, 18.0 | 19.1, 17.8, 22.5 |
| Pairs, sums added after each block | 17.8, 17.7, 17.8 | 18.8, 18.8 | |
| Pairs, scales worked out after the first two blocks | 18.4, 18.2, 18.4 | 19.3, 19.4 | |
| Pairs, the operations grouped by kind | 16.9, 16.9, 17.1 | 17.8, 18.0 | |
| Pairs, chunk 4 KiB | 16.9, 17.9, 18.2 | 18.2, 19.2 | |
| Pairs, chunk 16 KiB (24 and 32 the same) | 16.8, 16.8, 17.0 | 17.1, 17.1 | |

On the board, 4 cores:

| | Before | Pairs |
| --- | --- | --- |
| Five prompts, prompt tok/s | 113.7 to 117.3 | 122.0 to 128.8 |
| Five prompts, decode tok/s | 22.8 to 23.3 | 22.8 to 23.3 |
| 196 tokens typed, prompt tok/s | 110.90 | 120.93 |
| The same after an 800-token reply (context 1,669) | 68.8 | 72.60 |
| 1000-token reply, tok/s | 18.28 | 18.26 |

The five prompts match the oracle and the typed prompts' and the long reply's tokens are the same as before. The 16 KiB chunk, better on one core, was not with four (five prompts 119.5 to 128.4, the long one 119.87), so the chunk stays 8 KiB; batches of 40 and 64 gave the long prompt 120.79 and 120.38 against 120.86 at 48. Also asked of the bench: `movi` of a value other than zero takes a vector pipe (16 in 8 cycles, where zero takes 5), so the float bits the sums start from stay loads. All three suites pass, the verification build included. `matmul.o` 1,964 to 2,660 bytes: 696 bytes for 8 to 10% of a prompt. Image 19,452.

**M8: softmax's largest value four at a time (10 Dec 2026).** Log: `tests/logs/2026-12-10-pi5-softmax-max.log`. `softmax` found its largest value as upstream does, one compare and select after another, each waiting on the last. With no NaN among the values the largest is the same number however it is found, so it is now `fmax` over four at a time; a NaN in the result sends it back to the one-by-one scan, whose order then decides. A zero of the other sign can come out, and `exp(x - max)` is the same bytes for either. It shows where attention is long:

| | Before | Now |
| --- | --- | --- |
| 1000-token reply, tok/s (twice each) | 18.26, 18.26 | 18.38, 18.38 |
| 196 tokens typed at context 1,473 to 1,668, prompt tok/s | 72.56 | 72.88 |
| 196 tokens typed at 33 to 228 | 120.93 | 121.22 |
| Five prompts, prompt and decode tok/s | 122.0 to 128.8, 22.8 to 23.3 | 122.2 to 128.8, 22.8 to 23.3 |

The same tokens in every case; the five prompts match the oracle. All three suites pass. `math.o` +52 bytes, image 19,516 (from 19,452).

**M8: the core's prefetcher settings: readable, not ours to change (10 Dec 2026).** Log: `tests/logs/2026-12-10-pi5-prefetcher.log`. The Cortex-A76 keeps them in `CPUECTLR_EL1` (S3_0_C15_C1_4). Read from the probe at EL1, with a command added for the purpose and not kept: `0x2000000960023000` on the boot core. By the r3p1 manual's field names (Arm 100798_0301; this core is r4p1, whose manual was not found, so bit 61 and the thresholds are read with that caution):

| Field | Value here | Meaning |
| --- | --- | --- |
| `PF_DIS` [15], `RPF_DIS` [5], `PF_STI_DIS` [8], `PF_STS_DIS` [7] | 0 | The data, region and both store prefetchers are on |
| `PF_SS_L2_DIST` [13:12] | 3 | Stride prefetch to L2 at its longest distance, 40 lines |
| `RPF_LO_CONF` [4], `RPF_PHIT_EN` [3] | 0 | The region prefetcher as reset |
| `PFT_LS`, `PFT_MM`, `PFT_IF` [41:36] | 0 | No prefetch hints sent on to the memory |
| `WS_THR_L2`, `L3`, `L4`, `DRAM` [25:18] | 0 each (the manual's reset is 1 each) | Runs of stores skip L1 after 256 bytes, L2 after 768, and go straight to memory after 64 KB: the shortest settings |
| `MXP_EN` [61] | 1 (reset 0) | Max-power throttling of the vector and load-store units is enabled, if the cluster's pin allows it. The bench shows no sign of it: `sdot`, `fmla` and loads each run at a steady two a cycle |

Writing it needs bit 1 of `ACTLR_EL2`, which is ours, and of `ACTLR_EL3`, which is the firmware's. With ours set, writing the register's own value back from EL1 did not trap to us: the core stopped in the firmware and the watchdog reset the board 16 s later. So the firmware (BL31 v2.6-240) keeps the register to itself and nothing here can be changed from the image. The only way in is a stage of our own at EL3 (`armstub=` in `config.txt`), which also means owning what BL31 does for us now, PSCI among it. Not started; Tim Ellis's decision. What it might buy is not known and cannot be measured from here: the prefetchers are already all on at full distance, and the fields left to try are the store thresholds (the cache writes, 0.2 ms of a prompt token's 8), the region prefetcher's training, and the hints to memory, the one that could touch decode.

**M8: a stage of our own at EL3, and what the core's settings are worth (10 Dec 2026).** Log: `tests/logs/2026-12-10-pi5-el3.log`. At Tim Ellis's word ("lets try EL3 and apply positive gains not at a loss of quality"). `tests/el3.s` (`make BOARD=rpi5 el3`, 4,096 bytes, 1 KB of it code) goes on the bench card as `el3.img` with `armstub=el3.img` in `config.txt`: the boot loader then starts all four cores in it at EL3, at address 0, in place of its own BL31. What that BL31 does was read from its source (Raspberry Pi's arm-trusted-firmware, branch `bcm2712`, commit fc45bc49, which is the `v2.6-240-gfc45bc492` the console used to name; kept in `llm.asm-refs/el3/`), and the stage does the same for a core: the EL3 registers, the workaround for erratum 1946160, `CPUECTLR` and `CLUSTERECTLR` at BL31's values, the local timer's prescaler, then the kernel at EL2. The other cores wait in `wfe`, and PSCI's CPU_ON, CPU_OFF, SYSTEM_RESET and SYSTEM_OFF are answered here. It differs in two things: `ACTLR_EL3` lets EL2 and EL1 write `CPUACTLR` and `CPUECTLR`, and the GIC is left alone (the image polls). In QEMU (`-M virt,secure=on,virtualization=on -bios`) the probe came up behind it with four cores before the card was touched.

On the board: each core's letter, then the loader; the probe entered at EL2, CNTFRQ 54 MHz, the clock 2,400 MHz by the counter, four cores online, every register read before (`CPUECTLR`, `CPUACTLR` 1 to 3, the cluster's) as BL31 left it, and a write to `CPUECTLR` from EL1 now taken. The image behind it is the image behind BL31: five prompts match, 122.3 to 128.6 tok/s, decode 22.8 to 23.3, the 196-token prompt 121.11, the 1000-token reply 18.42 with the same tokens.

Then `CPUECTLR`, one field at a time from BL31's value, written by every core at EL2 on its way in (a line in `boot.s`, not kept). Two prompts (64 and 96 tokens of reply) and the 196-token typed one; every run matched the oracle:

| Setting | Prompt tok/s | Decode tok/s | 196-token prompt |
| --- | --- | --- | --- |
| BL31's value, `0x2000000960023000` (twice) | 128.17, 128.57 | 23.29, 23.16 | 121.24, 121.17 |
| Store thresholds at the core's reset values | 128.08, 128.41 | 23.29, 23.16 | 120.40 |
| Store streaming off | 127.35, 127.80 | 23.26, 23.12 | 119.51 |
| Data prefetch off (`PF_DIS`) | 91.84, 113.24 | 7.05, 6.95 | 104.69 |
| Region prefetcher off | 123.92, 128.98 | 22.91, 22.72 | 120.93 |
| Region prefetcher: always train; propagate on a hit | 128.24, 128.92; 127.45, 127.99 | 23.26, 23.10 both | 121.19; 120.49 |
| Prefetch hints to memory, always; conservative | 128.01, 128.75; 128.22, 128.65 | 23.25, 23.04; 23.25, 23.10 | 121.05; 121.15 |
| Store prefetch at issue off; store-stride prefetch off | 128.10, 128.56; 128.07, 128.68 | 23.26, 23.10; 23.23, 23.07 | 121.24; 121.02 |
| Max-power throttle off (`MXP_EN` 0) | 128.08, 128.83 | 23.30, 23.16 | 121.24 |
| Stride prefetch to L2 at 22 lines (BL31: 40) | 128.47, 129.76 | 22.70, 22.53 | 122.22 |
| At 28 lines | 128.80, 129.51 | 23.17, 23.07 | 122.12 |
| At 34 lines | 128.09, 128.40 | 23.36, 23.23 | 120.96 |
| The cluster's prefetch matching delay 0, 2, 7 (reset 5) | 128.1 to 128.7 | 23.29, 23.16 each | 121.14 to 121.24 |

- Decode lives on the hardware prefetcher: 7 tok/s without it. But it is already set as far as it goes, and the memory, not the prefetcher, is the limit (D11).
- Raspberry Pi's store thresholds are the best of the three for this image too, and its max-power throttle costs nothing here: with it off every number is the same.
- The one thing found: the L2 stride distance. Shorter favours the prompt and costs decode. At 34 lines decode gains about 0.4% (a 1000-token reply 18.47 and 18.46 tok/s against 18.38 and 18.38, the same tokens) and the prompt is as it was or 0.2% down.

Nothing is changed in the image or in `sdcard/`. The stage is a bench tool like the loader; the bench card has it now, at BL31's settings, and loses nothing by it (delete the `armstub=` line to go back). Shipping it for the 0.4% would put a third file of ours on the card (rule 1 names what the card holds) and make EL3 ours to keep right: Tim Ellis's decision.

**M8: the model read from the card by the image (10 Dec 2026).** Log: `tests/logs/2026-12-10-pi5-sd.log`. At Tim Ellis's word ("do the sd driver"). Gate G1 goes from option A to B (`docs/DESIGN.md`, D14; the tag `firmware-load` is the commit before).

*Why.* The firmware's own log of a boot: 5.6 s to `config.txt` read, `model.asmbin` read from 5.6 to 32.6 s (23 MiB/s: the card at 3.3 V and 50 MHz), the device tree at 36.9 s, the image started at 37.5 s. 31 of the 37 s are the model.

*What.* Two files, linked for the Pi alone; `virt` keeps the initrd.

- `sd.s` (828 bytes): the SDHCI host at `0x10_00FF_F000`, polled, no interrupts, no DMA. It starts the card again (CMD0, CMD8, ACMD41 asking for 1.8 V), switches the signals (CMD11, the pads' supply by GPIO, the host's bit), selects the card, four data lines, CMD6 to SDR104, the clock to 200 MHz, and lets the host tune its sampling point (CMD19, at most 40 times). Reads are CMD18 with a block count and the host's own CMD12, at most 65,535 blocks a command, the words taken from the host's buffer. A card that stays at 3.3 V, or refuses SDR104, runs at 50 MHz. It sends no command that writes.
- `fat.s` (452 bytes): the first partition of an MBR or a GPT, FAT32. The whole allocation table is read once to the end of the room; a chain of clusters is read a run at a time, so a file in one piece is one read. The root directory is read like a file and searched for the long-name entry `model.asmbin`, exactly so written; the entry after it says where the file is.
- `kernel.s`: on the Pi the model goes to the longest free stretch of the first RAM range (`arena_init` now takes how many ranges to look at), low, where the firmware put it too, so the copies for cores 1 to 3 lie as before. `sdcard/config.txt` loses its `initramfs` line.

*On the board* (through a probe with commands for it, not kept; the tree's probe now reads the model as the image does and prints the time and CRC-32):

| Step | Result |
| --- | --- |
| Reads in the state the firmware leaves (3.3 V, 50 MHz) | 32 MiB in 1.39 s: 23.1 MiB/s. Sector 0 is a protective MBR, the GPT's first entry starts at block `0x8000` |
| `sd_init` | 72 ms. Host control 2 reads `0x8b`: 1.8 V, SDR104, tuned |
| Reads at SDR104 | 32 MiB in 0.348 s, 92 MiB/s, the same CRC-32 as at 3.3 V. The whole partition, 646 MiB, in 6.84 s: 94.4 MiB/s of the 95.4 the bus can carry |
| `fat_load` to an address of its own | 6.737 s with `sd_init`: 643,469,504 bytes, CRC-32 `2e1495b4`, the file's |
| Twelve reads of the whole partition, 7.6 GiB | One CRC-32 twelve times, no error from the host |
| A card that will not go to 1.8 V (ACMD41 sent without the request) | 3.3 V, 50 MHz, 23 MiB/s, the same CRC-32 |
| A card that refuses the mode (mode 5 asked for, which no card has) | Asked again for mode 1: 1.8 V, 50 MHz, the same CRC-32 |
| A reset with the card left at 1.8 V and 200 MHz | The firmware boots from it again, every time (some forty resets) |
| The image, five parity prompts | Match. 122.7 to 128.8 tok/s prompt, 22.5 to 23.2 decode: as before |

*Found on the way.* Between two tuning blocks the host keeps "data lines busy" set, so a command that waits for it never goes; only "command line busy" is waited for, as Linux does. With that the first tuning passed.

*Tests.* `tests/fat.py` in `make test`: `fat.s` as a Linux program with a file for the card, on images made by `sfdisk`, `sgdisk` and `mkfs.vfat` and passed by `fsck.vfat` (the cases are in `docs/DESIGN.md`, section 12), natively and on an emulated Cortex-A76. `make test` 102 ok, `make test-qemu` 14, `make test-serial` 10. `sd.s` has no double in QEMU; its proof is the table above.

*What it costs.* 1,344 bytes: the Pi's image is 20,860, from 19,516 (`sd.s` 828, `fat.s` 452, `kernel.s` +51, `runtime.s` +12, and alignment). Per file: `boot.s` 900, `fdt.s` 1,053, `drivers.s` 740, `runtime.s` 1,108, `smp.s` 1,084, `kernel.s` 3,382, `serial.s` 828, `sd.s` 828, `fat.s` 452, `math.s` 2,220, `matmul.s` 2,660, `head2.s` 2,952, `tokenizer.s` 436, `transformer.s` 2,140. The `virt` image goes from 19,260 to 19,324: `arena_init`'s argument.

*Without the firmware's load* (the bench card's `config.txt` now the repo's five lines; the EL3 stage's line is out too, so this is Raspberry Pi's firmware as it ships):

| What | With `initramfs` | Without |
| --- | --- | --- |
| The firmware starts the image | 37.5 s after reset | 5.8 s |
| The image to its prompt (card read, the three copies, the rest) | 0.6 s and the firmware's 31 | 7.37 s, 6.74 of it the card |
| Reset to prompt | about 38 s | about 13 s |
| Device tree | `0x08a42400`, the model after it | `0x2efec400` (751 MiB) |
| Model | `0x08a56000` | `0x00505ac0`, after the image, memory nothing had filled: CRC-32 `2e1495b4` |

Five parity prompts match with the model there: 122.7 to 128.7 tok/s prompt, 22.6 to 23.1 decode. The copies and everything else after the read are 0.6 s, so there is nothing to gain by making them in parallel. The times are from a reset through the development loader, whose own transfer is left out; the image as `kernel_2712.img` itself has not been timed from power.

*Not done.* An MBR card on the board (host test only), a boot with no card, and a second try after a read error: one ends in "no model".

**M8: the firmware's part of the start, measured (10 Dec 2026).** Log: `tests/logs/2026-12-10-pi5-boot.log` (every line of a reset stamped as it arrives; three more resets; the bootloader's settings as the firmware reports them). Nothing is changed by this entry.

From a reset the firmware starts the image at 5.77 to 5.79 s (three resets):

| From | To | What |
| --- | --- | --- |
| 0 | 0.9 s | The reset itself and the first stage's start |
| 0.95 | 2.76 s | SDRAM initialised |
| 2.76 | 4.1 s | RP1's firmware loaded, PCIe brought up |
| 4.1 | 4.2 s | Second stage: USB power, the USB controllers |
| 4.2 | 4.76 s | Nothing printed, then the card's first command |
| 4.76 | 5.06 s | The card started, the partition found (twice), `config.txt` read |
| 5.06 | 5.8 s | Device tree read, core voltage set (0.2 s), HDMI looked at, `cmdline.txt`, a 0.2 s gap, the image loaded and started |

From power it is about 4 s more. In each of the five power-ons in the logs the first card command comes at 9.2 to 9.6 s, where a reset has it at 4.8: between "Boot mode: SD" and the card the boot loader waits. Its settings, read from the board through the mailbox (`bootloader_config`), are the stock ones of release 2025/03/10: `BOOT_UART=1`, `BOOT_ORDER=0xf461`, `NET_INSTALL_AT_POWER_ON=1`. Raspberry Pi's release notes say of the last: "Display the bootloader network-install UI for longer on a cold boot ... To revert to the previous behaviour remove NET_INSTALL_AT_POWER_ON=1 from the bootloader config", and their documentation gives `NET_INSTALL_ENABLED` about a second of every boot for its keyboard check.

So power to prompt is about 17.4 s (10.0 of firmware, 7.4 of ours) and a reset to prompt 13.2 s. What could be had:

- The boot loader's settings, which live in the board's EEPROM, not on the card: `NET_INSTALL_AT_POWER_ON=0` for the 4 s at power-on, `NET_INSTALL_ENABLED=0` for perhaps the half second before the card on every start. Changing them means writing the EEPROM (a one-time update file on the card, or Raspberry Pi OS). Tim Ellis's decision; not done.
- `config.txt`: at most the 0.7 s after it is read. Candidates are `uart_2ndstage=0` (the firmware's own log lines, which the bench reads) and `force_eeprom_read=0`. Needs the card; not tried.
- The SDRAM and RP1 phases, 3.2 s, have no setting.

Found while reading the boot loader's release notes: it once required a GPT's entries in sector 2 and no longer does. `fat.s` assumed sector 2 too; it now reads where the header says (two instructions, `fat.s` 460 bytes, the image still 20,860; a case in `tests/fat.py` with the entries at sector 300; the bench card's model CRC-32 as before).

**M8: the boot loader's two settings, changed on the bench board (10 Dec 2026).** On Tim Ellis's word ("fix ours"). Log: `tests/logs/2026-12-10-pi5-eeprom.log`. Nothing in the image or on the card changes: the settings live in the board's EEPROM, so they cannot ship with a card. For users they are step 4 of `docs/CARD.md`, optional.

*What was written.* Raspberry Pi's own image of the release the board already ran (2025/03/10, `2bb2ae64`), with its settings section rewritten by their `rpi-eeprom-config`: 24 bytes differ, all between offsets 720,903 and 721,003. It went on the card as `pieeprom.upd` beside `pieeprom.sig` (its SHA-256 and a time), which the boot loader looks for at every start. Nothing from the card was run and the firmware wrote nothing to the card. The boot loader's lines: `SELF-UPDATE timestamp current 0 new 1796922976`, `Writing EEPROM`, `Verify BOOT EEPROM`, `BOOT-EEPROM: UPDATED`, a reset by itself, then `skip` on the next start. The two files were removed afterwards. Read back from the board through the mailbox: `BOOT_UART=1`, `BOOT_ORDER=0xf461`, `NET_INSTALL_AT_POWER_ON=0`, `NET_INSTALL_ENABLED=0`; version and date as before. The image and the tools are kept outside the repository.

| | Before | After |
| --- | --- | --- |
| Power-on: the first card command, by the boot loader's clock | 9.2 to 9.6 s | 4.3 s |
| Power-on: first serial line to the image's start | not timed in one piece | 4.43 s |
| Reset to the image's start (three resets) | 5.77 to 5.79 s | 5.32, 5.32, 5.32 s |

The 4.6 s wait at power-on was `NET_INSTALL_AT_POWER_ON`. The half second of silence before the card on every start was `NET_INSTALL_ENABLED`'s keyboard check, which was a guess until now. A power-on is now a reset plus whatever comes before the first serial line, which the boot loader stamps 1.36 s (0.58 after a reset).

So power to prompt is about 13.2 s (5.8 by the boot loader's clock, 7.4 of ours) where it was nearer 18 than the 17.4 of the entry above, and a reset to prompt 12.7 s. Both are sums: the image as `kernel_2712.img` has still not been timed from power in one run.

*Given up.* Holding Shift at power-on to install an operating system over the network. *To put it back:* the same two files made with the stock settings, or Raspberry Pi Imager's bootloader card.

*Not done.* The guide's route (`rpi-eeprom-config --edit` under Raspberry Pi OS) is Raspberry Pi's documented one and was not run here. The `config.txt` candidates are untried.

**M8: the boot loader updated to 2026/12/02 (10 Dec 2026).** On Tim Ellis's word. Log: `tests/logs/2026-12-10-pi5-bootloader-1202.log`. The tag `bootloader-2025-03-10` marks the last commit developed and measured on the old release; its message has that release's version, checksum, settings and figures. Nothing in the image or on the card changes.

*What was written.* Raspberry Pi's `pieeprom-2026-12-02.bin` (SHA-256 `fe6328c1...1adc`), version `8f766213`, with the board's four settings lines carried over (`BOOT_UART=1`, `BOOT_ORDER=0xf461`, `NET_INSTALL_AT_POWER_ON=0`, `NET_INSTALL_ENABLED=0`): 32 bytes differ from stock, all in the settings section. The stock settings of the two releases are the same three lines. Same route as the entry above. It was written twice: by the old boot loader, then again by the new one, which found no update time recorded; the third start says `skip`. Read back through the mailbox: the four lines, `2026/12/02 07:14:07`, version `8f766213c5769196abf8b8d03fc773c3c4b3ce1a`. BL31 is now v2.6-243-ge4d6694234 (was v2.6-240-gfc45bc492).

| | 2025/03/10 | 2026/12/02 |
| --- | --- | --- |
| Reset to the image's start (three resets each) | 5.32 s | 5.37 s |
| Power-on: first serial line to the image's start | 4.43 s | 4.37 s |
| The model read from the card, CRC-32 | 6.737 s, `2e1495b4` | 6.738 s, `2e1495b4` |
| Five parity prompts | match | match |
| Prompt, tok/s | 122.7 to 128.8 | 122.9 to 128.6 |
| Decode, tok/s | 22.5 to 23.2 | 22.4 to 23.1 |
| RAM ranges, cores, clock, level entered at | | the same |
| Device tree | `0x2efec400`, 80,826 bytes | `0x2efec300`, 81,140 bytes |

So the update is worth nothing in speed and costs nothing. RP1's firmware is now loaded while the SDRAM is initialised (1.66 to 2.86 s of 1.0 to 3.1), but a new second stage for A/B updates takes 0.75 s where there was none, and the card's first command comes at 4.31 s as before. The firmware's boot arguments grew (frame buffer sizes, `iommu_dma_numa_policy`), which the image ignores.

The new release prints its clock correctly: the old one showed hundredths and thousandths where tenths and hundredths belong. The old stamps in the entries above are therefore right to the second only; the "1.36 s" of the first serial line at power-on was 1.14, and power to prompt on the old release about 13.0 s, not 13.2. On the new one the firmware starts the image 5.46 s after power by its own clock and 5.28 s after a reset: power to prompt about 12.8 s, a reset to prompt 12.7 s, both still sums.

*Changed on the console.* After `config.txt` is read the firmware's lines for the second device-tree read, `cmdline.txt` and the image load no longer appear. Since release 2025/07/03 `enable_rp1_uart=1` sends the boot messages to the header UART, which is the LLM port. Where they went is not confirmed: the bench has one adapter, on the console.

*The way back.* The old release with the same settings is kept outside the repository as update files. The new boot loader refuses an image older than the board's factory minimum; it reports the board's as 0 (`MFG ver device 0 image 3`), so the old image should pass. Not tried.

**M8: two lines in `config.txt`, 0.15 s (10 Dec 2026).** Log: `tests/logs/2026-12-10-pi5-config-lines.log`. Boot loader 2026/12/02. `sdcard/config.txt` gains `uart_2ndstage=0` and `os_check=0`; the image is unchanged.

Four lines from Raspberry Pi's documentation were tried, first together, then fewer. Resets are timed from the command to the loader's line, three each, good to 0.05 s (the script's read interval); the firmware's own "Starting OS" figure is exact where it prints.

| `config.txt` | Reset to the image's start | Power-on, first serial byte to the image's start | "Starting OS" after a reset |
| --- | --- | --- | --- |
| The five lines | 5.37 s | 4.37 s | 5,279 to 5,280 ms |
| With `uart_2ndstage=0`, `force_eeprom_read=0`, `disable_poe_fan=1`, `os_check=0` | 5.17 to 5.22 s | not stamped | not printed |
| With `uart_2ndstage=0`, `os_check=0` | 5.17 to 5.22 s, then 5.22 three times | 4.21, 4.22 s | not printed |
| With `os_check=0` | 5.32 s | 4.37 s | 5,259 to 5,266 ms |

- `force_eeprom_read=0` and `disable_poe_fan=1` buy nothing here: dropped.
- `os_check=0`, 20 ms: the firmware no longer reads the device tree a first time to check that it suits the board. The documentation offers it for bare-metal use.
- `uart_2ndstage=0`, the rest, 0.10 to 0.15 s. The documentation gives 0 as the default, but with `enable_uart=1` on this board the line changes what happens: the firmware's own lines after `config.txt` (the files it reads, "Starting OS") stop. *What it costs:* a card that fails at that stage says less on the console; deleting the line brings the lines back. Whether it also keeps the firmware's text off the header UART is not known.

With the seven lines the five parity prompts match (122.8 to 128.6 tok/s prompt, 22.6 to 23.1 decode), and the probe's report is the same as with five: device tree, boot arguments, both UARTs' settings, the model's CRC-32, 6.74 s for the card read. Power to prompt is now about 12.7 s and a reset to prompt 12.6 s, sums as before.

*Not tried.* `uart_2ndstage=0` alone (its share is by subtraction), and `BOOT_UART=0` in the boot loader's settings, which would stop the earlier lines too but may leave the console UART unset, which the image relies on.

**M8: `BOOT_UART=0` on the bench board, 0.30 s (10 Dec 2026).** On Tim Ellis's word. Log: `tests/logs/2026-12-10-pi5-boot-uart-0.log`. A third boot loader setting, so again nothing that ships with the card; it is in step 4 of `docs/CARD.md`.

Written as before (`pieeprom.upd` and `pieeprom.sig`, removed afterwards): the 2026/12/02 image on the board with one byte changed. Read back: `BOOT_UART=0`, `BOOT_ORDER=0xf461`, `NET_INSTALL_AT_POWER_ON=0`, `NET_INSTALL_ENABLED=0`.

| | `BOOT_UART=1` | `BOOT_UART=0` |
| --- | --- | --- |
| Reset to the image's start (three resets) | 5.22 s | 4.91, 4.92, 4.92 s |
| Five parity prompts | match | match |
| Prompt, tok/s | 122.8 to 128.6 | 122.3 to 128.4 |
| Decode, tok/s | 22.6 to 23.1 | 22.4 to 23.1 |

The boot loader printed about 75 lines before `config.txt` at the speed the line carries them; that was the 0.30 s. The console itself is as it was: BL31's two lines and the image print at 115,200, and the probe reads the same divisor and settings from the UART, so the image's habit of keeping the firmware's divisor still holds. A reset to prompt is now about 12.3 s and power to prompt about 12.4 s, sums as before.

*What it costs.* The firmware says nothing before the image starts. A board that fails before then (no card, a bad `config.txt`) is silent on the console, and the bench can no longer time a power-on from the serial line or read the firmware's phases; the entries above are the record of those. Setting `BOOT_UART=1` again brings it all back.

*Where the start now goes,* from a reset: 4.9 s of firmware (SDRAM about 2.1 s, the second stage 0.75 s, PCIe, the card, the device tree and the core's voltage), 6.74 s reading the model from the card, 0.6 s for the copies and the rest.

**M8: the boot loader's SDRAM bank layout, measured (10 Dec 2026).** On Tim Ellis's word. Log: `tests/logs/2026-12-10-pi5-banklow.log`. Nothing in the image or on the card is changed by this entry; the decision it leads to is open.

`SDRAM_BANKLOW` in the boot loader's settings says where the SDRAM's four bank bits sit in an address. By Raspberry Pi's table: 0 puts all four on top (sixteen 1 GiB regions here), 1 three on top and one below the row (eight regions of 2 GiB), 2 two and two (four of 4 GiB), 3 one and three (two of 8 GiB), 4 all below the row (no regions). Unset means 1 on a Pi 5, which is what the board has run until now, and it is why D11 found that streams sharing 2 GiB hold each other up.

*How.* One update of the settings with a section for each value, `[partition=56]` to `[partition=60]`, and `BOOT_UART=1` for the duration. The probe writes the number into `PM_RSTS` and resets; the boot loader takes the section and still boots the card. The firmware's `numa=fake=` in the boot arguments confirms each: 8 unset and for 1, 16 for 0, 4 for 2, 2 for 3, none for 4. The update itself is not in the log (the listener caught nothing of it); the settings read back afterwards are.

*Memory*, GiB/s in all, 64 MiB a stream, the probe of commit `105835d` (the bench in today's probe no longer works: it calls a pool whose contract has changed since):

| Streams | unset | 1 | 0 | 2 | 3 | 4 |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 13.3 | 13.2 | 12.9 | 13.2 | 13.2 | 13.2 |
| 2, 128 MiB apart | 10.4 | 10.2 | 7.2 | 11.1 | 12.0 | 12.5 |
| 4, 128 MiB apart | 7.3 | 7.2 | 4.7 | 9.2 | 10.8 | 10.7 |
| 4, 1 GiB apart | 10.6 | 10.4 | 11.8 | 9.0 | 10.5 | 10.5 |
| 4, 2 GiB apart | 13.2 | 13.0 | 11.7 | 11.5 | 12.2 | 12.2 |
| 3, 4 GiB apart | 13.3 | 13.1 | 11.4 | 13.1 | 12.5 | 12.6 |
| 2, 8 GiB apart | 13.3 | 13.2 | 11.7 | 13.2 | 13.2 | 13.2 |

(These are the probe's MiB/s over 1,024; the 13.6 of the earlier entries is the same figure over 1,000.) The more bank bits below the row, the less streams that lie together hurt each other, and the less is gained by setting them apart.

*The image as it is* (copies 2 GiB apart), five parity prompts, which match under every value:

| | unset | 1 | 0 | 2 | 3 | 4 |
| --- | --- | --- | --- | --- | --- | --- |
| Prompt, tok/s | 122.9 to 128.5 | 122.4 to 128.2 | 110.0 to 116.5 | 125.2 to 132.4 | 124.8 to 133.2 | 124.9 to 133.3 |
| Decode, tok/s | 22.4 to 23.1 | 22.4 to 22.9 | 20.3 to 20.8 | 22.2 to 22.6 | 21.9 to 22.3 | 21.9 to 22.2 |

2 to 4 make the prompt 3 to 4% faster (its reads lie together, in the arena) and decode 2 to 4% slower (its copies are 2 GiB apart, which is no longer far enough). 0 is worse at both.

*A trial image with the copies 4 GiB apart* (`COPY_GAP` in `board.inc`, two bytes of the image; built outside the tree, not kept), parity matching in every run:

| | unset | 2 | 3 | 4 |
| --- | --- | --- | --- | --- |
| Prompt, tok/s | 121.4 to 127.7 | 127.2 to 133.6 | 127.4 to 134.5 | 127.4 to 134.6 |
| Decode, tok/s | 22.3 to 22.8 | 22.9 to 23.3 | 22.6 to 23.0 | 22.6 to 23.0 |

With `SDRAM_BANKLOW=2` and the copies 4 GiB apart both rates are the best measured: prompt 3 to 4% above today's, decode 1 to 2%. The same image on a board with the setting unset is about 1% slower than today's at both, and the copies then need 13 GiB of addresses, so a board with 8 GB would make none.

*Decided* (Tim Ellis, 10 Dec 2026: "lets leave this on stock settings for this one rather than changing the eeprom settings"): not taken. `SDRAM_BANKLOW` stays unset and the copies 2 GiB apart. The board's settings go back to the four lines of the entry before this one.

**M7: the HDMI console (10 Dec 2026).** On Tim Ellis's word ("do the HDMI console"). Logs: `tests/logs/2026-12-10-pi5-hdmi.log`, `-pi5-fbcon-time.log`, `-pi5-m7-parity.log`, `-pi5-m7-parity-exact.log`; photographs `2026-12-10-pi5-hdmi.jpg` (the banner and a chat turn) and `-pi5-hdmi-scrolled.jpg`. What the console prints now also shows on a monitor on HDMI0: 80 x 25 characters, at 1920 x 1080 twice the size, 1280 x 800 pixels in the middle. The plan's acceptance, a photo of the boot banner and a chat turn on screen, is met.

*What the firmware gives* (boot loader 2026/12/02). By mailbox it answers a display's size (tag 0x40003), a frame buffer for it (0x40001) and the bytes from one pixel row to the next (0x40008): 1920 x 1080, 0x3f4800 bytes at 0x3f800000, 3,840. It takes no size from us (Circle's notes on the Pi 5 say the same) and no depth: asked for 32 bits it answers 16, red in the top five (a red band drawn that way was red). The RAM the device tree reports stops at 0x3f800000 when there is a frame buffer, so nothing of ours can lie in it. It looks for a display once, as it starts. With none, every answer is 0 and the allocation fails; a display that comes later is not seen before the next start.

The bench's monitor is behind a KVM switch, which shows the Pi no display while it points at the other machine, and takes the USB serial adapter with it when it points at the Pi. So each look at the screen was: the Pi powered on by hand with the switch at the Pi, the switch turned back, the image sent to the waiting loader with no reset in between, the switch turned to the Pi again to look.

*The code.* `fbcon.s` (commit `db7b4c9` had it for 32-bit pixels): `fb_set` takes a frame buffer and clears it, `fb_putc` a byte of console output. Two arrays of a byte a cell hold the characters as written and as painted; text moving up paints the cells that differ and no others. `drivers.s` gained `fb_init`, three mailbox calls and `fb_set`: answers of 0, a display under 640 x 400, or pixels of four bytes are no screen, and then `fb_putc` returns after three instructions. `con_putc` calls `fb_putc` first; `kernel.s` calls `fb_init` beside the clock's mailbox calls, before anything is printed. The map has the frame buffer as cached RAM and the display is read from memory, so each pixel row written is cleaned out of the cache (`dc cvac`). With that the text is there at once; without it was not tried.

*Tests.* On a host, `tests/fb.s` runs `fbcon.s` on plain memory and `tests/fbcon.py` compares every byte with a screen written in Python: 21 cases (sizes from 640 x 400 to 1920 x 1080, a pitch with padding, odd margins, full lines, the last cell, backspace, UTF-8 and control bytes, 6,000 bytes of noise, no screen, and a stray pixel that must outlast a move in a cell that did not change), natively and under `-cpu cortex-a76`, and that `fb_putc` keeps every register `con_putc` may not spoil. Three faults put in by hand were caught (everything repainted, a register spoilt, a line wrapped early); a missing cache clean cannot be, there. On the board: the first photograph; then a longer answer, after which the 25 lines the Python screen makes of the serial log are the 25 lines of the second photograph. The five parity prompts match on the board in both builds, and `make test` and `make test-qemu` pass.

*What it costs.* 1,536 bytes: the Pi's image is 22,396, from 20,860 (`fbcon.s` 1,360, of which 760 are the 95 glyphs; `fb_init` 120; the two calls 8; alignment 48), and 4,032 bytes of BSS. Per file: `boot.s` 900, `fdt.s` 1,053, `drivers.s` 864, `runtime.s` 1,108, `smp.s` 1,084, `kernel.s` 3,386, `serial.s` 828, `sd.s` 828, `fat.s` 460, `fbcon.s` 1,360, `engine/math.s` 2,220, `matmul.s` 2,660, `head2.s` 2,952, `tokenizer.s` 436, `transformer.s` 2,140.

In time, measured on the board at 2,400 MHz on the same RAM with no display attached: 0.9 ms to clear the screen at the start, 1.8 us a character, 2.9 ms to move a full screen up with every cell changing (per cell 0.4 us of drawing and 1.0 of cleaning the cache; dropping the second `dc cvac` of a row gains 3% of that and is wrong for a row that crosses a cache line). A reply moves the text up about once in 15 tokens, so the drawing is 0.2 to 0.4% of decode. Serial only, the rates are what they were: 123 to 129 tok/s for a prompt, 22.5 to 23.2 decode.

*Not explained.* One pair of runs, the same two chat lines and the same text: with the display 22.28 and 21.28 tok/s decode, without it 22.62 and 21.56, which is 1.5 and 1.3% where the drawing accounts for 0.02 and 0.2%. It is one pair, so it may be chance. It may also be the display itself: 1920 x 1080 at 16 bits is read out of memory 60 times a second, 249 MB/s beside the 13 GiB/s that decode lives on. Not measured.

**M7: the text moved up with one cleaning of the cache, and what a display costs (11 Dec 2026).** On Tim Ellis's word ("do 1 and 2"). Logs: `tests/logs/2026-12-11-pi5-hdmi-cost.log`, `-pi5-m7-scroll-parity.log`, `-pi5-m7-scroll-parity-exact.log`.

*The change.* `fbcon.s` cleaned each cell's pixel rows out of the cache as it painted them, 2,000 cells of 32 rows when a full screen moved up. Now `cell` only paints, and `clean` pushes out a cell when a character is drawn and all of the text, once, when it has moved up. On the board with no display, every cell changing: 1.0 ms to move the text up, from 2.9; a character 1.8 us as before. On the display: after some hundred moves the screen was the 25 lines the Python screen makes of the serial log (Tim Ellis, looking: "yep looks good"). 64 bytes: `fbcon.s` is 1,444 and the image 22,460. The five parity prompts match on the board in both builds; `make test` and `make test-qemu` pass.

*What a display costs.* Four questions of 23 to 28 tokens with replies of 128, 128, 128 and 34, `/new` before each. Decode, ms:

| | No display | Display, drawing off | Display, drawing on |
| --- | --- | --- | --- |
| A bill becomes a law | 5,649 | 5,734 | 5,751 |
| A short story | 5,759 | 5,846 | 5,857 |
| Ten facts, a line each | 5,721 | 5,806 | 5,818 |
| Two sentences (34 tokens) | 1,474.8 | 1,497.0 | 1,499.7 |

No display: five runs in three boots, all within 0.2%. With a display: a scratch image in which `/help` turns the drawing off and on, so that both are one boot and minutes apart; three rounds, each column within 0.05% once the screen was full. So the display itself takes 1.5% of decode, with nothing drawn, and the drawing 0.2 to 0.3% more: a millisecond for each line of the reply, as the bench has it. A prompt is 0.4% slower with a display (124.2 to 126.2 tok/s against 124.6 to 126.9).

The 1.5% is not ours to remove with the drawing, and its cause is not established. The display is read out of memory 60 times a second, 249 MB/s beside the 13 GiB/s that decode lives on, which would be 1.8%. But in the first boot with a display the gap grew over the first minute (0.5, 0.6, 1.2% and then 1.6 to 1.7%), and the parity run straight after the display's last session, with no display, was up to 1% below its usual rates for about two minutes and then as usual (the questions above ran once more after it: 5,652, 5,760, 5,722, 1,474.8). Something slow, heat perhaps, has a part in it. No temperature was read.

**The bench board's boot loader settings back to the four lines (11 Dec 2026).** On Tim Ellis's word. Log: `tests/logs/2026-12-11-pi5-eeprom-restore.log`. The sections of the SDRAM bank layout test are gone from the board: `BOOT_UART=0`, `BOOT_ORDER=0xf461`, `NET_INSTALL_AT_POWER_ON=0`, `NET_INSTALL_ENABLED=0`, release 2026/12/02, read back after the update (update-time 1796934396). The card no longer holds `pieeprom.upd` and `pieeprom.sig`. A reset reaches the loader in 4.91 to 4.92 s, as before the test.

**M7: all of the text painted again, in memory order, when it moves up (11 Dec 2026).** On Tim Ellis's word ("do 2 and 3": faster drawing, and the display's hardware off when there is no monitor; the drawing stays on). Logs: `tests/logs/2026-12-11-pi5-fbcon-stream-bench.log`, `-pi5-fbcon-stream-insitu.log`, `-pi5-m7-rows-display.log`, `-pi5-m7-rows-parity.log` and `-exact.log` (the first try), `-pi5-m7-stream-parity.log` and `-exact.log` (what is in the tree), `-pi5-hvs-nodisplay.log`.

*The first try, and why it gained nothing.* A cell's glyph row written with one 16-byte store (two at twice the size) where a loop wrote pixel by pixel. On the bench (a full screen, 40 lines of 79 characters at the bottom, no display, 2,400 MHz) a line took 0.43 ms, from 1.03. In a chat on the display it took what the old code took: the four questions of the entry above gave the same decode times to 0.05% (Tim Ellis, looking at the screen: "looks good"). So the cost in a chat is not the instructions.

*Where the cost is.* A scratch image with the screen on the RAM at 0x3f800000 and no display, `/help` turning the drawing off and on: the drawing costs there what it costs on the display, so it can be measured without the KVM switch. Decode with the drawing, less decode without, ms, for the four questions:

| Drawing | Bill | Story | Ten facts | Two sentences |
| --- | --- | --- | --- | --- |
| The first try: changed cells, a cell at a time | 16.6 | 11.2 | 11.1 | 3.0 |
| The same, a character's cell not cleaned out of the cache | 15.2 | 9.1 | 11.1 | 2.2 |
| The same, nothing cleaned out of the cache | 21.2 | 16.2 | 15.2 | 3.7 |
| All of the text, a pixel row at a time | 7.8 | 3.4 | 5.1 | 0.9 |
| The same and the margins too | 7.9 | 4.4 | 5.1 | 1.2 |
| **What is in the tree** | **6.7** | **5.0** | **4.5** | **1.4** |

The cost comes with each move of the text, about a millisecond, whatever the instruction count. The reading that fits (not proved): memory the cache does not hold is fetched to be written in pieces, cell after cell down the screen, and the engine's own lines are pushed out on the way. Stores that run through memory in order, each line written whole, cost less than half. Leaving the cache uncleaned costs more, not less.

*The change.* `fbcon.s` keeps the characters only. A character paints its cell. Text that has moved up is painted again, all 2,000 cells, a pixel row at a time from left to right (`paint`), and then cleaned out of the cache once. The second array, of what is on the screen, is gone with the comparing. This departs from the plan's "repaint of changed cells only", which was upstream's way and right for a frame buffer that is slow to write; here writing in order is what counts. Drawing is now about 0.1% of decode, from 0.2 to 0.3. On the bench: 0.36 ms a line, a character 1.8 us, the clear at the start 0.9 ms.

*Tests.* 23 cases on a host, natively and under `-cpu cortex-a76`. The stray pixel that had to outlast a move is replaced by two cases: a character paints its own cell and nothing else, and a move paints the text and leaves the margins. `fb_putc` now uses four vector registers and keeps them; `tests/fb.s` checks all 32, both halves. Seven faults put in by hand were caught (a vector register not restored, 79 cells a line, the doubled pixels' halves swapped, the last line not emptied, a character painting two cells, half of the ink, a glyph row on one pixel row). `make test` and `make test-qemu` pass. On the board the five parity prompts match in both builds (image crc32 `429ba3fb`); the drawing itself has run there on the RAM at 0x3f800000, in the scratch image of the table's last row.

*On the monitor* (log: `tests/logs/2026-12-11-pi5-m7-stream-display.log`). The image of this entry, sent to the board after a power-on with the display, the four questions twice, so some hundred moves of the text: the screen was the 25 lines the Python screen makes of the serial log (Tim Ellis, looking: "looks good"). Decode on the second pass 5,710, 5,826, 5,785 and 1,491.0 ms, where the code before gave 5,751, 5,857, 5,818 and 1,499.7 on the display: 0.5 to 0.7% less, the drawing and where the engine's code landed together, one run.

*Size.* 64 bytes: the image is 22,524, from 22,460; `fbcon.s` 1,500, from 1,444, of which 760 are the glyphs. BSS 2,032 bytes, from 4,032. They buy the 0.1 to 0.2% of decode. Per file: `boot.s` 900, `fdt.s` 1,053, `drivers.s` 864, `runtime.s` 1,108, `smp.s` 1,084, `kernel.s` 3,386, `serial.s` 828, `sd.s` 828, `fat.s` 460, `fbcon.s` 1,500, `engine/math.s` 2,220, `matmul.s` 2,660, `head2.s` 2,952, `tokenizer.s` 436, `transformer.s` 2,140.

*With no monitor there is nothing to switch off.* The scaler (at 0x107c580000, version 0x2454) with no display at the start: the control registers of all three of its channels read 0 and each status reads empty. The firmware leaves it off; the 1.5% a display costs is not being paid without one. Nothing changed.

*Found on the way: where the engine's code lands is worth half a percent.* The image of this commit with no display, the four questions: 5,615, 5,734, 5,694 and 1,467.8 ms of decode, against 5,649, 5,759, 5,721 and 1,474.8 for the commit before (five runs within 0.2%). No engine instruction differs. `fbcon.o` is linked ahead of the engine and grew, so the engine's routines sit 32 to 40 bytes further on (`matmul_range` at 0x2f5c, from 0x2f34). The scratch images say the same: the last row's image, drawing off, 5,619, 5,729, 5,690 and 1,466.9, the first row's 5,650, 5,760, 5,721 and 1,474.7. The exact build moved more: 16.2 to 16.5 tok/s decode on the parity prompts, from 15.7 to 16.0. Nothing in the tree fixes where the hot loops fall, so the next change to a file linked before the engine can take this back. Not acted on. (12 Dec 2026: it was not the code. `fbcon.s`'s BSS shrank by 2,000 bytes in that commit and `g_xq` moved with it; see the entry of that date, which fixes its address.)

**M8: the card reader's edge cases, what the board does (11 Dec 2026).** On Tim Ellis's word ("try and prepare the card reader edge cases"), with nobody at the bench. Log: `tests/logs/2026-12-11-pi5-card-edges.log`. Nothing in the image is changed by this entry.

*How.* The tree's probe with commands for the card (not kept): `sd_init`, `sd_read` with a CRC-32 of what came, `fat_load`, and the two pins of the card's supply. The probe's watchdog was set before each, so a hang would have ended in a reset; none did. The first 32 MiB of the partition are CRC-32 `105624f6` every time they are read below.

| What | Result |
| --- | --- |
| The slot's pins as the firmware leaves them (the word at `0x107d517c04`) | `0x4257`: bit 3, the pads at 1.8 V, clear; bit 4, the card's supply, set; bit 5, no card, clear. `0x425f` after `sd_init` |
| `sd_init` a second time, the card not powered off between | 0 after 20 ms. The card does not offer 1.8 V again (it is there already), so the mode is 50 MHz: 32 MiB in 1.39 s, 23 MiB/s, right. The whole model would be 28 s |
| A block past the card's end asked for | `sd_read` gives up after 0.95 s: 2^24 looks at the host's status, no block came. A read after that fails at once (the host reports a command error) |
| `sd_init` straight after that failure, then a read | 0 after 20 ms; 32 MiB right, at 23 MiB/s. Twice in a row the same |
| The tuned sampling point switched off at 200 MHz | Reads still right, 0.353 s: no error to be had that way |
| The 50 MHz mode clocked at 200 MHz | Right, 1.39 s: nor that way |
| The card's supply off (as near to an empty slot as the bench gets with no hand) | `sd_init` fails after 1.4 ms, at CMD8: the host's status `0xc8001`, a broken answer. The card's lines read low; in an empty slot they are pulled high and the host should report no answer at all, which ends the same way. Not seen |
| The supply on again | `sd_init` 244 ms, SDR104 again, 32 MiB in 0.353 s |

So a card that fails once can be read on a second try, and how: after a failure `sd_init` alone gives the slow mode, a power cycle of the card the fast one. A failing read costs a second before it is given up. A data error in the middle of a block (a CRC error) could not be made on this card and host.

*Tests.* `tests/fat.py` gained a card laid out as 32 GB cards are sold: an MBR, the partition at sector 8192, 64 sectors to a cluster (13 cases, natively and under `-cpu cortex-a76`).

*Not done: they need a hand.* An MBR card in the board. The card taken out with the image or the probe waiting. The image's "fatal: no model" on the Pi: it halts there. Each is a few minutes with the probe above.

*Since.* The second try in `fat_load` (the next entry) was put to Tim Ellis as a new path in the image, and he took it.

**M8: a second try for the card (11 Dec 2026). Built on the branch `card-retry` and merged the same day on Tim Ellis's word ("merge card retry").** Logs: `tests/logs/2026-12-11-pi5-card-retry.log`, `-pi5-card-retry-parity.log`, `-pi5-card-retry-parity-exact.log`.

*The change.* `fat_load` is its old self called twice: if the first try gives nothing, whatever the reason, everything is done once more. The second `sd_init` finds the card at 1.8 V already, so that try runs at 50 MHz (the entry above): the mode a card that fails at 200 MHz needs. Where there is nothing to find (no card, no file, no room) the second try is over in milliseconds and the image says "no model" as before. `sd.s` is unchanged.

*On the board,* through the probe, with `sd_read` made to give up after the first block of a chosen read (a scratch change, not kept), the card powered off and on before each line:

| What | `fat_load` |
| --- | --- |
| Nothing wrong | 6.74 s, 643,469,504 bytes, CRC-32 `2e1495b4` |
| The first read (sector 0) cut short | 26.9 s, the same bytes |
| The twelfth read cut short, in the middle of the model, the card still sending | 28.6 s, the same bytes |
| Nothing wrong, after those | 6.91 s (0.17 of it the card's power coming up) |
| The card's supply off | Nothing, after 2.9 ms |

The image: the five parity prompts match in both builds (123.2 to 128.2 tok/s prompt, 22.7 to 23.3 decode; the verification build 16.2 to 16.5). The four questions of the display entries, no display: 5,605 to 5,624, 5,728 to 5,734, 5,691 to 5,695 and 1,467.8 ms, as before the change.

*Tests.* The host driver (`tests/card.s`) can fail any of its calls and then refuses to read until the card is started again. `tests/fat.py`, 22 cases, natively and under `-cpu cortex-a76`: each of the six calls of a load failing once still gives the model, with two starts; failures in both tries give nothing and there is no third; where there is nothing to find the card is started twice and read at most twice. A version with one try and one with three were both caught. `make test` 170 ok, `make test-qemu` 14.

*What it costs.* 32 bytes: `fat.s` 492, from 460. The image is 22,524 as before (padding ahead of the next file took them up), and the engine sits 32 bytes further on. Per file otherwise as in the M7 entry above.

*What it does not do.* It says nothing while the slow try runs: some 20 s more of an empty console. A card that fails at 50 MHz too ends in "no model". Powering the card off and on for a second try at full speed works (the entry above) and was not taken: a card that failed at 200 MHz is better served slower, and one path is one path.

**M8: the card reader's edge cases, with a hand (11 Dec 2026).** Logs: `tests/logs/2026-12-11-pi5-card-hands.log`, `-pi5-mbr-card-parity.log`. The image is the one with the second try, 22,524 bytes, CRC-32 `cf05ca0c`.

*The slot empty.* The probe of the entries above waiting under its watchdog, the bench card taken out with the power on.

| What | Result |
| --- | --- |
| The slot's pins (the word at `0x107d517c04`) | `0x427f`: bit 5, no card, set |
| The host | It has noticed: no card in its state word (`0x1ffa0001`), and it has taken the card's bus power away itself (the power byte `0x0e`, from `0x0f`) |
| `sd_init` | Gives up after 1.5 s at its first command, which never leaves the host: 2^24 looks. Twice the same |
| `sd_read` | The same, 1.5 s |
| The card put back, no reset | The pins say a card (`0x425f`), and `sd_init` gives up as before: the bus power is still off, and `sd.s` never sets it (the firmware does, at start) |
| After a reset, the card in | `sd_init` 72 ms, 32 MiB right in 0.352 s |
| The image sent with the slot empty | `fatal: no model (model.asmbin on the card)`, 5.1 s after the send began: the send, then two tries of 1.5 s. It halts there, as written |

So an empty slot ends cleanly and nothing hangs. A card put in afterwards is not read without a reset. No code for that: the image reads the card once, at start, and with the image on the card there is no start without one.

*An MBR card.* A second 64 GB card, erased at Tim Ellis's word ("overwrite the card") and given an MBR, one FAT32 partition at sector 8192 and 32 KiB clusters (as cards of 32 GB are sold), by this machine's disk service; the loader, the device tree, the two text files and the model copied with `tools/mksd.sh` and the model compared after a remount. The Pi started from it.

| What | Result |
| --- | --- |
| The five parity prompts | All match: 123.1 to 128.2 tok/s prompt, 22.6 to 23.3 decode |
| `fat_load` through the probe | 6.82 s, 643,469,504 bytes, CRC-32 `2e1495b4` (the bench card: 6.74 s), at 200 MHz |

*Still not done.* A card of 32 GB or less (SDHC). A read error of a card's own making.

**M8: the fan, and the clock above 2.4 GHz (11 Dec 2026).** Decision D15 (`docs/DESIGN.md`); the tag `one-clock` is the commit before. Logs: `tests/logs/2026-12-11-pi5-fan-probe.log`, `-oc-probe.log`, `-oc-3000-d0-parity.log`, `-oc-old-image-3000.log`, `-oc-long-d0.log`, `-oc-long-d50.log` (with `-oc-long.prompt` and `.gen_tok`, what was asked and the host's tokens), `-oc3000-parity.log`, `-oc3000-parity-exact.log`, `-oc3000-soak.log`, `-nofan-parity.log`, `-nofan-parity-2.log`, `-fan-back-parity.log`.

*What Tim Ellis asked for:* "cpu voltage and overclock. make sure the fan works. even nicer if there is fan control. if we can detect the fan overclocking should automatically be on, else off."

*The fan,* through the probe. RP1 is at `0x1C_0000_0000` (at Linux's `0x1F_...` every read is `0xdeaddead`).

| What | Result |
| --- | --- |
| As the firmware leaves it | The fan's control pin, RP1's GPIO 45, is an output held high (function 5; its bit set in the pins' output and enable words), and the fan stands still. PWM1 is not running and its clock is off (`0x01000000`) |
| The pin driven low | The fan turns: the register at `+0x3c` of PWM1 reads its turns a minute, 6,650 two seconds after the start and 8,400 to 9,000 at rest; 0 when it stands. RP1 measures this itself |
| The pin given to PWM1's channel 3, low for its duty, 24 kHz from the 50 MHz crystal | 30%: 3,300 turns a minute. 50%: 5,050. 100%: 8,400. 0: it stops |
| The chip, idle | 31.8 C with the fan still, 28.5 C at full |

*The clock,* through the probe's mailbox requests.

| What | Result |
| --- | --- |
| The ARM clock's limit | 2.4 GHz; 2.6 GHz asked for is answered with 2.4. `arm_freq=3000` in `config.txt` makes it 3.0 GHz, `arm_freq=3200` 3.2 |
| The core's voltage | The firmware's, by the rate asked for: 0.750 V at 1.5 GHz, 0.866 at 2.4, 0.893 at 2.6, 0.921 at 2.8, 0.948 at 3.0 (some 0.007 more with the chip 5 C warmer). A request to set it is answered and not obeyed. `over_voltage_delta=50000` adds 0.05 V at every rate but 1.5 GHz's: 0.920 at 2.4, 0.974 at 2.8, 1.002 at 3.0, 1.016 at 3.1, 1.030 at 3.2 |
| The first minute after a start | The cores are at the limit whatever is asked (2.4 GHz asked, 3.0 measured), then at what was asked last. With `initial_turbo=0` they start at 1.5 GHz and a request holds at once |
| `fat_load` at 1.5, 2.4 and 3.0 GHz | 6.7395, 6.7394 and 6.7395 s: the card's time, not the cores' |

*Which rate is right.* One generation of 1,900 tokens for each boot, every token compared with the host's run of the same engine (the five parity prompts are 3 to 8 s of work, this is 115 s). The fan at full or by the image.

| Rate | The firmware's voltage | With 0.05 V added |
| --- | --- | --- |
| 2.4 GHz | right, 1 of 1 | |
| 2.8 GHz | right, 3 of 3 | |
| 2.9 GHz | wrong, 1 of 2 (81 tokens agree) | |
| 3.0 GHz | the parity prompts: wrong in 2 of 5, and with the image of before in 4 and 2 of 5 | right, 2 of 2 |
| 3.1 GHz | | wrong, 2 of 2 (81 and 26 tokens agree) |
| 3.2 GHz | | the reply turns to one character over and over, then the image stops and only the power brings the board back |

So a rate too high gives wrong tokens long before it gives a crash, and the parity prompts are what shows it. 0.05 V moves the edge up by 200 MHz. Put to Tim Ellis as three choices (2.8 GHz with 0.05 V, 300 MHz under the first rate that fails; 3.0 GHz with 0.05 V, 100 MHz under it; 2.7 GHz at the firmware's voltage): he took 3.0 GHz with 0.05 V.

*What was built.* `fan.s`: `fan_init` at the image's first instruction (the clock, the channel at full, the pin), so the fan has the model's 6.7 s to get going; `fan_rpm`; `fan_poll`, called where a line is waited for and once for each token or batch, which once a second asks the firmware for the temperature and sets the duty: 30% up to 49.8 C, full from 72.8 C, a straight line between, never less than 30% so the fan does not stop. `kernel.s`, after the load: a fan that turns, and the ARM clock's limit is asked for and set; none, 2.4 GHz. `sdcard/config.txt`: `arm_freq=3000`, `initial_turbo=0`, `over_voltage_delta=50000`. Without `initial_turbo=0` a board with no fan would run its first minute at 3.0 GHz.

*On the board,* the image as built (22,780 bytes, CRC-32 `7f6015ed`; the verification build `74475394`), the fan in:

| The first parity prompt, 34 tokens in and 64 out | 2.4 GHz | 3.0 GHz |
| --- | --- | --- |
| Prompt | 128 tok/s (266 ms) | 150 tok/s (226 ms) |
| Decode | 23.3 tok/s (2,707 ms) | 25.9 tok/s (2,436 ms) |
| The same, verification build | 74.6 and 16.5 | 90.4 and 19.8 |

The five parity prompts match in both builds at 3.0 GHz; the other four: 146.6, 149.6, 150.6 and 142.0 tok/s prompt, 25.5, 25.5, 25.7 and 25.3 decode. The long generation: 151 tok/s prompt and 16.57 decode, from 129 and 15.07 (decode waits for memory, and gains nothing above 2.8 GHz: 16.49 there).

*The soak.* 30 boots of the long generation at 3.0 GHz, an hour: all 57,000 tokens right, 150.5 to 151.9 tok/s prompt and 16.56 decode in every one. Two more straight after, with the temperature printed: the hottest look 57.1 and 57.6 C, the fan at 4,200 to 4,600 turns a minute (about half). The firmware begins to slow the cores at 80 C.

*No fan.* The fan's plug pulled: five boots, each `clock : 2400 MHz`, the five parity prompts match, 127.5 tok/s prompt and 23.0 decode on the first; the same a second time. The plug back in: five boots at `clock : 3000 MHz`, the prompts match, 150 and 25.9.

*Tests.* `tests/fan.py` with `tests/rp1.s` (in `make test`): `fan.s` as a Linux program with RAM where RP1's registers are and stand-ins for the timer and the firmware; 11 cases, natively and under `-cpu cortex-a76`. Seventeen faults put into `fan.s` one at a time (the slope, the floor, the range, the second, a register spoiled, the wrong channel, the clock's other bits lost, the pin left an output and others) were each caught. `tests/soak.py` is the long generation above, for the board. `make test` 192 ok, `make test-qemu` 14.

*What it costs.* 256 bytes: the image is 22,780, from 22,524 (`fan.s` 220, 44 more in `kernel.s`, 8 less of padding). Per file: `boot.s` 900, `fdt.s` 1,053, `drivers.s` 864, `runtime.s` 1,108, `smp.s` 1,084, `kernel.s` 3,430, `serial.s` 828, `sd.s` 828, `fat.s` 492, `fbcon.s` 1,500, `fan.s` 220, `math.s` 2,220, `matmul.s` 2,660, `head2.s` 2,952, `tokenizer.s` 436, `transformer.s` 2,140. At 3.0 GHz the core has 1.00 V where 2.4 GHz has 0.87, and a board with no fan runs its 2.4 GHz at 0.92 V, because the 0.05 V is added at every rate.

*Not done.* More than an hour. A warm room, or a case. Any other board: the rate is this chip's. A voltage between: 0.05 V was the only step tried.

**M8: `g_xq` and the arena's start at fixed addresses (12 Dec 2026).** On Tim Ellis's word ("number 1 please": pin the hot loops' placement). Logs: `tests/logs/2026-12-11-pi5-place-code.log`, `2026-12-12-pi5-place-sweeps.log`, `-place-counters.log`, `-place-measure.log`, `-place-parity.log`, `-place-parity-exact.log`, `-fan-speed.log`.

*How.* One boot a figure: a 47-token prompt and 320 tokens generated, decode in ms, the board warm, 3.0 GHz. The image of 11 Dec gives 13,462.0 to 13,462.9 on seven boots through the day (with the watchdog added, 13,463.4 to 13,465.4 on fifteen), and every reply below is the same 320 tokens. Scratch images (not kept) moved one thing at a time: `nop`s in the code, bytes of `.bss` ahead of one buffer and as many taken off after it, bytes taken from the arena before the engine's buffers. From the fourth run on they carried the probe's watchdog.

*What does not move decode.* The engine's code, 4 to 64 bytes on: 13,455.8 to 13,485.0, 0.2% between best and worst (at 2.4 GHz 15,024.4 to 15,050.3). The code 4 KiB or 64 KiB on, the stacks, the small globals, the model with its copies, the output layer's buffers, each alone: within 4 ms.

*What does.* The address of `g_xq`, the quantised vector a matmul multiplies by: with nothing else moved, 13,237 to 13,615 over 28 places up to 96 KiB on, 2.8% between best and worst, and 1 KiB can be the whole of it (78, 79 and 80 KiB on: 13,571, 13,320, 13,287). With `g_xq` where it was, the arena's start: 13,356 to 13,501 over five places. The two are not independent: with `g_xq` 0x740 after a multiple of 128 KiB the arena 0 to 112 KiB on gives 13,227 to 13,238 in all eight places, and what is left is where in a 4 KiB page the arena starts: 13,185 to 13,287 over sixteen places 256 bytes apart. Any `.bss` added ahead of the engine moved both; that is the half a percent the entry of 11 Dec put down to the code.

*Why, as far as it is known.* A decoded token's matmuls run on one core, which takes the weights from memory as fast as it comes. The core's counters over the 320 tokens (cache refills at each level, bus accesses, stalled cycles, instructions; `-place-counters.log`) at a fast, the old and a slow place for `g_xq`: the refills at each level are within 1.3% of one another, the slow place has 8% more bus accesses, and the stalled cycles are 0.24 s fewer at the fast place and 0.14 s more at the slow one, which is the whole difference in time. So at the fast place the same lines are fetched and arrive sooner: the prefetching, not what the caches hold. Which addresses it likes was measured, not explained.

*What was done.* `engine/matmul.s`: `g_xq` 0x740 after a multiple of 128 KiB (`.balign` and `.space` in `.bss`). `runtime.s`: `arena_init` starts the arena 0xd00 into a page, where it rounded up to 64 bytes. Neither now moves when something else in the image grows.

| | 11 Dec | Now |
| --- | --- | --- |
| The first parity prompt, 34 tokens in and 64 out: prompt | 150 tok/s (226.8 ms) | 150 tok/s (227.4 ms) |
| The same: decode | 25.9 tok/s (2,435 ms) | 26.3 tok/s (2,400 ms) |
| The same, verification build | 90.4 and 19.8 | 90.6 and 19.9 |
| 320 tokens, 3.0 GHz, two boots each in turn | 13,462.4 and 13,462.4 ms | 13,179.5 and 13,179.2 ms |
| 320 tokens, 2.4 GHz (as with no fan), two boots each in turn | 15,032.4 and 15,032.6 ms | 14,879.3 and 14,879.5 ms |

2.1% of decode at 3.0 GHz, 1.0% at 2.4 GHz, where the places were not looked for. The five parity prompts match in both builds (image crc32 `d6195f02`, verification build `f65a3c3a`); the other four: 147.9, 150.0, 150.8 and 141.7 tok/s prompt, 25.8, 25.9, 26.2 and 25.8 decode. `make test` (192) and `make test-qemu` pass.

*What it costs.* 4 bytes in `runtime.s` (1,112, from 1,108), taken up by padding: the image is 22,780 bytes still. `.bss` ends 216 KiB later (0x22eb40, from 0x1f8b40), of which nothing is in the image. Per file: `boot.s` 900, `fdt.s` 1,053, `drivers.s` 864, `runtime.s` 1,112, `smp.s` 1,084, `kernel.s` 3,430, `serial.s` 828, `sd.s` 828, `fat.s` 492, `fbcon.s` 1,500, `fan.s` 220, `math.s` 2,220, `matmul.s` 2,660, `head2.s` 2,952, `tokenizer.s` 436, `transformer.s` 2,140.

*Seen on the way.* The image of 11 Dec stopped in the middle of a generation, at 3.0 GHz with 0.05 V added, after some 90 boots at that setting: nothing more on the serial port until Tim Ellis took the power off and on (`tests/logs/2026-12-11-pi5-place-hang.log`). Once; cause not known. Straight after that power-on the same image decoded the 320 tokens in 13,284 ms, 1.3% less than ever before, and was back at 13,463 thirteen minutes later. The fan held at full for six boots and at 30% for six gives the same figure (13,463.5 to 13,464.4): it is not the chip's heat as the fan changes it. Not explained.

*Not done.* The places for 2.4 GHz. A second board. Why.

**M7: what a display costs, and why (12 Dec 2026).** On Tim Ellis's word ("number 8 please"). Logs: `tests/logs/2026-12-12-pi5-display-cost.log`, `-display-none.log` (no display); the first try, which hung: `-display-hang.log`. Nothing in the image is changed by this entry.

*How.* The board powered on by Tim Ellis with the monitor (1920 x 1080) on it, the serial adapter moved from the KVM switch to the development machine so that the monitor could stay. A scratch image (not kept) at 3.0 GHz that asks for no frame buffer and draws nothing, with three commands at the prompt: a call to the firmware, a register read, a register write. One prompt of 47 tokens typed after `/clear`, 160 tokens of reply, the same every time; decode in ms, and core 0's counters.

| | Decode, ms | Prompt, ms |
| --- | --- | --- |
| No display (the same image, the boot before) | 6,303.0 to 6,307.8, eight runs | 309.4 to 311.1 |
| Display, as the firmware leaves it | 6,415.3 to 6,418.7, some thirty runs | 311.4 to 312.3 |
| The monitor's channel of the scaler switched off | 6,303.3 to 6,306.4, four runs | 310.5 to 311.1 |
| Switched on again | 6,415.5 to 6,417.1, three runs | 311.8 to 312.2 |
| The scaler's second channel (640 x 480, nothing on it) switched off | 6,415.3 to 6,417.9, four runs | 311.8 to 312.1 |

*The cause.* The scaler reads the frame from memory for every picture: 1920 x 1080 at 16 bits, 60 times a second, 249 MB/s. With its channel off (`DISP0_CTRL0` at 0x107c580100, bit 31; the scaler is the D0 chip's, channels at 0x100, 0x140, 0x180) decode is what it is with no display, at once, and with it on again the cost is back at once: 1.8% of decode, 0.35% of a prompt. 249 MB/s beside the 13 to 14 GB/s that decode takes its weights at is 1.8%. The counters agree: the same bus accesses either way, 0.34e9 more cycles on core 0 with the display, all of them stalled. It is not heat: the chip was at 54 to 58 C through all of the last three rows.

*What does not change it.* The firmware's blank-screen call (tag 0x00040002) is answered and nothing changes. Asked for 32 bits or for 640 x 360, the firmware keeps its one buffer (0x3f800000, 4,147,200 bytes, 16 bits): the calls are answered and the scaler reads what it read. The second channel is enabled by the firmware with nothing plugged in and costs nothing that can be measured.

*What would.* Fewer bytes a second: a smaller frame for the scaler to enlarge (960 x 540 would be a quarter, about 0.45%, and is the size `fbcon.s` already draws without doubling), or fewer bits a pixel. The firmware does not do either when asked while the image runs, so it would be `config.txt`'s frame buffer lines, if this firmware obeys them, or a display list of our own. Not tried; put to Tim Ellis.

*Seen on the way.* Straight after a power-on the first runs are faster and reach the steady figure in about twenty seconds: with the display 6,333, 6,374, 6,415 and then 6,416 to 6,418 (the chip at 30, 37, 39 C), and in the boot before 6,333, 6,365, 6,404. This is the 1.3% of the entry above, and it is there with a display and without: memory that has just been powered, not the display. Not explained.

**M4 reviewed (12 Dec 2026).** On Tim Ellis's word, of the two things M4 settled beyond the design: "if either of those are improper fix them, else this point is done". Nothing in the image is changed.

*An ERROR in the middle of a TOKEN stream.* Proper on the Pi. While a generation runs `serial.s` answers any frame but a valid CANCEL with BUSY or BAD_FRAME, between forward passes, so no frame is cut by another; the generation goes on, and every GENERATE still gets its one DONE or one ERROR. The fault was on the host: `tools/llmserial.py` took any ERROR as the end of the reply, so the TOKENs and the DONE still to come were read as the next request's answer. A test that sends a PING at the third token failed with it. Now BUSY or BAD_FRAME after a TOKEN is not the reply's end, and a CANCEL that had been sent is sent again; a BAD_FRAME before any TOKEN with a CANCEL sent is settled by a PING (READY: the GENERATE was the damaged frame; BUSY: the CANCEL was). `docs/DESIGN.md`, section 9, says how a host tells the two.

*A request cancelled during prefill leaves the conversation untouched.* Proper. `generate` goes back to the stored position and stores none: the prompt's entries in the cache lie past it and the next turn writes over them. One case the design did not say: the reset flag, and the other port's turn, end the conversation before the prompt goes in, and a cancel does not bring it back; DONE reports position 0. Now it says so, and it is tested.

*Tests.* `tests/protocol.py`, a new check `host`: BUSY in a reply through the library, a damaged CANCEL in decode and in prefill, a damaged GENERATE followed by CANCEL, the reset flag with a cancelled prompt. `make test-serial` passes.

**M8: the cores' rate follows the fan (12 Dec 2026).** On Tim Ellis's word ("fix 1 and 4"; the fourth of the list put to him was that a fan stopping while the image runs is not noticed). D15 says so now; the tag `clock-at-start` is the commit before. Logs: `tests/logs/2026-12-12-pi5-fan-stop.log`, `-fan-parity.log`, `-fan-parity-exact.log`.

*The change.* `fan_poll`, once a second, after it has set the fan's speed: does the fan turn (RP1's count of its turns a minute, 0 or not)? If that is not as at the last look, the cores' rate is set: 2.4 GHz with the fan still, the ARM clock's limit, asked of the firmware then, with it turning. The first look always sets a rate. `kernel.s` calls it where its own one look was, after the model's load, and keeps the rate it returns for the banner; `fan_rpm` is gone. While the fan does as before the firmware is asked what it was asked before, the temperature, and no more. Nothing is printed when the rate changes: it would land in a reply.

*Tests.* `tests/fan.py`, 14 cases from 11: the firmware's stand-in answers for the ARM clock's limit (a different one each time) and sets a rate (7 Hz off what it is asked, so that what `fan_poll` returns is seen to be its answer); no fan, a fan, one that stops and starts, one that does so between two looks, and stops and starts in the 2,000 looks at random. `fan.s` broken in 19 ways: 18 caught, and the nineteenth (the two numbers the fan's state is kept as, the other way round) does nothing different. `make test` 198 ok, `make test-qemu` 14 ok.

*On the board,* 3.0 GHz, a display attached. The tree's image with scratch commands at its prompt to read a register, write one and ask the firmware (not kept). The fan was stopped by giving its pin back to software as the firmware leaves it (0x85 in GPIO 45's function register: held high, the fan stands still) and started by giving it to the PWM again (0x80); rate, turns and temperature read once a second; a turn is 25 prompt tokens and 160 generated:

| | Rate, by the firmware | Turns a minute | The turn: prompt, decode, ms |
| --- | --- | --- | --- |
| At the start | 3,000 MHz | 3,810 | 170.7, 6,433.5 |
| The fan stopped | 3,000 MHz 1.1 s later, 2,400 MHz 2.5 s later | 0 from 1.1 s | 199.8, 7,264.6 |
| Started again, 20 s on | 3,000 MHz 1.3 s later | 2,651 | 170.5, 6,433.4 |
| Stopped as a turn began | 2,400 MHz after it | 0 | 170.8, 7,115.4 |
| Started again | 3,000 MHz 1.2 s later | 2,833 | |

The four turns printed the same bytes. So the rate changes between two tokens of a reply and nothing is lost by it. The five parity prompts match in both builds; the first: 149.78 tok/s prompt and 26.24 decode (149.52 and 26.25 before), the verification build 90.50 and 19.85.

*Not tried.* The plug pulled with the power on: nobody was at the bench. A fan on the edge of standing still would take the rate down and up with it, a second at a time; not seen.

*What it costs.* 64 bytes: the image is 22,844, from 22,780 (CRC-32 `dc2f0b07`; the verification build 23,228 as before, `6c89e22b`). `fan.s` 308, from 220; `kernel.s` 3,378, from 3,430; 28 more of padding. 8 bytes of BSS, and `.bss` ends where it did. They buy an overclock that does not go on without its cooling. Per file: `boot.s` 900, `fdt.s` 1,053, `drivers.s` 864, `runtime.s` 1,112, `smp.s` 1,084, `kernel.s` 3,378, `serial.s` 828, `sd.s` 828, `fat.s` 492, `fbcon.s` 1,500, `fan.s` 308, `engine/math.s` 2,220, `engine/matmul.s` 2,660, `engine/head2.s` 2,952, `engine/tokenizer.s` 436, `engine/transformer.s` 2,140.

**M8: a watchdog (12 Dec 2026).** On Tim Ellis's word ("fix 1 and 4"; the first of the list put to him was the watchdog: a hang made on purpose, and the watchdog in the shipped image). Logs: `tests/logs/2026-12-12-pi5-wdog-scratch.log` (the probe's watchdog in a scratch image, before the tree had one), `-wdog.log`, `-wdog-parity.log`, `-wdog-parity-exact.log`, `-wdog-fan-stop.log`, `-wdog-fan-watch.log`.

*The change.* `drivers.s` gains `wdog`: the counter at its most, sixteen seconds, and a full reset at 0, as the probe has set it since M5 and Linux's `bcm2835_wdt.c` does. `fan_poll` calls it at its look once a second, so the count starts at the first look, after the model's load, and an image that no longer comes by `fan_poll` is reset. `fatal` ends in `sys_stop`, which turns the watchdog off (Linux's value for that) and halts: a message such as "no model" stays where it is. A trap's handler halts with the watchdog running. `/halt` and `/reboot` go to the firmware as before, and fall into `sys_stop` should it return.

*Tests.* `tests/fan.py`: the watchdog's stand-in counts its calls, one for each look and none between. `fan.s` broken in two more ways (no call; a call at every poll): both caught. `wdog` and `sys_stop` are twelve and five instructions of register writes with no host test; the board is theirs. `make test` 198 ok, `make test-qemu` 14 ok, `make test-serial` 11 checks ok.

*On the board,* 3.0 GHz, the tree's image with scratch commands at its prompt (not kept): `/h`, an endless loop; `/r` of an address that is not mapped, a trap; `/s`, the write `sys_stop` makes and then 40 s in a loop without a feed.

| What | Result |
| --- | --- |
| 40 s at the prompt, then a turn of 160 tokens | No reset |
| `/s` | The prompt again after 43.0 s: no reset, and none in the 20 s after, fed again |
| `/r` of `0x20_0000_0000` | The trap's line, then the loader's 21.8 s later |
| `/h` | The loader's line 21.3 s later |
| 45 minutes: 95 turns of 160 tokens, the rate and the fan read every 2 s | No reset, no hang; decode 6,439.3 to 6,441.0 ms |
| The fan stopped and started, as in the entry above | The same: down 2.5 s after, up 1.3 s after |

Of the 21 s some 5 are the firmware's, from the reset to the loader. The five parity prompts match in both builds; the first: 150.06 tok/s prompt and 26.24 decode (149.78 and 26.24 before), the verification build 90.50 and 19.85.

*What this does not say.* Why the two scratch images of the night before, which fed the same watchdog the same way, were not reset when they hung. A loop and a trap are; whatever stopped those boards was neither, or stopped the watchdog too.

*What it costs.* 64 bytes: the image is 22,908, from 22,844 (CRC-32 `6bd4ffe7`; the verification build 23,356, `bc798707`). `drivers.s` 932, from 864; `fan.s` 312, from 308; 8 less of padding. They buy a board that comes back by itself: reset within 16 s of hanging, and from a reset to the prompt, the conversation gone, is the 12 s of any start. Per file: `boot.s` 900, `fdt.s` 1,053, `drivers.s` 932, `runtime.s` 1,112, `smp.s` 1,084, `kernel.s` 3,378, `serial.s` 828, `sd.s` 828, `fat.s` 492, `fbcon.s` 1,500, `fan.s` 312, `engine/math.s` 2,220, `engine/matmul.s` 2,660, `engine/head2.s` 2,952, `engine/tokenizer.s` 436, `engine/transformer.s` 2,140.

**M8: the two fixed addresses at 2.4 GHz: looked for, nothing better (12 Dec 2026).** On Tim Ellis's word ("fix 3"; the third of the list put to him was that the addresses had been found at 3.0 GHz and not looked for at 2.4, where they gave 1.0% and not 2.1%). Log: `tests/logs/2026-12-12-pi5-place24.log`. Nothing in the image is changed.

*How.* As in the entry of the fixed addresses: one boot a figure, the 47-token prompt and 320 tokens generated, decode in ms. Scratch images (not kept) with the rate held at 2.4 GHz as if no fan turned (the fan turning), and one or both of the two places moved; where `g_xq` moved, all after it stayed. Every reply the same 320 tokens. The tree's places, eight boots through the run: 14,880.1 to 14,883.8.

| Moved | Places | Decode, ms |
| --- | --- | --- |
| The arena's start within its page, 256 bytes apart | 15 | 14,891 (0xb00) to 14,993 (0x200) |
| The same, 64 bytes apart from 0xc40 to 0xd80 | 5 | 14,896.9, 14,879.6, 14,880.3, the tree's, 14,882.3, 14,890.1 |
| `g_xq` within its page, 256 bytes apart | 15 | 14,884 (0x840) to 15,302 (0xc40) |
| The same, 64 bytes apart from 0x640 to 0x880 | 8 | 14,976.5, 14,969.9, 14,880.4, 14,882.6, the tree's, 14,887.5, 14,889.1, 14,889.2, (0x840), 14,885.4 |
| `g_xq` 4, 8, 16, 32 and 64 KiB on | 5 | 14,961.6 to 14,970.9 |
| Both: `g_xq` at 0x440, 0xb40 or 4 KiB on, the arena at 0x100, 0x900 or 0xb00 | 9 | 14,909 to 15,021 |

*So.* Of 57 other places none is faster than the tree's by more than the 3 ms one image differs from itself. The places found at 3.0 GHz are the fast ones at 2.4 GHz too, and worst to best is the same 2.8% there. That they gave 1.0% at 2.4 GHz and 2.1% at 3.0 is the old places: they were not as slow at 2.4. `g_xq` at 0x740 lies in a level stretch from 0x6c0 to at least 0x880, two steps of 64 bytes from its lower edge (0x680 is 0.6% slower); the arena's 0xd00 has two level steps below it and one above.

*Not done.* The same fine steps at 3.0 GHz. A board without a fan in fact: these ran with the fan turning and the rate held down.

**M8: faster just after power-on: it is the board's temperature, and two speeds (12 Dec 2026).** On Tim Ellis's word ("fix 2"; the second of the list put to him was the 1.3% of the first twenty seconds after a power-on, not explained), and his thought while it ran: "perhaps this can be better with better cooling approach". Log: `tests/logs/2026-12-12-pi5-warmup.log`. Nothing in the image is changed.

*How.* No power was cut. A scratch image (not kept): the tree's with the fan held at full and commands at the prompt to ask the firmware and to write a register. The board cooled by its cores at 1.5 GHz and the fan at full, or kept warm by the fan stopped; then 3.0 GHz and the 47-token prompt typed after `/clear`, 160 tokens of reply or 24, decode in ms, the chip's temperature read before each. No display.

*It comes back whenever the board is cool.* Warm, 41 to 48 C: 6,305.6, 6,305.5, 6,306.8. After eight minutes at 1.5 GHz, 26.8 C: 6,223.0, 6,249.4, and then 6,305.3 to 6,306.0 six times. After five minutes at 2.4 GHz with the fan stopped, 40.6 C: 6,308.4, 6,305.0, 6,305.0, 6,305.0. So not the power-on, and not the rate having been lower: the temperature.

*Two speeds and a step between.* Replies of 24 tokens one after another from 26.8 C: twelve at 857.97 to 858.22 ms over 17 s, the chip reading 39.5 C at the last; then 869.48, 858.30, 871.39; then thirty at 869.16 to 869.61. Nothing in between: 1.3% in one step. The prompt's 47 tokens: 309.5 to 309.8 ms before, 310.6 to 311.4 after, 0.4%.

*What it most likely is.* The memory's refresh. The memory chip reports from its own temperature whether it may be refreshed at half or a quarter of the rate, and a refresh is time in which nothing is read; a Raspberry Pi engineer said as much of this board in 2024 (quoted in Jeff Geerling's "Raspberry Pi boosts Pi 5 performance with SDRAM tuning"), and the boot loader here is two years newer. It fits: two levels, a step at a temperature, the work that waits for memory (decode) changed by three times as much as the work that waits less (the prompt). It was not read from the memory: the controller's registers are not documented. The chip's sensor, the only one there is, reads the processor; the memory chip is beside it and has its own.

*What cooling can do,* 3.0 GHz, 160 tokens, 6,305 the slow figure and 6,223 the fast:

| Between turns | Fan | Decode, ms |
| --- | --- | --- |
| A turn every 28 s (the watch of the watchdog's entry, a display attached), cores waiting at 3.0 GHz, chip 42 to 45 C | The image's own: 30% | The slow figure every time, 95 turns |
| 25 s, cores waiting at 3.0 GHz, chip 36 falling to 34 C | Full | 6,301.0, 6,299.7, 6,298.0, 6,296.2, 6,294.7 |
| 60 s, then 120 s, the same, 32 C | Full | 6,295.0, 6,278.8 |
| 30 s with the cores at 1.5 GHz, 30 C | Full | 6,300.4, 6,285.0, 6,285.1, 6,269.8 |
| 10 s with the cores at 1.5 GHz, 32 C | Full | 6,280.8, 6,292.9, 6,290.8, 6,289.6 |
| Eight minutes with the cores at 1.5 GHz, 27 C | Full | Fast for 17 s, then slow |
| None: one reply after another | Full, and 30% | Slow (the entry of the fixed addresses: 13,463.5 to 13,464.4 either way) |

So the fan at full, 8,400 to 9,000 turns a minute where the image holds 2,600, buys 0.1 to 0.4% of decode in a conversation with pauses and nothing in a long reply; slowing the cores while they wait adds up to 0.2%. Even from the coldest start the fast speed lasts 17 s of work: what warms the memory past its step is the work itself or the processor beside it; which, and whether the bench's cooler touches the memory chip at all, was not looked at. The image's fan never stops (30% is its least); the fan heard full and then still during these runs was the test's doing.

*Decided here.* Nothing changed: 0.1 to 0.4% is not worth a fan at full. The whole 1.3% would need the memory chip itself kept under its step while it works, which is hardware: a heat sink or moving air on it. Not tried.

**M8: the key/value cache made smaller without changing a float: looked at, nothing there (12 Dec 2026).** On Tim Ellis's word ("can the kv-cache not be compressed instead for a performance/space gain", "in a way that does not affect arithmatic", "research it if there is time"). No board: the engine as a Linux program, a scratch copy whose `softmax` counts every attention weight by its exponent (not kept); its reply to the first parity prompt is the oracle's.

*What could be exact.* The cache is 32-bit floats, 448 MiB at a context of 2,048, read whole for every token. A narrower form cannot give the same floats back (keys and values are sums of float products and use the whole mantissa), and a lossless coder decodes far slower than the 13.6 GiB/s the memory gives the bytes at. That leaves leaving positions out. `expf4` gives +0 below -87.34, so a position whose score is that far under its head's largest has a weight of exactly 0, and its value adds nothing: such a position's value need not be read, and with a coarse copy of the keys to prove the score, as `head2.s` does for the output layer, nor its key.

*The count.* One thread, greedy.

| Reply | Weights counted | Exactly zero | Smallest | Under 2^-25 | 0.001 and more |
| --- | --- | --- | --- | --- | --- |
| The first parity prompt, 64 tokens | 2.1 million | 0 | 2^-54 | 0.6% | 41.3% |
| A story, 274 tokens from a prompt of 26 | 20 million | 0 | 2^-67 | 1.1% | 26.1% |
| An essay, 1,500 tokens from a prompt of 47: every token | 536 million | 0 | 2^-91 | 4.8% | 7.1% |
| The same, the tokens with 512 positions and more behind them | 477 million | 0 | 2^-91 | 5.2% | 5.8% |

No weight is zero, and none is within 2^35 of it: there is nothing to leave out. A weight under 2^-25 is too small to move a sum near 1 by its last bit, but it is one in twenty at best, and leaving those out is not exact (the sum is of 128 values of either sign, and of other small terms). So the cache cannot be read in fewer bytes and give the same tokens for certain; the 16-bit form in the table above stays the way to read fewer, at its price.

**M8: the LLM port's receiver, hardened for three wires (12 Dec 2026).** On Tim Ellis's word ("do 4 serial hardening work. note we only have tx/rx/gnd pins on this board"). The tag `serial-before-overrun` marks the code before it. Logs: `tests/logs/2026-12-12-pi5-serial-wire.log` (every run over the wire, the ones that failed too), `-serial-parity.log`, `-serial-parity-exact.log`.

*The plan's two ways, and the one taken.* The plan says RTS/CTS or an interrupt-fed ring, whichever costs fewer bytes. RTS/CTS needs two wires more than there are. A ring fed by interrupts bends rule 5 (interrupts masked, everything polled), and for the header's UART, which is RP1's, it means the PCIe bridge's interrupts as well; it was not built and is not proposed. Taken instead: the receive rule stays the flow control, the receiver empties the UART at every look, and a host that sends too much is told at once.

*How it was run on a wire.* The bench has the debug connector only, so a scratch build put the LLM port there and left the console out (not kept; it resets on a frame the protocol does not have). That is the first time the frame protocol has run on the Pi at all.

*What the wire showed.*

| What | Result |
| --- | --- |
| The protocol suite as it was, on the Pi | All but one check: the largest GENERATE sent into a running reply lost its end in the UART and the Pi said nothing, since it had seen no zero |
| Idle receive: 600 frames of 2,050 bytes at each of 115,200, 230,400, 460,800 and 921,600 baud | All whole: the idle loop comes by the UART in under 0.35 ms |
| How the Pi's PL011 says it has lost bytes: 40 bytes without a zero after token 5 of a reply, one zero after token 12 | Twice for one loss: in its status register at once (`UARTRSR` bit 3, cleared by a write), and in bit 11 of the next byte it takes, however much later, which that write does not take back. QEMU's never loses a byte |
| A look that took one frame, 40 PINGs sent into a reply and CANCEL sent again at each ERROR | The UART never emptied: every look found it full and what came between lost. The CANCEL did not arrive in 17 tokens, and ten ERRORs were still to come after DONE |

*The change.* `llm_getc` (`drivers.s`) no longer shares the console's receive: with nothing waiting it reads the status register, and if bytes have been lost it clears that and says so, once. `frame` (`serial.s`) answers that with BAD_FRAME there and then and refuses what it was collecting and everything up to the next zero, which is answered with BAD_FRAME once more. A look during a generation (`serial_busy`, and the generation's own poll) takes every frame that waits, up to 16, all 32 bytes can hold, or up to a CANCEL; the bound is there so that a host that never stops sending cannot hold a look for ever, the watchdog being fed from the same loop. An idle look still takes one frame: the idle loop is fast. `tools/llmserial.py` starts a frame it sends again after an ERROR with a zero. Section 9 of the design has the rule ("Receive rule", "Lost bytes").

*Tests.* New, in `make test`: `tests/frames.py` with `tests/ser.s`, `serial.s` as a Linux program against a model of the rules in Python, 29 cases, natively and on an emulated Cortex-A76; it is where the lost-bytes code runs off the board. `serial.s` broken in 20 ways: 18 caught; the other two change nothing that can be seen (an empty UART counted as a frame; one byte fewer refused after a loss, which the frame check refuses anyway). `tests/protocol.py --port` gains the check `lost`, and its `errors` check takes a real UART's answers to the largest frame. `make test` 256 ok, `make test-qemu` 14 ok, `make test-serial` 11 checks ok.

*On the board,* the final code, scratch build as above:

| Run | Result |
| --- | --- |
| The whole of `tests/protocol.py` | 10 checks ok, 1,000 requests in 332 s among them |
| 5,000 requests | 1,661 s, no framing error, every reply the reference's |
| 250 replies of 40 tokens with 40 to 2,059 bytes sent into each: the largest frame, 40 PINGs, bytes at random with and without a zero; a CANCEL after 123 of them | 989 ERRORs. Every reply whole, or cancelled at most 3 tokens after the bytes' end where a CANCEL followed; READY to the PING after each; the same question's reply unchanged every tenth round |
| One loss, as in the table above | One BAD_FRAME at the next look, one at the zero |
| The five parity prompts from bootargs, the tree's image, both builds | Match, all ten |

The same three runs passed on the version before the last (a loss said twice, as the UART does): 5,000 requests, 250 replies, 1,144 ERRORs.

*Speed,* the first parity prompt, before and after: prefill 150.06 and 149.70 tok/s, decode 26.24 and 26.22. The look is a few instructions longer once a token.

*Size.* The image is 23,036 bytes (22,908): `drivers.s` 980 (932), `serial.s` 876 (828), and the rest is alignment. The 96 bytes buy a host that is told when it has sent too much, a CANCEL that gets through whatever was sent before it, and a port that is in step after either. Per file: `boot.s` 900, `fdt.s` 1,053, `drivers.s` 980, `runtime.s` 1,112, `smp.s` 1,084, `kernel.s` 3,378, `serial.s` 876, `sd.s` 828, `fat.s` 492, `fbcon.s` 1,500, `fan.s` 312, `engine/math.s` 2,220, `engine/matmul.s` 2,660, `engine/head2.s` 2,952, `engine/tokenizer.s` 436, `engine/transformer.s` 2,140. The verification build is 23,420 (23,356).

*Not done.* The plan's 24-hour soak. The header's pins. A generation at a rate above 115,200.

**M8: a batch against a token at a time, number for number (12 Dec 2026).** A test only; nothing in the image changes. Found while trying the first of the ideas above: the last layer's work for prompt tokens left out, then broken on purpose six ways, and the parity run passed four of the six. One was a real fault in the making: the last token's attention in the last layer reading up to the wrong position, which changes that token's logits and none of the five prompts' tokens. Parity compares tokens with the oracle's, and a token can survive a wrong number.

*The test.* `tests/run.s` asked for no tokens takes the prompt through `forward_n` in batches, keeps the logits and the whole key and value cache, fills them as fresh memory is, takes the prompt again through `forward` a token at a time, and compares every byte; `forward_n` has also to take what it says it takes and leave the buffers where they were. `tests/same.py` runs it on the five parity prompts and on one of 137 tokens, three batches: 1 and 4 threads and the verification kernel in `make test`, and on an emulated Cortex-A76 in `make test-a76`, where it passes too (nine minutes). With the parity run it catches all six. `make test` 274 ok.

It also says something that had rested on the kernel's own vectors and on tokens until now: a batch gives every token the bits one pass gives it, logits and cache.

**M8: the last layer's unread work left out of a prompt (12 Dec 2026).** On Tim Ellis's word ("doing 3 in the above list (skip last layers output work) would be a potentially quick win to start with"). Logs: `tests/logs/2026-12-12-pi5-last-layer-before-1.log`, `-after-1.log`, `-before-2.log`, `-after-2.log`, `-last-layer-exact.log`.

*The change.* Of the last layer, a token that gets no logits gives the cache its keys and values and nothing else that is ever read: its attention, both feed-forward matmuls and the two additions go into an `x` no later layer takes. `forward_n` now stops such rows there. In the last layer, once the cache is filled, the row the logits come from goes on alone, and none does when no logits are wanted: a batch of a long prompt that is not its last, and the passes that close a turn in the cache. Every number that is read is computed as before, by the same operations; the cache holds the same bytes.

*Tests.* `tests/same.py`, written for this (the entry above), and the parity run: the change broken six ways, all six caught between them. `make test` 274 ok, `make test-qemu` 14 ok, `make test-serial` 11 checks ok.

*On the board,* 3.0 GHz, the five parity prompts from bootargs, the image before and after in turn, twice. All twenty replies match the oracle; the verification build's five too (prefill 92.73 tok/s, where it was 90.56).

| Prompt | Prefill before, tok/s | After | Decode before, tok/s | After |
| --- | --- | --- | --- | --- |
| phase1-cache-64 | 149.68, 149.57 | 153.16, 153.50 | 26.24, 26.24 | 26.24, 26.23 |
| en-concise-64 | 147.33, 147.12 | 150.76, 150.58 | 25.82, 25.82 | 25.82, 25.82 |
| ru-utf8-64 | 150.30, 150.01 | 153.60, 153.41 | 25.88, 25.88 | 25.88, 25.88 |
| logic-math-96 | 150.94, 151.09 | 154.61, 154.51 | 26.13, 26.14 | 26.13, 26.13 |
| think-mode-192 | 141.36, 141.77 | 144.17, 144.22 | 25.73, 25.74 | 25.73, 25.73 |

*Speed,* the first parity prompt, before and after: prefill 149.68 and 153.16 tok/s, decode 26.24 and 26.24. A prompt gains 2.3%; a decoded token goes through the whole last layer as before. The two passes that close a turn are each a twenty-eighth shorter, which no figure here shows.

*Size.* `engine/transformer.s` is 2,192 bytes (2,140): the 52 buy the 2.3%. The image stays 23,036, the bytes taken from its alignment; the verification build is 23,484 (23,420).

**M8: the next tokens guessed from the conversation and checked in the same pass (13 Dec 2026).** On Tim Ellis's word for the second of the list put to him ("fix 2"). Logs: `tests/logs/2026-12-12-pi5-guess-cost-1.log`, `-2`, `-3`, `-4`, `-8` (a pass's cost); `-guess-chat-before.log`, `-guess-chat-after.log` (twelve conversations); `2026-12-13-pi5-guess-2900-old29.log`, `-new29.log`, `-a329.log`, `-guess-2900-final.log`, `-guess-3000-final.log`, `-guess-3000-final-exact.log`.

*The change.* A greedy reply repeats the conversation: a list written out again, a paragraph corrected, a sum checked. The engine now keeps the token fed at each position. Before the pass for a new token, `generate` looks back for the last place where that token followed the one before it; if there is one, the pass takes the two tokens that came next there as well, as guesses for the next two positions. Each row's logits are then computed only when wanted: row 0's give the next token as before, and if that is the first guess, row 1 is already the pass that token needed, and so on. A wrong guess costs its row and nothing else; its keys and values are written over before anything reads them. Every token is picked from the same numbers as before, so the tokens are the oracle's. A sampled reply is not guessed for. How it works is in docs/DESIGN.md, section 8.

*What a pass costs,* measured before anything was built (3.0 GHz, context near 100): a pass of 1, 2, 3, 4 and 8 rows without logits is 30.0, 42.3, 39.1, 48.9 and 66.5 ms; a token with its logits was 38.1. So two guesses cost 9 ms and each right one saves 31. Replayed on twelve recorded conversations, two guesses from a match of two tokens came out best.

*A pass at a long context.* The first build was no faster on long conversations with thinking on: at a context of 1,400 a pass with guesses cost 56 ms more than one without, not 9. A pass of more than one row gave its attention to the pool, and four cores reading the one key and value cache get half of what one core does (D11's finding, for the weights). `par_attn` now keeps a pass of up to three rows on the calling core, as it did a single token. No bytes; at 2.9 GHz the longest conversation went from 18.45 to 19.82 tok/s, the three others up by 1.3 to 2.4%.

*Tests.* `tests/record_refs.py` records six conversations from the oracle's `--chat` (`tests/expected/chat/`: 2,665 reply tokens; two end at the end of a small context with guesses in hand). `tests/qemu.py` types them at the console and compares every turn's tokens, under KVM all six and under an emulated Cortex-A76 two; `tests/hw.py` does the same on the board after the five prompts. Before that the image's replies on twelve conversations of 10,054 tokens were compared with the oracle's: the same. The change broken fifteen ways: eleven are caught by these (one by hanging), and four only make it slower, which no host test sees. One of the eleven, rows taken past the context's end, passed a first context-filling case; the two there now were found by trying 50. `make test` 274 ok, `make test-qemu` 20 ok, `make test-serial` 11 checks ok, `make test-qemu-a76` 15 ok.

*On the board.* All eleven checks of `tests/hw.py` pass at 2.9 GHz (a build that asks for that rate) and at the card's 3.0 GHz, the verification build's too. At 3.0 GHz one run in eleven of the longest conversation gave one wrong token; that is the board's rate and has an entry of its own below.

| Conversation, decode tok/s over all its turns | Before | After |
| --- | --- | --- |
| edit (4 turns, 163 tokens) | 24.84 | 32.04 |
| email (4 turns, 272) | 24.62 | 34.41 |
| maths (4 turns, 403) | 23.53 | 26.69 |
| maths-think (4 turns, 1,600, thinking on) | 18.11 | 19.92 |

Before is the image of the commit before at 2.9 GHz; decode does not move with the rate (the first parity prompt: 26.24 at both). Of the twelve conversations timed with the first build at 3.0 GHz, the six not kept as tests went from 21.10, 21.63, 21.90, 24.40, 20.44 and 19.96 tok/s to 25.08, 25.55, 21.74, 24.76, 25.22 and 19.99: a reply that repeats nothing gains nothing, and one lost 0.7% before attention was kept on one core.

*Speed,* the first parity prompt, before and after: prefill 153.16 and 152.87 tok/s, decode 26.24 and 27.95. At 2.9 GHz: prefill 149.88 and 149.65, decode 26.24 and 27.95.

*Size.* The image is 23,228 bytes (23,036): `kernel.s` 3,530 (3,378), `engine/transformer.s` 2,228 (2,192), `smp.s` 1,084 as it was. The 192 buy 6.5% of decode on a plain question and up to 40% on a conversation that revises what was said. Per file: `boot.s` 900, `fdt.s` 1,053, `drivers.s` 980, `runtime.s` 1,112, `smp.s` 1,084, `kernel.s` 3,530, `serial.s` 876, `sd.s` 828, `fat.s` 492, `fbcon.s` 1,500, `fan.s` 312, `engine/math.s` 2,220, `engine/matmul.s` 2,660, `engine/head2.s` 2,952, `engine/tokenizer.s` 436, `engine/transformer.s` 2,228. The verification build is 23,676 (23,484). The engine's memory grows by 8 KiB, the tokens' history.

*Not done.* The speed has no host test: a build that never guesses passes them all. Guesses for a sampled reply. More than two guesses, or a longer match, which the replay did not favour at these costs. The LLM port's protocol on the board over a wire with this image (it ran in QEMU): a host now gets up to three TOKEN frames together.

**The board does not hold 3.0 GHz: the same pass twice, different numbers (13 Dec 2026).** Found by the entry above; it is not caused by it. Logs: `tests/logs/2026-12-12-pi5-guess-chat-after.log` (the wrong token), `-guess-chat-after-again.log`, `-guess-rep-new3000-1.log` to `-5.log`, `-guess-crc-1.log`, `-guess-stress-1.log`, `-guess-stress-long-1.log`, `-guess-stress3-1.log` to `-3.log`, `-probe-3000-1.log`, `-2.log`, `-probe-2400-1.log`, `-2.log`, `-probe-3000-fanfull-1.log`, `-probe-2900-1.log`, `-probe-2800-1.log`, `2026-12-13-pi5-probe-3000-onerow-1.log`, `-probe-2900-soak-1.log` to `-3.log`.

*What was seen.* The last of twelve conversations timed on the board gave a token that was not the oracle's: turn 4, token 31, " do" for " calculate". The oracle's logits there are 23.36 and 23.25, too far apart for rounding to matter. The same image and conversation again: right, five times, and right in five runs of later builds. Under KVM it was right every time (the count was not kept). The token came from a guessed row, so the guessing was looked at first, and the weights' copies that a pass of several rows reads (D11): the model and its three copies have the file's CRC-32 after every turn.

*The probe* (`tests/passes.py`, kept as a bench tool). A build that, after each turn's statistics, does one pass of three rows at the conversation's end and their logits 2,000 times, and compares every number with the first time's. The arithmetic has no chance in it. On the `edit` conversation, four turns, so 8,000 passes a run:

| Rate, with `over_voltage_delta=50000` | Checks that differ, of 8,000 passes | The chip |
| --- | --- | --- |
| 3.0 GHz | 17; 142 | 69 to 71 C |
| 3.0 GHz, the fan held at full | 8 | 69 to 71 C |
| 3.0 GHz, passes of one row (16,000) | 2 | 58 to 60 C |
| 2.9 GHz | 0; and 0 in three runs more (24,000) | 68 to 71 C; 60 to 69 C |
| 2.8 GHz | 0 | 68 to 70 C |
| 2.4 GHz | 0; 0 | 61 to 63 C |
| The same build in QEMU under KVM (24,000) | 0 | |

A check is the three rows' hidden states, or one row's logits. What differs at 3.0 GHz is of every kind: a whole pass a little off, one row of the output layer, four rows that are computed together. The clock was not changed by the fan's look in any run. Earlier forms of the probe counted 84 in 24,000 passes, and before that 1 in 8,800, the same evening: the rate of faults varies a great deal, the fact of them does not.

*What it means.* At 3.0 GHz with 0.05 V added this chip miscomputes under load, a few times a minute in passes of three rows at 70 C, and about once in five minutes in passes of one row at 59 C, which is what a decode was before this change. Most faults move a logit a little and no token; one moved a token. The choice of 11 Dec rested on 1,900 tokens compared at each rate, twice, and that could not see this. It is not heat that the fan can take away: the fan at full leaves the chip at the same 70 C and the faults there, and passes of one row fault at 59 C. 2.9 GHz at the same voltage gave none in 32,000 passes. Decode is the same at 2.9 and 3.0 GHz, held by memory as it is; a prompt is 2.1% slower (the entry above).

*Decided (13 Dec 2026).* Tim Ellis: "arm_freq=2900". He would have kept 3.0 GHz if it could be made to work ("prefer to avoid lowering from 3ghz if we can make it work"); more voltage (`over_voltage_delta` above 50000, the chip at 70 C already) is the one thing that was not tried. `sdcard/config.txt` and the bench card ask for 2,900; D15 has it.

*Not done.* Any voltage but the two. More than one evening at 2.9 GHz, a warmer room, a second board. Which core faults, or whether it is the memory.

**M8: a prompt kernel on rows laid four side by side: timed, slower, not built (13 Dec 2026).** On Tim Ellis's word ("do as you say for one, we can do it in a branch"). Logs: `tests/logs/2026-12-13-pi5-kbench-il-1.log` (a probe that did not return; the watchdog reset the board), `-2.log`, `-3.log`. The probes were in the branch `interleaved-rows` (`tests/kbench.s`, commit f54f001), not here; the branch was deleted on 14 Dec 2026, the entry of that day.

*The idea.* llama.cpp lays four rows' weights side by side, sixteen bytes holding four weights of each, so that `sdot` by element gives the four rows' sums in four lanes and every vector of a batch shares each load. It measured 1.23 and 1.98 times for prompts on a Pi 5.

*Why that gain is not ours.* llama.cpp adds a block's 32 products as integers and converts once. The oracle's arithmetic converts every sum of four products and adds it into one of 32 float sums a row, each in its own order (rule 8). Laid side by side that is still one `sdot`, one `fsub` and one `fmla` for every sixteen bytes and vector, as now: the layout saves loads, and the kernel is held by its vector operations (the entry of 10 Dec: 26 a group against two a cycle). And four rows together have 128 sums to keep apart, more than there are registers, so a group of rows must be passed over four or eight times with the partial sums put aside.

*Timed.* Two forms in `tests/kbench.s`, timing only (weights of zeros; nothing makes the layout): four vectors and half a block a pass, and two vectors and a block a pass. One core at 3.0 GHz, K 1024 in the cache, 32 vectors, cycles for 128 weights and a vector:

| | Cycles |
| --- | --- |
| The kernel as it is (`rows2`) | 16.8 |
| Rows side by side, four vectors and half a block a pass | 17.8 |
| Rows side by side, two vectors and a block a pass | 17.2 |

`sdot` by element runs at two a cycle, as `sdot` does. In the cache is this form's best case: from memory its passes read a line in eight, eight times over.

*So* nothing is built: no second layout of the weights, no boot-time pass over them, no question for rule 3. The image is unchanged. What would gain is llama.cpp's arithmetic, a block summed before it is converted, and that changes the floats: Tim Ellis's word would be needed, as for the other pieces that change the arithmetic.

**The card asks for 2.9 GHz (13 Dec 2026).** Tim Ellis: "card in, arm_freq=2900". `sdcard/config.txt` and the bench card: `arm_freq=2900`, the voltage as it was. The image is unchanged (23,228 bytes, crc32 `949f88ac`): it takes the limit the card sets, and its banner says `clock : 2900 MHz`. The first parity prompt at the card's rate: prefill 149.65 tok/s, decode 27.95 (`tests/logs/2026-12-13-pi5-card2900-tree-1.log`, behind the diagnostic stage of the entry below; the same figures as the build that asked for 2,900 itself, above). D15, `docs/CARD.md` and the lines above say 2.9. Then the card as it ships (no `armstub` line) behind the firmware's BL31: all eleven checks of `tests/hw.py` pass, the first parity prompt at 149.57 and 27.95 (`tests/logs/2026-12-13-pi5-card2900-bl31-1.log`).

**M8: our EL3 stage behind the boot loader of 2 Dec 2026, and the core's four untried settings (13 Dec 2026).** On Tim Ellis's word ("we can also follow on with 2"; then, the stage not starting, "card in, 2": diagnose it). Logs, all `tests/logs/2026-12-13-pi5-`: `card2900-el3-1.log` and `card2900-el3-listen-1.log` (the stage of 10 Dec: `abcd!!!!` and nothing more), `el3diag-1.log` to `-4.log` (two diagnostic stages), `el3diag-peek-1.log` and `-2.log` (the memory read back), `ectl2-*.log` and `ectl3-*.log` (the settings).

*What was wrong.* The boot loader on the board now (2 Dec 2026; the stage last ran behind 10 Mar 2025) writes eight bytes into the file it loads as `armstub=`, at 0x140: 0x6c0 here. What they are for is not known; nothing found says. In `tests/el3.s` that was on top of `msr mdcr_el3`, so every core took an undefined-instruction exception at EL3 and the stage's own vectors printed `!` and stopped.

*How it was found.* A diagnostic stage (scratch, not kept): the stage's sequence with its vectors set by the second instruction, and a handler that uses no memory, prints the vector, ESR, ELR, FAR and SPSR, and steps over a fault taken at EL3. Every core: ESR `02000000` (an instruction that is not one) at 0x140 and at 0x144, the two long apart in time. Then a 208-byte image through the loader that prints the first 8 KiB of memory: the stage as on the card but for the words the boot loader is known to write (0xf0 cleared, 0xf8 and 0xfc filled), the stage's own record at 0x630, and 0x140 to 0x147. The first diagnostic stage set its vectors late and showed only that the fault came before them: the core went to offset 0x200 of whatever lay at address 0.

*The fix.* `tests/el3.s` starts its code at 0x148. Under QEMU with the eight bytes written into the file the probe comes up at EL2 behind it as before. *Not run on the board:* the card still holds the diagnostic stage, which does the same after stepping over the two faults.

*The settings,* behind the diagnostic stage at the card's 2.9 GHz. `CPUECTLR_EL1` written by every core at EL2 on its way in (a line in `boot.s`, not kept), one field at a time from BL31's value. The first parity prompt, one boot each, every reply matching the oracle, four cores:

| `CPUECTLR_EL1` | | Prefill tok/s | Decode tok/s |
| --- | --- | --- | --- |
| BL31's value, three boots | `0x2000000960023000` | 149.86, 149.72, 149.63 | 27.95, 27.95, 27.95 |
| Not written by the image | the stage's, the same | 149.45 | 27.95 |
| `CA_UCLEAN_EVICT_EN` 0: a clean line leaving L2 does not take its data on to L3 | `0x2000000160023000` | 149.78 | 27.56 |
| and `CA_EVICT_DIS` 1: nor is L3 told that it left | `0x2000000560023000` | 148.42 | 24.75 |
| `TLD_PRED_DIS` 1 | `0x2000000970023000` | 149.70 | 27.95 |
| `PFT_LS` 2 | `0x2000008960023000` | 149.60 | 27.95 |

No write trapped (the stage would have printed it). The `ectl2` logs but the first are runs sent before the stage's other cores were waiting, which the diagnostic stage makes two minutes: one core online, not counted.

*So* nothing is built. Two settings are slower and two change nothing; with the ones of 10 Dec that is the register's prefetch, write-streaming and eviction fields, and none beats what the firmware's BL31 leaves by more than the 0.4% found then. The image is unchanged.

*The bench card afterwards:* `config.txt` as `sdcard/config.txt` has it, no `armstub` line, the diagnostic stage deleted, the fixed `el3.img` on it unused.

**M8: the tokeniser timed on the board, and what other implementations do (13 Dec 2026).** At Tim Ellis's word, to look at optimisations in the tokeniser from other implementations and for this board. Log: `tests/logs/2026-12-13-pi5-tokbench-1.log`. Nothing is built; the image is unchanged.

*What it is.* `tok_encode` (224 bytes): a token a byte, then again and again the pair of lowest rank in the whole text, found by looking every pair up in the merge table (2^19 entries, 8 MB), merged, the rest moved down. A text of n bytes costs about n^2 / 2 look-ups. It runs before the prefill's clock starts, so no figure so far has it in.

*Timed.* A scratch image (not kept) whose `/bench` tokenises the first 32 to 2,027 bytes of two texts, prose from `docs/DESIGN.md` and Python from `tools/llmserial.py`, four times each after 16 MiB of weights read through the caches; 2.9 GHz, the second run of two, the best of the three later times and the first:

| Bytes | Tokens | As it is, us | first | Ranks kept, us | first |
| --- | --- | --- | --- | --- | --- |
| 32 | 6 | 1.4 | 6.9 | 0.7 | 2.5 |
| 128 | 36 | 26.7 | 42.5 | 5.7 | 12.2 |
| 512 | 206 | 384 | 415 | 47 | 63 |
| 1,023 (a console line's most) | 369 | 1,568 | 1,622 | 157 | 181 |
| 2,027 (a frame's most) | 640 | 7,189 | 7,272 | 561 | 590 |

The Python is within 10% of the prose at every length. A look-up is 11 cycles: after the first pass every entry asked for is in L1 or L2, and the table's 8 MB cost only the first pass, 5 to 80 us. So the longest request waits 7.2 ms for its tokens and then 4.3 s for its prefill (640 tokens): 0.17%. The first parity prompt, 89 bytes, waits about 25 us before 227 ms.

*Ranks kept* is the scratch image's second routine: each pair's rank in an array beside the tokens, a merge looks up three pairs, the lowest rank is found sixteen at a time with `umin`. The same tokens in all 28 cases. 460 bytes where `tok_encode` is 224.

*Other implementations* (read on 13 Dec 2026; sources in the survey's list: llama.cpp `src/llama-vocab.cpp`, Hugging Face `tokenizers`, tiktoken `src/lib.rs`, GitHub's `bpe` crate, SentencePiece, YouTokenToMe, kitoken). All but SentencePiece and the `bpe` crate split the text into words first and merge within a word, which is what makes them fast: a word is a few bytes. Within a piece: a heap of pairs and linked tokens (llama.cpp, SentencePiece, YouTokenToMe, tiktoken above 100 bytes, kitoken above 192); ranks kept and a linear search (tiktoken, kitoken for short pieces); one sweep that merges and looks for the next lowest (Hugging Face); a word cache (Hugging Face). The `bpe` crate is linear on unsplit text and gives this routine's tokens, with an automaton over all 151,000 token strings. None found vectorises the search.

*A cut that keeps the tokens.* Of the 65,536 pairs of bytes only 11,689 are the last byte of some merge's left token and the first of its right. Where two neighbouring bytes of the text are not such a pair no merge can cross, so the text can be cut there and each piece merged alone. Checked on the host against the oracle's tokens for the two texts above and a Russian and a Chinese sentence: the same. The pieces are 3.3 and 4.6 bytes on average, the longest 12 and 21 (45 in the Chinese). Not built and not timed on the board: a table of 8 KB made at start from the merge table.

*What the others have that this does not: the split itself.* The model's `tokenizer.json` splits with a regular expression before merging (and normalises to NFC); upstream does not, and D4 left it out because the five parity prompts come out the same. The oracle with and without its split (`--no-pretok`), 13 Dec 2026: the same tokens for the five prompts, every line of the six conversations, and sentences of numbers, punctuation, Russian and Chinese; different at 2 places in the 2,027 bytes of prose (`` ' `/', 'memory' `` for `` ' `', '/memory' ``), at 49 in the Python, one for each indented line (`'   ', ' out'` for `'    ', 'out'`), and wherever two spaces run together. So a prompt with indented code reaches the model in tokens it was not trained on. What that does to the replies has not been measured. The console takes one line, so it is mostly the LLM port's requests that can carry such text.

*So.* In speed there is at most 7 ms a request to have, for some 100 to 240 bytes; it is in the table of improvements, not built. The split is a question of quality and of D4, and Tim Ellis's.

**M8: the matmul kernel against this core's limits, and what other implementations do (13 Dec 2026).** At Tim Ellis's word, to look at optimisations in matmul from other implementations and for this board. Logs: `tests/logs/2026-12-13-pi5-kb-pmu-1.log` to `-23-tab3w.log` (the kernel bench with the core's counters), `2026-12-13-pi5-mm-wsc-1-proto.log` to `-11-wsc3.log` (whole images). Nothing is built; the image is unchanged.

*How.* Scratch builds of `tests/kbench.s` (not kept) that program six of the core's counters and print them for each line of the bench's table: one core, 2.9 GHz. Everything below is for 128 weights and one vector unless said. The Cortex-A76's own figures are from Arm's Software Optimization Guide for it (issue 10).

*The kernel as it is.*

| | K 1,024 | 2,048 | 3,072 |
| --- | --- | --- | --- |
| One vector, weights in the cache, cycles | 19.07 | | 17.78 |
| One vector, weights from memory | 23.44 | | |
| A batch of 32 in pairs, in the cache | 16.77 | 16.77 | 17.05 |
| A batch of 32 in pairs, from memory | 17.98 | | 18.48 |
| One pair, in the cache | 16.88 | 16.35 | 16.06 |

One pair at K 8,192, a single row: 15.75. So a group costs about 15.6 cycles a vector and each row about 10 more (its sixteen accumulators cleared and summed): 8% of the kernel at K 1,024.

The pair kernel's counters, a group and vector: 47.5 instructions; cycles with nothing to dispatch from the front end 0.00; branches mispredicted 0.00; L1 refills 0.00 for a pair, 0.03 at a batch of 32 of K 1,024, 0.17 at 2,048, 0.30 at 3,072; L2 refills 0.00; cycles stalled on the back end 2.7 to 3.8. Nothing is lost fetching, predicting or loading. The core has two vector pipes and the group's vector work fills them.

*What each part costs,* by leaving it out (a wrong answer, timing only; batch of 32 in the cache, K 1,024, where the kernel is 16.77): no `fsub` 13.53; no `fmla` 13.04; the four-register loads of the constant left out 16.45; the second vector's loads left out 16.57; no `fcvtl` 16.29. Each vector operation left out gives back 0.40 to 0.47 of a cycle; a load next to nothing. The constant by eight single loads is slower (17.02). The loop aligned to 64 bytes: 16.77, no change.

*Other orders.* Five orders of the group's instructions (each block's `fsub` and `fmla` among the next block's `sdot`s, the sets of temporaries taken in turn): one pair at K 1,024 17.26 to 17.85 against 16.88, all slower at every width.

*Loops of the operations alone,* cycles for 128 weights and two vectors, where the kernel's steady 31.2 is to be set: its 32 `sdot`, 32 `fsub` and 32 `fmla` with nothing depending on anything 27.00 (two pipes would be 24 by the guide's figures); with the kernel's dependencies 29.00; with the scales' work 30.33; with every load 30.50. So the kernel is within 3% of what this core gives for this mix. What the mix loses to the pipes is `fmla`'s latency of 4 among operations of 2 (the bench of 10 Dec: sixteen `sdot` with `fmla` 8.5, with `fsub` 8.0).

*The one exact change found: a chunk's scales converted once.* `fcvtl` is two operations on one pipe only, and the pair kernel converts the same weight scales again for every pair of the batch. A scratch kernel converts a chunk's scales once into 2 KiB of the stack and the pairs load floats: 72 bytes, all 274 host checks pass. On the bench: a batch of 32 in the cache 16.44, 16.44, 16.80 (2.0, 2.0, 1.5% fewer); from memory 17.66 and 18.19 (1.8, 1.6%); a batch of 48 1.3 to 2.3% fewer; one pair 17.41 against 16.88, 3% slower, the conversion shared with nobody.

In whole images, the same run twice, the tree's image beside it:

| | Prompt, tok/s | Decode |
| --- | --- | --- |
| First parity prompt (34 tokens, 64 decoded): tree | 149.67, 149.73 | 27.95, 27.95 |
| scratch | 150.71, 150.60 | 27.59, 27.59 |
| Fourth (39, 96): tree | 150.35 | 26.42 |
| scratch | 154.06 | 25.66 |
| Fifth (18, 192): tree | 141.36 | 26.12 |
| scratch | 140.88 | 24.99 |

Decode is 1.3 to 4.3% slower. Not where things lie: the tree's kernel with the stack pointer moved 2 KiB (27.90, 27.95), with all later code 64 or 128 bytes on (27.92 to 27.95), with the constant's line at the scratch's address (27.92, 27.94) is the tree; the scratch with any of those changed is still 27.53 to 27.59. It is the guesses of 13 Dec: a decoded token's pass with its two guesses is one vector alone and one pair, so decode runs the pair kernel, one pair at a time, from memory, which is the case the bench had slower. The bench has no line for it: it should.

With the conversion ahead kept to two pairs or more, and a branch in the group's loop for where the scales come from (112 bytes; 274 host checks pass): decode is the tree's (27.96 and 27.92; 26.45; 26.12), and a prompt is 149.88 and 149.46 against 149.68 and 149.70, 152.90 and 152.79 against 150.62 and 150.68, 140.11 and 139.88 against 141.46 and 141.08. Between 0.9% slower and 1.5% faster for 112 bytes and a second path in the kernel: left.

*The batch against L1.* In the cache, 16 vectors against 48: K 1,024 16.72 and 16.96, 2,048 16.28 and 17.11, 3,072 16.50 and 17.09. Forty-eight vectors 3,072 long are 162 KiB, the L1 is 64. From memory the other way, 18.56 and 17.90 at 3,072: fewer vectors share each read of the weights. Tiling both is in the table of improvements; not built.

*Other implementations* (read on 13 Dec 2026: llama.cpp's `vec_dot_q8_0_q8_0`, tinyBLAS and `ggml_gemm_q8_0_4x4_q8_0`; KleidiAI; XNNPACK's `neondot` kernels; Arm Compute Library; ruy; MLAS; MNN; ncnn; OpenBLAS and BLIS for the Neoverse N1). None keeps eight float lanes a block as the oracle's arithmetic does: they add a block's products, or a row's, as integers and go to floats once. Vector operations for 128 weights and a vector: 26 here; 17 for llama.cpp's `vec_dot`; 11 for its four rows side by side and for KleidiAI; 8 with one scale a row. None has int8 code tuned for the A76; where there is a variant for a core it is for the A55 or the X1. A loop of `vec_dot`'s mix on the bench: 22.17 cycles for 128 weights and two vectors against 30.50, about 27% off a prompt's matmuls and nothing off decode. The arithmetic is not written: it changes the floats, so it is in the table of improvements that may affect quality.

*So.* The kernel does the oracle's arithmetic at within 3% of what the core's two vector pipes give for it, and the one exact change that takes work out of the loop costs decode more than it gives a prompt. What is left that keeps the output is small (the batch tiled, about 1.5% of a prompt's matmuls at best). The gain others have is in the arithmetic, and that is Tim Ellis's to decide.

**M8: `engine/math.s` on this core, and what other implementations do (13 Dec 2026).** At Tim Ellis's word, to look at optimisations in `math.s` from other implementations and for this CPU and NEON. Logs: `tests/logs/2026-12-13-pi5-mathb-1-base.log` to `-6-e5-timing-only.log` (each routine alone, with the core's counters), `-math-img-1-e1.log` to `-2-tree.log` (three prompts in whole images), `-math-chat-1-tree.log`, `-e1.log`, `-e3.log` (the longest conversation). Nothing is built; the image is unchanged.

*What each routine costs.* A scratch bench (not kept): each routine alone on one core at 2.9 GHz, data in the cache, random inputs.

| Routine, as the model calls it | Cycles | A token |
| --- | --- | --- |
| `silu_mul`, 3,072 values | 35,827 | 28 times: 1.00M cycles, shared by the four cores |
| `softmax` for 16 heads at a context of 32 | 6,059 | 28 times |
| at 128 | 22,989 | |
| at 1,024 | 161,574 | 4.5M cycles, 1.6 ms: on one core for a decoded token |
| `rmsnorm`, 1,024 | 741 | 57 times |
| `rmsnorm`, a layer's 24 heads of 128 | 3,214 | 28 times |
| `rope_cs`, 64 angles | 2,100 to 2,600 by build | 28 times, the same angles each time |
| `rope_apply`, 24 heads | 1,481 | 28 times |
| `vec_add`, 1,024 | 390 | 56 times |
| `argmax`, the vocabulary | 124,132 | once: 43 us |
| `sample_top_p`, the vocabulary | 3,628,914 | once, with `temp` above 0: 1.25 ms |

The norms, rotation and adds are 0.09 ms of a prompt token's 6.7. The exponential is the file's weight: every SiLU value, every attention weight, every probability of a sampled token.

*The exponential on this core.* `expf4` takes 40 to 47 cycles for four values and 68 instructions. By the A76's guide it is 41 vector operations: 13 are `ld1r` (a load and a vector operation each), 6 the register copies between the polynomial's steps, 4 `frintn` and `fcvtns` (two each, on one pipe only). The copies also lengthen the chain every value waits on, to about 62 cycles, and the core holds less than two calls in its window at once. The entry of 10 Dec that found two vectors a call no faster was measuring this: it shared neither loads nor copies.

*Rewritten* (scratch, `expf4` only): constants laid out as whole registers and loaded with `ldr`/`ldp`, three multipliers taken by element from one register; k by adding 1.5 x 2^23 and taking it off again, k + 127 as the sum's bits less a constant; `fmaxnm`, `fminnm` for the two compare-and-selects (a NaN's lane is zeroed by the mask as before); each polynomial step into a freshly loaded constant. 19 vector operations, none bound to one pipe. Every lane's multiplies, adds and fused steps are the ones it had, and on the host the old and new routines give the same bits for all 2^32 inputs (the check finds a constant one bit out). 8 bytes less code, 116 more of constants.

| Cycles | Tree | Rewritten | and two vectors a call |
| --- | --- | --- | --- |
| `silu_mul` 3,072 | 35,827 | 20,972 | 18,303 |
| 16 `softmax` of 32 | 6,059 | 3,669 | 3,321 |
| of 128 | 22,989 | 13,698 | 12,136 |
| of 1,024 | 161,574 | 90,100 | 76,990 |
| `sample_top_p` | 3,628,914 | 2,839,048 | 2,717,470 |

Two vectors a call (`expf8`, with `silu_mul` and `softmax` taking eight values a turn) is 128 bytes more. It is still the chain and the window that hold it, about 24 cycles for four values in SiLU where the pipes would allow 14; four vectors a call was not tried and would need every free register. SiLU's `fabs` and `fneg` as one `orr`: no faster (21,669).

In whole images, each run twice, prompt and decode in tok/s:

| | Tree | Rewritten | Two vectors |
| --- | --- | --- | --- |
| First parity prompt | 149.66, 149.50; 27.95, 27.95 | 150.08, 150.24; 28.02, 28.02 | 150.45, 150.45; 28.04, 28.04 |
| Fourth | 150.68, 150.77; 26.44, 26.45 | 151.00, 150.90; 26.55, 26.51 | 151.49, 151.46; 26.57, 26.53 |
| Fifth | 141.05, 141.35; 26.12, 26.12 | 141.94, 142.10; 26.23, 26.24 | 142.66, 142.34; 26.26, 26.20 |
| The conversation `maths-think`, decode over its four turns | 19.77 | 20.12 | 20.17 |
| its turns, ending at contexts 435, 863, 1,287, 1,705 | 25.12, 20.99, 18.64, 16.20 | 25.31, 21.30, 19.02, 16.58 | 25.34, 21.36, 19.09, 16.64 |

The tokens are the oracle's in every run, and `make test` passes with either (274 ok). The gain grows with the context because a decoded token's softmax is over the whole context on one core.

*The sampler.* `sample_top_p` walks the vocabulary four times one value at a time; its scan for the largest probability is a compare-and-select chain of about five cycles a value. With the logits scaled four at a time and the largest found as `softmax` finds its own (four at a time, upstream's scan if a NaN is among them), on top of the two-vector exponential: 1,960,974 cycles for 3,628,914, 0.68 ms a sampled token for 1.25. 80 bytes; the host's 327 sampler cases pass. The kept sum and the cumulative walk depend on their order and stay as they are. Not timed in a whole image: no recorded test samples.

*The rest.* `rope_cs` is scalar double and is called for the same position in every layer: a table by position made once would save 27 of 28 calls, 0.3 to 0.4% of a prompt token; in NEON it would save less for more code. `rmsnorm`, `rope_apply`, `vec_add` and `argmax` are already NEON and within what their loads and stores allow; together with `rope_cs` they are 1.4% of a prompt token. A second accumulator in softmax's scan for its largest would take about 250 cycles off a softmax of 1,024 (5,600 after the rewrite): not tried.

*Other implementations* (read on 13 Dec 2026: llama.cpp's `ggml_v_expf`, `ggml_v_silu`, soft max, RMS norm, RoPE and samplers; Arm's Optimized Routines; XNNPACK; ncnn; MNN; Highway; ONNX Runtime's MLAS; candle's Qwen3). None gives our bits: all use other coefficients, most degree 5 in two halves, most fuse the rounding into a multiply. 14 to 20 vector operations for four values, where the rewrite has 19. Arm's and XNNPACK's keep constants as whole registers and round with a shift constant, which is where two of the rewrite's parts come from; XNNPACK takes four vectors a turn, MLAS, MNN and we two. None chooses a math kernel by core (XNNPACK does only for matmul). llama.cpp's RMS norm and RoPE are scalar C and its RoPE is recomputed in every layer, as ours; candle makes the table once. llama.cpp's sampler cuts to the top 40 before top-p, so its exponential never sees the whole vocabulary: that changes what is sampled. A loop of Arm's shape in place of ours (wrong constants, timing only): SiLU 15,739 and softmax of 1,024 69,720, 9 to 14% under the exact two-vector form. So the exact rewrite has nearly all of it.

*So.* One change here is worth its bytes and keeps every bit: the exponential rewritten, +128 bytes of image for 0.2 to 0.6% of a prompt and 0.3 to 2.3% of decode, more the longer the conversation. Two vectors a call adds a little for another 128. The sampler's loops are 80 bytes for half a millisecond of a sampled token. Each is Tim Ellis's to say.

**M8: the exponential rewritten for the Cortex-A76, four vectors a call and two (13 Dec 2026).** On Tim Ellis's word for the entry above: "rewrite. do both 2 and 4 vector forms". Decision D16; the tag `one-exp-vector` is the commit before. Logs: `tests/logs/2026-12-13-pi5-mathb-7-base.log` to `-15-f4p12.log` (the bench), `-math-img-3-f2.log` to `-4-tree.log`, `-math-chat-2-f2.log` to `-chat-3-pf4.log` (scratch images), `-exp-tree-1.log` (the eleven checks with the image as built).

*The change.* `engine/math.s`: the exponential's steps are macros over the vectors a call names, written out twice: `expf16` for four vectors, `expf8` for two; `expf4` and `expf1` enter `expf8` with a copy. What each lane goes through is what the entry above measured (constants as whole registers, k by 1.5 x 2^23, `fmaxnm` and `fminnm`, no register copies), with one thing more: a lane to be cleared has its scale 2^k cleared, where the result was, which takes an operation off the end of the chain. `softmax` takes sixteen values a turn, then eight, then one at a time, its two sums fed in upstream's order; `silu_mul` sixteen, then eight (its length is now a multiple of 8, as upstream's is, where it was 4; `par_silu` in `smp.s` shares it out in eights).

*The same bits.* A host check (scratch, not kept: it needs the old routine) gives every one of the 2^32 float bit patterns to the old `expf4` and to `expf4`, `expf8` and `expf16`, in each of their vectors: no difference. With one constant one bit out it finds 22,810. `make test` 274 ok (softmax to the whole vocabulary, 400 SiLU lengths of which 151 leave eight over, 327 sampler cases), `make test-qemu` 20 ok, `make test-serial` 11 checks ok; under an emulated Cortex-A76 the five prompts' tokens are the oracle's (`make test-a76`'s first part; the suites under emulation were still running when this was written, and their result is in the next entry). GNU as and clang assemble it to the same bytes.

*The forms on the bench,* cycles, one core:

| | Tree | Two vectors | Four, two by copies | Four and two |
| --- | --- | --- | --- | --- |
| `silu_mul` 3,072 | 34,888 | 15,950 | 12,990 | 15,222 |
| 16 `softmax` of 32 | 6,057 | 3,298 | 2,578 | 2,566 |
| of 100 | 20,098 | 11,096 | 11,038 | 9,805 |
| of 128 | 22,748 | 11,903 | 9,846 | 9,912 |
| of 1,000 | 174,308 | 90,874 | 77,239 | 77,393 |
| of 1,024 | 161,331 | 75,979 | 61,271 | 61,502 |
| `sample_top_p` | 3,629,096 | 2,679,192 | 2,571,655 | 2,545,691 |
| `math.s`, bytes | 2,220 | 2,452 | 2,888 | 3,092 |

Four vectors a call is 15 to 22% under two on softmaxes of 32, 128, 1,000 and 1,024 values, and no better at 100, whose four odd values each go through all four vectors' work; a body for two takes 11% off that one and changes no other. SiLU's line moves by where its loop lies: the four-vector form with its loop 4 to 48 bytes on gave 12,808 to 14,723, which covers the last column's 15,222 less well than the softmax lines' agreement does; softmax's own did not move (61,195 to 61,382).

*In whole images, and what got in the way.* The five prompts cannot tell the forms apart (each about half a percent over the tree). The longest conversation, `maths-think`, decode over its four turns: two vectors 20.26, four with two by copies 20.26, four and two 20.34, tree 19.78. The middle one did not fit the bench. It was not the exponential: the tree with nothing changed but 12, 24, 40 or 52 bytes of padding after `math.s` gives 19.73, 19.67, 19.75 and 19.83, where it gives 19.78 with none. The code after `math.s` (`matmul.s`, `head2.s`, `tokenizer.s`, `transformer.s`) moves with every change of `math.s`'s size, and a decoded token at a long context is up to 0.8% faster or slower by where it lands in a 64-byte line. The two-vector form and the built one move it 52 bytes in 64, the best place of the five; the four-vector form alone moved it 40, and padded to 52 gives 20.30. So at one place: 19.83 the tree, 20.26, 20.30, 20.34. Which loop it is has not been found, and nothing holds it in place: it is in the table of improvements.

*As built,* the eleven checks on the board, the card as it ships, 2.9 GHz; before is the run of the same eleven in `2026-12-13-pi5-card2900-bl31-1.log`:

| | Prompt, tok/s | Decode |
| --- | --- | --- |
| First parity prompt | 149.57 to 150.13 | 27.95 to 28.06 |
| Second | 146.78 to 148.54 | 25.59 to 25.70 |
| Third | 149.70 to 150.92 | 26.49 to 26.61 |
| Fourth | 150.60 to 151.74 | 26.45 to 26.61 |
| Fifth | 141.50 to 142.45 | 26.12 to 26.31 |
| Conversations `edit`, `email`, `maths` | | 31.96 to 32.31, 34.47 to 34.82, 26.61 to 26.96 |
| `maths-think`, to a context of 1,705 | | 19.77 to 20.34 |
| `trip-full`, `hash-full` | | 26.04 to 26.15, 26.22 to 26.33 |

Every token is the oracle's.

*Size.* The image is 24,124 bytes (23,228), CRC-32 `507756e1`: `engine/math.s` 3,092 (2,220), 756 of code and 116 of constants, and 24 of padding after it. `smp.s` 1,084 as it was.

*Not done, kept for later* (each in the table of improvements): the sampler's two scalar loops in NEON; the rotation's cosines and sines once a position; a second running maximum in softmax's scan; the exponential without clamps where its callers cannot need them; the code after `math.s` held at a measured place.

**The emulated Cortex-A76 suites on the exponential's commit (13 Dec 2026).** They were still running when the entry above was written. On it: `make test-a76` 16 ok, `make test-qemu-a76` 15 ok, `make test-serial-a76` 11 ok; no failure in any. With them every suite has passed on that commit.

**M8: the five kept-for-later items measured; four built, the placement one not (13 Dec 2026).** At Tim Ellis's word: "prove each of the 5 recommendations provide performance, not at a loss of quality, delivery benchmarks at each stage then a final overall performance increase for included changes". Logs: `tests/logs/2026-12-13-pi5-place-1-pl-b0.log` to `-place-4c-pl-b0.log` (placement), `-mathb-16-t0.log` to `-mathb-17-t0.log` (the bench), `-stage-p1-*.log` to `-stage-p4-*.log` (the first parity prompt), `-stage-m1-*.log` to `-stage-m4-*.log` (the longest conversation), `-stage-samp-a-*.log` to `-g-*.log` (a sampled reply), `-five-tree-1.log` and `-five-tree-samp-a.log` to `-c.log` (the tree as built). In the names `pl-b0` is the tree before, `p0` it with the pin, `p1` to `p4` each change added in the order below, `u4` all four without the pin, which is the tree now.

*How.* Each change is its own image on top of the one before, each image byte for byte what its commit builds. The first parity prompt was run four times round all the images, in a different order each round; the longest conversation, `maths-think`, twice round (four times for the last two); a sampled reply seven times. The sampled reply is new: the first parity prompt, 256 tokens, `temp=0.7 topp=0.9 seed=42`, its tokens compared with the oracle run with the same settings (a scratch script). Every run in every series gave the oracle's tokens.

*One run is not one figure.* The tree before, unchanged, gave 20.24 on the longest conversation in three runs and 20.34 or 20.35 in eight; an image's sampled decode 22.68 or 22.69 in four runs and 22.53 in two. A slow run is slow in every turn, its boot output is the same, and the upper level repeats to 0.01. The first parity prompt's decode does not do it (28.05 to 28.08 in seven runs of the tree before); its prompt figure spreads 0.3 to 0.5 tok/s from run to run. The cause is not found. Below, a single figure for the conversation or the sampled reply is the level that repeats.

*Each change, on the bench* (`engine/math.s` alone, one core, cycles; softmax lines are 16 calls):

| | Tree before | Two maxima | and `expf16` without the upper clamp | and the sampler |
| --- | --- | --- | --- | --- |
| 16 `softmax` of 32 | 2,571 | 2,672 | 2,600 | 2,600 |
| of 100 | 9,805 | 9,587 | 9,313 | 9,302 |
| of 128 | 9,909 | 9,534 | 9,255 | 9,241 |
| of 1,000 | 77,384 | 73,520 | 70,848 | 70,874 |
| of 1,024 | 61,377 | 57,833 | 55,179 | 55,565 |
| `silu_mul` 3,072, instructions | 27,663 | 27,663 | 26,895 | 26,895 |
| `sample_top_p` | 2,545,787 | 2,510,892 | 2,567,981 | 1,890,119 |

A second run of each gave the softmax lines within 1%. SiLU's cycles are not in the table: its line still moves with where its loop lies (13,959 to 15,381 for the tree's own code, 12,069 to 13,921 for the last two columns'), so only its count of instructions is given. The sampler's line rose by 2% with the third column although its softmax is the same loop that got faster at 1,024: the sampler's two one-by-one sums moved 4 bytes; the sampler change alone on the tree before is 1,848,109.

*In whole images,* 2.9 GHz, tok/s; the four prompt and decode figures are the four runs' lowest and highest:

| Image | Prompt | Decode | `maths-think` | Sampled reply |
| --- | --- | --- | --- | --- |
| Tree before | 150.11 to 150.36 | 28.05 to 28.08 | 20.34 | 22.64 |
| with the pin | 150.03 to 150.48 | 28.03 to 28.08 | 20.32 | |
| and the rotation's table | 150.22 to 150.74 | 28.06 to 28.11 | 20.40 | |
| and two maxima | 150.25 to 150.56 | 28.05 to 28.11 | 20.43 | |
| and `expf16` without the upper clamp | 150.36 to 150.66 | 28.05 to 28.12 | 20.43, 20.44 | 22.69 |
| and the sampler | 150.28 to 150.50 | 28.12 to 28.13 | 20.42 | 22.78 |
| The same without the pin: the tree now | 150.55 to 150.65 | 28.10 to 28.11 | 20.40 | 22.76 |

*1. The rotation's cosines and sines once a position.* `model_init` fills a table, `[max_seq][head_dim / 2]` of each, with the `rope_cs` call `r_qk` made for every token in every layer; `r_qk` points `rope_apply` at the position's row. The same call with the same arguments, so the same floats. 48 bytes; 1 MiB of the arena at a context of 2,048; 2,048 calls at start, about 2 ms by the bench's cycles a call. Decode on the first parity prompt 28.06 to 28.10 by the runs' means, 20.32 to 20.40 on the longest conversation, both runs. The prompt figure's mean rose 0.2 tok/s, which is inside its spread.

*2. Softmax's largest in two running maxima.* Eight values a step, then four, then the last four. 32 bytes. A softmax of 1,024 is 5.8% faster (3,836 cycles a call to 3,615), of 128 3.8%, of 100 2.2%; one of 32 is 6 cycles slower. The longest conversation 20.40 to 20.43, both runs. The first parity prompt, whose softmaxes are of 35 to 98 values, does not show it.

*3. `expf16` without the upper clamp.* What the table of improvements proposed, both clamps gone, is not exact: a cleared lane's polynomial has to stay finite to come out +0, so the lower clamp stays. The upper one can go where no value is above it. SiLU's are -|x|. Softmax's are x - max, none above zero when the largest was found among values with no NaN; with a NaN, upstream's scan can leave a max that is not the largest, so that softmax (and one of fewer than four values) now goes by eights through `expf8`, which keeps both clamps, the sums in the same order. One thing more left with the clamp: it made a signalling NaN's lane +0, and without it that lane is a NaN; softmax has no NaN where it calls `expf16`, and SiLU's result for a NaN x is that NaN either way. Host checks (scratch): `expf16` against the form before on every float not above the clamp and not a signalling NaN, in each of its four vectors, no difference; `silu_mul` on every one of the 2^32 floats in each of its six vectors, no difference; 1.2 million softmaxes, 1.2 million SiLUs and 1.2 million sampler calls with NaNs, infinities and arbitrary bit patterns among them, no difference; the same checks find a softmax sent the wrong way (53,107 cases) and a constant one bit out. 4 bytes fewer. A softmax of 1,024 is a further 4.6% faster (3,615 to 3,449), of 32 2.7%; SiLU runs 768 fewer instructions of 27,663. In whole images it does not show: 20.43 to 20.43 or 20.44.

*4. The sampler's scaling and largest probability four at a time.* 80 bytes. `sample_top_p` 26% faster on the bench, 0.68M cycles of a sampled token's 128M. A sampled reply 22.69 to 22.78 tok/s at the level that repeats (five runs of seven against four of seven). A greedy reply does not call it.

*5. The code after `math.s` at a measured place: not built.* The earlier entry's five figures were single runs, and the same image can differ by as much. Measured again with repeats: the tree before 20.34; all the code after `math.s` 36 bytes on, 20.24 (one run); only from `rows` on, 20.18 and 20.24 at its two levels; only from `head2.s` on, 20.31 (four runs); pinned by a `.balign 64` and three `nop`s where it lies now, 20.32, and the same with 80 bytes more before it, 20.32; pinned at the multiple of 64, 20.25. So where `matmul.s` lies in a 64-byte line moves this conversation by 0.3 to 0.5%, and the place of the tree before is as good as any tried. The pin was committed first, so that the four changes after it could not move that code, and taken out at the end: with the four in, pinned against not, the first parity prompt is 150.28 to 150.50 against 150.55 to 150.65 for the prompt and 28.12 to 28.13 against 28.10 to 28.11 for decode (four runs each) and the conversation 20.42 against 20.40. Nothing in it for a turn as a whole, and no bytes to save either way.

*As built,* the eleven checks on the board, the card as it ships, 2.9 GHz; before is the entry of the exponential above (`-exp-tree-1.log`):

| | Prompt, tok/s | Decode |
| --- | --- | --- |
| First parity prompt | 150.13 to 150.45 | 28.06 to 28.10 |
| Second | 148.54 to 148.28 | 25.70 to 25.68 |
| Third | 150.92 to 150.66 | 26.61 to 26.63 |
| Fourth | 151.74 to 151.89 | 26.61 to 26.62 |
| Fifth | 142.45 to 142.81 | 26.31 to 26.35 |
| Conversations `edit`, `email`, `maths` | | 32.31 to 32.36, 34.82 to 34.85, 26.96 to 26.94 |
| `maths-think`, to a context of 1,705 | | 20.34 to 20.40 |
| `trip-full`, `hash-full` | | 26.15 to 26.18, 26.33 to 26.36 |
| A sampled reply of 256 tokens | | 22.64 to 22.76 |

Every token is the oracle's, the sampled reply's included (three runs, 22.76 each). Together: about 0.1% of decode on the short prompts (the five single runs above are 0.1% down to 0.15% up; the first prompt's four-run mean is 28.07 to 28.11), 0.3% on the longest conversation, 0.5% on a sampled reply; the prompt figures are inside what one run differs from the next.

*Tests.* On the tree as built: `make test` 274 ok, `make test-qemu` 20 ok. `make test-serial` and the emulated Cortex-A76 suites were running when this was written; their result is in the next entry.

*Size.* The image is 24,316 bytes (24,124), CRC-32 `84075898`: `engine/math.s` 3,200 (3,092), `engine/transformer.s` 2,276 (2,228), and 36 more of padding. 192 bytes for the figures above.

*Seen on the way, not followed.* The two levels of one image. `sample_top_p`'s two one-by-one sums are 2% of it faster or slower by where they lie; they could skip four values at a time where none is kept, which is exact and not written. Each kernel at its own measured place.

**M8: all five together, predicted and run once (13 Dec 2026).** At Tim Ellis's word: "work out which of these 5 things gives the most optimisation combined, drop any with an overall negative effect or that make the result worse. predict out come and benchmark the combination once". Logs: `tests/logs/2026-12-13-pi5-all5-tree-1.log`, `-all5-tree-samp-1.log`.

*Worked out* from the entry above's runs, by a whole turn's time (its prompt tokens at the prompt's rate and its reply's at decode's). The rotation's table, the two maxima, `expf16` without the upper clamp and the sampler's loops each leave every figure the same or better. The pin by itself is a little worse (20.32 against 20.34); with the other four in it is better on all three decode figures (28.12 to 28.13 against 28.10 to 28.11, 20.42 against 20.40, 22.78 against 22.76) and 0.12% worse for the prompt, and a turn is mostly decode: the first parity prompt's turn is 2,501.6 ms with it and 2,503.0 without. So all five, and the pin is back; the entry above took it out judging it alone. Nothing is dropped. Of the 32 combinations seven were run on the board; the others are not ruled out by a measurement, only by each item's effect where it was measured.

*Predicted* before the run: prompt 150.4 (150.28 to 150.50), decode 28.13, the longest conversation 20.42, a sampled reply 22.78, or about 22.64 at its lower level.

*Run once,* the eleven checks and one sampled reply, the card as it ships, 2.9 GHz; before is the tree with four (`-five-tree-1.log`):

| | Prompt, tok/s | Decode |
| --- | --- | --- |
| First parity prompt | 150.45 to 150.42 | 28.10 to 28.13 |
| Second | 148.28 to 148.40 | 25.68 to 25.72 |
| Third | 150.66 to 150.79 | 26.63 to 26.65 |
| Fourth | 151.89 to 151.42 | 26.62 to 26.61 |
| Fifth | 142.81 to 142.58 | 26.35 to 26.37 |
| Conversations `edit`, `email`, `maths` | | 32.36 to 32.39, 34.85 to 34.76, 26.94 to 27.06 |
| `maths-think`, to a context of 1,705 | | 20.40 to 20.35 |
| `trip-full`, `hash-full` | | 26.18 to 26.20, 26.36 to 26.39 |
| A sampled reply of 256 tokens | | 22.76 to 22.78 |

Every token is the oracle's. The first parity prompt and the sampled reply came out as predicted. The longest conversation did not: 20.35 where this image, byte for byte, gave 20.42 in each of four runs earlier in the day. Every turn of it is slower (25.46, 21.57, 19.35, 16.88 against 25.56, 21.65, 19.42, 16.94), which is how the lower level of the entry above looks; this image had not shown one. One run was asked for, so it was not repeated, and which level is the image's usual one is not settled by five runs.

*Tests.* `make test` 274 ok, `make test-qemu` 20 ok on this tree. `make test-serial` passed on the tree with four (11 ok); the emulated Cortex-A76 suites started there were stopped at 5 ok of `make test-a76` when the tree changed, and all four are running on this tree as this is written.

*Size.* The image is 24,316 bytes, as with four: the pin's 12 bytes and its padding fall inside what was padding. CRC-32 `948c4489`.

**M8: the pin out; four of the five are in (13 Dec 2026).** Tim Ellis: "is there an item(s) that lower either decode or prefill in previous benches? what does it look like if we leave them out, even if the other item gains?", and to the answer, "do as you suggest". No new board run: the figures are the two entries above's.

*What lowers something.* The pin, clearly: the first parity prompt's rate 150.41 with it against 150.59 without over four interleaved runs each, every run without it above every run with; it gives 0.07 to 0.1% of decode in return (28.13 against 28.11, the longest conversation 20.42 against 20.40, a sampled reply 22.78 against 22.76). The sampler's loops, slightly, and only by moving the code after them 64 bytes: the longest conversation 20.42 with them against 20.43 and 20.44 without, measured with the pin in; they give 0.4% on a sampled reply and stay. The two maxima cost a softmax of 32 values 6 cycles on the bench, under 0.01% of a token. Nothing else.

*The tree now* is the four without the pin, the image of the first of the two entries above byte for byte (CRC-32 `84075898`): first parity prompt 150.45 and 28.10 in its run of the eleven checks, the longest conversation 20.40, a sampled reply 22.76, every token the oracle's. Against the tree before the five, by four-run means: prompt 150.27 to 150.59, decode 28.07 to 28.11. Not measured: the pin and the sampler's loops both out.

*Tests.* On this tree `make test` 274 ok and `make test-qemu` 20 ok, run again after the revert; `make test-serial` 11 ok on the same sources earlier in the day. The emulated Cortex-A76 suites have not finished on any of today's last three trees, each being stopped when the tree changed; they are running on this one as this is written.

**M8: the tokeniser keeps each pair's rank (13 Dec 2026).** Tim Ellis: "do the tokeniser speed-up". Logs: `tests/logs/2026-12-13-pi5-tokbench-2.log` (the routine timed), `-tok-p1-k0.log` to `-tok-p4-k1.log`, `-tok-m1-k0.log` to `-tok-m2-k1.log` and `-tok-e1-k0.log` to `-tok-e8-k1.log` (whole images before, `k0`, and after, `k1`), `-tok-tree-1.log` (the eleven checks on the tree).

*What.* `tok_encode` looked every pair of the text up in the merge table again for every merge. Now each pair is looked up once and its rank kept in `g_key` beside the tokens as rank << 13 | the pair's place (a rank is under 2^18, a place under `MAX_TOKENS`, which the file checks). The lowest key, found eight at a time with `umin` in two running minima, is then the lowest rank at the first place it occurs: the pair upstream merges. A pair that does not merge keeps the table's empty rank and has its top bit set. A merge moves the tokens and keys after it down one, four at a time, the keys counting one less, and looks up the two pairs the new token is in. Of the two forms in the table of improvements this is the second; the cut is not built. Against the scratch routine of the entry that timed it: the place is inside the key, where that one kept ranks alone; `tok_encode` is 396 bytes where that one was 460, and the longest request 0.42 ms where that one took 0.56.

*The same tokens.* On the host, the routine as it was and this one side by side on 400,000 texts with guard words after their output: pieces of the repository's own prose, Python and assembly and of Russian, Chinese and Japanese sentences, the same with bytes changed at random, any bytes, four symbols at random, one byte repeated; lengths 0 to 8,491 bytes, with room for 1 to 8,192 tokens; 71,247 cut at `max`, 96,545 through `tok_chat`. 61,407,684 tokens, none differs, nothing written past `max`. With the scalar tail's decrement taken out the check fails. On the board, the 28 cases of the bench in both runs, and every token of the eleven checks is the oracle's.

*Timed* as in the entry before it: a scratch image (not kept) whose `/bench` runs both routines on the first 32 to 2,027 bytes of the prose, four times each; 2.9 GHz, the second run of two, the best of the three later times and the first:

| Bytes | Tokens | As it was, us | first | Now, us | first |
| --- | --- | --- | --- | --- | --- |
| 32 | 6 | 1.7 | 3.9 | 0.8 | 5.3 |
| 128 | 36 | 26.7 | 38.0 | 4.1 | 14.5 |
| 512 | 206 | 385 | 401 | 36.7 | 66.9 |
| 1,023 (a console line's most) | 369 | 1,558 | 1,575 | 119 | 173 |
| 2,027 (a frame's most) | 640 | 7,218 | 7,220 | 417 | 521 |

The Python is within 8% of the prose at every length from 128 (2,027 bytes: 443 us). The first call is slower by the table's entries not yet in the caches, as before. So the longest request waits 0.42 ms for its tokens where it waited 7.2, before a prefill of 4.3 s.

*Whole images,* since 172 bytes more before `transformer.s` and `matmul.s` move them: the image before and after in turn, the card as it ships, 2.9 GHz.

| | Before | After |
| --- | --- | --- |
| First parity prompt, prompt tok/s, four runs | 150.55, 150.43, 150.49, 150.50 | 150.35, 150.60, 150.75, 150.69 |
| its decode | 28.10, 28.10, 28.09, 28.11 | 28.10, 28.10, 28.07, 28.09 |
| `maths-think`, two runs | 20.41, 20.39 | 20.45, 20.44 |
| `edit`, eight runs | 32.37 six times; 32.21, 32.19 | 32.39 five times, 32.38; 32.22, 32.25 |

Nothing is lower by more than one run differs from the next; no padding was added. `edit` was run eight times because the tree's run of the eleven gave 32.24 where the two runs before gave 32.36 and 32.39: it has the two levels `maths-think` has, 0.5% apart, in both images, two runs of eight each.

*The eleven checks on the tree,* once; before is the tree with four (`-five-tree-1.log`):

| | Prompt, tok/s | Decode |
| --- | --- | --- |
| First parity prompt | 150.45 to 150.90 | 28.10 to 28.09 |
| Second | 148.28 to 148.19 | 25.68 to 25.71 |
| Third | 150.66 to 150.65 | 26.63 to 26.61 |
| Fourth | 151.89 to 151.44 | 26.62 to 26.62 |
| Fifth | 142.81 to 142.42 | 26.35 to 26.34 |
| Conversations `edit`, `email`, `maths` | | 32.36 to 32.24 (its lower level, above), 34.85 to 34.87, 26.94 to 26.96 |
| `maths-think`, to a context of 1,705 | | 20.40 to 20.46 |
| `trip-full`, `hash-full` | | 26.18 to 26.19, 26.36 to 26.37 |

Every token is the oracle's. A prompt's rate differs by 0.3 to 0.5 tok/s from one run to the next.

*Tests.* `make test` 274 ok, `make test-qemu` 20 ok and `make test-serial` 11 ok on this tree. The emulated Cortex-A76 suites that the entry above left running were stopped when this work began, so none has finished on a tree since `797987d`; the three are running on this one as this is written and get their own entry when they end.

*Size.* `tokenizer.o` 608 bytes from 436, and 32,800 bytes of BSS (`g_key`: a key for each of 8,192 places and eight more); the other files as they were (`math.o` 3,200, `matmul.o` 2,660, `transformer.o` 2,276). The Pi image is 24,444 bytes from 24,316, CRC-32 `a71bd41b`. What the bytes buy (rule 2): up to 6.8 ms a request.

**The emulated Cortex-A76 suites on the tokeniser's commit (13 Dec 2026).** They were running when the entry above was written. On it: `make test-serial` 11 ok, `make test-a76` 16 ok, `make test-qemu-a76` 15 ok, `make test-serial-a76` 11 ok; no failure in any. With them every suite has passed on that commit, which has the day's four changes to `engine/math.s` and `engine/transformer.s` in it as well: the first tree since `797987d` on which the emulated suites ran to their end.

**M8: the sampler's two sums pass sixteen probabilities at a time (13 Dec 2026).** Tim Ellis: "do the sampler's two sums skipping four at a time". Logs: `tests/logs/2026-12-13-pi5-sampb-1-sk0.log` to `-sampb-10-late.log` (the routine on the bench), `-skip-*.log` (whole images: `k1` is the tree before, `s16` the change in line, `s16p` and `fin` with nine instructions of padding, `pd1` to `pd41` with that many, `late` what is built; `-skip-tree-2.log` the eleven checks on the tree; `-skip-vm1-pd1.log` was stopped part way).

*What.* With `temp` above 0, `sample_top_p` sums the probabilities that are at least the threshold, then walks them again to the drawn one: twice over the vocabulary's 151,936, a compare and a branch each, for the handful a real reply keeps. Now `kept` takes the largest of sixteen (`fmaxnm`, so that a NaN, which is never kept, does not hide a kept one) and passes all sixteen when it is under the threshold. Where one of sixteen is kept the sixteen are taken one by one in upstream's order, the ones not kept adding -0.0, which leaves any sum as it is, and the walk ending only on a kept one (`fccmp`): so nothing branches on which of them are kept.

*Why sixteen and why no branches,* on the bench: a scratch build (not kept) of `sample_top_p` alone over 151,936 logits, `temp` 0.7, `topp` 0.9, one core, 2.9 GHz, cycles a call, two runs each within 0.2%. Few kept is a random vocabulary with four logits far above, which is what a reply looks like; a tenth kept at random is the bench's own uniform logits; all kept is every logit the same.

| | Few kept | A tenth, at random | All kept |
| --- | --- | --- | --- |
| As it was | 1,276,700 | 1,925,500 | 1,586,000 |
| Four at a time, the kept ones by a branch | 966,800 | 2,204,700 | 1,776,300 |
| Sixteen, by a branch | 902,200 | 2,131,200 | 1,483,900 |
| Four, no branch | 966,700 | 1,779,500 | 1,701,000 |
| Eight, no branch | 921,300 | 1,700,700 | 1,525,500 |
| Sixteen, no branch | 901,800 | 1,455,500 | 1,466,100 |
| Sixteen, the largest against the threshold (built) | 881,600 | 1,451,100 | 1,461,600 |
| Thirty-two, the same | 876,600 | 1,418,400 | 1,426,300 |

Four at a time, as asked, is slower than before where every token is kept, and any width with a branch is slower where a tenth are; sixteen without is faster in all three, and thirty-two is 24 bytes for 0.6 to 2.4% more. What is left of the 882,000 is the softmax over the vocabulary.

*The same result.* On the host, the routine before and this one side by side on 3,000,000 cases: 1 to 300 logits and 1,000 to 151,936; values bell-shaped at four widths, all equal, a few high, four values, any bits, NaNs and infinities among them, one far above, runs of kept and not; seven `temp`, twelve `topp` with NaN, 2 and -1 among them; the generator at both ends of its range. The token, the generator's state and every probability the same in all. With `fcmge` made `fcmgt` in an earlier form 258,595 differ. On the board every sampled reply below is the oracle's 256 tokens.

*Where the 92 bytes went.* In line they moved everything after `math.s`, and a prompt's rate with it; whole images in turn with the tree before, the card as it ships, 2.9 GHz, prompt tok/s:

| | Before | With the change |
| --- | --- | --- |
| In line, no padding: the first parity prompt, four runs | 150.55, 150.58, 150.60, 150.53 | 150.36, 150.41, 150.39, 150.09 |
| Nine instructions of padding (128 bytes on, so the same place in a 64-byte line): the first, four runs | the same four | 150.59, 150.77, 150.43, 150.63 |
| the second, three runs | 148.06, 148.24, 148.38 | 147.52, 147.60, 147.63 |
| the third | 150.64, 150.95, 150.84 | 150.37, 150.45, 150.41 |
| the fourth | 151.54, 151.65, 151.58 | 151.26, 151.14, 151.36 |
| The second prompt once at each of 96, 104, 112, 120, 128, 144, 160, 192 and 256 bytes on | 148.14, 148.11 | 148.28, 148.08, 147.60, 148.27, 147.61, 147.93, 147.56, 147.54, 147.31 |

The run at 112 was slow in all it measured. So the place in a 64-byte line is not all of it: eight bytes apart (120 and 128) is 0.45% of the second prompt. One instruction of padding (96) kept the five prompts over four rounds but the fifth's decode was 26.32, 26.27, 26.33, 26.32 against 26.34, 26.34, 26.35, 26.34, and `maths-think` 20.35 and 20.34 against 20.46 and 20.44; seven (120) kept prompts and decode over four rounds, `maths-think` 20.34 and 20.42. Neither was shown to lower nothing, and each would hold only until the next byte before the kernels.

*Built instead:* what the change adds is in a section `.late` that `link.ld` puts after `.rodata`, and `sample_top_p` in `.text` is as long as it was (the loop for `topp` of 1 went to `.late` with `kept`, and two `nop`s make up the length). The image is then byte for byte the one before, but for 128 bytes inside `sample_top_p` and 100 added at its end: a prompt and a greedy reply run the instructions they ran, where they were. `.late` is there for the next addition too. The Makefile's comparison of the two assemblers takes `.late` in.

*Whole images,* the tree before and after in turn:

| | Before | After |
| --- | --- | --- |
| A sampled reply of 256 tokens, undisturbed runs, ms | 11,204.4 to 11,205.5 (eleven runs) | 11,179.5 to 11,181.1 (six) |
| as tok/s | 22.76 | 22.81 |
| First parity prompt, prompt tok/s, three runs | 150.42, 150.55, 150.14 | 150.67, 150.79, 150.54 |
| its decode | 28.08, 28.09, 28.06 | 28.09, 28.10, 28.10 |
| Second to fifth prompts, prompt | 148.09, 148.32, 148.21; 150.73, 150.53, 150.73; 151.52, 151.34, 151.60; 142.23, 142.51, 142.35 | 148.15, 148.23, 148.14; 150.73, 150.73, 150.56; 151.30, 151.53, 151.60; 142.56, 142.46, 142.15 |
| their decode | 25.71, 25.72, 25.72; 26.61, 26.60, 26.62; 26.61, 26.58, 26.62; 26.34 three times | 25.71, 25.70, 25.69; 26.63, 26.63, 26.62; 26.59, 26.63, 26.62; 26.34 three times |
| `edit`, `email`, `maths`, `maths-think`, `trip-full`, `hash-full`, two runs | 32.39, 34.88, 27.05, 20.44, 26.19, 26.36; 32.38, 34.88, 27.05, 20.45, 26.19, 26.37 | 32.39, 34.88, 26.96, 20.45, 26.18, 26.37; 32.39, 34.88, 27.06, 20.45, 26.19, 26.37 |

By the bench a sampled token should be 0.136 ms shorter; it is 0.095.

*The two levels, seen closer.* A sampled reply's decode time repeats to 1 ms in 11,200 when a run is undisturbed, and about half of all runs of any image are not: they are slower by 3 to 70 ms, by no fixed amount. So "two levels" was too tidy, and an image's figure is best taken as its fastest runs', which agree. The same holds for `maths-think` (20.44 to 20.46, or about 20.35) and `edit` (32.38, or about 32.22). What disturbs a run is still not known.

*The eleven checks on the tree,* once (`-skip-tree-2.log`); before is the tokeniser's entry's run: the five prompts 150.90 to 150.50, 148.19 to 148.41, 150.65 to 150.78, 151.44 to 151.70, 142.42 to 142.24 prompt, and 28.09 to 28.09, 25.71 to 25.72, 26.61 to 26.62, 26.62 to 26.62, 26.34 to 26.35 decode; `edit` 32.24 to 32.38, `email` 34.87 to 34.73 and `maths-think` 20.46 to 20.36 (both disturbed in this run: 34.88 and 20.45 twice each in the table above), `maths` 26.96 to 27.06, `trip-full` 26.19 to 26.19, `hash-full` 26.37 to 26.37. Three sampled replies on the tree's image: 22.81 each. Every token is the oracle's.

*Tests.* `make test` 274 ok and `make test-qemu` 20 ok on this tree. `make test-serial` and the three emulated Cortex-A76 suites are running on it as this is written and get their own entry.

*Size.* `math.o` 3,300 bytes from 3,200: `.text` as it was, `.late` 100. The Pi image is 24,544 bytes from 24,444, CRC-32 `fc2d3d9c`. What the bytes buy (rule 2): 0.1 ms of every sampled token, 0.22%.

**The output-changing ideas rejected (14 Dec 2026).** Tim Ellis: "all the 'waiting on your decision' list change the math i believe, keep them documented but as rejected for that reason". The six rows of the table that was "Possible later improvements that may affect quality" are now under "Rejected": the coarser first pass of the output layer, keys and values as 16-bit floats, row-scaled weights, the split into words before merging (D4 stands), the kernel's sums as llama.cpp's, the exponential as other libraries have it. Nothing was built for any of them, so nothing is taken out.

**Two of the six put back (14 Dec 2026).** Told that the coarser first pass of the output layer and the split into words before merging change no arithmetic, Tim Ellis: "ok put those two back". They are under "Possible later improvements that wait for a decision"; the other four stay rejected. Neither is started.

**The rows laid four side by side rejected, its branch deleted (14 Dec 2026).** Tim Ellis: "we remove the interleaved-rows branch and move this into rejected list". The branch held one commit, f54f001: the two timing probes in `tests/kbench.s` and their line in `tests/kbench.py`, and the three logs that are here as well. Nothing of it was in the image. The idea's row is the last of the "Rejected" table, out of "Looked at and left".

**The split into words rejected for now (14 Dec 2026).** Asked why it would be done with no gain in speed: for the tokens the model was trained on, where spaces run together, at a cost in bytes and in the oracle's replies to such prompts, with no measurement that replies are better. Tim Ellis: "ok reject that one then for now". Its row is the last of the "Rejected" table; D4 stands. Of the two put back, the coarser first pass of the output layer alone waits for a decision.

**The serial and emulated Cortex-A76 suites on the sampler's commit (14 Dec 2026).** They were running when the sampler's entry was written. On `a294e26`: `make test-serial` 11 ok, `make test-a76` 16 ok, `make test-qemu-a76` 15 ok, `make test-serial-a76` 11 ok; no failure in any. With `make test` and `make test-qemu` before the commit, every suite has passed on it.

**Two hangs at 2.9 GHz in a day of timing (14 Dec 2026).** Logs: `tests/logs/2026-12-14-pi5-tile-e3-o-ctl.log`, `tests/logs/2026-12-14-pi5-tile-q1-v1.log`. While the batch's tiles were being timed the board stopped twice, each time after a prompt's tokens were printed and before its reply: the first in a boot's first prompt, of 345 tokens; the second in a boot's sixth, of 19. Nothing more came from the console, `/reboot` was not answered, and the board had to be powered off and on. Both images were scratch builds whose arithmetic and order of work are the tree's: the first has `matmul_range` rewritten with its tiles as large as the batch, the second is the tree with that routine's frame 192 bytes where it is 160, two bytes of the image different. The day had about 170 boots and 1,100 prompts on the board, at the card's 2,900 MHz with the firmware's BL31 and its watchdog not fed by anything; the tree's own image hung in none of about 60 boots, which is too few to say the two images are the cause. The cause is not known. It is in "Not verified", and back on the list of what is left, where the hangs at 3.0 GHz had been taken off on 12 Dec.

**M8: a batch too large for the L1 cache goes through the rows in tiles (14 Dec 2026).** Tim Ellis, of the table's row: "get it done". Logs: `tests/logs/2026-12-14-pi5-tile-*.log`, of which `-tree-1.log` and `-tree-long-1.log` are the tree's image, `-t1-late.log` to `-t4-tfw.log` and `-tl*` the standard prompts and the long one, `-s1-late.log` to `-s4-tfw.log` the sweep of lengths; the rest are the variants that were not built.

*What is built.* `matmul_range` took each chunk of rows (8 KiB) through all of a batch's vectors. A batch of 48 at K 3,072 is 166 KiB of `g_xq`, and the L1 cache is 64, so every chunk brought the vectors back from the L2. Now a batch whose vectors are more than 64 KiB (`FIT`) is taken 48 KiB of vectors at a time (`TILE`: 20 vectors at K 2,048, 14 at 3,072, an even number), and each tile goes through 256 KiB of rows (`RBLOCK`) before the next tile goes through the same rows, which are then in the L2. The odd vector is in the first tile and is taken first, as before. A batch that fits, and any K not in whole groups, goes by the instructions it went by before, at their addresses and with their frame: one of them, the first after the prologue, is now a branch to the test. The test and the tiles are in `.late`. The kernels are the same two and are called for the same rows and vectors; only the order differs, so the tokens are the same.

*Timed.* The tree before and the image built, fastest of four runs each in alternating order, prefill in ms; decode the same in all (2,242.3 to 2,243.7 ms against 2,243.1 to 2,244.2 for the first prompt's 64 tokens):

| Prompt, tokens | Before | Built | |
| --- | --- | --- | --- |
| 34 | 225.49 | 225.06 | -0.19% |
| 25 | 168.60 | 168.51 | -0.05% |
| 33 | 218.76 | 218.08 | -0.31% |
| 39 | 256.84 | 256.18 | -0.26% |
| 18 | 126.20 | 126.29 | level: four runs 126.29 to 126.54 against 126.20 to 126.48 |
| 345 | 2,520.90 | 2,512.57 | -0.33% |

And 48 lines of prose of 15 to 79 tokens typed in one boot, the context cleared before each, one token generated (the same tokens from both images), four rounds in alternating order, fastest of the four: 15 prompts of 15 to 20 tokens within 0.22% either way and their totals a round the same (1,278.4 to 1,280.3 ms before, 1,278.3 to 1,280.1 built); 20 prompts of 21 to 37 tokens 0.10 to 0.59% less; 44 to 46 tokens 0.09 to 0.47% less; two of 48 tokens -0.06 and +0.16%; 49 to 79 tokens 0.20 to 0.39% less; all 48 together 0.22% less. The first parity prompt on the tree's image: 150.90 tok/s and 28.09 (`-tree-1.log`), where the tree before gave 150.42 to 150.78 in the same hours; `maths-think` 20.45 as before.

*What was tried on the way.* Each a scratch image on the board, the 345-token prompt unless said.

- The odd vector taken last, after the pairs: 0.5 to 0.6% slower, all of it in the last batch of 9. The single-vector kernel prefetches and the pair kernel does not, so the odd one first brings the chunk in for the pairs.
- Tiles of 40 KiB and of 56 KiB: 4 to 6 ms slower than 48. Blocks of rows of 128 and of 512 KiB: slower than 256.
- Tiles for every batch, the ones that fit as well: the best on this prompt (2,511.6 ms) and 0.3 to 0.9% slower on one batch of 44 to 48 tokens and on one of 18.
- Tiles of equal size (48 as 16, 16, 16 where the built one has 20, 20, 8): 0.07% less over the sweep where the built rule has 0.22%.
- The whole loop rewritten as one nest, tiles as large as the batch when it fits: 0.15 to 0.35% slower on a batch of 14, 16, 18 or 20 tokens and 0.1 to 0.3% faster on one of 15, 17 or 19, in five rounds. About ten cycles a chunk. Taking the odd vector out of the pair loop halved it. The tree with only that routine's frame 32 bytes larger was level, and the rewritten loop without blocks of rows was 0.24% slower on the even ones: so it is the loop's own instructions and where they lie, and no cause was found beyond that. The built form leaves the old loop where it was for such a batch.

*Measuring.* A sweep in one boot repeats to about 0.1% a prompt. After the power is cycled the board is 0.5% faster and warms over about four rounds (a round's total 2,792 ms, then 2,796, 2,807, 2,808), so the fastest of several rounds favours whichever image ran first; the rounds here alternate the order, and were run warm. The board hung twice during this work, the entry above.

*Size.* `engine/matmul.s` 2,916 bytes from 2,660, the 256 all in `.late`; the other files as they were. The Pi image is 24,800 bytes from 24,544, CRC-32 `90b1df14`; outside `.late` it differs from the image before in one instruction and the header's length. The bytes buy 0.2 to 0.6% of a prompt of more than 20 tokens.

*Tests.* `make test` 274 ok and `make test-qemu` 20 ok on the tree before the board saw it; then all eleven checks of `tests/hw.py` on the board, and the 345-token prompt with the tokens the tree before gave. The serial and emulated Cortex-A76 suites are running on it as this is written and get their own entry.

**The serial and emulated Cortex-A76 suites on the tiles' commit (14 Dec 2026).** They were running when the entry above was written. On it: `make test-serial` 11 ok, `make test-a76` 16 ok, `make test-qemu-a76` 15 ok, `make test-serial-a76` 11 ok; no failure in any. With `make test` and `make test-qemu` before the commit, every suite has passed on it.

**The tokeniser's cut form: built outside the tree, timed, rejected (14 Dec 2026).** The last unbuilt half of the table's tokeniser row. Tim Ellis, the same day: "'The tokeniser's cut form' move this to the rejected list at a convenient point". Nothing of it is in the tree; `tok_encode` stays as built on 13 Dec 2026, with each pair's rank kept.

*What it was.* A pair of neighbouring bytes can lie inside a token only if some merge has a left token ending in the first and a right token starting with the second. A table of 65,536 bytes, one for every pair of bytes, made once by `tok_init` from the merge table; `tok_encode` then cuts the text at every pair the table does not hold and merges each piece alone. Pieces are short, so the merging is near-linear whatever the text.

*Same tokens.* 400,000 texts on the host through both forms, no difference; on the board the bench's texts give the same count and the same sum of tokens with either image (the fifth and sixth fields of the `TB` lines).

*Measured* on the board at 2.9 GHz, one core, the fastest of four passes:

| Text | Ranks kept (built) | The cut |
| --- | --- | --- |
| 2,027 bytes, the longest request the image takes | 417 to 444 us | 45 to 47 us |
| 1,023 bytes | 119 to 129 us | 20 to 22 us |
| 128 bytes | 4.1 us | 2.5 us |

The table took 6.6 ms to make at start (6.2 ms a second time). The form was 228 bytes in `.late`, 65,536 bytes of BSS, and a call from `model_init`.

*Why it is not worth its bytes.* The longest request is followed by a prefill of 4.3 s; the 0.4 ms saved is a ten-thousandth of it, and the table's 6.6 ms at start is what about eighteen such requests save. No rate moves.

*Logs.* `tests/logs/2026-12-14-pi5-tokcut-1-tk0.log` (the built form), `tests/logs/2026-12-14-pi5-tokcut-1-tk1.log` (the cut).

**M8: a batch asks for its next chunk of weights while it uses this one (14 Dec 2026).** Tim Ellis, of the list's rows that change no output: "next we'll do all the points in 'Speed, output unchanged, not built' except the display one". Logs: `tests/logs/2026-12-14-pi5-pf-*.log` (the sweeps and the board's eleven, by series a to v), `-kbench-dist-*.log`, `-kt-*.log` (the kernel bench).

*What is built.* A batch of four vectors or more, K in whole groups, has a loop of its own in `matmul_range`, linked last (`.late`), around the same two kernels. In it `rows2` is told where the next chunk begins (`x8`) and how many bytes of it a pair's row is to ask for (`x29`: a row's bytes over the number of pairs, and one more). At each of its rows each pair prefetches that many bytes into the L2 cache and moves on, so the next chunk is asked for a few lines at a time through the whole of this one, and by the time the first vectors use it memory has brought it. A batch of 20 vectors or more takes chunks of 16 KiB where a smaller one takes 8 KiB. One vector or three, which is what a decoded token is, never reach that loop: they go through the loop that was there, instruction for instruction, with `x29` 0, and `rows2` then does one `cbnz` a row that falls through, in place of a register copy the new form does not need. No kernel moved.

The tiles of this morning's entry (`414b4ac`) are out. With the fetch, a batch with tiles and one without took the same time (0.04% apart over the sweep); with the larger chunk as well the tiles cost 0.5%. So they no longer earn their 256 bytes.

*How it was found, in order.* The sweep is 48 lines of prose of 15 to 79 tokens typed in one boot with `max_tokens=1`, each form in turn and then in the opposite order; a round's sum repeats to about 0.1%.

| Tried | Against | A prompt's time, summed over the sweep |
|---|---|---|
| The first pair of a chunk prefetching all of the next chunk at once, in several forms (how far ahead, how many of its lines, a tile at a time or not) | The tiled tree | 0.2% faster at best; an even number of vectors 1% faster at 4,096 ahead and an odd number 2 to 5% slower. Moved 28 bytes, the gain went: asking for a chunk's 136 lines at once is what memory does not answer in time |
| Every pair asking for its share at each row (above) | The best of those | 3.7% faster: an even number of vectors 5%, an odd number 2.3% |
| Chunks of 4 KiB; of 16 KiB | That | 1.8% slower; 0.4% faster, slower up to 20 vectors and faster above |
| The tiles left out; tiles of 40 and 64 KiB | That | The same (0.04%); 0.2% slower |
| No tiles, 16 KiB from 22 vectors; from 20 | That | 1.2% faster; the best of 12, 16, 24 and 32 KiB and of the thresholds tried |
| The same, written into the one loop with two tests a chunk | The tree, on the board's eleven | A prompt 164.45 for 150.84, but decode on `edit` 32.24 for 32.39 and on the kernel bench three vectors from memory 20.24 cycles for 19.96. The two tests are on a token's path as well; whether they are what cost it was not gone into. Not taken |
| The batch in a loop of its own, the fetch a row (what is built) | The one before | The same prompt times; the bench's three vectors at 19.91 |
| The same with the fetch before each pair's call, the kernels untouched | What is built | 0.4% slower: up to 19 vectors 0.3 to 0.7% faster, 20 to 26 1 to 1.9% slower |
| The share rounded up to whole lines | What is built | 0.3% slower |
| The fetch started 1,024 and 2,048 bytes into the next chunk | What is built | 0.06% faster and 0.06% slower: nothing |

*On the board,* the eleven checks of `tests/hw.py`, the image as built and the tree before it turn about, four rounds, nothing on the display's connector. All eleven ok every time. The first parity prompt: 164.40 tok/s for 150.74, decode 28.09 for 28.08. The other four prompts 161.36, 163.59, 164.17 and 156.51 for 148.64, 151.24, 152.00 and 142.48. A prompt of 345 tokens: 2,360 ms for 2,525, with the tokens the tree before gave.

Decode was the question, after the form that was not taken: Tim Ellis, "ok we dont want to drop decode more". Over the four rounds, each check's four decode rates, the tree before and then as built:

| Check | Before | As built |
|---|---|---|
| phase1-cache-64 | 28.08 28.09 28.10 28.09 | 28.09 28.09 28.09 28.09 |
| en-concise-64 | 25.70 25.71 25.71 25.70 | 25.70 25.72 25.72 25.70 |
| ru-utf8-64 | 26.61 26.62 26.61 26.61 | 26.62 26.61 26.63 26.60 |
| logic-math-96 | 26.62 26.62 26.62 26.62 | 26.62 26.58 26.62 26.58 |
| think-mode-192 | 26.34 26.29 26.34 26.35 | 26.35 26.27 26.34 26.34 |
| edit | 32.39 32.39 32.40 32.40 | 32.39 32.38 32.39 32.37 |
| email | 34.87 34.88 34.88 34.73 | 34.88 34.74 34.88 34.85 |
| maths | 27.05 27.05 26.96 26.96 | 27.05 26.95 26.96 27.05 |
| maths-think | 20.36 20.44 20.44 20.46 | 20.45 20.44 20.45 20.44 |
| trip-full | 26.16 26.19 26.20 26.19 | 26.19 26.16 26.19 26.19 |
| hash-full | 26.37 26.37 26.37 25.90 | 26.35 26.37 26.37 26.35 |

Each has runs a few tenths of a percent low on either side (the list's "about half of runs slower", not explained), and the two sides' best are within 0.05% on every check. Two read lower as built more often than not: `edit`, by 0.01 tok/s on average, and `logic-math-96`, 26.58 twice where the tree before gave 26.62 four times, having given 26.57 the day before. That is inside what the runs differ by, and it is said here because it is the one thing that could be a cost. The last round's last run (the tree before, `hash-full` 25.90) was while the serial adapter was being moved to another socket.

Every routine is at the address it had: the batch's loop and the fetch are in `.late`, after `math.s`'s code there, and nothing follows them.

*Sizes.* The image 24,756 bytes, 44 fewer than with the tiles (24,800). By file: `engine/matmul.s` 2,872 for 2,916; the others as they were (`boot.s` 900, `fdt.s` 1,053, `drivers.s` 980, `runtime.s` 1,112, `smp.s` 1,084, `kernel.s` 3,530, `serial.s` 876, `sd.s` 828, `fat.s` 492, `fbcon.s` 1,500, `fan.s` 312, `engine/math.s` 3,300, `engine/head2.s` 2,952, `engine/tokenizer.s` 608, `engine/transformer.s` 2,276).

*Gates.* `make test` 274 ok and `make test-qemu` 20 ok on the tree with it in; the Pi image is byte for byte the one the four rounds timed. The serial and emulated Cortex-A76 suites get their own entry.

**The serial and emulated Cortex-A76 suites on the fetch's commit (14 Dec 2026).** They were running when the entry above was written. On `29e3e8a`: `make test-serial` 11 ok, `make test-a76` 16 ok, `make test-qemu-a76` 15 ok, `make test-serial-a76` 11 ok; no failure in any. With `make test` and `make test-qemu` before the commit, every suite has passed on it.

**M8: the engine linked at one fixed place; timed, not built (14 Dec 2026).** Logs: `tests/logs/2026-12-14-pi5-pa-a1-main.log` to `-pa-a3-fix.log` (the eleven checks, three rounds, main's image and the scratch one in turn; no display, a USB stick in a socket for the storage branch's work). The table's last unbuilt row. The images now come in five kinds (the card, USB, NVMe, with the screen, without) and in each the engine's code lies somewhere else, by what is linked before it: the kernels 780 bytes lower without the screen, 1,728 higher with `usb.s`. A scratch tree linked the engine straight after `boot.s` instead: `link.ld` took `.text.boot`, then at 0x39c the engine's objects' code, constants and `.late`, then everything else, so that nothing linked after it moves it. 0x39c is 9,728 bytes below where `math.s` starts on main, 152 lines of 64 bytes, and the constants and `.late` came 184 lines lower: every engine symbol at its old place within a line, every `.bss` address the same. 24,768 bytes for 24,756. `make test` 274 ok, `make test-qemu` 20 ok.

All eleven checks ok in all six runs. Prompts, tok/s, three rounds:

| Check | main | The engine at 0x39c |
|---|---|---|
| `phase1-cache-64` | 164.39, 164.46, 164.64 | 164.32, 164.14, 164.33 |
| `en-concise-64` | 161.32, 161.27, 161.30 | 161.41, 161.27, 161.41 |
| `ru-utf8-64` | 163.64, 163.86, 163.77 | 163.67, 163.65, 163.55 |
| `logic-math-96` | 164.08, 164.05, 163.82 | 164.12, 164.20, 164.09 |
| `think-mode-192` | 156.66, 156.67, 156.60 | 156.38, 156.42, 156.43 |

Decode is level: the first parity prompt 28.10, 28.07, 28.09 and 28.08, 28.09, 28.09; the other ten within 0.1% but for `maths` (27.05 three times; 26.96 twice and 27.05) and one `maths-think` (20.45; 20.35 once), the low readings main has had on other days.

*What it says.* The first parity prompt and the longest are lower in every round, by 0.14 and 0.15%; `logic-math-96` is higher in every round, by 0.09%. So a routine's place within its 64-byte line is not all that counts: the same code 9,728 bytes lower times prompts differently, each prompt its own way. Why is not known. Nothing may lower a prompt or decode, so it is not built, and the images go on being timed one by one; so far each has decoded as main does.

**M8: each hot routine at each place in a 64-byte line, on the kernel bench; none better than where it is (14 Dec 2026).** Logs: `tests/logs/2026-12-14-pi5-kscan-s2a-0-0-0-0.log` to `-kscan-s2s-0-0-0-15.log` (65 runs of `tests/kbench.s` at 2,900 MHz: five of the tree as it is, and fifteen for each of `rows`, `rows2`, `dot2_f32` and `saxpy2_f32` with one to fifteen `nop`s before it, the same number taken off before the next routine so that only the one moves). The other half of the placement row: is any kernel faster in itself somewhere else in its line.

Cycles for 128 weights and a vector, the bench's eight cases, and for a call of the two attention kernels:

| | Where it is now | The fifteen other places |
|---|---|---|
| `rows`, one vector, in the cache: 1,024 wide and 3,072 wide | 19.09 and 17.80 | 19.08 to 19.22, and 17.78 to 17.98 |
| `rows2`, a batch of 32 in the cache: 1,024, 2,048 and 3,072 wide | 16.90, 16.87, 17.14 | 16.90 to 16.91, 16.86 to 16.96, 17.13 to 17.37 |
| From memory: one vector, and a batch at 1,024 and 3,072 wide | 23.43 to 23.46, 17.07, 16.75 | 23.42 to 23.51, 17.07 to 17.09, 16.74 to 16.79 (whichever routine moved) |
| `dot2_f32` | 69.1 to 69.3 | 68.8 to 72.2 |
| `saxpy2_f32` | 34.4 | 34.3 to 34.5 |

The five runs of the tree as it is agree to 0.01 of a cycle, 0.2 for `dot2_f32`. No routine has a place that is better than its own by more than that, but for `dot2_f32` at 4 and at 36 bytes into a line, 68.8 both times: 0.4% of a routine that is a small part of a token at a long context, under anything a whole image can show. Some places are worse: `rows` at the head of a line 0.7 and 1.0%, `rows2` 52 bytes in 1.3% at 3,072 wide, `dot2_f32` up to 4%. So the tree's places are among the best there are, and there is nothing to move.

*With the entry above.* Tim Ellis, of the fixed place that cost a prompt 0.14%: "is there an overall benefit in doing it in conjunction with step 2? if so we should do it, and there should be an exception for this type of thing - where a combined change provides an overall benefit when 2 or more things are aligned". The exception stands for what comes later: parts that pay only together are timed and judged as one change. Here the second part gives nothing, so the two together are the first alone, and neither is built.

**Display branch: the screen left out when the image is built, and the text's size changed while it runs (14 Dec 2026).** No log: neither has been on the board. Two things Tim Ellis asked for the same day.

*`make BOARD=rpi5 DISPLAY=0`.* `fbcon.s` and its font are not linked, `fb_init` and the two calls to the screen are not assembled, and the firmware is never asked for a frame buffer. The image is 23,200 bytes for 24,800 (23,156 for 24,756 once on the prefetch's commit) and builds in `build/rpi5-noscreen`. The default, `DISPLAY=1`, is the image as it was, byte for byte. Without the screen the code after it lies 852 bytes earlier, the kernels among it, so its rates are not known until it is timed; "we must test each for performance however after that".

*The size.* In place of the list's smaller frame: "can we instead make this changable at runtime, so those of us with terrible eyes can make it larger", and then "i mean at runtime so i can change it while its running. launching it at a non-default setting via the command line can be a thing though". `/bigger` and `/smaller` at the prompt step the text's size, 1 to 8 times the font's, and clear the screen; `scale=N` on the card's command line is the size it starts at, and without it the size is by the frame as before. The commands take no number because no command of the console does. From 3 times up the text is as many columns and lines as fit, 80 and 25 at most, in the middle: 80 by 22 at 3 on 1920 x 1080, 60 by 16 at 4. Sizes 1 and 2 are drawn by the instructions that drew them; from 3 a glyph's row of 16 bytes is spread by a table made when the size is set. 320 bytes in the image with the screen (25,120; 25,076 once on the prefetch's commit); none in the one without, whose bytes do not change, nor QEMU's.

*Tests.* `tests/fbcon.py` has 38 cases for 23: sizes asked for from 1 to 8 and one of 99, the size changed in the middle of text, the limits at 1 and 8, a stray pixel in the margin that a change of size clears, and a display too small for any screen. The host suite is 304 ok for 274.

*Not done.* Either build on the board; the sizes looked at on a display; prompt and decode timed for both builds, with a display there and without.

**Display branch: both builds on the board, a display attached (14 Dec 2026).** Logs: `tests/logs/2026-12-14-pi5-disp-a1-hw-*.log`, `-a2-hw-*.log` (the eleven checks, two rounds: main's image, the build with the screen, the build without), `-b1-hw-blank.log`, `-c1-*.log`, `-c2-*.log`. The KVM switch was at the Pi, so the firmware found a display; the serial adapter is in the development machine itself since today and no longer goes with the switch. Nobody looked at the screen: Tim Ellis was away. What is here is that the images run and what they cost.

All eleven checks ok for all three images, both rounds. The first parity prompt, first round:

| Image | Bytes | Prompt, tok/s | Decode, tok/s |
|---|---|---|---|
| main (`29e3e8a`), the screen as it was | 24,756 | 163.80 | 27.58 |
| The branch, with the screen and its sizes | 25,076 | 163.54 | 27.57 |
| The branch, `DISPLAY=0` | 23,156 | 164.13 | 27.61 |

The second round: 163.85 and 27.60, 163.50 and 27.59, 164.19 and 27.60. The other ten checks' decode rates are within 0.1% of each other across the three images, but for runs low on one side or another as on main.

*What it says.* The build with the sizes decodes as main does; its prompt reads 0.2% lower on this check in both rounds and higher on three of the other four prompts, which is what runs differ by. The build without the screen decodes the same and its prompts are 0.1 to 0.3% faster in both rounds, the kernels being 852 bytes from where they were.

*An attached display costs decode in every build.* With nothing on the connector main's image decodes this prompt at 28.09; with the display there all three give 27.6, 1.8% less, the build that never asks for a frame buffer included. So leaving the screen out of the image does not give that back: the firmware goes on showing its own frame. A scratch image that asked the firmware to blank the screen (mailbox tag `0x00040002`, 1) decoded at 27.58 as well. What would stop it is not known yet; the display's own registers are being read up on, outside the tree.

*The sizes, on the board.* Two questions in one conversation, 96 tokens each, `think=0`: at the size the frame gives, with `scale=4`, and with `/bigger` typed once before the first question and seven times before the second (so the second reply is drawn at 8 times) and `/smaller` twice after. The replies' tokens are the same in all three (one CRC), and `/help` lists the two commands. Decode 25.13 and 24.29 at the frame's size, 25.09 and 24.27 at 4, 25.13 and 24.23 with the commands. The build without the screen, given `scale=4` and `/bigger`: the same tokens, the option ignored, the command answered as any unknown one is, by the list of commands, which does not have it; 25.15 and 24.33.

*Not done.* The screen looked at, at any size. The build without the screen timed with no display attached, which is the figure that compares with main's 28.09.

**Display branch: the sizes seen, the builds timed with no display, and the build without the screen stops the firmware's display (14 Dec 2026).** Logs: `tests/logs/2026-12-14-pi5-disp-d1-look3.log` to `-d3-show.log` (the sizes shown), `-e1-hw-*.log` (the eleven checks, no display: main's image, the build with the screen, the build without), `-f1-hvs-read-nodisplay.log`, `-f2-hvs-stop.log` (the scaler read and its channels stopped, through the probe), `-f4-hw-*.log` (the eleven checks with a display attached: the build without the screen as it was, and a scratch one that stops the channels), `-g1-hw-noscreen.log` and `-g2-hw-noscreen-display.log` (the build as committed, without and with a display), `-f6-end.log`, `-g3-end.log` (the screen build after each, saying the test is over).

*The sizes.* `-d3-show.log`: the build with the screen typed to at sizes 2, 3, 4, 5 and 6 and back to 3, each for 20 s, with Tim Ellis at the monitor (1920 x 1080): "the screen did change size with the settings". (`-d1` was shown to a KVM switch pointing elsewhere, `-d2` was stopped: its script waited for a line that never comes.)

*No display attached.* The first parity prompt, all eleven checks ok for each image, one round:

| Image | Bytes | Prompt, tok/s | Decode, tok/s |
|---|---|---|---|
| main (`29e3e8a`) | 24,756 | 164.62 | 28.09 |
| The branch, with the screen and its sizes | 25,076 | 164.21 | 28.09 |
| The branch, `DISPLAY=0`, before `fb_off` | 23,156 | 164.68 | 28.09 |

So with nothing on the connector the three decode alike, and leaving the screen out buys its 1,600 bytes and no speed. Tim Ellis: "ok so maybe display shouldnt be optional in the sense of the code needs removing, unless there is something minimal to do what is necessary to stop", and of stopping what the firmware shows: "scan out".

*What the firmware leaves.* Read through the probe (`m`, four words at an address; facts from Linux's `vc4_regs.h` and `bcm2712.dtsi`, read outside the tree). The scaler is at 0x10_7c58_0000 and its first word's low byte is its version: 0x54 on this board, which Linux calls the D layout, a channel's control word at 0x100, 0x140 and 0x180 with bit 31 "enabled" and bit 30 "reset". With no display as the board started, no channel is enabled and neither pixel valve is. With one: channel 0 is 0x877f0437, enabled, 1920 x 1080, and channel 1 is 0x827f01df, enabled, 640 x 480, the port with nothing on it; both run (status mode 2), both pixel valves are enabled. A frame read from memory again and again, for each port, is what an attached display costs.

*Stopped through the probe.* As Linux stops a channel (`__vc6_hvs_stop_channel`): the control word written with "reset" set, then with "enabled" clear. "Reset" does not read back. At once, 5 s and 30 s later both channels read not enabled, status mode 0; the pixel valves, not touched, still read enabled; the firmware answered a mailbox request each time (the temperature). At the monitor: "went black, lost signal". The firmware starts them again at the next reset.

*Timed, a display attached.* The first parity prompt, eleven checks ok for each:

| Image | Bytes | Prompt, tok/s | Decode, tok/s |
|---|---|---|---|
| `DISPLAY=0` as it was | 23,156 | 163.97 | 27.59 |
| Scratch: the same with the channels stopped as it starts | 23,220 | 164.22 | 28.10 |

The other ten checks' decode rates rise by 1.5 to 1.9% in the same way (the first: 25.27, 26.16, 26.18, 25.85, 31.90, 34.35, 26.64, 20.20, 25.74, 25.91; the second: 25.72, 26.63, 26.62, 26.33, 32.38, 34.88, 27.06, 20.35, 26.17, 26.35), `maths-think` by 0.7%.

*Built.* `fb_off` in `drivers.s`, called by `kernel.s` where the build with the screen calls `fb_init`, in the Pi image built with `DISPLAY=0` and no other: if the scaler's version is 0x54, each of the three channels that is enabled is written with "reset" and then without "enabled". It differs from the scratch image in two ways: it reads the control word once and writes the same two values, and it leaves a scaler of any other version alone, where the scratch one also had the older layout's addresses (0x30, 0x50, 0x70), which nothing here could try. As committed: no display, eleven checks ok, 164.60 and 28.08 (`edit` at 32.25 for 32.39, a low run of the kind main has; the other nine level with the same build before it, `-e1-hw-noscreen.log`); a display attached, the first parity prompt 164.64 and 28.09 and `edit` 32.39.

Bytes: `drivers.o` 928 for 856 and `kernel.o` 3,530 for 3,526 in the build without the screen, the image 23,220 for 23,156. The build with the screen (25,076) and QEMU's (21,172) are the same bytes as before. What the 64 bytes buy: 1.8% of decode when a display is plugged in to an image that does not use it.

*Gates.* `make test` 304 ok and `make test-qemu` 20 ok with it in; the image without the screen is byte for byte the one in `-g1` and `-g2`.

*Not done.* The build with the screen pays the 1.8% for the frame it shows, and a little of it for the 640 x 480 channel of the empty port, which it could stop; not tried. The branch is not merged. (Corrected 16 Dec 2026: the empty port's channel costs nothing and had been tried. The entry of 12 Dec has it switched off through a scratch image, and the note under "Looked at and left" has the figures.)

**Storage branch: one seam, and what the USB controllers are after a boot from the card (14 Dec 2026).** Log: `tests/logs/2026-12-14-pi5-usb-read-1.log`. At Tim Ellis's word ("start usb support in a branch while waiting", then "why not add-in pcie so you can work out how to integrate the 3 nicely and optimally"). Three builds, one driver each: `make DISK=sd` (the default), `usb`, `nvme`. `fat.s` asks for blocks through `disk_init` and `disk_read`, which `$(DISK).s` supplies; only `sd.s` exists. The SD image's bytes are as before. A USB or PCIe build has no card reader in it, and neither goes through the firmware's load.

*References*, outside the tree: `llm.asm-refs/usb/NOTES.md` and `llm.asm-refs/pcie/NOTES.md`, each with its sources (Linux 6.12, U-Boot, circle, the RP1 data sheet) and a list of what could not be established from them.

*Read on the board,* through the probe, after a boot from the card with `pciex4_reset=0`, nothing in any USB socket. Both controllers read the same, at `0x1C_0020_0000` and `0x1C_0030_0000`:

| What | Value | Meaning |
| --- | --- | --- |
| CAPLENGTH, HCIVERSION | `0x20`, `0x0110` | The operational registers at +`0x20` |
| HCSPARAMS1 | `0x03000440` | 64 slots, 3 ports |
| HCSPARAMS2 | `0x140000f1` | 2 scratchpad buffers, which have to be given |
| HCCPARAMS1 | `0x0240fe6d` | 64-bit addresses, contexts of 64 bytes, extended capabilities at +`0x900` |
| DBOFF, RTSOFF | `0x500`, `0x460` | |
| USBCMD, USBSTS | 0, 1 | Halted: the boot loader has not started them |
| PORTSC, ports 1 to 3 | `0x2a0` | Powered, nothing connected |
| GCTL | `0x61a81004` | Host mode already |
| GSNPSID | `0x5533330b` | DWC3 3.30b |
| RP1 GPIO 42, 43 control | 5, 2 | VBUS enable is an ordinary output as left, over-current is the controller's |
| The bridge's inbound window (`0x10_0012_4034`, `…40b4`) | `0x3b000008`, `0x3b000001` | 8 MiB at `0x3b00_0000`, bus address equal to CPU address. Linux and circle make it 64 GiB at bus `0x10_0000_0000`; with it as left, only those 8 MiB can be given to a controller |

*Not yet known:* which socket is which controller and port, and whether VBUS is in fact on: both need a drive in a socket.

**Storage branch: the USB controller started, and a first command answered (14 Dec 2026).** Log: `tests/logs/2026-12-14-pi5-usb-a1.log`. `usb.s`, linked by `make DISK=usb` in place of `sd.s`; so far the probe's image only (`make BOARD=rpi5 DISK=usb probe`). `disk_init` makes the bridge's inbound window all of RAM (bus `0x10_0000_0000`, 64 GiB, to CPU 0: three registers), stops and resets the first controller, gives it one slot, its 2 scratchpad pages, a command ring of 16 and an event ring of 256, starts it, and sends a command that does nothing. `disk_read` fails; no drive is looked for yet.

On the board, no drive in any socket: the command's event came back, "success", naming our TRB at bus `0x10_0050_7100`. So the controller reads our memory and writes to it through the window, the rings are right, and polling the event ring works with interrupts off. `USBCMD` 1 and `USBSTS` 0 afterwards; the bridge's registers read back `0x15`, `0x10` and 1. Its `MISC_CTRL` reads `0xa8003000` as the boot loader left it: the 64 GiB size and the access bit are there already, only the window was small. Everything shared with the controller is cleaned out of the cache before the doorbell, and an event's line is dropped from the cache before it is read.

Next: a drive in a socket. Then the port, the slot, the address, the descriptors, the two bulk endpoints, and the read.

**Storage branch: `usb.s` written to the read, and `nvme.s` written; neither run with a drive (14 Dec 2026).** No log: nothing here has been on the board. Both assemble with both assemblers and link into the probe (`make BOARD=rpi5 DISK=usb probe`, `DISK=nvme`); the host suite is 274 ok and the SD image's bytes are as before. `nvme.s` at Tim Ellis's word the same day: "add nvme into the usb branch while waiting".

| File | Bytes of code | Memory of its own |
|---|---|---|
| `sd.s` | 828 | 64 |
| `usb.s` | 2,576 | 48 KiB |
| `nvme.s` | 2,024 | 40 KiB |

*`usb.s`.* The controller that has something in a socket is the one started (ten seconds for it to show). A drive on port 3 is SuperSpeed and is waited for; one on port 1 or 2 is reset. Then a slot, an address, the configuration's descriptors read for the bulk-only interface's two endpoints (a UAS alternative is passed over), the endpoints configured, and INQUIRY, TEST UNIT READY until it is, READ CAPACITY, which has to say 512 bytes. A read is READ(10), 1 MiB a command: the command block, the data in TRBs that each stay inside 64 KiB of addresses, and the status block are all handed over before either doorbell, and the one event waited for is the status block's. Any event that does not say "done" ends it; nothing is recovered from.

*`nvme.s`.* The link is brought up from nothing, since the boot loader resets that bridge before it starts us: bridge reset, SerDes on, the PLL's eight values for 54 MHz, the inward window as `usb.s` found it to work on the other bridge (the second window register, 64 GiB at bus `0x10_0000_0000`), the outward one (bus `0x8000_0000` at CPU `0x1b_8000_0000`), generation 2, the drive's reset released, a second for the link. The calibration the two bridges share is left as the boot loader made it, since RP1's link is running on it. Then the root port's bus numbers and window, the drive's one address register, and the drive: off, admin queues, on, who it is, namespace 1 (blocks of 512 bytes or it is refused), one queue pair. A read is up to 2 MiB a command (or the drive's limit), four commands out at once, each with a page of page addresses of its own, the drive writing straight to where `fat.s` wants the blocks.

*The cache,* both: the memory a read fills is dropped from the cache before the command (its two end lines written out first, since they may be shared) and again when the command is done. In `nvme.s` that work goes on while other commands are out.

*Not known until the board says:* whether the slot's 3.3 V is on without a HAT+ being detected (it is the boot loader's to switch on); what the bridge's registers are after the boot loader's reset, and whether reading them before our own reset can hang (so `disk_init` resets first); what the cache work costs against the read; generation 3, which Raspberry Pi does not certify, against generation 2. The two files have the same four small routines (a pause, a wait on a register, the two cache loops), each file with its own copy since one is linked.


**Storage branch: the model read from a USB stick (14 Dec 2026).** Logs: `tests/logs/2026-12-14-pi5-usb-b1.log`, `-b3.log`, `-b4.log` (the probe built with `DISK=usb`), `-b2-hw.log` (the image, the eleven checks). The stick: a Samsung of 64 GB with a USB-C plug, given by Tim Ellis to be overwritten ("usb is attached. overwrite it."; it held an operating system's installer), made one FAT32 volume on the development machine through UDisks, the model copied to it as `model.asmbin` and compared. In one of the board's blue sockets, the card still in its slot for the loader.

*The first run with a drive* was `usb.s` as committed (`f3e4899`), nothing changed: the controller found the stick, addressed it, read its descriptors, and `fat.s` read the model through it. Its bulk endpoints take 1,024 bytes a packet, so the link is SuperSpeed.

| Run | Model read, ms | MiB/s | CRC-32 |
|---|---|---|---|
| `-b1` | 3,431 | 178.9 | `2e1495b4`, the file's |
| `-b3` | 3,438 | 178.5 | the same |
| `-b4` | 3,438 | 178.5 | the same |

The card reads at 94 MiB/s (6.5 s for this file), so the stick halves the wait.

*The image,* `build/rpi5-usb/image.img` (26,484 bytes; the card's is 24,756): all eleven checks ok, the model read from the stick at each start, no display attached. The first parity prompt: prompt 164.41 tok/s, decode 28.08 (main's image: 164.40 and 28.09). The other ten decode as the card's image does (25.71, 26.63, 26.61, 26.34, 32.39, 34.89, 27.07, 20.49, 26.19, 26.36). Each check is done 3.1 s sooner.

*Not done.* A run with no drive in any socket (the driver waits 10 s for one and gives up; not seen on the board since the read was added); a drive in a USB 2 socket (done later the same day, the entry "The stick in a USB 2 socket"); a hub; any other drive, and one whose blocks are not 512 bytes is refused, not tried; a read that fails half way; the board started from the stick with no card in it, where the boot loader has used the controller before us; power to the prompt. `nvme.s` has still not run.

**The output layer's first pass with coarser codes: counted, not built (14 Dec 2026).** No board log: nothing ran on the board. Tim Ellis: "do 'A coarser first pass of the output layer' and ensure outputs match then benchmark as usual". Before any assembly, what decides it was counted on the development machine: how many rows a coarser coding leaves for the exact pass.

*The steps.* The host's engine (`build/test/run`, one thread) on the five parity prompts under `gdb`, stopped at each return of `head2_scan`: the vector the kernel takes (`g_h2f`) and the number of rows listed, 470 decode steps. The tree's 4-bit codes list a median of 61 rows a step, a mean of 729, 2,107 at the ninth decile, 16,738 at most: the exact pass reads under 1 MB on most steps, where the first pass reads 82.7 MB.

*The count.* `head2_rows`, `head2_prep` and the limit of `head2_range` written again in numpy (scratch, outside the tree), with the model's own output layer and final norm. For the tree's coding it lists a median of 60 rows and a mean of 721 on the same steps, the same count as the engine at 147 of 470 and never more than 332 off, so it counts as the engine does. Then other codings, each with levels of least squared error for weights of root mean square 40 as the tree's sixteen are:

| The coarse copy | Bytes a row | Read a token | Rows listed: median | mean |
|---|---|---|---|---|
| The tree: 960 columns as 4-bit codes, 64 kept | 544 | 82.7 MB | 60 | 721 |
| The same with the limit summed over four groups of columns | 544 | 82.7 MB | 56 | 627 |
| 3-bit codes, 64 kept | 424 | 64.4 MB | 57,499 | 65,498 |
| 3-bit codes, 64 kept, four groups | 424 | 64.4 MB | 53,515 | 62,398 |
| 2-bit codes, 64 kept | 304 | 46.2 MB | 151,936 | 150,876 |
| 2-bit codes, 256 kept, four groups | 448 | 68.1 MB | 147,089 | 137,447 |
| The 480 smallest gains' columns at 2 bits, 480 at 4, 64 kept | 424 | 64.4 MB | 121,741 | 101,156 |
| 448 at 2 bits, 448 at 4, 128 kept | 464 | 70.5 MB | 85,645 | 80,660 |

*What it says.* The limit is the worst a row's error can be, and eight levels have 1.9 times the error of sixteen: with it the largest lower limit falls below most rows' upper limits, and a third of the output layer and more goes to the exact pass at every step. 57,499 rows are 62 MB read out of order to save 18 MB read in order; 2 bits redo everything. The tree's 4 bits are just on the right side of that edge. The outputs would have matched in any of them, since the exact pass decides the token whatever the first pass lists; there was nothing to gain to benchmark, and no assembly was written. The limit summed over groups of columns lists 13% fewer rows for the same bytes, which is nothing in time: the exact pass is already under 1 MB.

**The stick in a USB 2 socket (14 Dec 2026).** At Tim Ellis's word ("stick is in usb2 so if it works cross that off"). Logs: `tests/logs/2026-12-14-pi5-usb2-a1.log` (the probe built with `DISK=usb`), `-usb2-a2-hw.log` (the image, the eleven checks). The same stick and file as in the entry "the model read from a USB stick", moved to one of the board's black sockets; the card in its slot for the loader; main after the merge (`7bfe0b6`), `usb.s` unchanged.

*The probe:* the drive found, its bulk endpoints 512 bytes a packet (high speed). The model read in 16,092 ms, 38.2 MiB/s, CRC-32 `2e1495b4`, the file's.

*The image,* `build/rpi5-usb/image.img` (26,804 bytes): all eleven checks ok, the model read from the stick at each start, no display attached. The first parity prompt: prompt 164.33 tok/s, decode 28.08. The other ten decode at 25.70, 26.61, 26.61, 26.35, 32.42, 34.91, 27.08, 20.40, 26.15, 26.35. Each check takes 9.5 s longer than from the card.

*Still not done:* no drive in any socket; a hub; any other drive; the board started from the stick with no card in it; power to the prompt.

**The serial and emulated Cortex-A76 suites on the merge (14 Dec 2026).** They were running through the entries above. On `7bfe0b6`, main with `display` and `storage` merged: `make test-serial` 11 ok, `make test-a76` 16 ok, `make test-qemu-a76` 15 ok, `make test-serial-a76` 11 ok; no failure in any. With `make test` (304 ok) and `make test-qemu` (20 ok) after the merge, every suite has passed on it.

**The drive stopped once the model is in RAM (14 Dec 2026).** Tim Ellis: "if storage is not relevant after the initial load, it should not have an impact on speed. hence it should be dismounted and disabled probably when the load is finished for now." Told that it gains no speed: "keep it". Logs: `tests/logs/2026-12-14-pi5-place-e1-before.log` to `-place-e3-stop.log` (timed, outside the tree), `-stop-a1.log` and `-stop-a3.log` (the probes, registers read after the load), `-stop-a2-hw.log` and `-stop-a4-hw.log` (the tree's images, the eleven checks).

*What was built.* Each driver has a third routine, `disk_stop`, and `fat_load` leaves through it whether it found the file or not; a later `disk_init` starts everything again, as does the firmware after a reset. Nothing is mounted, so there is nothing to dismount: no driver ever writes.

| Driver | What `disk_stop` does | Bytes | On the board |
|---|---|---|---|
| `sd.s` | The host's clock register to 0: the host's clock and the card's stop | 12 | Read back after the load: 0 where it was running. The eleven checks ok, each start read from the card again after the reset |
| `usb.s` | The controller's run bit cleared: it sends nothing more and touches none of our memory. Nothing if no controller was found | 32 | Read back after the load: the stick's controller halted (its status 0x11), the other never started. The eleven checks ok, the stick in a USB 2 socket |
| `nvme.s` | The drive told to shut down as before its power goes (bit 14 of its configuration register). Nothing if `disk_init` did not get to the end | 36 | Not run, like the rest of the file: no drive |

The routines are in a new section, `.last`, linked behind the engine's `.late` (`link.ld`), and `fat_load`'s `ret` became a branch, so no routine moved: checked symbol by symbol in the card's and the USB image against the ones before. Sizes: the card's image 25,088 bytes (25,076), USB 26,836, NVMe 26,328, and 12, 32 and 36 more on the three without the screen; `virt` 21,172 as it was. `tests/card.s` counts the calls and `tests/fat.py` wants exactly one stop in each of its 22 cases, found or not; a read after a stop fails there.

*Speed.* None gained and none lost. The same scratch image with and without `sd.s`'s stop, three rounds of the eleven checks, no display: the first parity prompt 164.20, 164.29 and 164.21 tok/s with it, 164.18, 164.33 and 164.11 without; decode 28.08 three times with it, 28.09, 28.09 and 28.10 without. That agrees with the USB image of the entry "the model read from a USB stick", which left its controller running and timed as the card's image did. What it gives is that nothing but the engine drives a bus or reaches memory after the load, and that a drive can be taken out or lose power without the image knowing.

*The tree's images after it:* `make test` 304 ok, `make test-qemu` 20 ok. On the board, the card's image: all eleven checks ok, the first parity prompt 164.37 and 28.08. The USB image, the stick in a USB 2 socket: all eleven ok, 164.34 and 28.08.

*Not done.* `nvme.s`'s stop on a drive. A USB drive's power: the controller is halted, the socket's 5 V is not switched off, and whether this stick then sleeps was not measured. A card or stick pulled out after the load.

**What the merge cost a prompt, and where it was (14 Dec 2026).** Tim Ellis, as the merged image was about to be left untimed: "wait wwe should finished the merged timings just in case". Logs, all `tests/logs/2026-12-14-pi5-`: `merge-d1-before.log` to `merge-d3-merged.log`, `place-e1-before.log` to `place-e3-stop.log` (the eleven checks, three rounds each); `place-f1-before.log` to `place-f6-exact.log`, `place-g1-before.log` to `place-g6-strict.log`, `place-h1-before.log` to `place-h6-tidy.log` (the five parity prompts, six rounds each); `place-i1-hw.log` (the tree's image, cut short). No display; the images in turn within a round, each started from a reset. "Before" is main's image before the merge (`0e827e6`, 24,756 bytes). Every check in every run matched the oracle.

*What the merge did.* The first parity prompt read lower in the merged image in every one of nine rounds, decode level: 164.12, 164.02, 164.30 against 164.19, 164.64, 164.64, then 164.13, 164.07, 164.25, 164.32, 164.17, 164.20 against 164.38, 164.52, 164.20, 164.59, 164.46, 164.33. That is 0.14% over the six. The other four prompts were within 0.06% either way. `storage` added nothing to the card's image (`disk_init` is `sd_init` renamed); it was the screen's sizes from `display`:

| What grew | By | What it moved |
|---|---|---|
| `fb_init` in `drivers.s` (it takes a size) | 8 bytes | `runtime.s` and the pool in `smp.s`, 8 bytes on |
| `kernel_main`, `t_jump`, the two new commands | 32 | the kernel's turn and generation and `serial.s`, 40 on in all |
| `fbcon.s` (`fb_set`, `fb_size`, `paint`) | 216 | `fan.s` and all of the engine, 256 on in all |
| The kernel's names and help text | 44 | the engine's constants 48 or 64 on: the exponential's off the 64-byte line they began on |

*Four trials,* each a scratch image the size of the merged one, give or take 16 bytes, with code moved behind the engine and nothing else changed:

| Trial | Back where it was before the merge | First parity prompt, against "before" in the same rounds | The other four |
|---|---|---|---|
| The engine's code | The engine's routines only (256 bytes of screen code behind it) | 164.18, 164.33, 164.11 against 164.40, 164.34, 164.48 | level to 0.18% lower |
| And its constants and late code | Every symbol of the engine | 164.17, 164.22, 164.27, 164.39, 164.44, 164.28 against 164.38, 164.52, 164.20, 164.59, 164.46, 164.33 | logic-math 0.14% lower, where the merged image is 0.02%; the rest within 0.05% |
| And the platform, strictly | Also every platform routine that runs in a prompt, `fb_set` cut in two to do it | 164.48, 164.50, 164.48, 164.39, 164.38, 164.43 against 164.47, 164.49, 164.56, 164.50, 164.46, 164.62 | within 0.04% either way |
| The same with whole routines | As the third, but `fb_putc` 120 bytes on and `fb_size`, `down`, `clean` moved whole; built on the tree | 164.47, 164.43, 164.32, 164.34, 164.52, 164.42 against 164.67, 164.33, 164.48, 164.60, 164.52, 164.38 | 0.07% lower to 0.06% higher |

Decode was level in all four (the first parity prompt 28.06 to 28.10 in every run of every image).

*What it says.* Putting the engine back did little and putting all of it back moved the loss to another prompt; the prompt came back when `runtime.s`, the pool and the kernel's turn were back where they had been. In the first two trials the pool lay 128 bytes lower and the kernel's turn 104, in the merged image 8 and 40 higher. So the code that hands out a pass's work and waits for it is as sensitive to where it lies as the kernels are, by about a tenth of a percent, and 8 bytes are enough. Which routine it is was not looked for: the two trials that restore it restore all of them. The first trial is in the "Rejected" table at Tim Ellis's word; the second is not in the tree either.

*What is in the tree,* the fourth trial. Before the engine every routine that runs in a prompt is where it was before the merge, and what the screen's sizes added is in `.last`:

- `drivers.s`: the last three instructions of `fb_init`, for the branch that reaches them. The routine is 120 bytes again.
- `kernel.s`: `kernel_main` calls a two-instruction `screen` that loads the size and goes on to `fb_init`; `/bigger` and `/smaller`; `/reboot`, whose 8 bytes are the command table's two new entries; the message for a card with no model, 45 bytes for the 44 the new names took.
- `fbcon.s`: `fb_size`, `down` and `clean`, 216 bytes, what the sizes added to `fb_set`, `fb_putc`, `down` and `paint`.

Still not where they were: six command routines 8 bytes on (`/clear` to `/help`), `fb_putc` 120 on (with no screen its first four instructions run for each character printed), `paint`, and in BSS the prompt's text and the serial buffers 8 on and the fan's state 168 on, since the options and the screen's state grew. All of it under `.ifdef DISPLAY`: the image without the screen and `virt` are byte for byte what they were. The card's image is 25,080 bytes (25,088 before it).

*The tree's images after it:* `make test` 304 ok, `make test-qemu` 20 ok. On the board the card's image is the timed one byte for byte, so the five parity prompts have run on it six times. Of the eleven checks in one run (`place-i1-hw.log`) the five parity prompts were ok, the first at 164.60 and 28.07, when the board was powered off for the stick's start-up files; the six conversations have not run on this image, nor anything on the USB image (26,828 bytes). `place-i2-hw.log` was never written.

*Not done.* The other images are not laid out by this: in the USB and NVMe images `fan.s` and the engine lie on by the driver's size, as before the merge, and in the image without the screen `drivers.s` and the kernel are shorter, so its pool lies 52 bytes lower than the card's and its kernel's turn 56. None of them has been timed against one with those put back. The six conversations on the card's image and the eleven checks on the USB image; the long suites on this commit.

**The board started from the stick, no card in it (14 Dec 2026).** Tim Ellis took the card out and brought the stick to the development machine ("device off, usb in computer, SD card removed from device"), then: "card inb device on". Logs: `tests/logs/2026-12-14-pi5-stick-a0.log` (the loader answers), `-stick-a1.log` (the probe built with `DISK=usb`), `-stick-a2.log` (the card's probe: no card), `-stick-a3-hw.log` (the image, the eleven checks), `-stick-a4.log` and `-stick-a5-hw.log` (after the change below).

*On the stick,* copied by `tools/mksd.sh` beside the model, nothing removed: the bench's loader as `kernel_2712.img`, `config.txt`, `cmdline.txt`, the device tree; each compared after the copy, and the model's CRC-32 still `2e1495b4`. In a blue socket. The boot loader's order is the stock one (the card, NVMe, USB), so with the slot empty it comes to the stick by itself.

*What ran.* The loader came up from the stick. The card's probe found no card (nothing read in 3.0 s, the host's state without a card), so nothing came from one. The USB probe read the model in 3,546 ms, CRC right: `usb.s` as it was, after a boot loader that had used the controllers itself. The image, sent through the loader: all eleven checks ok, each done 3.1 s sooner than from the card.

*What the boot loader leaves.* After a start from the card both controllers are halted when we come to them. After a start from the stick the one without the drive is still running (its command register 0xd: run, interrupts on), with whatever rings the boot loader gave it somewhere in RAM; ours, with the drive, we reset in `disk_init` and halted in `disk_stop`. A running controller writes an event to its ring when something is plugged in or out. So `disk_stop` now halts both, the one found or not: 44 bytes where it was 32, all in `.last`; the USB image is 26,840 bytes (26,828) and the one without the screen 24,992. Read back on the board after the load: both halted (0xc and status 1; 0 and status 0x11). The image with it, started from the stick: all eleven checks ok.

*Speed.* The first parity prompt 164.49 tok/s and decode 28.10 in the second run of the eleven, the board warm, no display: what the card gives. The first run, straight after the board had been off for the copy, read 165.26 and 28.45, and its next three prompts 0.5% and 1.3% higher in the same way; by the fifth check decode was at its usual figure. That is the cool board of the entry on decode's two speeds, not the stick: it is not a gain.

*Not done.* The image itself as `kernel_2712.img` on the stick, started by the boot loader with no loader between (the stick would have to come back for it); power to the prompt from the stick; no drive in any socket; a hub; any other drive.

**The card's image after the placement change: the eleven checks (14 Dec 2026).** Logs: `tests/logs/2026-12-14-pi5-place-i3-a0.log` (the board was still off: no loader), `-place-i3-hw.log`. Owed by the entry "what the merge cost a prompt", whose run was cut short. The card back in its slot, the board powered on a minute before: all eleven checks ok, the six conversations among them (32.38, 34.73, 27.05, 20.44, 26.19, 26.37). The first parity prompt read 165.15 tok/s and decode 28.47, and the next two prompts high in the same way: the board just switched on, as in the entry above, not a gain. The eleven checks on the USB image are the entry above's, run after this commit's image was built.

**The USB image on the stick as the kernel: from power to its prompt with nothing else (14 Dec 2026).** Tim Ellis brought the stick back and put the card in ("done to both"), then swapped them again ("yep its on"). Logs: `tests/logs/2026-12-14-pi5-stick-b1-ref.log` (the card's image through the loader, the card's `cmdline.txt` as its arguments), `-stick-b2-boot.log` (the board started by itself from the stick).

*On the stick,* by `tools/mksd.sh`: `build/rpi5-usb/image.img` of `8977bb7` (26,840 bytes) as `kernel_2712.img` in place of the loader, the tree's `config.txt` and `cmdline.txt`, the device tree, the model; compared after the copy. No card in the board, the stick in a blue socket.

*What ran.* The boot loader started the image from the stick and the image read the model from it: the banner (4 cores, 2,900 MHz, 613 MiB of model, an arena of 9,539 MiB; through the loader it is 9,535) and the prompt. `/bench` at the prompt gave the reply the card's image gives, letter for letter, 53 tokens:

| | Prompt, tok/s | Decode, tok/s |
|---|---|---|
| The card's image, through the loader | 161.31 | 25.72 |
| The USB image, started from the stick | 161.36 | 25.72 |

`docs/CARD.md` has the stick's commands in place of the card-and-stick ones.

*Not done.* The time from power to the prompt: the boot loader says nothing on the console and the moment of power-on was not recorded (the prompt was there 99 s after the listener started, most of it the swap). No drive in any socket; a hub; any other drive; a stick in a black socket as the only drive.

**The image without the screen against the card's image, after the placement change (14 Dec 2026).** Logs: `tests/logs/2026-12-14-pi5-nosc-a1-screen.log` to `-nosc-a6-noscreen.log` (the five parity prompts, six rounds, the two images of `8977bb7` in turn, each from a reset; no display, the card in its slot). Asked by the entry "what the merge cost a prompt": in the image built with `DISPLAY=0` the pool lies 52 bytes lower than in the card's and the kernel's turn 56, and it had not been timed since. Every check matched the oracle.

| Prompt | The card's image, tok/s | Without the screen | |
|---|---|---|---|
| phase1-cache-64 | 164.42, 164.53, 164.36, 164.54, 164.52, 164.48 | 164.48, 164.67, 164.42, 164.55, 164.48, 164.55 | level |
| en-concise-64 | 161.21, 161.30, 161.40, 161.22, 161.41, 161.22 | 161.64, 161.67, 161.54, 161.56, 161.70, 161.71 | 0.21% higher |
| ru-utf8-64 | 163.62, 163.71, 163.74, 163.75, 163.77, 163.63 | 163.95, 163.73, 163.82, 163.92, 163.85, 163.82 | 0.09% higher |
| logic-math-96 | 163.76, 163.81, 164.02, 164.21, 164.13, 164.18 | 164.33, 164.41, 164.24, 164.17, 164.39, 164.29 | 0.17% higher |
| think-mode-192 | 156.51, 156.54, 156.62, 156.43, 156.61, 156.59 | 156.61, 156.68, 156.78, 156.68, 156.83, 156.71 | 0.11% higher |

Decode is level: the first parity prompt 28.08 to 28.11 in both, the others within 0.06%.

*What it says.* The image without the screen gives nothing up by where its routines lie, so nothing is put back in it. It is a little ahead on four prompts of five. Whether that is where its pool and kernel lie, where its engine lies (780 bytes lower), or the screen's code not being there at all, was not looked for; nothing is changed in either image by this entry.

**With the bench left alone: the LLM port's suite on today's tree at four rates, the console's other paths, the handler's line (14 Dec 2026).** Tim Ellis: "do the bits from "board work" that you can do with me away - except the soak". Logs: `tests/logs/2026-12-14-pi5-llm-a1.log` (the way back to the loader), `-llm-b1-*.log`, `-llm-c1-*.log`, `-llm-c2-*.log`, `-llm-c3-*.log` (the suite's lines in `-protocol.log`, the board's console up to the image's start in `-console.log`), `-console-a1.log`, `-trap-a1.log`. The card in its slot, the board at the bench loader throughout; nothing was timed.

*The LLM port.* A scratch build of `f259930` as on 12 Dec: `board.inc` puts the LLM port on the debug connector's UART and leaves the console out. With no console there is no `/reboot`, so the scratch `serial.s` also takes one frame more when idle, type 0x7e with the body `RESETNOW`, and resets the board (not kept; under QEMU a wrong body is answered ERROR 2 and the right one brings READY again in 0.5 s; on the board the loader asked again 5.1 s after it). Image crc32 `a657c10f`. `tests/protocol.py --port /dev/ttyUSB0`, the board back at its loader after each:

| Rate | Checks | Result |
| --- | --- | --- |
| 115,200 | All ten | Pass. The soak: 1,000 requests in 314 s, no framing error. Bytes lost: 50 replies, 205 ERRORs, each reply whole or cancelled within 3 tokens |
| 921,600 (`llm_baud=`) | All ten | Pass. 1,000 requests in 309 s, no framing error. 112 ERRORs |
| 460,800 | ready, parity, turns, cancel, host, lost | Pass. 128 ERRORs, cancelled within 2 tokens |
| 230,400 | The same six | Pass. 151 ERRORs |

The five parity prompts match the oracle at each rate. Until today the rates above 115,200 had only carried frames to an idle image.

*The console.* The card's image (`build/rpi5/image.img` of `f259930`, crc32 `5aa71d41`) sent through the loader, each line typed when the prompt shows, `print_tokens=1`; the reference is `build/virt/image.img` under KVM at 4 cores with the same bootargs and the same lines (a scratch script, not in `tests/`). Prompt tokens, reply bytes and reply tokens of every turn are compared.

| Case | Bootargs | Lines | Turns, reply tokens |
| --- | --- | --- | --- |
| The session | `max_tokens=192` | en-concise-64, `/clear`, `/think`, think-mode-192, `/nothink`, a follow-up | 3, 386; the first two the oracle's as well; the three commands' lines seen |
| Sampling | `temp=0.7 topp=0.9 seed=7`, 40 tokens | en-concise-64 | 1, 40 |
| Sampling | `temp=1.0 topp=0.95 seed=123`, 120 tokens | A story asked for, and a follow-up | 2, 181 |
| Sampling, no seed given | `temp=0.8`, 80 tokens | The story | 1, 80 |
| `raw=1` | 64 tokens | Two lines to continue | 2, 128 |
| `single_turn=1` | 64 tokens | en-concise-64, a follow-up, the story | 3, 150 |
| `raw=1 single_turn=1` | 48 tokens | Two lines to continue | 2, 96 |

All seven the same as under KVM. For `raw=1` and `single_turn=1` that is the board against the emulator, not against the oracle: no reference of the oracle's is kept for them.

*The handler.* A scratch image, the tree's with two instructions at the head of `/help` that read 0x20_0000_0000 (crc32 `8ac7cecd`; the address of 12 Dec's scratch command). Typed at the prompt:

    trap: esr elr far 0000000096000005 0000000000601594 0000002000000000

A data abort from the same level, a translation fault at level 1; the `ldr`'s own address (the loader's shim puts the image at 0x60_0000, and the instruction is at 0x1594 in the scratch ELF); the address read. The loader asked again 21.3 s after the line was typed, by the watchdog. Under QEMU `virt` that address is mapped, so the same image prints its help there and no trap is made; the handler has no test in the suites.

*Not done with the bench left alone.* `fatal` on the board (it halts with the watchdog off, and the board would stay down until its power is cycled); the header's pins (no wires); the 24-hour soak (left out by the word above).

**The serial and emulated Cortex-A76 suites after the placement change (14 Dec 2026).** They were running through the entries above. Started on `fb140c3`; the commits since change `usb.s` and nothing else that is assembled, and no suite builds an image with it. `make test-serial` 11 ok, `make test-a76` 16 ok, `make test-qemu-a76` 15 ok, `make test-serial-a76` 11 ok; no failure in any. With `make test` (304 ok) and `make test-qemu` (20 ok) run again on the tree as it is, every suite has passed on it.

**Qwen3-1.7B with Q4_K rows, a second image (14 Dec 2026; D17).** Tim Ellis: "does this need optimising for qwen3 1.7b q4? nice if it can support this and the other optimally"; then "do as you describe, with 1.7B as a separate build target", "ensure there are multiple paths if things need to be different for q8 and q4" and "remember its a requirement to keep both quanitsations/models optimal and not reduce 0.6b".

*What is built.* `make MODEL=1.7b`, with `BOARD=`, `DISK=` and `DISPLAY=` as before, assembles the same sources with `Q4K` defined and links `engine/matmul4.s`. Every difference is chosen where it is assembled, none when the image runs: the header's check (`.asmbin` v4, its flags, all seven layer matrices Q4_K), the layers' matmul (`par_matmul4`, `matmul4_range`; the output layer and `head2.s` stay Q8_0), the blocks' sums `quant_x` writes for the rows' minimum term, one vector on every core where the Q8 rows take the calling core, 64 KiB of stack a core for 16, and the line for a wrong file. Its objects, images and references are apart (`build/*-1.7b`, `tests/expected/1.7b/`). The seven 0.6B images built after the work are byte for byte those built before it, and `make test` (304 ok) and `make test-qemu` (20 ok) pass as they did.

*The file.* Qwen/Qwen3-1.7B (28 layers, 2,048 wide, 6,144 in the feed-forward, 16 heads on 8, the 0.6B's vocabulary) through the oracle's `scripts/export_weights.py --quant q4_k --imatrix scripts/imatrix/qwen3-1.7b.npz`: 1,133,805,760 bytes, SHA-256 `0a7b480ed5d06cbdbb157b6825a875184e998a436e7a888b3a85668e96ad3cf8`. The reference's own table for this model gives a perplexity of 10.442 as floats, 10.485 as Q8_0, 10.855 as Q4_K and 14.998 as Q4_0, which is why Q4_K and not Q4_0.

*The kernel* (`engine/matmul4.s`, its header has the format and the order of every operation). The arithmetic is the oracle's exact Q4_K, to the bit; the codes are not negative, so `sdot` is exact and there is no second form for verification. One vector takes each row as it lies. A batch takes the rows a chunk at a time and opens the chunk once, on the stack: the codes a byte each, the headers as floats; every pair of vectors then runs the Q8 kernel's two-vector loop over that from the cache, and the odd vector its one-vector loop. While a chunk is used each pair asks for its share of the next, as the Q8 kernel does.

*Timed on the Pi*, one core at 2.9 GHz, `tests/kbench.s` with `MODEL=1.7b`, cycles for 128 weights. The Q8 kernel is the tree's, on its own widths.

| | One vector, cache | Batch of 32, cache | One vector, memory | Batch of 32, memory |
| --- | --- | --- | --- | --- |
| Q8, rows of 1,024 | 19.1 | 16.9 | 23.5 | 17.1 |
| Q8, rows of 3,072 | 17.8 | 17.1 | | 16.7 |
| Q4_K first form (each vector through the packed rows), rows of 2,048 | 29.4 | 24.8 | 30.3 | 25.4 |
| The same, rows of 6,144 | 29.0 | 24.5 | 30.2 | 24.8 |
| **Q4_K as committed, rows of 2,048** | 28.1 | 17.9 | 28.7 | 17.9 |
| **The same, rows of 6,144** | 27.6 | 18.4 | 29.1 | 18.3 |

Smaller batches from memory, rows of 2,048: 26.6 for two vectors, 24.2 for three, 21.8 for four, 19.5 for eight, 18.4 for sixteen; rows of 6,144, eight: 20.2. Logs: `tests/logs/2026-12-14-pi5-q4k-kb-a1-q8.log` (Q8), `-a1-q4k.log` (first form), `-a6-q4k.log` (as committed).

The steps between, each on the same bench:

1. A batch from an opened chunk of 8,192 weights: 24.8 to 18.3 from the cache, 25.4 to 18.8 from memory (`-a2-q4k.log`).
2. The next chunk asked for early, the odd vector on the opened chunk, chunks of 16,384 for 20 vectors or more: from memory 18.8 to 18.0, and 20.5 to 18.7 for rows of 6,144; 33 vectors 18.7 to 18.1 (`-a3-q4k.log`).
3. The header's sixteen numbers made floats by adding them to the bits of 1.5 x 2^23 and one `fsub`, where `scvtf` has one pipe and two cycles: one vector 29.4 to 28.2 (`-a4-q4k.log`).
4. Chunk sizes: 16,384 for every batch takes 0.2 to 0.6 off the small ones (four vectors 22.2 to 21.8; `-b1.log`), and 32,768 for 20 vectors or more takes rows of 6,144 from 18.7 to 18.3 (`-b2.log`). 32,768 or 24,576 for every batch is no better for the small ones (`-b3.log`, `-b4.log`). Kept: 16,384, and 32,768 from 20 vectors.

*Tried and left.* Opening a chunk costs about 20 cycles for 128 weights, once: 8.4 for the headers and 11 for the codes, found by leaving each out (`-x1.log`, `-x2.log`). The codes unpacked by the first pair as it uses them, stored for the rest, in place of a loop of their own: slower, 18.1 for 17.9 at 32 vectors and 27.5 for 26.7 at two (`-a5-q4k.log`).

*Verified.* The kernel and the quantiser against the oracle's vectors (255 and 300 cases; the kernel also under an emulated Cortex-A76). The engine against the oracle on the five prompts at 1, 2, 3, 4 and 8 threads, and a prompt in one batch against a token at a time. `make MODEL=1.7b test` 308 ok; `make MODEL=1.7b test-qemu` 20 ok: the image under KVM at 1, 4 and 7 cores, the console session, the six conversations, and the two errors it must report (no model; too little RAM, at 1.5 GiB where the 0.6B's check uses 1: QEMU cannot load this file into 1 GiB, and at 2 the image runs with a context of 2,048).

*Not measured: the whole model on the Pi.* No card or stick here holds the file, so there is no prompt or decode figure for it. Counted, not measured: decode is held by memory and the layers are 793 MB a token for the 0.6B's 467, so about 15 tok/s; a prompt is held by the kernel, 3.2 times the weights at 17.9 cycles for the Q8 kernel's 16.9, so about 48. To run it: `make BOARD=rpi5 MODEL=1.7b`, then `IMAGE=build/rpi5-1.7b/image.img tools/mksd.sh` with `models/qwen3-1.7b-q4_k.asmbin` as the model. `docs/CARD.md` gets its steps once they have been done on the board.

*Size.* `BOARD=virt`: 23,924 bytes for the 0.6B's 21,172. The Pi's: 27,832 (25,080); with no screen 25,984 (23,232); USB 29,656 (26,840); USB with no screen 27,808 (24,992); NVMe 29,072 (26,320). Per file where it differs: `matmul4.s` 2,668 (new), `matmul.s` 2,924 (2,872), `smp.s` 1,104 (1,084), `transformer.s` 2,296 (2,276).

**The 1.7B image on the Pi (14 Dec 2026).** Tim Ellis: "usb in computer, card out of pi, fix usb will put back in pi"; then "on", and after the stop below, "done". On the stick, by `tools/mksd.sh`: the bench's loader as `kernel_2712.img` and the 1.7B file as `model.asmbin`, each compared after a fresh mount; what it held before (the 0.6B file, the 0.6B USB image) was compared with the local copies first. No card in the board. The image is `build/rpi5-1.7b-usb/image.img`, sent through the loader. No display: the KVM pointed away from the Pi (Tim Ellis, asked on 15 Dec 2026).

prompt 53.94 tok/s, from 52.42; decode 15.17, from 7.76.
The first parity prompt (phase1-cache-64, 34 prompt tokens, 64 generated), 4 cores at 2.9 GHz; "from" is the first image that ran, before the two changes below.

*The first run stopped: `fatal: no model`.* The Pi's image loads the model into the longest free stretch of the first range of RAM, which is 1,020 MiB, and this file is 1,081: `fat_load` had no room. The 0.6B's 613 MiB fit, so it had never shown, and QEMU's `virt` gets the file from the emulator. It is also the first `fatal` on the board: its line printed, and the board then answered nothing until its power was cycled, as written (the watchdog is off there). Log `-m1-hw.log`.

*Where the file goes.* With the first two ranges to choose from it went to 1 GiB: the tokens were right, prompt 52.42 and decode 7.76, and the banner's arena was the whole of the last range, 12,288 MiB: no copies of the weights. A copy 2 GiB after a file at 1 GiB crosses from the second range into the third, and `mem_copies` makes none if any does not lie in free RAM (`-m2-hw.log`; `-m3-hw.log` is the same image again, sent when the next build had not assembled). Loaded from an even 2 GiB instead, the copies are at 4, 6 and 8 GiB, the arena 6,954 MiB: prompt 53.85, decode 14.17 (`-m4-hw.log`). In `kernel.s`, with `Q4K` on the Pi only: 20 bytes.

*Cores for a decoded token.* The same image with `threads=` 1, 2 and 3 (`-m5-t1.log` to `-t3.log`), and 4 from the run above:

| Cores | 1 | 2 | 3 | 4 |
| --- | --- | --- | --- | --- |
| Prompt, tok/s | 14.59 | 28.64 | 42.09 | 53.85 |
| Decode, tok/s | 7.71 | 14.12 | 15.23 | 14.17 |

One core is held by its arithmetic, two nearly so; three are at what memory gives (793 MB of layers a token at 15.2 is 12 GB/s; the 0.6B's one core takes 13), and a fourth lowers it. So one vector on Q4_K rows is shared among three cores at most (`ONE4` in `board.inc`, looked at in `share`, 44 bytes in `smp.s`); a prompt's batch keeps all four. With it: prompt 53.93, decode 15.18 (`-m6-hw.log`).

*Tried and left: the kernel's own prefetch for one vector.* It asks for two lines half a row's weights ahead, as the Q8 kernel does. Without it decode is 14.47 (`-m7-nopf.log`). Three lines a super-block at a fixed distance, into L1: 15.10 at 1,152 bytes, 15.17 at 2,304, 14.54 at 4,608, 11.39 at 9,216; into L2: 14.82 at 4,608, 11.00 at 16,384 (`-m8-*.log`). Nothing above the 15.18 it had; left as it was.

*All eleven checks* (`-m9-hw.log`), every token the oracle's:

| Check | Prompt, tok/s | Decode, tok/s |
| --- | --- | --- |
| phase1-cache-64 | 53.94 | 15.17 |
| en-concise-64 | 52.97 | 14.07 |
| ru-utf8-64 | 53.70 | 14.31 |
| logic-math-96 | 54.06 | 15.12 |
| think-mode-192 | 51.28 | 15.08 |
| edit, 4 turns | | 15.31 |
| email, 4 turns | | 16.51 |
| maths, 4 turns | | 13.47 |
| maths-think, 4 turns | | 11.94 |
| trip-full | | 14.09 |
| hash-full | | 14.60 |

What was counted before the run was about 48 for a prompt and about 15 for decode.

*Size.* The 1.7B images now, with the 0.6B's beside them: `BOARD=virt` 23,988 (21,172); the Pi's 27,960 (25,080); with no screen 26,048 (23,232); USB 29,720 (26,840); USB with no screen 27,872 (24,992); NVMe 29,136 (26,320). `smp.s` is 1,148 (1,084) and on the Pi `kernel.s` 20 more than the 0.6B's; where the sections are aligned makes the rest. The seven 0.6B images are still byte for byte what they were.

*Suites on this tree.* `make MODEL=1.7b test` 308 ok, `test-qemu` 20 ok, `test-serial` 11 ok; `make test` 304 ok, `make test-qemu` 20 ok. `make MODEL=1.7b test-a76` 16 ok on the commit before (`734b6a7`); the two emulated suites of the image have not run for this model.

*Not done.* The image from a card; the time from power to the prompt with this file; a display's cost; the addresses of `g_xq` and the arena for this model; any other board.

**The 1.7B image on the stick as the kernel (15 Dec 2026).** Tim Ellis: "usb in computer", then "in pi and repowered". On the stick by `tools/mksd.sh`: `build/rpi5-1.7b-usb/image.img` of `559853c` (29,720 bytes, CRC-32 `143b8c27`, the image of the eleven checks) as `kernel_2712.img` in place of the loader, beside the model; both compared after a fresh mount. No card in the board. Log: `tests/logs/2026-12-15-pi5-q4k-n1-boot.log`.

The boot loader started the image from the stick and the image read the model from it: the banner (4 cores, 2,900 MHz, 1,081 MiB of model, an arena of 6,954 MiB, as through the loader) and the prompt. `/bench` gave the reply the same sources give under KVM, letter for letter, 232 bytes; prefill 52.99 tok/s and decode 14.07 for its 25 and 46 tokens, which is the second parity prompt's 52.97 and 14.07 through the loader. The decode line still says `cores=4`: it prints the pool's size, and three of them take a token's rows.

*Not done.* The time from power to the prompt (the moment of power-on was not recorded; the prompt was there 78 s after the listener started, most of it the swap). `docs/CARD.md` has the steps as they were done here.

**The open list with Tim Ellis at the bench (15 Dec 2026).** "im here. no ssd today, we will have that tomorrow. lets work through the rest of the open list..."; "i dont have 8gb or other board yet either". Asked and answered: the KVM pointed away from the Pi for every 1.7B run, so those figures are without a display; at the bench today there is a second microSD card, and no wires for the header, no hub, no other USB drive; the default 0.6B image laid out as the one without the screen is dropped, not to be tried; the 24-hour soak waits until after the SSD.

*A restart to the prompt, the 1.7B image as the stick's kernel.* `/reboot` typed at the prompt to the next prompt: 13.35 s (the first of three; `tests/logs/2026-12-15-pi5-q4k-n2-reboot.log` has the others and, before them, a run my script gave up on though the prompt had come). The banner and the prompt arrive together: the model's 1,081 MiB are read before anything is printed.

*Power to the prompt, the 1.7B image as the stick's kernel, no card: not measured.* The console logged with the time of every burst of bytes (`tests/logs/2026-12-15-pi5-q4k-n4-power.log`; the stick in a blue socket). One stray byte, 0xFF, then the boot loader's first line 9.47 s later, then the banner and prompt together 6.80 s after that. The byte was first taken for the moment the power came back, which would make 16.27 s from power to the prompt. That does not hold: in two power cycles with the 0.6B on the stick, the power off for about 20 s each time, no such byte came at all (below), and how long the power was off in this one was not confirmed. So what is measured is the boot loader's first line to the prompt, 6.80 s, and a restart by `/reboot`, 13.35 s, of which 6.55 s are before that line. The boot loader prints nothing of its own (`BOOT_UART=0`) and the serial line carries no mark of the power.

*The stick in a black socket as the only drive* (`-n3-power.log`). The boot loader started the image from it and the image read the model: 30.72 s from the boot loader's first line to the prompt, which is the 1,081 MiB at USB 2's rate (6.80 s in a blue socket); a stray byte came 11.69 s before that line, and what it marks is not known. `/bench` afterwards gave the reply the same sources give under KVM (prefill 53.14 tok/s, decode 14.12); the board had been restarted once more between, unseen by the log, and the socket was not asked about then.

*The 1.7B from a card* (`tests/logs/2026-12-15-pi5-q4k-p1-card-hw.log`). Tim Ellis: "caRD in just overwrite this one no backup". The second card (64 GB, the MBR one; it held the loader and the 0.6B file, both the same as the local copies): the loader, the tree's `config.txt` and the 1.7B file by `tools/mksd.sh`, compared after a fresh mount. In the Pi's slot, the stick out, no display. `build/rpi5-1.7b/image.img` of `559853c` (27,960 bytes) through the loader: all eleven checks give the oracle's tokens.

prompt 53.97 tok/s, from 53.94; decode 15.18, from 15.17.
The first parity prompt (phase1-cache-64), 4 cores at 2.9 GHz, no display; "from" is the USB image with the model on the stick. Each check is done about 6 s later than from the stick: the card reads the 1,081 MiB more slowly.

*The USB image with no drive in any socket* (`tests/logs/2026-12-15-pi5-usb-nodrive.log`; the card with the loader in the slot, the stick out). `build/rpi5-usb/image.img` (the 0.6B's, 26,840 bytes) through the loader: `fatal: no model (model.asmbin on the card)` 20.1 s after the loader's ok, which is the driver's 10 s wait for a drive, twice (`fat_load` tries once more), and then the halt. As written; the line names the card in the USB image too. The board stays down until its power is cycled.

*The 0.6B image as the stick's kernel again, for the same times* (`tests/logs/2026-12-15-pi5-usb-power-06b.log`, `-06b-2.log`). Tim Ellis: "usb stick in computer too". On the stick: `build/rpi5-usb/image.img` (26,840 bytes, the bytes it had before the 1.7B work) and the 0.6B file, compared after a fresh mount; the 1.7B files it held were the local ones. No card, a blue socket, two power cycles with the power off for about 20 s. The boot loader's first line to the prompt: 4.12 s (the first of the two). No stray byte before it either time. A restart by `/reboot`: 10.65 s to the prompt (the first of three), 6.52 s of it before the boot loader's first line.

| The stick's kernel | Boot loader's first line to the prompt | `/reboot` to the prompt |
| --- | --- | --- |
| 0.6B, blue socket | 4.12 s | 10.65 s |
| 1.7B, blue socket | 6.80 s | 13.35 s |
| 1.7B, black socket | 30.72 s | |

From power to the boot loader's first line is not measured for either.

**Where `g_xq` lies for the 1.7B (15 Dec 2026).** Tim Ellis, going to sleep: "get what you can done but no releasing it and no 24 hour soak and optimise this 4 bit thing ensuring both 4 and 8 bit remain as optimal as possible". The card with the loader and the 1.7B file in the slot, no stick, no display; every image through the loader.

prompt 53.95 tok/s, from 53.97; decode 15.32, from 15.18.
The first parity prompt (phase1-cache-64), 4 cores at 2.9 GHz; "from" is the tree before, from the same card (the entry "The 1.7B from a card").

*How.* As for the 0.6B on 12 Dec: scratch builds of the card image with one address moved, one boot a figure, the first parity prompt with 128 tokens generated, decode in ms (`tests/logs/2026-12-15-pi5-q4k-place.log`). Every boot's tokens were the oracle's. The tree's own image, 19 boots among the others: 8,851.8 to 8,865.0.

| What was moved | Boots | Decode, ms |
| --- | --- | --- |
| `g_xq` within its page, 256 bytes apart (the tree's is 0x740) | 15 | 8,793.8 (0x840) to 8,894.6 (0x140) |
| `g_xq` 4 to 96 KiB on | 7 | 8,851.6 to 8,884.3 |
| `g_xsum` within its page, 256 bytes apart | 16 | 8,812.0 to 8,880.8 |
| The arena's start within its page (the tree's is 0xd00) | 15 | 8,855.1 to 8,894.3 |
| `g_xq` at 0x840, 0x040 or 0x440 with `g_xsum` at 0, 0x400 or 0x900 | 9 | 8,784.3 to 8,807.5 |
| `g_xq` at 0x840 with `g_xsum` at 0x500 and 0xc00 | 2 | 8,788.0 and 8,787.0 |

The faster places of `g_xq` are 1 KiB apart: 0x040, 0x440, 0x840 and 0xc40 gave 8,802.2, 8,806.6, 8,793.8 and 8,822.5. With `g_xq` at 0x840 the place of `g_xsum` no longer matters (five places, 8,784.3 to 8,790.0), and the arena is best where it is.

*Again, in turns.* The tree and `g_xq` at 0x840, four boots each:

| Boot | The tree: prompt, decode, ms | 0x840: prompt, decode, ms |
| --- | --- | --- |
| 1 | 630.37, 8,864.98 | 630.23, 8,796.70 |
| 2 | 630.19, 8,859.31 | 630.37, 8,791.87 |
| 3 | 630.17, 8,855.47 | 630.29, 8,788.91 |
| 4 | 630.58, 8,855.41 | 630.06, 8,790.51 |

*What is built.* `engine/matmul.s`: with `Q4K`, `g_xq` lies 0x840 after a multiple of 128 KiB; without, 0x740 as before. It is BSS: the image is the same 27,960 bytes. The six 0.6B images are byte for byte what they were.

*All eleven checks* (`tests/logs/2026-12-15-pi5-q4k-q1-hw.log`), every token the oracle's:

| Check | Prompt, tok/s | Decode, tok/s |
| --- | --- | --- |
| phase1-cache-64 | 53.95 | 15.32 |
| en-concise-64 | 53.02 | 14.18 |
| ru-utf8-64 | 53.67 | 14.43 |
| logic-math-96 | 54.07 | 15.19 |
| think-mode-192 | 51.19 | 15.19 |
| edit, 4 turns | | 15.36 |
| email, 4 turns | | 16.61 |
| maths, 4 turns | | 13.53 |
| maths-think, 4 turns | | 11.97 |
| trip-full | | 14.23 |
| hash-full | | 14.75 |

*Suites.* `make MODEL=1.7b test` 308 ok, `test-qemu` 20 ok, `test-serial` 11 ok, run on a copy of the tree with the change, because the emulated suite of the commit before was still using the tree's build directory.

**The 1.7B's batch loops, its small batches and its output layer's first pass (15 Dec 2026).** The same night and word as the entry above; the card holds the loader and the 1.7B, no display, and no 0.6B image was sent.

prompt 54.58 tok/s, from 53.95; decode 15.66, from 15.32.
The first parity prompt (phase1-cache-64), 4 cores at 2.9 GHz, the card, through the loader, no display; "from" is the tree before (the entry above).

*How.* Two tools, both scratch. The kernel bench (`tests/kbench.s`) with one file of `engine/matmul4.s` after another, one core, cycles per 128 weights (`tests/logs/2026-12-15-pi5-q4k-kb-*.log`; `-kb-ops.log` is single instructions in a loop). And whole card images with one change each, first run under KVM and sent only if their tokens were the tree's: the first parity prompt with 128 tokens generated, prefill and decode in ms (`tests/logs/2026-12-15-pi5-q4k-var.log`, `-var2.log`). To time a pass of n vectors the image was given guesses of token 0 at every token, which are always wrong: 128 passes of n vectors.

*What the bench showed about the core.*

| What | Figure |
| --- | --- |
| `ldr` of one vector register, 16 in a loop | 8.6 cycles: 1.9 registers a cycle |
| `ldp` of two | 22.4 cycles for 32 registers: 1.4 a cycle |
| `ld1` of two or of four | 2.0 a cycle; in the batch loops no faster than `ldr` (`-kb-l1.log` to `-l3.log`: 18.03 to 18.10 against 17.70) |
| `movi` of zero | No vector pipe: 16 in 5.0 cycles |
| `movi` of another value, `mov` of a register | A vector pipe each, as `sdot`, `fsub` and `fmla`: 2 a cycle. So 1.5 x 2^23 stays a load |
| `scvtf` | One every two cycles |
| The pair loop with one thing left out (wrong results; `-kb-ka.log` to `-kg.log`, `-m1.log` to `-m6.log`), from 17.70 | No `fsub` 15.09, no `fmla` 14.92, no `sdot` 14.84; no loads of the vectors' values 17.38, of the weights 17.69, of 1.5 x 2^23 17.23; loads alone 14.72; arithmetic alone 16.24 |
| The same loop at other row lengths (`-kbk-c1t.log`), 256 to 4,096 wide | 22.7, 19.8, 18.2, 17.8, 18.0: 11.6 cycles a row and vector beside 16.9 per 128 weights |

So the loop is not held by its loads or by its number of instructions; each kind of arithmetic costs about the same, and the two pipes give 1.7 operations a cycle on this chain where single instructions get 2. A vector's 128 weights are 24 such operations whatever the order.

*What is built*, each timed alone and then together (ms, the tree 630.2 and 8,791):

| Change | Prefill | Decode | Bytes |
| --- | --- | --- | --- |
| The batch loops: single `ldr` for the minimum terms where `ldp` was, and a pair's two sub-blocks summed before either's `fsub`, the second's `fmla` first (the commit before this one) | 624.0 | 8,788 | 40 |
| A batch of six vectors or fewer opens one row at a time (`SMALL4`), where it opened 16,384 weights: a decoded token and its two guesses | 630.2 | 8,679 | 8 |
| The output layer's first pass, and so the making of its coarse copy, on three cores (`ONE4`), as a decoded token's rows already are | 629.0 | 8,679 | 12 |
| All three | 623.1 | 8,554 | 60 |

A pass by its vectors, before and with a row at a time (ms a pass): two 94.2 and 82.7, three 108.1 and 96.5, four 115.2 and 109.9, six 146.2 and 144.2, eight 180.0 and 183.8, sixteen 321.1 and worse at every smaller chunk tried. Six is where it stops paying. The image is 27,960 bytes as before: `engine/matmul4.s` 2,716 from 2,668, `smp.s` 1,160 from 1,148, and where the sections are aligned takes the 60 back. The six 0.6B images are byte for byte what they were.

*All eleven checks* (`tests/logs/2026-12-15-pi5-q4k-b1-hw.log`), every token the oracle's:

| Check | Prompt, tok/s | Decode, tok/s |
| --- | --- | --- |
| phase1-cache-64 | 54.58 | 15.66 |
| en-concise-64 | 53.62 | 14.46 |
| ru-utf8-64 | 54.32 | 14.90 |
| logic-math-96 | 54.63 | 16.04 |
| think-mode-192 | 51.71 | 15.87 |
| edit, 4 turns | | 16.41 |
| email, 4 turns | | 17.72 |
| maths, 4 turns | | 14.50 |
| maths-think, 4 turns | | 12.83 |
| trip-full | | 14.48 |
| hash-full | | 15.02 |

*Suites.* `make MODEL=1.7b test` 308 ok, `test-qemu` 20 ok, `test-serial` 11 ok; `make test` 304 ok. A prompt whose last batch is two to seven tokens, through `tests/run.s` at one and four threads: the same logits and cache as a token at a time, all six.

*Looked at and left.*

- A kernel of its own for two vectors on the rows as they lie (a token and one guess; each group of codes split once for both), with one guess in place of two. Written as a scratch, right to the bit on both vectors against the oracle's 255 cases and through the three suites. One core: 46.9 cycles per 128 weights for the pair, where one vector is 28.1 and the opened pair 52.6 (`-kb-p1.log`). A pass of two: 79.8 ms on three cores, 78.6 on four, 79.3 with the fourth given a small share, with the first pass on three cores; through the opened path it is 82.7 without that, which is worth about 1 ms. One vector is 66.2. It would have to be 72 to pay: counted over all the recorded replies at 79.8, one guess is 208,955 ms where two guesses are 207,521. On this prompt it measured 8,469 against 8,554. Not built: 1,296 bytes for nothing overall.
- The number of guesses following how the last ones did (two, then more after a pass whose guesses were all right; one, then more), counted over the recorded replies with the pass costs above: none under the two the tree always takes.
- No guesses at all: 8,478 on this prompt with the first pass on three cores, under the tree's 8,554, but 15% more over the recorded replies.
- A pair or three vectors kept to three cores: slower (11,665 for 10,580; 14,819 for 12,355).
- The next row asked for through the row and not in a burst, into L1, two rows on, or not at all: the same or slower.
- A batch's vectors quantised by one job: nothing (629.5 for 630.2).
- The minimum terms summed inside the main loop, in half-length chains, with loads by a register offset, or the opening loop a super-block at a time: the same or slower (`-kb-k1.log` to `-k11.log`).

*Not tried on the 0.6B.* Its card was not in the Pi. Its kernel has no `ldp` of vector registers in a hot loop. Its output layer's first pass on three cores is the one thing here that could be timed on it.

**The order of the 1.7B's pair loop (15 Dec 2026).** The same night and word; the card holds the loader and the 1.7B, no display, and no 0.6B image was sent.

prompt 55.22 tok/s, from 54.58; decode 15.65, from 15.66.
The first parity prompt (phase1-cache-64), 4 cores at 2.9 GHz, the card, through the loader, no display; "from" is the tree before (the entry above).

Decode is the same: with 128 tokens generated, the tree before and this one in turn in one session, 8,560.8 and 8,556.6 ms, then 8,556.5 and 8,556.8. Prefill there is 623.0 and 615.8, twice (`tests/logs/2026-12-15-pi5-q4k-var3.log`).

*What changed.* Only the order of the instructions in `rows4x2`'s loop over four sub-blocks (`engine/matmul4.s`); the same instructions, every sum as before; the second sub-block's weights have two registers of their own (v5, v25), since both sub-blocks' are now held at once. Two sub-blocks at a time: both sub-blocks' weights, the first vector's 1.5 x 2^23 and its four `sdot`, the second's, every `fsub`, every `fmla`. Before, the first sub-block's `sdot` for both vectors came before the second's weights were loaded. `matmul4.o` is 2,716 bytes and the image 27,960, as before.

*How it was found.* A scratch generator wrote the loop in a given order and the kernel bench timed each (`tests/logs/2026-12-15-pi5-q4k-order.log`): one core, 32 vectors, cycles per 128 weights and vector. W is a sub-block's two loads of weights, M a vector's load of the four 1.5 x 2^23, D its four `sdot` with their loads of values, F its `fsub`, A its `fmla`; 1 and 2 are the vectors, a and b the sub-blocks.

| Order | K 2,048, 7 rows | K 2,048, a chunk | K 6,144, a chunk | Memory, K 2,048 | Memory, K 6,144 |
| --- | --- | --- | --- | --- | --- |
| The tree before: M1 M2 Wa D1a D2a Wb D1b D2b F1a F2a F1b F2b A1b A2b A1a A2a | 17.81 | 17.69 | 17.93 | 17.78 | 18.00 |
| By stage: M1 M2 Wa Wb D1a D1b D2a D2b F1a F1b F2a F2b A1a A1b A2a A2b | 17.87 | 17.70 | 17.87 | 17.79 | 17.94 |
| Weights first: Wa Wb M1 M2 D1a D2a D1b D2b F1a F2a F1b F2b A1a A2a A1b A2b | 17.81 | 17.62 | 17.77 | 17.71 | 17.85 |
| Weights first, M with its vector's `sdot`: Wa Wb M1 D1a D1b M2 D2a D2b F1a F1b F2a F2b A1a A1b A2a A2b | 17.68 | 17.48 | 17.61 | 17.56 | 17.68 |
| **Built**: Wa Wb M1 D1a D1b M2 D2a D2b F1a F2a F1b F2b A1a A2a A1b A2b | 17.70 | 17.49 | 17.62 | 17.58 | 17.70 |
| The second vector first: Wa Wb M2 D2a D2b M1 D1a D1b F2a F2b F1a F1b A2a A2b A1a A1b | 17.65 | 17.46 | 17.59 | 17.54 | 17.67 |
| A vector at a time: M1 Wa Wb D1a D1b F1a F1b A1a A1b M2 D2a D2b F2a F2b A2a A2b | 18.95 | 18.80 | 18.77 | 18.90 | 18.84 |
| A sub-block at a time: M1 M2 Wa D1a D2a F1a F2a A1a A2a Wb D1b D2b F1b F2b A1b A2b | 19.18 | 19.06 | 19.01 | 19.16 | 19.08 |
| One stage behind: M1 M2 Wa D1a D2a Wb F1a F2a D1b D2b A1a A2a F1b F2b A1b A2b | 19.00 | 18.90 | 18.88 | 19.00 | 18.95 |
| Seven orders drawn at random, the best and the worst | 17.96, 18.71 | 17.76, 18.56 | 17.81, 18.61 | 17.85, 18.66 | 17.87, 18.68 |

What it is made of: both sub-blocks' weights before anything else (up to 0.1 under by stage), and each vector's M straight before its four `sdot` (about 0.15 more). With those, the order inside `fsub` and inside `fmla` changes nothing (three more orders, all within 0.01). The built one is the row that the file's macros write as they stand. In whole images it and the row above it measured the same prefill (615.8 and 615.4, then 615.8 and 615.6).

*All eleven checks* (`tests/logs/2026-12-15-pi5-q4k-b2-hw.log`), every token the oracle's:

| Check | Prompt, tok/s | Decode, tok/s |
| --- | --- | --- |
| phase1-cache-64 | 55.22 | 15.65 |
| en-concise-64 | 54.23 | 14.46 |
| ru-utf8-64 | 54.95 | 14.91 |
| logic-math-96 | 55.28 | 16.05 |
| think-mode-192 | 52.09 | 15.88 |
| edit, 4 turns | | 16.42 |
| email, 4 turns | | 17.74 |
| maths, 4 turns | | 14.53 |
| maths-think, 4 turns | | 12.84 |
| trip-full | | 14.46 |
| hash-full | | 15.03 |

*Suites.* `make MODEL=1.7b test` 308 ok, `test-qemu` 20 ok, `test-serial` 11 ok; `make test` 304 ok. The six 0.6B images are byte for byte what they were.

*The 0.6B's kernel in the same orders* (`tests/logs/2026-12-15-pi5-q8-order.log`; the bench only, its card was not in the Pi; `rows2`, 32 vectors, cycles per 128 weights and vector):

| Order | K 1,024, cache | K 2,048, cache | K 3,072, cache | Memory, K 1,024 | Memory, K 3,072 |
| --- | --- | --- | --- | --- | --- |
| The tree's | 16.90 | 16.88 | 17.14 | 17.08 | 16.75 |
| Weights first, M with its vector's `sdot` | 16.88 | 16.85 | 17.19 | 17.02 | 16.69 |
| The 1.7B's before this entry | 17.00 | 16.93 | 17.17 | 17.16 | 16.82 |
| By stage | 16.96 | 16.93 | 17.20 | 17.14 | 16.79 |
| The second vector first | 16.89 | 16.84 | 17.10 | 17.02 | 16.65 |

The 0.6B's loop is already where the 1.7B's has now come to; nothing is changed in it. The last row is 0.1 to 0.6% under the tree's on the bench: to be timed in a whole 0.6B image, with the output layer's first pass on three cores, when its card is in the Pi.

*Looked at and left.* The kernel for two vectors on the rows as they lie (the entry above), written again in this order: 46.8 cycles per 128 weights for the pair, where it was 46.9 (`-kb-p2.log`). Counted over the recorded replies, one guess would need a pass of two at about 76 ms to pass the tree's two guesses, and it is 79.8. Not built.

**A hang in a reply at 2.9 GHz, and the pair loop's second vector first: timed, not built (15 Dec 2026).** The same night and word; the card holds the loader and the 1.7B, no display. Logs: `tests/logs/2026-12-15-pi5-q4k-var4.log`, `-order.log` (its last twelve runs), `-b3-hw.log`, `-b3-after.log`.

*The hang.* In the sixth of the eleven checks (`edit`, its first turn) the board stopped about 25 tokens into a reply of 88: the last bytes are `**"I and my`, every token to there the oracle's. Nothing more came; 30 s of listening, a return and `/reboot` were not answered (`-b3-after.log`), and the watchdog, which the image feeds once a second and which resets at sixteen, did not reset it. The board is down until its power is cycled; no board work was done after it. The image was the tree's with the order below, sent through the loader at the card's 2,900 MHz. Before it that image had run seven boots that night (two of 128 tokens, five checks), all right; the day's logs have 328 boots, 274 replies and 102 runs of the kernel bench, and this is its one hang. The two of 14 Dec were in a prompt's prefill; this is in a reply, and the first of the 1.7B image. The cause is not known, as for the two of 14 Dec; whether the order has a part in it cannot be said from one hang, and nothing in it suggests so: the same instructions and registers, and the tokens to there were right. It is in "Not verified", and hangs are back on the list of what is left.

*The order.* The entry above left one row of its table 0.02 to 0.03 under the built one on the bench: the second vector's M and `sdot` before the first's, and so its `fsub` and `fmla`. In whole images, in turn in one session, prefill of the first parity prompt with 128 tokens generated: built 616.8 and 615.8 ms, this 614.9 and 615.0, the row between them 615.4 and 615.4; decode the same in all (8,554 to 8,558; one of 8,539). Twelve more runs of the bench around it (the names q1 to q12 in `-order.log`): the same order again 17.61 17.45 17.62 17.54 17.69; the first vector's `fmla` first, the second sub-block first throughout, and `fmla` by sub-block all within 0.01 of it; every other one worse, and the second vector's `fmla` before the first's `fsub` much worse (18.87 18.70 18.58 18.80 18.65). So it is where this search ends.

Not built. On the standard test it measured prompt 55.29 tok/s, from 55.22; decode 15.66, from 15.65 (phase1-cache-64, the card, through the loader, no display). With it in the tree: `make MODEL=1.7b test` 308 ok, `test-qemu` 20 ok, `test-serial` 11 ok, `matmul4.o` 2,716 bytes and the image 27,960 as before; the first five checks ok (55.29 15.66, 54.30 14.47, 55.03 14.92, 55.39 16.05, 52.17 15.87), then the hang. The other six have not run, so it is not in: the tree's `engine/matmul4.s` is the entry above's, and its image the one all eleven passed (crc32 `31723840`). To build it, `acc4` becomes the second vector's half (`acc2 n, c, d, lo, hi`: the two `fmla` by v31), and each half of the loop reads, here for sub-blocks 0 and 1:

```
        wts4    0, 6, 7
        wts4    1, 5, 25
        ld1     {v27.16b, v28.16b, v29.16b, v30.16b}, [x3]
        dot4    x9, 0, 6, 7, 27, 28
        dot4    x9, 1, 5, 25, 29, 30
        ld1     {v16.16b, v17.16b, v18.16b, v19.16b}, [x3]
        dot4    x13, 0, 6, 7, 16, 17
        dot4    x13, 1, 5, 25, 18, 19
        sub4    27, 28, 29, 30
        sub4    16, 17, 18, 19
        acc2    0, 27, 28, 8, 12
        acc2    1, 29, 30, 9, 13
        acc1    0, 16, 17
        acc1    1, 18, 19
```

What it waits for: the board's power cycled, and all eleven checks. (Run on the same day: it stopped the board again and is dropped, the entry after the next.)

**The 1.7B's suites under an emulated Cortex-A76 (15 Dec 2026).** Host only. `make MODEL=1.7b test-a76` 16 ok, on the tree as it is and on the tree two commits before (`bb79d71`); `test-qemu-a76` 15 ok and `test-serial-a76` 11 ok on `bb79d71`, whose kernel has the same instructions as today's in another order. The serial suite needed one change to pass: under emulation the 1.7B's largest request is silent for longer than the 600 s `tests/protocol.py` waited (its `errors` check took 2,220 s in all), so for a model over 1 GiB the wait is four times that. The 0.6B's wait is as it was.

**The second vector first stops the board a second time: dropped (15 Dec 2026).** Tim Ellis, the board's power cycled: "power cycled, its on", "leave it at 2.9"; then "are they? it looks like its hung", "i think you made a bug", "light is red", and after a second power cycle "done". Logs: `tests/logs/2026-12-15-pi5-q4k-b4-up.log`, `-b4-hw.log`, `-b4-after.log`, `-b5-up.log`, `-b5-hw.log`.

*What happened.* The order of two entries above was put back in the tree (the image the same bytes as before, crc32 `75f49498`) and the eleven checks run. Nine were ok. In the tenth (`trip-full`, `ctx=140`) the board stopped after the prompt's tokens were printed and before any reply; the last byte came at 11:55:28 and nothing in the ten minutes after. The board's light was red, which is how it shows when it is powered down, not when a core spins; that agrees with a dead console and a watchdog that never resets. The light was not looked at for the hang of the night or the earlier ones.

*Counted.* This image: 18 boots, two stopped (one in a reply, one before a reply). The committed order's (crc32 `31723840`): 26 boots, none, of which eleven after this, on the board ten minutes from its power cycle, all ok (`-b5-hw.log`: 55.30 and 15.82 on the first prompt; the candidate's nine an hour before gave 55.39 and 15.84 there, a board just powered on being the faster of its two speeds). The day's other 1.7B images: about 300 boots, none. So the entry before last was wrong to say nothing pointed at the order: both stops are its.

*Not known.* How. The two images are the same size, every routine at the same address, and differ only in the order of the pair loop's instructions; the dependences between them are kept, and the tokens were the oracle's to the byte where each run stopped, as in 308 host cases. No trap was printed. The image's own ways to power the board down are `/shutdown` (PSCI SYSTEM_OFF) and nothing else; a worker leaves through PSCI CPU_OFF only when told to stop. Nothing here says whether the board was powered down by a call or by its supply's protection at 2,900 MHz. The two scratch images that hung on 14 Dec were also the tree's work in another arrangement.

*So.* The order is dropped and not to be sent again; `engine/matmul4.s` is the committed one, and the figures stay prompt 55.22 tok/s, decode 15.65 (`-b2-hw.log`). What it would have given was 0.13% of a prompt. The clock stays at 2,900 MHz, by the word above. Hangs stay on the list of what is left, now with this to go on: an image that stops the board about one boot in nine, and one beside it that does not.

**The 0.6B's output layer's first pass on three cores (15 Dec 2026).** Tim Ellis: "stick is in for the 0.6b ideas". The card with the loader in the slot, the stick with the 0.6B's file in a blue socket, no display, 2,900 MHz. Logs: `tests/logs/2026-12-15-pi5-q8-c0-up.log`, `-q8-h3.log`, `-q8-n7.log`, `-q8-h3-before-hw.log`, `-q8-h3-after-hw.log`, `-q8-h3-think.log`.

prompt 164.69 tok/s, from 164.20; decode 28.17, from 28.08.
The first parity prompt (phase1-cache-64), 4 cores at 2.9 GHz, the USB image through the loader, the model read from the stick, no display; "from" is the tree before, in the same hour.

*How.* Whole USB images with one change each (scratch), each first run under KVM and sent only if its tokens were the tree's: the first parity prompt with 128 tokens generated, three rounds turn about, prefill and decode in ms.

| Image | Prefill | Decode |
| --- | --- | --- |
| The tree before | 206.93, 206.73, 206.82 | 4,667.54, 4,670.34, 4,668.63 |
| The first pass and the making of the coarse copy on three cores | 206.41, 206.50, 206.71 | 4,651.92, 4,653.02, 4,651.69 |
| On two | 206.54, 206.75, 207.00 | 4,672.95, 4,676.88, 4,677.60 |
| On one | 208.26, 208.21, 208.18 | 4,855.46, 4,859.72, 4,858.81 |

And a second three rounds, with the same instructions and a limit of four, which limits nothing, to see what the 64 bytes do by lying there:

| Image | Prefill | Decode |
| --- | --- | --- |
| The tree before | 206.59, 206.97, 206.77 | 4,667.73, 4,668.37, 4,670.32 |
| A limit of four | 206.81, 206.87, 206.88 | 4,670.03, 4,671.41, 4,669.86 |
| On three | 206.58, 206.67, 206.90 | 4,650.17, 4,651.12, 4,651.87 |
| The pair loop's second vector first | 206.21, 206.02, 205.92 | 4,668.03, 4,667.69, 4,669.09 |
| Both | 206.30, 206.10, 206.21 | 4,654.74, 4,652.69, 4,652.51 |

Three cores take 17 ms off 128 tokens, 0.36% of decode, every round; the bytes alone give nothing. It is part of what was seen on 10 Dec and not found ("the fourth core costs about 2% somewhere"). A prompt is within what the rounds vary by.

*What is built.* In `share` (`smp.s`) the limit the 1.7B image has had since `bb79d71`, `ONE4` cores for the output layer's first pass and for the making of its coarse copy, is assembled into every image; the 1.7B's own part of it, one vector on Q4_K rows, stays under `Q4K`. 36 bytes of `smp.s` (1,120 from 1,084), for 0.36% of decode. The 1.7B images are byte for byte what they were (the Pi's crc32 `31723840`).

| Image | Bytes | Before |
| --- | --- | --- |
| `build/virt` | 21,172 | 21,172 |
| `build/rpi5` | 25,144 | 25,080 |
| `build/rpi5-noscreen` | 23,296 | 23,232 |
| `build/rpi5-usb` | 26,904 | 26,840 |
| `build/rpi5-usb-noscreen` | 25,056 | 24,992 |
| `build/rpi5-nvme` | 26,320 | 26,320 |

By file, `build/rpi5`: `boot.o` 900, `fdt.o` 1,053, `drivers.o` 992, `runtime.o` 1,112, `smp.o` 1,120, `kernel.o` 3,613, `serial.o` 876, `sd.o` 840, `fat.o` 492, `fbcon.o` 1,716, `fan.o` 312, `math.o` 3,300, `matmul.o` 2,872, `head2.o` 2,952, `tokenizer.o` 608, `transformer.o` 2,276.

*All eleven checks,* the tree before and the image as built (crc32 `6b4bbe61`, the bytes of the scratch image timed above), every token the oracle's:

| Check | Prompt before, tok/s | Built | Decode before, tok/s | Built |
| --- | --- | --- | --- | --- |
| phase1-cache-64 | 164.20 | 164.69 | 28.08 | 28.17 |
| en-concise-64 | 161.38 | 161.53 | 25.70 | 25.80 |
| ru-utf8-64 | 163.63 | 163.76 | 26.60 | 26.70 |
| logic-math-96 | 164.02 | 164.15 | 26.61 | 26.72 |
| think-mode-192 | 156.69 | 156.85 | 26.32 | 26.38 |
| edit, 4 turns | | | 32.39 | 32.54 |
| email, 4 turns | | | 34.76 | 34.93 |
| maths, 4 turns | | | 27.07 | 27.17 |
| maths-think, 4 turns | | | 20.49 | 20.44 |
| trip-full | | | 26.18 | 26.28 |
| hash-full | | | 26.36 | 26.45 |

`maths-think` read low in that run, as it has on other days (20.36, 20.35). Twice more, the two images turn about (`-q8-h3-think.log`): 20.49 and 20.49 before, 20.55 and 20.55 built; `email` 34.90 and 34.89 before, 34.95 and 35.06 built. The prompt's 0.1 to 0.3% in the table is not the change's: the rounds above have prefill level.

*Suites.* `make test` 304 ok, `test-qemu` 20 ok, `test-serial` 11 ok.

*The pair loop's second vector first: timed, not built.* The order of the 1.7B's entries above, in `rows2`: 0.35% of a prompt in the rounds above, nothing on decode, the tree's tokens under KVM, and none of its six boots stopped. It is the order whose image stopped the board twice in 18 boots in the 1.7B's loop, by a way that is not known, and six boots say little about one in nine. It would also leave the verification kernel on the present order: `EXACT`'s form of the loop uses v5 and v25, which this order needs for the second sub-block's weights. Waits for Tim Ellis's word.

*Not done.* The stick and the cards hold the images of before this entry. The card's image (`build/rpi5`) is not timed by itself: it is the USB image without the drive's driver, and the two timed alike when the USB image was made.

**The 0.6B's pair loop, the second vector first (15 Dec 2026).** Asked whether to build it, Tim Ellis: "try it on the 0.6b". The card with the loader in the slot, the stick with the 0.6B's file in a blue socket, no display, 2,900 MHz. Logs: `tests/logs/2026-12-15-pi5-q8-t7-hw.log`, `-q4k-c1-hw.log`; the rounds that timed it are the entry above's (`-q8-n7.log`).

prompt 164.89 tok/s, from 164.69; decode 28.18, from 28.17.
The first parity prompt (phase1-cache-64), 4 cores at 2.9 GHz, the USB image through the loader, the model read from the stick, no display; "from" is the tree before (the entry above), two hours earlier.

*The trial.* The tree with the order as a scratch image (crc32 `10263f72`), its tokens under KVM the tree's: four rounds of the eleven checks, 44 boots, every token the oracle's and none stopped. With the six boots of the entry above that is 50. The same order in the 1.7B's loop stopped the board twice in 18; at that rate 50 boots without one would be a chance of about 1 in 360. So what stopped the board is not this order wherever it stands. The first prompt in the four rounds: 164.89, 165.06, 165.00, 165.01 and 28.18, 28.20, 28.17, 28.21; `maths-think` 20.45, 20.57, 20.46, 20.46.

*Was it memory that ran out in the 1.7B?* Tim Ellis: "is there a chance this was a memory allocation failure on the 1.7b q4?" Not by what the logs hold. Nothing asks the arena for memory after `model_init` (three calls, all at start), and both stops came after the banner, one in a reply and one after the prompt's tokens. An arena that is short prints `fatal: not enough RAM` and waits with the power on; neither log has the line, and the light was red. The stopped image and the committed one are the same size and ask for the same memory: every boot of both reports an arena of 6,954 MiB.

*What is built.* `rows2` in `engine/matmul.s` takes a group's blocks two at a time: both blocks' weights, the second vector's 1.5 x 2^23 and its eight `sdot`, the first's, every `fsub`, then every `fmla`, the second vector's first (macros `wts2`, `sums2`, `sub2`, `acc2`, `two2`). Each lane's operations and their order are as they were. The second block's weights are held in v5 and v25, which the verification kernel (`EXACT`) used for the signs; its `half` now negates the weights where they lie and puts them back, with v4 alone, so there is one order of the loop in the source. No byte more: `matmul.o` 2,872, and every image the size it was (the table of the entry above). The image that was on trial is the tree's (`build/rpi5-usb`, crc32 `10263f72`).

*The 1.7B image* holds `rows2` and so has other bytes (27,960 as before, crc32 `fde3ece8` for `31723840`), but nothing in it calls `rows2`: its layers go through `engine/matmul4.s` and its output layer is one vector. Its eleven checks on the board (`-q4k-c1-hw.log`), all ok: 55.20 and 15.65 on the first prompt, 54.22 14.47, 54.95 14.91, 55.31 16.04, 52.11 15.87, and decode 16.44, 17.73, 14.51, 12.84, 14.48, 15.02. Its figures stay 55.22 and 15.65.

*Suites.* `make test` 304 ok, `test-qemu` 20 ok, `test-serial` 11 ok; `make MODEL=1.7b test` 308 ok, `test-qemu` 20 ok, `test-serial` 11 ok.

*Seen on the way, not done.* The 1.7B image carries `rows2` and the batch loop of `matmul_range` without a caller. Leaving them out would make it smaller and move what follows them, so it would need timing.

**NVMe: the driver's first drive, and the bench's SSD erased and written from the Pi (15 Dec 2026; D18).** Tim Ellis: "everything is in now including nvme. not powered on. you will need to partition and fix the nvme disk somehow from the pi." The adapter is a Pimoroni NVMe Base Duo, two sockets behind an ASMedia ASM1182e switch ("this has two SSD ports in it. in this case it has one SSD connected - out of an old HP laptop"); the drive an SK hynix of 512 GB, NVMe 1.3, 1,000,215,216 blocks of 512 bytes, 256 KiB a command. The card with the loader in the slot, the stick in a blue socket, no display, 2,900 MHz. Logs: `tests/logs/2026-12-15-pi5-nvme-a0-up.log` to `-a7-path.log` (the driver), `-b1-dry.log`, `-b2-write.log` and `-c3-end.log` (the tool), `-b3-probe.log`, `-c1-hw.log`, `-c2-stop.log`.

prompt 164.98 tok/s, from 164.89; decode 28.21, from 28.18.
The first parity prompt (phase1-cache-64), 4 cores at 2.9 GHz, the NVMe image through the loader, the model read from the SSD, no display; "from" is the USB image with the model from the stick (the entry above). The engine is the same in both; the model is in RAM 1.7 s sooner.

*What `nvme.s` had wrong,* written on 14 Dec with no drive here. Three things, each found with the probe's `m` and `w`:

| Seen | Cause | Now |
| --- | --- | --- |
| The link never came up (`-a1-probe.log`); the PLL's registers read back as they were at reset | Every packet to the PHY carried bit 21. That field is the port's number above 16, and the port is 0: my note of Linux's `brcm_pcie_mdio_form_pkt` had it as a constant. The eight values for 54 MHz went nowhere | The bit is gone. The link trains at once, 5 GT/s, one lane (`-a3-port0.log`). The shared calibration was tried by hand on the way and is not needed (`-a2-rescal.log`) |
| The device on bus 1 is not a drive (`-a3-port0.log`): class 0604, `1b21:1182` | The adapter has a switch. Its upward port is on bus 1, two ports downward as devices 3 and 7 of the bus behind it, the drive behind one of those (`-a4-walk.log`) | `disk_init` walks: each device is asked its class, a bridge is given the next bus number and looked behind, up to four deep, until an NVMe class is found. A bus that is a link holds one device, which answers at every device number, so only device 0 is asked there; a switch's own bus is asked all 32 |
| With the drive found, the first write to its registers was never answered and every read behind the root port then came back all ones, 50 ms each (`-a5-stop.log`, `-a6-writes.log`); the root port's error register said completion timeout | The walk had given every bridge the window. The switch sends a memory write to any port that holds the window, also a port with nothing behind it and its memory decode off, and waits there | Only the bridges on the way to the drive that was found get the window and their command bits (`-a7-path.log`) |

Also gone: the root port's "show me a device that is not ready" bit, since the walk reads the class, which is all ones until a device answers. The slot's 3.3 V was found on, as the header says the boot loader leaves it (GPIO 28 an output, high).

*The drive's stop* (`disk_stop`, 14 Dec 2026, never run with a drive): after the probe's load the drive's control register reads `0x464001`, shutdown asked for, and its status 9: ready, shutdown complete (`-c2-stop.log`).

*The SSD.* It held the laptop's Windows. Tim Ellis: "delete windows from it", "and everything", "do it"; nothing was copied off it first. The tool (D18) is not in the tree and nothing in the build makes it: the probe with a copy of `nvme.s` to which a write command and a deallocate were added, and a list of what to write, made on the development machine: a 4 GiB volume in a file (`sfdisk`: an MBR with one FAT32 partition from sector 2,048; `mkfs.vfat` with 32 KiB clusters, so the table `fat.s` reads whole is 512 KiB), the files put in with `tests/fat.py`. On the Pi the tool read the model from the stick, checked its size and CRC against the list, checked the drive's block count, told the drive to give up every block (deallocate, all 1,000,215,216), wrote 1,263,433 blocks, the model's from RAM, read every one of them back and compared: 0 words differ (`-b2-write.log`). A run before it with the two writing calls not assembled read the same places and found 80,410,863 words that differed, which was Windows (`-b1-dry.log`).

The volume holds `kernel_2712.img` (the 0.6B NVMe image, 26,512 bytes), `config.txt`, `cmdline.txt`, `bcm2712-rpi-5-b.dtb` and `model.asmbin` (the 0.6B, crc32 `2e1495b4`). On the development machine the file it was written from passes `fsck.vfat`, and the host test of `fat.s` finds the model in it.

That the rest of the drive is empty rests on the drive having taken the deallocate without an error. The tool's own check, a megabyte at block 500,000,000 reading zero, shows nothing: it read zero in the run before the erase too. The drive's last megabyte reads zero (`-c3-end.log`, the tool with no writing call in it, which also compared the volume's blocks again: 0 differ), and that shows nothing either: the tool writes zeros there itself. (Corrected 16 Dec 2026; this said the megabyte spoke for the erase. The second write's entry has a check that does.)

*The model from the SSD.* The tree's probe (`make BOARD=rpi5 DISK=nvme probe`): 643,469,504 bytes in 1,732 ms, 354 MiB/s, crc32 `2e1495b4` (`-b3-probe.log`). The stick takes 3,357 ms and the card 6.7 s.

*All eleven checks,* the NVMe image (crc32 `888901b7`) through the loader, every token the oracle's (`-c1-hw.log`): 164.98 and 28.21 on the first prompt, 161.81 25.83, 164.07 26.73, 164.48 26.73, 157.56 26.45, and decode 32.54, 35.07, 27.17, 20.41, 26.29, 26.48. Each check is over about 1.8 s sooner than with the stick: the first in 7.5 s, for 9.3.

*Size.* `nvme.o` 2,220 bytes from 2,060: the walk and the way back, less the two things taken out. The image is 192 more, where the sections are aligned adding 32. They buy a drive behind a switch, which the bench's is. The images with another driver are byte for byte what they were.

| Image | Bytes | Before |
| --- | --- | --- |
| `build/virt` | 21,172 | 21,172 |
| `build/rpi5` | 25,144 | 25,144 |
| `build/rpi5-noscreen` | 23,296 | 23,296 |
| `build/rpi5-usb` | 26,904 | 26,904 |
| `build/rpi5-usb-noscreen` | 25,056 | 25,056 |
| `build/rpi5-nvme` | 26,512 | 26,320 |
| `build/rpi5-nvme-noscreen` | 24,664 | 24,472 |
| `build/rpi5-1.7b` | 27,960 | 27,960 |
| `build/rpi5-1.7b-nvme` | 29,392 | 29,200 |

By file, `build/rpi5-nvme`: `boot.o` 900, `fdt.o` 1,053, `drivers.o` 992, `runtime.o` 1,112, `smp.o` 1,120, `kernel.o` 3,613, `serial.o` 876, `nvme.o` 2,220, `fat.o` 492, `fbcon.o` 1,716, `fan.o` 312, `math.o` 3,300, `matmul.o` 2,872, `head2.o` 2,952, `tokenizer.o` 608, `transformer.o` 2,276.

*Suites.* `make test` 304 ok, `test-qemu` 20 ok, `test-serial` 11 ok. None of them runs `nvme.s`: it is assembled by both assemblers and has run on the board only.

*Not done.* The board started from the SSD by its boot loader, with the card out (the order is card, NVMe, USB): it needs Tim Ellis at the board, and `docs/CARD.md` says nothing of NVMe until it has been seen. The tool stays in the scratchpad until then, in case the volume has to be made another way for the boot loader, which would need his word again; then it is deleted, as D18 says. The 1.7B from the SSD: the volume holds one `model.asmbin`, the 0.6B. A drive with no switch before it. The stick and the cards hold the images of before today's changes.

**The board started from the SSD, no card (15 Dec 2026).** Told the step (power off, the card out, power on), Tim Ellis: "done". Logs: `tests/logs/2026-12-15-pi5-nvme-d1-self.log`, `-d2-reboot.log`, `-d3-bench.log`. No display, 2,900 MHz.

The image was at its prompt and answered `/help` (`-d1-self.log`). After `/reboot` it is back at the prompt 8.4 s later with no loader's line between, the banner as from the card: 4 cores, 2,900 MHz, the model 613 MiB (`-d2-reboot.log`). `/bench`, which is the second parity prompt typed at the console: the reply's text is that of today's check through the loader, 25 tokens of prompt at 162.07 tok/s and 53 of reply at 25.83; through the loader the same prompt gave 161.81 and 25.83 (`-d3-bench.log`, `-c1-hw.log`).

*Not shown.* That it was the SSD and not the stick that started it. The stick holds a 0.6B image and the model too, the banner does not say what was read, and whether the stick was in a socket was not asked. The boot loader's order has NVMe before USB. The stick out and a power cycle would show it.

**The board started from the SSD alone (15 Dec 2026).** The stick was still in for the entry above: my step had named the card only. Tim Ellis took it out and power cycled: "done". Nothing in the card slot, nothing in a USB socket, no display, 2,900 MHz. Log: `tests/logs/2026-12-15-pi5-nvme-e1-ssd-only.log`.

The image was at its prompt and answered `/help`. After `/reboot` it is back at the prompt 8.4 s later, the banner as before (4 cores, 2,900 MHz, the model 613 MiB). `/bench`, the second parity prompt: the reply's text that of the check through the loader, 25 tokens of prompt at 161.91 tok/s and 53 of reply at 25.82; through the loader 161.81 and 25.83 (`-c1-hw.log`).

So the boot loader finds the volume behind the adapter's switch as the tool made it (an MBR, one FAT32 partition), and the SSD is done. The tool is deleted from the scratchpad, as D18 says; another write to the drive would need Tim Ellis's word and the tool written again. `docs/CARD.md` has the build and the copy for an NVMe drive; the copy from a computer, by `tools/mksd.sh` into the drive's mounted volume, is the stick's and has not been done with an SSD here.

*Not done.* Power to the prompt from the SSD, timed (the boot loader prints nothing with `BOOT_UART=0`, so there is no first line to time from). The 1.7B from the SSD. A drive with no switch before it. The stick and the cards hold the images of before today's changes.

**The 1.7B on the SSD: the drive's second write (16 Dec 2026; D18 again).** Tim Ellis: "can you get the 1.7b on the card without me having to do anything". Not without a hand: the image on the SSD takes no code, the boot loader reads nothing from serial, and it tries NVMe before USB, so the loader on the stick was passed over twice (no monitor was attached for the boot menu that Space opens). Asked whether to write the 1.7B over the 0.6B once the loader was up, he put the stick in the computer ("ok stick is in computer"), and in the end the first card in the slot ("lost which sdcard is which so fix the one in the reader for this": it was the bench's loader card already and was not changed). The card with the loader in the slot, the stick with the 1.7B's file in a blue socket, no display, 2,900 MHz. Logs: `tests/logs/2026-12-16-pi5-nvme-f1-dry.log`, `-f2-write.log`, `-g1-hw.log`.

prompt 55.12 tok/s, from 55.22; decode 15.68, from 15.65.
The first parity prompt (phase1-cache-64), 4 cores at 2.9 GHz, the 1.7B NVMe image through the loader, the model read from the SSD, no display; "from" is the 1.7B's figures, the card's image with the model from the card (15 Dec 2026).

*The tool,* written again from the session's record, since the first was deleted: as before, with the 1.7B's file read to where `kernel.s` puts it (from 2 GiB, in the second range of RAM; the first range is too short for it) and the volume made with `build/rpi5-1.7b-nvme/image.img` (29,392 bytes, crc32 `7b5c2e0c`) and the 1.7B model (1,133,805,760 bytes, crc32 `3d805dc5`). The same layout: an MBR, one FAT32 partition of 4 GiB from sector 2,048, 32 KiB clusters. The file it was written from passes `fsck.vfat` and the host test of `fat.s` finds the model in it.

*The run.* First with no writing call assembled (`-f1-dry.log`): the model from the stick in 5,633 ms, its CRC the record's, the megabyte at block 1,000,000 (in the 0.6B model the drive then held) all 131,072 words not zero. Then the tool (`-f2-write.log`): every block given up, 2,221,121 blocks written, read back, 0 words differ.

*The erase does take.* The megabyte at block 1,000,000, read after the deallocate and before anything was written: 0 words not zero, where the run before had 131,072. This is the check the first write lacked: this drive gives zeros for blocks it has been told to give up.

*All eleven checks,* every token the oracle's (`-g1-hw.log`): 55.12 and 15.68 on the first prompt, 54.17 14.47, 54.87 14.92, 55.27 16.06, 52.06 15.88, and decode 16.46, 17.75, 14.51, 12.63, 14.36, 15.02. No boot stopped. The tree is as it was: no image changed, so no suite was run.

*Not done.* The board started from the SSD with the 1.7B, the card and the stick out: Tim Ellis's step, and the tool stays in the scratchpad until it has been seen. The 1.7B's load time from the SSD by itself: the probe puts a model in the first range of RAM, where this one does not fit. The stick holds the loader and the 1.7B file; the first card the loader, the 0.6B file and files of the Radxa fork.

*Found in the boot loader's release notes, not tried.* A program on the Pi can ask the firmware for another boot order for the next restart only (`set_reboot_order`, 2025-01-14). With it a bench image could go from the SSD's image to the stick's loader and back with no hand on the board. Nothing of ours asks for it.

**The board started the 1.7B from the SSD alone (16 Dec 2026).** Tim Ellis: "card and stick out, repowered". Nothing in the card slot, nothing in a USB socket, the SSD attached, no display, 2,900 MHz. Log: `tests/logs/2026-12-16-pi5-nvme-h1-ssd-only.log`.

The image was at its prompt and answered `/help`. After `/reboot` it is back at the prompt 10.1 s later, where the 0.6B from this drive took 8.4: the banner 4 cores, 2,900 MHz, the arena 6,954 MiB, the model 1,081 MiB. `/bench`, the second parity prompt: the reply's text that of the check through the loader, 25 tokens of prompt at 54.15 tok/s and 46 of reply at 14.46; through the loader 54.17 and 14.47 (`-g1-hw.log`).

So the SSD's second volume is done, and the tool is deleted from the scratchpad again, as D18 says; another write to the drive would need Tim Ellis's word and the tool written once more. `docs/CARD.md` has the 1.7B's build for an SSD.

*Not done.* Power to the prompt from the SSD, timed (as before: the boot loader prints nothing to time from). The 1.7B's load time from the SSD by itself. A drive with no switch before it. The 0.6B is on no drive the board starts from by itself now: the first card and the stick hold the loader.

**A hang at the first prompt after a restart: the tree's 1.7B image from the SSD (16 Dec 2026).** Tim Ellis, leaving the bench: "do whatever you can from the list without me present." The hangs are on that list, and with only the SSD in the board nothing but its image could be run: a run of 100 restarts with eight `/bench` each was started. Nothing in the card slot, nothing in a USB socket, 2,900 MHz, no display as far as the last `/bench` before it says (14.46). Log: `tests/logs/2026-12-16-pi5-nvme-i1-soak.log`.

`/help` was answered. `/reboot`: the banner as it should be (4 cores, 2,900 MHz, the model 1,081 MiB) and the prompt after 10.2 s. `/bench`, typed 0.3 s after the prompt: the line came back and nothing after it. Nothing in 60 s, nothing in 90 s more, nothing after a return: no token, no reset by the watchdog, which this image feeds once a second. The board is down until its power is cycled, and no board work was done after it.

What it adds to the three before it. The image is the tree's, as committed (`build/rpi5-1.7b-nvme/image.img`, crc32 `7b5c2e0c`), where the two of 14 Dec and the one of 15 Dec were scratch images; it had passed its eleven checks that morning. It was started by the boot loader from the drive, with no loader of ours and no image sent by serial before it. It stopped before the first token of a reply, so in the tokeniser or the prompt's prefill, as the two of 14 Dec did. It was that image's fourteenth start of the day and its twenty-fifth prompt: eleven starts and 23 prompts in the checks, two starts and one prompt alone from the SSD, and this. The same three lines typed the same way had been answered at 05:18 (`-h1-ssd-only.log`). The cause is not known.

*Not done.* The other 99 restarts. Anything that would say where it stopped: the image prints nothing in a prefill, and the board cannot be asked afterwards.

*A lead, read from the code and the record the same day; nothing of it is checked.* A hang of the cores should not last. `fan_poll` feeds the watchdog once a second, from where a line is waited for and once a token or batch; a boot core stuck anywhere else, waiting in `run` for a worker that never finishes or in a kernel, stops feeding it, and sixteen seconds later the board is reset and the banner comes again some ten seconds after that. That has not happened at any of the four. So either the boot core is still going round a loop that feeds the watchdog and prints nothing, or the board is no longer running at all. One thing in the record speaks for the second: at the hang of 15 Dec Tim Ellis wrote "light is red". Raspberry Pi's documentation has the Pi 5's light red when power is first applied and in standby after a shutdown, and green from the firmware's start on, while it runs. What colour it is while this image runs has never been written down here. If it is green then, a red light at a hang means the board has been reset and has not started again, or has switched itself off, and the fault to look for is in the board's power or its restart at 2,900 MHz with 0.05 V added, not in the image's loops. Two things would tell, each a look: the light's colour while the image is at its prompt and at the next hang, and whether a short press of the board's power button brings a hung board back, as it does one in standby.

**The probe can hold the 1.7B (16 Dec 2026).** `tests/probe.s` put the model in the first range of RAM, where the 1.7B's file does not fit, and would not link for `MODEL=1.7b`. Assembled for that model it now takes the first two ranges and loads from 2 GiB, as `kernel.s` does, and has an empty `matmul4_range` beside its other empty routines. `make BOARD=rpi5 DISK=nvme MODEL=1.7b probe` gives 14,912 bytes, `DISK=usb` 15,312, the card's 13,536. The 0.6B's probes are the bytes they were (`DISK=usb` and `DISK=nvme` compared). Assembled only: the board was down (the entry above). The same instructions ran on the board that morning in the tool that wrote the SSD (`-f1-dry.log`). No image has the probe in it, so no suite was run.

*Not done.* The 1.7B's load from the SSD timed with it: one start through the loader.

**The same hang a second time, at the same place (16 Dec 2026).** Tim Ellis, having seen the first: "board restarted. going away again". The board answered `/help` (`tests/logs/2026-12-16-pi5-nvme-i2-up.log`), and a shorter run was started, 30 restarts of eight `/bench`: `tests/logs/2026-12-16-pi5-nvme-i3-soak.log`. As before: `/help` answered, `/reboot` and the banner and prompt after 10.1 s, `/bench` typed 0.3 s later, its line back, and nothing more in 150 s. No board work after it; the board is down until its power is cycled again.

So it is no longer one in some hundreds of boots. Every time the record has of this arrangement, the boot loader starting the image from a drive with no card in the slot, then `/reboot`, then `/bench` as soon as the prompt is back:

| When | Image, and what was in the board | `/bench` after `/reboot` |
| --- | --- | --- |
| 15 Dec (`-d2-reboot.log`, `-d3-bench.log`) | The 0.6B's, the SSD and the stick; `/bench` from a second script, some seconds after the prompt | Answered |
| 15 Dec (`-e1-ssd-only.log`) | The 0.6B's, the SSD alone | Answered |
| 16 Dec 05:18 (`-h1-ssd-only.log`) | The 1.7B's, the SSD alone | Answered |
| 16 Dec 19:18 (`-i1-soak.log`) | The same, untouched for fourteen hours at its prompt | Hung |
| 16 Dec 19:37 (`-i3-soak.log`) | The same, twenty minutes after a restart by hand | Hung |

The three lines typed, and the script's timing of them, are the same in the last three rows. What was different about the board between 05:18 and 19:18 is not known here: nothing was sent to it in between, and whether a display or anything else was plugged in or out, or the board moved, was not asked. Through the loader, with the card in the slot, the same image had answered 23 prompts in eleven starts that morning.

*Not tried, and not to be without Tim Ellis at the board:* `/bench` straight after a power-on, with no `/reboot` before it; a wait of some seconds between the prompt and `/bench`; the 0.6B's image in the same arrangement again; the light's colour and the power button (the lead above). Each costs a power cycle if it hangs.

**Two candidates on branches, not in the tree: neither has been on the board (16 Dec 2026).** Made with nobody at the bench and the board down. Each changes an image, so each waits for the board: the tree's images are the bytes they were.

*`rows2-out` (`512e279`): the 1.7B image without `rows2` and the batch loop.* The entry of 15 Dec left them as seen and not done. With `Q4K`, `matmul_range` sends every vector through `rows`, and the pair kernel, its fetching and the batch's loop are not assembled. The card's image 27,108 bytes for 27,960 (crc32 `a46c5914`); USB 28,868 for 29,784; NVMe 28,476 for 29,392; without the screen 25,260, 27,020 and 26,628. `matmul.o` 1,920 bytes of code for 2,584, and its 212 in `.late` gone. Every 0.6B image, and QEMU's, is byte for byte the tree's. `make MODEL=1.7b test` 308 ok, `test-qemu` 20 ok, `test-serial` 11 ok; `make test` 304 ok. What the timing has to answer: everything after `matmul_range` lies 664 bytes earlier, so 24 bytes on in its 64-byte line (`rows4` 52 bytes in for 12, `rows4x1` 36 for 60, `rows4x2` 32 for 56, `rows` at a line's head for 32). Nothing was added to hold the old places: that would be the placement idea of the rejected list.

*`drive-wording` (`f07645a`): "no model (model.asmbin on the drive)" from an image built with `DISK=usb` or `DISK=nvme`.* They said "on the card" (15 Dec, the USB image with no drive). The Makefile gives those builds the symbol `DRIVE` and `kernel.s` picks the line by it. No image changes size and no instruction moves: 7 bytes differ in the builds with the screen and 115 in those without, where the strings after it lie one byte on. The card's images and QEMU's are the tree's bytes. Both models' three suites ok (304, 20, 11; 308, 20, 11). `docs/CARD.md`'s table has the line on that branch. It would change the image on the SSD's volume and the stick's, which have their checks as they are: for Tim Ellis to say whether that is worth it.

*Also this day.* `docs/CARD.md` gave the 1.7B's USB image as 29,720 bytes, its size at `559853c`; the tree builds 29,784 and the guide now says so. That build has not itself been on the board: the one the stick started on 15 Dec was the 29,720 one.

**A third time, and without the `/reboot`: any prompt stops the board now (16 Dec 2026).** Tim Ellis, of the second: "oops i didnt press the button. the light was red", then "restarted". So the light was red at that hang as at the one of 15 Dec: by Raspberry Pi's documentation the board was off or held in reset, not running. The board answered `/help` (`tests/logs/2026-12-16-pi5-nvme-i4-up.log`). With him there, three checks were to run and stop at the first that hung (`-j1-seq.log`): `/bench` as the board stood after his power-on; `/bench` 15 s after a `/reboot`; `/bench` straight after one. The first hung: the line back, then nothing in 60 s.

So the `/reboot` has no part in it, nor how soon the prompt is typed. This evening three prompts were typed at this image and each stopped the board at once; that morning it answered 25. The image and the drive are the same bytes. What has changed is on the bench, not in the tree, and is not known here: asked of Tim Ellis (a display, the supply, the fan, anything plugged in or moved since 05:18).

**The light is green while the image runs; a card in the slot that the boot loader passed over (16 Dec 2026).** Tim Ellis: "card in pi and repowered - think the fpc cable is suspect", then "i fiddled with the cable and its green still". Log: `tests/logs/2026-12-16-pi5-nvme-k0-up.log`. So green is this image at its prompt and red was the board at a hang: off or held in reset, as Raspberry Pi's documentation has the two colours. The lead of the entry above stands on both legs now; the power button at a hang is still not tried.

The loader did not come up: a return was answered by the image's prompt, and after `/reboot` the banner was the 1.7B's from the SSD in 10.2 s (1,081 MiB). The boot loader tries the card first, so it found nothing to start on the card that is in the slot, or no card. Which card it is, and whether it is seated, is not known here. No prompt was typed.

**No card was in the slot; a fourth prompt, after the cable was reseated, stopped the board too (16 Dec 2026).** Tim Ellis, of the entry above (swear words left out): "there is no card in the socket just the SSD. i thought it was supposed to boot from that. if i carry on unplugging the fpc cable to put the ... card in you will [ruin] my FPC cable." So the boot loader passed over nothing: the slot was empty, and the board starts from the SSD as it is meant to. The card slot is behind the NVMe base's cable, which has to be unplugged for every card step; no card step is to be asked for while the base is fitted. One `/bench` was then typed, at the image as he left it with the cable reseated and the light green (`tests/logs/2026-12-16-pi5-nvme-k1-bench.log`): the line back and nothing in 45 s. Four prompts that evening, four stops.

**Another supply: two more prompts, two more stops (16 Dec 2026).** Tim Ellis: "i did change the power supply to a different one recently", of its port "can deliver up to 60W", then "i will try another one" and "try now". Which supply the board was on that morning, and when it was changed, is not known here. Logs: `tests/logs/2026-12-16-pi5-nvme-m1-supply.log`, `-m2-supply.log`. On the other supply `/help` was answered; `/bench`: the line back, then within 45 s BL31's two lines, the banner and the prompt again, with no reply between ("crashed"). Whether the board came back by itself or by his hand is not known. "try again": `/bench`, the line back and nothing in 45 s. Six prompts that evening on two supplies, six stops, none with a token.

**It was the power supply (16 Dec 2026).** Tim Ellis: "og psu in now". Logs: `tests/logs/2026-12-16-pi5-nvme-n1-ogpsu.log`, `-n2-ogpsu.log`, `-n3-ogpsu-seq.log`. On the supply the board had before, the same image from the same SSD, nothing else changed: `/help`, then twelve `/bench`, every one answered with the reply of the checked run: seven in a row, one 15 s after a `/reboot`, and three typed as soon as the prompt was back after a `/reboot`, which is where the evening's first two stops were.

prompt 54.26 tok/s, from 54.15; decode 14.62, from 14.46.
`/bench` (the second parity prompt), the first after the power-on, the 1.7B started from the SSD by the boot loader; whether a display was attached was not asked; "from" is the same prompt that morning (`-h1-ssd-only.log`). The twelfth gave 54.12 and 14.47: the board just powered is the faster of its two speeds, as on 12 Dec.

So the six stops of that evening were the supply giving way as four cores went to full load: on two other supplies, one of them a port he gives as "up to 60W", the board sat at its prompt and stopped at every prompt typed; the light red, which is the board off or in reset, and the watchdog with nothing left to reset. The image, the drive, the cable to the NVMe base and the `/reboot` had no part in it, and the entries above that looked there are answered by this one. The board asks more of a supply than a Pi 5 as sold: 2,900 MHz with 0.05 V added, the fan and the SSD on the same 5 V. `docs/CARD.md` names Raspberry Pi's 27 W supply in what is needed; its table of faults now has this one.

*Not known.* When the supply was changed ("recently"), and so whether the hangs of 14 and 15 Dec were on it: the one of 15 Dec had a red light too. What the original supply is, by its label. Whether the board restarted by itself at the stop in `-m1-supply.log`. The power button at a stop was never tried.


**A hundred restarts and 800 prompts on the original supply: none wrong, no stop; decode steps down as the board heats (16 Dec 2026).** On Tim Ellis's word ("ignore the pSU issue. get on with the stuff from before that"). Logs: `tests/logs/2026-12-16-pi5-nvme-p0-up.log`, `-p1-soak.log`. The 1.7B image the SSD holds (29,392 bytes, crc32 `7b5c2e0c`), started by the boot loader, nothing in the card slot or a USB socket: `/help`, then a hundred times `/reboot` and eight `/bench`, 67 minutes. Every restart had the prompt back in 10.1 or 10.2 s. All 800 replies are the same text, the checked run's.

prompt 54.13 tok/s, from 54.15; decode 14.49, from 14.46.
`/bench` (the second parity prompt), the first of the 800; whether a display was attached was not asked; "from" is the same prompt on the morning of that day (`-h1-ssd-only.log`).

*Seen on the way: a slower speed under steady work.* The first 54 prompts all decoded at the figure above. From the seventh restart on, the last prompts of each eight were slower, and from about the twentieth it was the same every time: the first three prompts after a restart at the figure above, the fifth to the eighth at the slow one (the 800th: prompt 53.78, decode 14.16), the fourth at either. That is 2.3% of decode and 0.6% of the prompt, in one step, and a restart of 10 s takes it back. It has the shape of the two speeds of 12 Dec (a step by temperature, decode changed by more than the prompt), and is nearly twice their 1.3%; the 1.7B waits for memory more. The image prints no temperature, so none was read; the fan's speed follows the chip's temperature (`fan.s`), and what it turned at was not read either. Whether the fan at full would keep the fast speed for this model is not tried: it needs a scratch image, and so a loader on the board.

**The stick set to bring every restart back to its loader (16 Dec 2026).** Tim Ellis: "the usb is in the computer - lets set this up to complete any missing steps that can use it". The stick's `config.txt` now has one line more than `sdcard/config.txt`: `set_reboot_order=0xf64`, the boot loader's option of 2025-01-14 (the boot order for the next restart only: USB, then NVMe), which the firmware sets each time it reads that file. So once the loader on the stick has been started, a `/reboot` or the watchdog should come back to the loader and not to the SSD's image; with the power off and on, or the stick out, the board starts from the SSD as before. The first start from the stick still needs a hand: Space held at power-on, with a keyboard and a monitor on the Pi, and USB chosen. The tree's `sdcard/config.txt` is unchanged and the EEPROM is not touched. The rest of the stick is as it was and was read back: the loader (456 bytes, the tree's build), `cmdline.txt`, the device tree, the 1.7B's file (crc32 `3d805dc5`). Not yet tried on the board.

**The stick in the Pi, a plain restart: the SSD's image, as the boot order has it (16 Dec 2026).** Tim Ellis: "stick in pi and restarted". Log: `tests/logs/2026-12-16-pi5-stick-q0-up.log`. `/help` was answered at the image's prompt: the boot loader tries NVMe before USB, so the stick is reached through the boot menu only (Space at power-on). Not done yet; the loader's first restart will show whether the stick's `set_reboot_order` line holds. Built and waiting for it: the candidate `rows2-out` (28,476 bytes, crc32 `bbe67b4b`), the 1.7B's probe, and two scratch images that print the chip's temperature before each rate, one with the fan held at full.

**M9: the documentation in the form of the Radxa fork's (16 Dec 2026).** Tim Ellis: "prepare the documentation in the style of the radxa one. include benchmarks and reorganise the project the same as that one." No hardware run; no source file changed, and the six images checked have the bytes they had (crc32 `2fe4c516`, `10263f72`, `888901b7`, `fde3ece8`, `2e50be5f`, `7b5c2e0c`), so no suite was run.

*What there is now.* A root `README.md` with the figures and a benchmark table. `LICENSE`: MIT with this project's notice and upstream's, the Radxa fork's text; `NOTICE` says so and names what the drivers were written from. `docs/CARD.md` cut to four steps of commands; what they do, the card's files, `config.txt` line by line, how it boots, the clock, the boot loader settings for a faster start, limits and licences are in the new `docs/CARD-INTERNALS.md`. This file: the guide first, in the fork's order (what you need, build, QEMU, the board, the console and its settings, the port and its protocol, how it works, speed, size, verified, not verified, milestones), and this log after it unchanged. The table of sizes is the Pi's images as they are, per file and per form; the table after M4 with the design's estimates is gone from here (`docs/DESIGN.md`, section 11, has the estimates).

*Three targets, as the fork has.* `make model` (and `make MODEL=1.7b model`): the checkpoint at a fixed revision, the exporter from a clone at a fixed commit in `build/`, the result checked against the SHA-256 of the file the board ran. `make parts`: Raspberry Pi's device tree from its firmware repository at the commit the bench's copy came from, checked. `make BOARD=rpi5 card CARD=DIR`: `tools/mksd.sh` with the image, the device tree and the model, into a mounted volume; nothing opens a device. `make run` now takes `ARGS='prompt="..."'` as the Makefile's own header writes it: the recipe quoted it twice and QEMU was handed the prompt's second word as a file.

*Tried.* `make parts` fetched the file and its sum is right. `make model` for both models in a scratch copy of the tree, the checkpoints those already on this machine (nothing of theirs was downloaded): both files come out with the right sums. `make card`: its three refusals (no `BOARD=rpi5`, no `CARD=`, a directory that is not a mount point); not run onto a volume. The QEMU lines of the guide are this tree's output of today.

*Not as the fork.* No sheet on the card (`sdcard/README.txt` there): rule 1 says what the card holds, and a sixth file would need Tim Ellis's word. No card image: the Pi's card is five files on FAT32, with nothing before the partition. No comparison with llama.cpp: it has not been run on this board. The fork is untouched.

**A sheet and the licence on the card (16 Dec 2026; D19).** Told that the Pi's card had neither, where the fork's has both, that rule 1 lists what the card holds, and that MIT asks for its notice with every copy, Tim Ellis: "yes". The tag `five-files` is the commit before. `sdcard/README.txt` is the sheet: what the card is, what it needs, the commands, the settings, the port, whose each file is, and the clock with the way back to 2.4 GHz. `tools/mksd.sh` copies it and `LICENSE` (as `LICENSE.txt`) with the other five. No image changed. Tried on a FAT32 volume made in a file and mounted: `make BOARD=rpi5 card` put the seven files there, each the same bytes as its source. Not on the board: the stick and the SSD hold what they held, and neither has the two files yet.

**The boot menu does not come up on this board (16 Dec 2026).** The plan put to Tim Ellis for the tasks that are left, with no card step: the boot loader's order changed to card, USB, NVMe (`BOOT_ORDER=0xf641`) by its own update from the stick, reached once through the boot menu; then stick in is the loader and stick out is the SSD. He put the stick in the computer, and the two update files went on it beside the loader (the 2026/12/02 image with two bytes changed, built as on 10 Dec and kept outside the repository; a build from the board's present settings gives the bytes that are on the board). At the Pi, a keyboard straight in a socket: "it never showed a menu, i held space and it just boots from the SSD". Logs: `tests/logs/2026-12-16-pi5-stick-r0-update.log` (noise as the power was handled), `-r1-update.log` (the SSD's 1.7B banner at 23:30, no loader). So nothing was written to the board, and the update files wait on the stick.

Why, most likely: the board's boot loader has `NET_INSTALL_ENABLED=0` and `NET_INSTALL_AT_POWER_ON=0` since 10 Dec, for the faster start. Raspberry Pi's documentation says the boot loader looks for a keyboard as part of network install, and that it costs about a second; with it off no key is looked for. Not shown: the documentation does not tie the menu to that setting in words. My step said Space would open the menu; I had not checked it against the board's own settings.

*Ways left that are not the menu.* The boot loader written over USB from the computer (Raspberry Pi's `rpiboot`: the power button held as the USB-C cable from the computer goes in; its `recovery5` takes a settings file), which needs their tool built here and its USB library installed. Or a card with only the two update files, put in once and left in the slot: one unplugging of the NVMe base's cable. Neither done.

**The candidate `rows2-out` through the 1.7B's emulated Cortex-A76 suites (17 Dec 2026).** No hardware run. The branch (`512e279`: the 1.7B image without `rows2` and the batch loop of `matmul_range`, which nothing in it calls; 852 bytes less, every 0.6B image the same bytes): `make MODEL=1.7b test-a76` 16 ok, `test-qemu-a76` 15 ok, `test-serial-a76` 11 ok, none failed. With the native suites of 16 Dec (308, 20 and 11 ok, and the 0.6B's 304) that is every suite. Still owed before it goes in: its timing on the board against the tree, which waits for a way to the loader. The worktree is removed; the branch stays.

**Published (17 Dec 2026).** Tim Ellis: "push the work here", to `github.com/FyrbyAdditive/llm.asm-pi5`, "as a fork of the radxa if poss", and "yes esure no secrets in logs", "including my actual email for example". No hardware run; no image changed (the six of the tree built again: CRC-32 `2fe4c516`, `10263f72`, `888901b7`, `fde3ece8`, `2e50be5f`, `7b5c2e0c`, as before).

*What was changed for it, through the whole history.* Every commit and the one annotated tag now carry GitHub's no-reply address in place of the address they were made with, so every commit hash is new; the hashes that this log, the logs and the commit messages name were changed to the new ones in the same pass. In the captured logs, four things that name the bench's own hardware or computer are replaced, each by a string of the same length: the board's serial number (`00000000`), the last three bytes of its Ethernet address (`88:A2:9E:00:00:00`), the card's serial number inside its CID, and the home directory in the paths `tests/hw.py` printed (`/home/usr`). 104 files differ at the tip, this log and 103 logs; nothing else in a log is touched. The history as it was is kept outside the repository, with the list of old and new hashes.

*What was searched.* Every version of every file, every commit message and the tag: no email address but the no-reply one and the co-author line's, no key or token, no network address, none of the four strings above. The two photographs of 10 Dec carry no camera data. Left as they are: two compiled Python files of the first days (added in the fifth and eighth commits, removed in the tenth), which hold this computer's path to `tests/`; they are in the Radxa repository already, and changing them would change the shared commits.

*The fork.* GitHub does not fork a repository into the account that owns it, so it is not one there. The first ten commits are the Radxa repository's, hash for hash (the fork point is `36b1045` in both), since that history was given the same address on 9 Dec. Pushed: `main`, the branches `rows2-out` and `drive-wording`, and the ten tags.

*Joined again (18 Dec 2026).* Tim Ellis, of the public list of commits: "its messy with logging/metrics only commits again, squash some sensibly". 30 commits that held only a log entry or a change's figures were joined to the commit they follow up, or to the log entries beside them: 194 commits are 164, the first 40 as they were. No file changed but this log, where the hashes it names are the new ones, as they are in the commit messages; the tags and the two branches are on the corresponding commits. Eight more log entries stay commits of their own: seven name the hash of the commit they would have joined, and one follows a commit that two branches start from. The history as it was is kept outside the repository, with the list of old and new hashes.

*The seven joined (20 Dec 2026).* Tim Ellis, of the seven log entries left as commits of their own: "the older commits that ciite their own hashes are probably merged log commits. welcome to fix". Each is now part of the commit it follows, with both messages and the entry's files and date: the screen's repaint (11 Dec), the exponential, the kernels' pin, the tokeniser's ranks and the sampler's sums (13 Dec), the tiles and the evening's board checks (14 Dec). Where an entry named that commit by its hash it now says "it" or leaves the hash out: nine places in this log and four lines of two messages. No other file changed. `main` goes from 172 commits to 165, the first 54 as they were; the hashes named here and in the messages are the new ones, and the tags and the two branches are on the corresponding commits. The entry after the commit that two branches start from stays a commit of its own. The history as it was is kept outside the repository, with the list of old and new hashes.

*Joined the same day.* Tim Ellis, of the commit list: "there are lots of consecutive log entries that are noisy and could be consolidated in git", "ones prefixed with \"Log:\"", "dont consolidate all of them maybe try and do it intelligently in groups or soemthing". 24 `Log:` commits that sat next to each other on one subject are now 9, each with the last one's files and date and the messages of all of them: the card reader by hand (11 Dec), the run-to-run speed (12 Dec), the three timings against other implementations (13 Dec), the tokeniser's ranks, the tiles, the placement (13 and 14 Dec), the starts of 15 Dec, and the evening of the power supply in two (16 Dec). `main` goes from 198 commits to 183. No commit with a tag or a branch on it, or named by its hash anywhere, was joined into a later one; the files at every commit that is left are the files it had, and no entry of this log changed. Commits from 11 Dec on have new hashes for the second time, the ones named here changed with them, and the first push was replaced.

**A second board: an 8 GB Pi 5 starts the guide's card (17 Dec 2026).** With Tim Ellis at the board: "got the pi 8Gb here. a card is in the slot. ensure card is setup right."

*The card.* It was the bench's 0.6B card in this computer's reader: the model and the device tree right by their sums, the kernel file the 456-byte loader, and five files left from the Radxa. Those and the loader were copied aside and taken off, and `make BOARD=rpi5 card` wrote the rest: seven files, the kernel the tree's image (25,144 bytes, CRC-32 `2fe4c516`), each compared with its source after the card was mounted again.

*The board.* Revision `d04171`, boot loader 2026/05/11 as it came, its lines on the serial port; its settings were not read. Its memory by the boot loader: `SDRAM_CONFIG: 14`, 64 Gbit in two ranks, `DDR 4267 Mbps dual-rank:1 byte-mode:0`; the bench's 16 GB board is `1b`, 128 Gbit, `byte-mode:1`. A supply that offers 5 V at 5 A, and a fan (Tim Ellis: "it does have a fan"). Its HDMI goes to the KVM switch, which was not pointing at it (Tim Ellis: "it is in the KVM but not selevted"); how many displays the image saw was not asked.

*What ran.* The first start, listened to and nothing sent (the boot loader's lines before 9.07 s of its clock are not in the log): the banner with 4 cores, 2,900 MHz, the model 613 MiB, and an arena of 1,352 MiB where the 16 GB board has 9,536, so the three copies of the weights were made. `/bench` five times: the reply's text is the 16 GB board's of 15 Dec in all five (25 tokens in, 53 out). The first: prompt 163.84 tok/s, from 161.82; decode 25.85, from 25.80 ("from" is the Speed table's `/bench` row, the 16 GB board through the loader with no display; the 8 GB board's HDMI in the KVM, not selected); the other four are in the log. `/reboot`: back at the prompt 13.1 s later, the whole of the boot loader's start in the log.

*The eleven checks, through the loader* (the loader put back on the card for it): every one gives the oracle's tokens. The first parity prompt: prompt 166.80 tok/s, from 164.89; decode 28.16, from 28.18 ("from" is the Speed table's first row, the 16 GB board's USB image; here the card's image).

*Decode is not steady on this board, and why.* The same prompt's decode differed by up to 5% from one start to the next (`-b2`), and in eight starts with `/bench` three times in each the first was 24.42 every time and the second 25.7 (`-b3`). Scratch images, not kept, each printing one more thing at the prompt:

| Printed | Seen |
| --- | --- |
| Each state the fan rule sets the clock by (`-b4`) | Set once at the start, never again, and decode dipped all the same |
| The firmware's throttle flags, the ARM clock as it measures it, the longest of the second's firmware calls (`-b5`) | No flag, 2,900 MHz at every look, and a call of 117 ms beside every dip |
| The temperature call alone, timed (`-b6`) | 0.86 ms, or 4.86 ms, or 103 to 104 ms; each long one beside a decode about 1.2 tok/s lower |

`fan_poll` asks the firmware for the temperature once a second and waits for the answer on the core that runs the generation, so the other three wait with it. Raspberry Pi's release notes for the boot loader of 4 Aug 2026 have it: "arm_mbox: Avoid slow calls every mbox message. They are only meant to be called every 100ms (arm_loader_update_throttled_status) or 20ms (power_monitor_execute) but are called once per mbox message." This board's boot loader was 2026/05/11; the bench's is 2026/12/02, and its decode repeats. Not the memory, then.

*The boot loader updated, and that ends it.* On Tim Ellis's word ("yes, card in computer"): Raspberry Pi's 2026/12/02 image (`8f766213`) unchanged, its settings the factory ones, on the card as `pieeprom.upd` and `pieeprom.sig` beside the loader. The board's lines (`-c0`): `SELF-UPDATE timestamp current 0 new 1797544148`, `Writing EEPROM`, `Verify BOOT EEPROM`, `BOOT-EEPROM: UPDATED`, a restart by itself; the new boot loader wrote once more (`MFG ver device 1 image 3`), restarted, then `skip` and the loader. The two files are still on the card and are skipped at each start. After it:

| | Boot loader 2026/05/11 | 2026/12/02 |
| --- | --- | --- |
| The temperature call, timed by the scratch image (`-b6`, `-c1`) | 0.86 ms, 4.86 ms, or 103 to 104 ms | 5.6 to 7.9 millionths of a second, the longest in 24 runs 0.13 ms |
| `/bench` in the scratch image, three starts of eight | A dip in every start | None; 25.84 at the first, 25.51 once the board is warm |
| The tree's image, the first `/bench` of a start (`-b3`, `-c2`) | 24.42 in eight starts of eight | 25.52 to 25.55 in four of four |
| The eleven checks (`-b1`, `-c3`) | All the oracle's tokens | All the oracle's tokens |

The first parity prompt on the new boot loader: prompt 166.74 tok/s, from 164.89; decode 27.83, from 28.18 ("from" as above, the 16 GB board). The guides now tell a reader to check the boot loader before anything else.

*Looked at, not built.* The temperature asked for at one look and read at the next, so that no call is waited for: it would take the image out of the firmware's hands on any boot loader, for some bytes; on 2026/12/02 a call is some millionths of a second, so there it buys nothing.

*Not done on this board.* The 1.7B (its third copy does not fit in 8 GB, and the image then makes none), a drive, the port for programs, a pass repeated to show that 2.9 GHz holds, any other place for the copies or the two fixed addresses.

*Asked for, not built.* Tim Ellis: "if we need a separate code path to make this optimal for this RAM chip (probably first port of call for optimisation) then perhaps we should fix it so it builds alternate versions for each board." A build per board would be a decision under rule 3, like `DISK=` and `MODEL=`; nothing measured says the 0.6B needs one.

Logs: `tests/logs/2026-12-17-pi5-8gb-a0-first-start.log`, `-a1-bench.log`, `-a2-reboot.log`, `-b1-hw.log`, `-b2-hw-again.log`, `-b3-starts.log`, `-b4-fanlog.log`, `-b5-status.log`, `-b6-tempcall.log`, `-c0-update.log`, `-c1-tempcall.log`, `-c2-starts.log`, `-c3-hw.log`, the board's and the card's serial numbers replaced as in the others.

**The 8 GB board: 2.9 GHz holds, its memory's regions are 1 GiB, and the 1.7B makes no copies there (17 Dec 2026).** With Tim Ellis at the board. Three of the things the entry above left as not done on it.

*2.9 GHz.* `tests/passes.py` with the 0.6B on the `edit` conversation: 8,000 passes, none differing, the clock set once, the chip at 66.4 to 68.6 °C, the model and its three copies the file's CRC-32 at every turn (`-d1`).

*Memory.* A scratch probe, not kept: `b BASE GAP LEN N` gives N of the four cores 256 MiB each to read, GAP apart from BASE, and prints MiB/s for all of them together (`-e1`, `-e2`). The figures compare places on this board with each other; the table of 10 Dec was another probe's.

| Streams | MiB/s in all |
| --- | --- |
| 1, at 1 GiB, 4 GiB or 6 GiB | 10,158 |
| 2 in one GiB (64, 256, 512 or 768 MiB apart from 4 GiB; 4.5 and 4.75 GiB) | 9,815 to 9,851 |
| 2 in two GiB (1 or 2 GiB apart; 4.75 and 5.0 GiB; 4.5 and 5.0 GiB) | 10,156 to 10,162 |
| 3 in one GiB | 8,156 |
| 3, 1 GiB apart | 10,130 |
| 4 in one GiB | 7,069 |
| 4, two to a GiB | 9,931 |
| 4, each in a GiB of its own (nine places, among them 1 GiB apart from 4 GiB, 2 GiB apart from 1 GiB, and 1.5 GiB apart from 1 GiB) | 10,053 to 10,089 |

Streams hold each other up when they lie in the same GiB, counted from an even GiB, and not otherwise: two that touch at 5 GiB, one each side, do not. Four in one GiB lose 30%, three 20%, two 3%. On the 16 GB board the same is true of 2 GiB (10 Dec), which is where `COPY_GAP` comes from. This board's RAM is three ranges by the device tree: below `0x3fc00000`, 1 GiB to 4 GiB, and 4 GiB to 8 GiB.

*The card, formatted again.* Its one partition was 630 MB and the 1.7B's file is 1,081 MiB. Tim Ellis: "reformat the card when this bench is done", and of the step that does it, "4 is authorised". That sets the plan's rule aside (nothing of ours writes to a block device) for this one card, once. Done from this computer through udisks, no `sudo`: the device checked first as the 59.5 GB card in the reader by its model, size and label, its small files already copied aside; then an MBR with one FAT32 partition from 4 MiB over the whole card, label `LLMASM`, 64 sectors a cluster; then the loader as `kernel_2712.img`, the 1.7B as `model.asmbin`, `config.txt`, `cmdline.txt`, the device tree, the sheet and the licence, each compared with its source after a remount. The firmware and the loader start from it (`-f0`). The 0.6B is no longer on this card, nor the boot loader's update files.

*The 1.7B, the tree's image* (`fde3ece8`, through the loader, `-f1`): the oracle's tokens on both prompts sent. The banner's arena is 4,096 MiB: the image puts the model at 2 GiB and a copy every 2 GiB after, the third would start at 8 GiB, and `mem_copies` then makes none, so four cores read one file.

*A scratch image, two bytes from it* (`c82f81fb`, `-f2`): the model from 1 GiB and `COPY_GAP` 1.5 GiB, so the four lie at 1.0, 2.5, 4.0 and 5.5 GiB, each in GiB of its own and none across 4 GiB. Arena 1,322 MiB, the oracle's tokens on the same two prompts.

prompt 55.54 tok/s, from 54.22; decode 14.71, from 9.14
(the first parity prompt, the 1.7B on the 8 GB board, the card's loader and the image sent to it, its HDMI in a KVM that is not switched to it; "from" is the tree's image on this board.)

The 16 GB board's figures for the prompt are 55.22 and 15.65 (the Speed table: its USB image, no display). Why this board is 6% under on decode is not known; `ONE4` and the other constants of the 1.7B were set on the 16 GB board.

Logs: `tests/logs/2026-12-17-pi5-8gb-d1-passes.log`, `-e1-streams.log`, `-e2-streams.log`, `-f0-card-1.7b.log`, `-f1-1.7b-tree.log`, `-f2-1.7b-gap15.log`; and `tests/logs/2026-12-16-pi5-stick-r2-update.log`, a third listen of 16 Dec beside `-r0` and `-r1`: the bench board's banner twice and nothing of an update.

**`RAM=8`: the 1.7B's image for the 8 GB board (D20), and what that board costs (18 Dec 2026).** On Tim Ellis's word: asked "Shall I add the `RAM=8` build option for the 1.7B image as decision D20?", "yep". Then: "give a clear benchmark, interesting if there is a performance penalty at this layout. this should also be documented if so", and "the readme has a benchmark table". With him at the board; its boot loader 2026/12/02, 2,900 MHz, the card's loader, its HDMI in a KVM not switched to it. The tag `one-layout` is the commit before.

prompt 55.54 tok/s, from 54.22; decode 14.93, from 9.14
(the first parity prompt, the 1.7B on the 8 GB board, the image sent to the card's loader; "from" is the 16 GB image on this board, which makes no copies there.)

*What is built.* `make BOARD=rpi5 MODEL=1.7b RAM=8`, in `build/rpi5-1.7b-8gb`. Under `RAM8`, `board.inc` has the model at 1 GiB (`MODEL_AT`, which `kernel.s` now takes from there: it includes `board.inc`), a copy every 1.5 GiB (`COPY_GAP`) and a decoded token on two cores (`ONE4`). 27,960 bytes, CRC-32 `aef95a78`, three bytes from the 16 GB image; no instruction added. The Makefile refuses `RAM=` with anything but `BOARD=rpi5 MODEL=1.7b`. Every other image is the bytes it was: the Pi's six (`2fe4c516`, `10263f72`, `888901b7`, `fde3ece8`, `2e50be5f`, `7b5c2e0c`), `DISPLAY=0` and QEMU's four. `make test` and `make test-qemu` pass for both models.

*The eleven checks with it on the 8 GB board* (`-i1`): all the oracle's tokens. The five prompts are in the Speed section's second table. The conversations' decode over all their turns, and the 16 GB board's of 15 Dec beside it: `edit` 16.06 (16.42), `email` 17.33 (17.74), `maths` 14.27 (14.53), `maths-think` 12.74 (12.84), `trip-full` 13.81 (14.46), `hash-full` 14.27 (15.03).

*Is it the layout?* Scratch images, not kept, each the five parity prompts through the loader, the oracle's tokens in every run. The first prompt's figures:

| On the 8 GB board | Prompt, tok/s | Decode, tok/s | Log |
| --- | --- | --- | --- |
| The 16 GB image: the model at 2 GiB, the third copy past the RAM, so none | 54.22 | 9.14 | `-f1` |
| The model at 1 GiB, a copy every 1.5 GiB, three cores a token | 55.53 | 14.71 | `-g1`, the eleven checks; again 55.43 and 14.68, 55.44 and 14.68 (`-h2`, `-h4`) |
| The same built with `DISPLAY=0` | 55.43 | 14.66 | `-g2` |
| The 16 GB board's places with the two copies that fit: the model at 2 GiB, copies at 4 and 6 | 55.20 | 14.64 | `-g3` |
| The 1.5 GiB places with two copies | 55.21 | 14.55 | `-g4` |
| A copy every 1.75 GiB | 54.81 | 14.64 | `-g7` |
| One core a decoded token | 55.09 | 8.42 | `-h1` |
| Two | 55.47 | 14.91 | `-g5`; again 55.48 and 14.91, 55.47 and 14.91 (`-h3`, `-h5`) |
| Four | 55.37 | 14.51 | `-g6` |
| What is built: 1 GiB, every 1.5 GiB, two cores | 55.54 | 14.93 | `-i1`, the eleven checks |

So no: the 16 GB board's spacing is no faster on this board than the one that fits all three copies, and a wider one is slower at both. The screen is not it either. Two cores for a decoded token are 1.4 to 1.6% above three on every prompt in three runs of each, with the prompt's time the same (613.0, 612.8, 613.0 ms for 612.3, 613.4, 613.3), so `RAM8` has two.

*What the board costs.* With its own image the 8 GB board reads a prompt 0.6 to 0.7% faster than the 16 GB board and writes the reply 3.2 to 4.7% slower; with the 0.6B, one image for both, 1.1 to 1.3% faster and 0.9 to 1.8% slower (the Speed section's two tables; the 16 GB board's 0.6B figures are its USB image, this board's the card's). It is the board: the memory is another part, and the same probe has not run on both. The README's table has a row for each board and model.

*Not qualified on the 16 GB board.* Tim Ellis, of the two cores: "has this been properly qualified on 16GB as not an improvement or was it with much older code that invalidates it". It has not. Three cores there is 14 Dec's table (two 14.12, three 15.23, four 14.17), taken with `threads=`, which puts every job on that many cores, and before the decode changes of 15 Dec; two cores for the token's rows with the rest on four has never been timed there. To be timed there, with the 0.6B's spacing ("we should try the same spacing we have now").

*Not done.* The `RAM=8` image started by the boot loader from a card: it has run through the loader only. `RAM=8` with `DISK=usb` or `DISK=nvme`: they build, and the 8 GB board has had no drive. The `RAM=8` image on the 16 GB board. The scratch memory probe on the 16 GB board.

Logs: `tests/logs/2026-12-17-pi5-8gb-g1-ram8-hw.log`, `-g2-noscreen.log`, `-g3-2gib-two-copies.log`, `-g4-ram8-two-copies.log`, `-g5-one4-2.log`, `-g6-one4-4.log`, `-g7-gap175.log`; `tests/logs/2026-12-18-pi5-8gb-h1-one4-1.log`, `-h2-ram8-again.log`, `-h3-one4-2-again.log`, `-h4-ram8-third.log`, `-h5-one4-2-third.log`, `-i1-ram8-hw.log`.

**Three cores qualified on the 16 GB board; the 0.6B's spacing, its first pass's cores and the arena's place on both boards; one probe on both (18 Dec 2026).** With Tim Ellis at the boards, and the last part on his word as he left: "i am off to sleep. try and finish up the 16gb testing". Nothing here is in the tree: every image was a scratch one, not kept, sent to the card's loader, the five parity prompts each, the oracle's tokens in every run. 2,900 MHz. The 8 GB board's HDMI in a KVM not switched to it; the 16 GB board's display state not noted, and its tree figures are the Speed table's, which had none. Decode is 1.1 to 1.3% faster just after power-on than warm on both boards (the 16 GB board's 1.7B 15.84 then 15.66, the 8 GB board's 0.6B 28.18 then 27.83), so every figure below is a warm run and the variants took turns.

*Three cores for the 1.7B's decoded token, on the 16 GB board.*

prompt 55.21 tok/s, from 55.23; decode 14.87, from 15.66
(the first parity prompt, the 1.7B on the 16 GB board with `ONE4` 2; "from" is the tree's image, `ONE4` 3, the run before it.)

Three runs of each (`-a1` to `-a3`, `-b1` to `-b3`): decode 15.66, 15.67, 15.66 against 14.87 three times, and 5.0 to 5.3% under on every one of the five prompts; the prompt's rate the same. Three stays. With two cores the two boards decode alike (14.87 here, 14.91 on the 8 GB board): the third core adds 5% here and takes 1.4% away there.

*The `RAM=8` image on the 16 GB board* (`-c1`): 54.64 and 13.63, 53.50 and 12.60, 54.35 and 13.04 on the first three prompts, and in the fourth the board powered itself off. Tim Ellis: "light was red, proper pi 5 psu". Its copies at 4.0 and 5.5 GiB share one of this board's regions, which is what the figures are. The image was not sent there again.

*The 0.6B on the 8 GB board.* Tim Ellis, of the 1.7B's 1.5 GiB: "we should try the same spacing we have now". The first prompt, the second warm round (`-k5` to `-k8`):

| On the 8 GB board, 0.6B | Prompt, tok/s | Decode, tok/s |
| --- | --- | --- |
| The tree: copies 2 GiB apart, three cores for the output layer's first pass | 166.96 | 27.83 |
| Copies 1.5 GiB apart | 165.90 | 28.13 |
| Two cores for the first pass | 166.39 | 28.05 |
| Both | 166.05 | 28.05 |

Over the five prompts and three rounds (`-j3` to `-j5`, `-k1` to `-k8`): 1.5 GiB gives 1.0 to 1.3% more decode, and the prompt 0.3 to 0.6% slower on two prompts and up to 1% faster on two; two cores give 0.7 to 0.8% more decode with the prompt inside its spread from run to run (the first prompt 166.39 to 167.34 against 166.62 to 167.42); the two together are no more than either.

*The 0.6B on the 16 GB board* (`-d2`, `-e2`, `-f2`, the second round):

| On the 16 GB board, 0.6B | Prompt, tok/s | Decode, tok/s |
| --- | --- | --- |
| The tree | 164.38 | 28.20 |
| Copies 1.5 GiB apart | 162.89 | 26.33 |
| Two cores for the first pass | 164.59 | 28.07 |

1.5 GiB is wrong for this board, as its 2 GiB regions say. Two cores are 0.4 to 0.5% under on decode on all five prompts (the second round; the first began cold). So the tree's 0.6B is right for the 16 GB board, and one 0.6B image cannot be the best for both: two cores for the first pass would be a second image, for the 8 GB board, as `RAM=8` is for the 1.7B. Not built; Tim Ellis's decision.

*The arena's place.* The arena (the cache of keys and values, a token's vectors) is the longest free stretch left by the copies, and it starts in a region one of them is in. Scratch images with one call added that keeps it out of there, each beside a twin of the same code that keeps it out of nothing. The first prompt, second round:

| | Prompt, tok/s | Decode, tok/s | Logs |
| --- | --- | --- | --- |
| 16 GB, 0.6B, as it is (9,535 MiB) | 164.73 | 28.22 | `-i2` |
| 16 GB, 0.6B, from 8 GiB (8,192 MiB) | 165.64 | 28.29 | `-j2` |
| 16 GB, 1.7B, as it is (6,954 MiB) | 55.20 | 15.68 | `-k2` |
| 16 GB, 1.7B, from 10 GiB (6,144 MiB) | 55.24 | 15.69 | `-l2` |
| 8 GB, 0.6B, as it is (1,352 MiB) | 166.62 | 27.82 | `-m2` |
| 8 GB, 0.6B, the last GiB (1,024 MiB) | 166.03 | 28.05 | `-n2` |
| 8 GB, 1.7B `RAM=8`, as it is (1,322 MiB) | 55.46 | 14.91 | `-o2` |
| 8 GB, 1.7B `RAM=8`, the last GiB (1,024 MiB) | 55.29 | 14.90 | `-p2` |

On the 16 GB board the 0.6B gains on both in both rounds: decode on all five prompts (0.2 to 0.6%), the prompt on four (0.4 to 1.8%) with the fourth the same. The 1.7B there reads a prompt a tenth of a percent faster and decodes the same on two prompts and 0.2 to 0.4% faster on three. On the 8 GB board the 0.6B gains 0.7 to 1.2% of decode and loses 0.4 to 0.8% of two prompts' reading, and the 1.7B gains nothing and reads 0.3% slower. So it is a candidate for the 16 GB board alone, small, and it would move code in `kernel.s`; not built.

*One probe on both boards.* The scratch probe of 17 Dec (`b BASE GAP LEN N`, MiB/s for all N streams together) on the 16 GB board (`-h1-streams`), beside the 8 GB board's of 17 Dec:

| Streams | 16 GB | 8 GB |
| --- | --- | --- |
| 1, at 4 GiB | 10,158 | 10,158 |
| 2, 256 MiB apart | 9,810 | 9,815 |
| 2, at 4 and 5 GiB | 9,814 | 10,156 |
| 2, at 4 and 6 GiB | 10,113 | 10,162 |
| 2, at 5 and 6 GiB | 10,116 | not run |
| 3, 256 MiB apart | 8,156 | 8,156 |
| 3, at 4, 5 and 6 GiB | 9,923 | 10,130 |
| 3, at 4, 6 and 8 GiB | 10,083 | no such place |
| 4, 256 MiB apart | 7,016 | 7,069 |
| 4, at 1, 3, 5 and 7 GiB | 10,085 | 10,053 to 10,089, nine places |
| 4, at 1, 2.5, 4 and 5.5 GiB (`RAM=8`'s) | 10,014 | in those nine |
| 4, at 4, 6, 8 and 10 GiB (the tree's 1.7B) | 10,062 | no such place |

The regions are 2 GiB here, from an even 2 GiB (4 and 5 GiB hold each other up, 5 and 6 do not), and 1 GiB there, as found before. Apart from that the two memories read alike to this probe: one stream the same to the MiB, four in places of their own the same. So the 8 GB board's lower decode is not its rate of reading in streams, and what it is has not been found; the entry before said the probe had not run on both.

*Not done.* The 8 GB board's 0.6B with two cores, built and started from a card. The arena's place built. Why a third core helps one board and not the other.

Logs: `tests/logs/2026-12-18-pi5-8gb-j1-06-2gib.log` to `-j5`, `-k1` to `-k8`, `-m1`, `-m2`, `-n1`, `-n2`, `-o1`, `-o2`, `-p1`, `-p2`; `tests/logs/2026-12-18-pi5-16gb-a0-17-tree-warmup.log`, `-a1` to `-a3`, `-b1` to `-b3`, `-c1-17-ram8.log`, `-d1` to `-f2`, `-i1` to `-l2`, `-h1-streams.log`.

**LFM3-1.7B: a third image, on the development machine and under QEMU only (18 Dec 2026; D22).** On Tim Ellis's word: "research a from-scratch, platform-optimal additional support for LFM3-1.7B. this case is allowed vs rules.", then "yes download it and build llama.cpp", and as he left for the night "then add the new model". He was away for all of it. Nothing went to a board, and what was chosen is in `docs/DESIGN.md`, D22 and section 7 ("LFM3"), for him to change.

*What there is.* `make MODEL=lfm3`, beside `MODEL=1.7b`: Liquid AI's LFM3-1.7B, 13 convolution layers and 11 of attention, from the vendor's own 4-bit weights. `engine/lfm3.s` stands where `engine/transformer.s` does; the tokenizer has that model's split into pieces; `engine/matmul4.s` reads its rows with one macro different; `kernel.s` has the conversation's first token and the texts; the rest of the image is the 1.7B's. `tools/lfm3_export.py` writes the model's file from the vendor's (`make MODEL=lfm3 model`: 1,115,685,952 bytes, SHA-256 `49a943c1...4487`, made twice to the same sum). The Qwen images did not change: 0.6B `2fe4c516`, 1.7B `fde3ece8`, `RAM=8` `aef95a78` (CRC-32, the card's forms), as before.

*What holds it.* There is no oracle for this model, so the tests are of another kind (`docs/DESIGN.md`, section 7):

| Check | Result |
| --- | --- |
| The NumPy reference (`tests/lfm3_ref.py`) against llama.cpp @3ea58b1 on the vendor's file | The same 24 greedy tokens on the bench prompt; the same token ids on 254 of 255 strings (the one: a typed tag, left as text on purpose) |
| The engine against the reference, the engine's tokens fed in (`tests/lfm3_record.py --check`) | 3,863 picks in eleven recordings: 3,837 the reference's first, the other 26 within 0.21 of its largest logit (limit 0.5); the longest is 1,703 positions, past the window of 256 |
| The 4-bit kernel as LFM3 assembles it against NumPy (`tests/lfm3_kernel.py`) | 48 cases, every bit, natively and on an emulated Cortex-A76 |
| `make MODEL=lfm3 test` | Passes: 306 checks. The five prompts' tokens at 1, 2, 3, 4 and 8 threads, both kernels of the output layer; batches against a token at a time on six prompts |
| `make MODEL=lfm3 test-qemu` (KVM, 1, 4 and 7 cores) | Passes: the five prompts as boots, the console session, six conversations typed turn by turn (3,409 reply tokens, 1,703 positions in the longest), too little RAM, no model |
| `make MODEL=lfm3 test-a76` (the engine as a program on an emulated Cortex-A76) | Passes: the five prompts with both kernels of the output layer, and batches against a token at a time |
| `make MODEL=lfm3 test-serial` (the port for programs, under KVM) | Passes: eleven checks, 1,000 requests |
| The Qwen suites on the tree as it now is: `make test`, `make test-qemu` and `make test-serial`, each also with `MODEL=1.7b` | Pass. All 17 Qwen images, 13 for the Pi and 4 for QEMU, are byte for byte what the commit before builds |
| The engine against llama.cpp itself (a CPU build: 8-bit activations, as the engine's; "float activations" stood here until 20 Dec 2026, wrongly), five prompts, greedy | Three replies the same to the last token (64, 60 and 192 tokens); two part at the 35th and 31st token, where the reference has two and three logits within 0.09 of each other |

*Found on the way.*

- A fault, by comparing with the reference: a convolution layer kept its input for 16 positions and a prompt's pass wrote 48 rows before reading any back. A token at a time gave the reference's token and a batch did not. Each row's sum is now taken before the next row is kept; `tests/same.py` has the case.
- The reference cannot be the test token for token. It adds floats in another order; with 8-bit activations that now and then rounds a value to the next integer, and the logits then differ by tenths (0.38 at the most, 0.08 root mean square, after one prompt). Its own replies part from the engine's at two near ties. So the recordings are the engine's, from its plain path, and the reference is given the engine's tokens and asked how far each pick is from its own best.
- Two assumptions in `tests/qemu.py` that held for Qwen3 only. Its session expected the first prompt's reply to end by itself inside 64 tokens; LFM3's does not, and a recording that ends at its limit is now compared as far as it goes. Its boot with too little RAM took the model's size and up to 511 MiB; LFM3 starts in that (its cache is 201 MB at 2,048 positions), so it is now the first multiple of 256 MiB that holds the file: 768 MiB, 1.25 GiB and 1.25 GiB for the three models. `tests/protocol.py`'s text-mode check had the first assumption too, and the same change.

*Size.* 29,432 bytes for the card's image (CRC-32 `4b884b14`), 1,472 more than the Qwen3-1.7B's; per file under "Size".

*Not done, and not known.* It has not run on a board: no speed. Its layers are 826 MB read for each token, where Qwen3-1.7B's are 793, so a decode near that model's is what to expect and is not a measurement. The placing of the file and its copies and the cores for a decoded token are the 1.7B's, not chosen for it; there is no `RAM=8` form. Nothing was timed, so nothing in `engine/lfm3.s` is tuned: the convolution's loops are plain, and the cache is allocated for every layer though 13 have none. No card guide: a card with this model's file on it carries Liquid AI's licence terms (`NOTICE`), and `tools/mksd.sh` does not copy that licence. `make MODEL=lfm3 test-qemu-a76` was not run.

**LFM3-1.7B on the board (18 Dec 2026; D22).** Tim Ellis back, the card in the computer and then in the 16 GB board at his word. The card: LFM3's file as `model.asmbin` (the SHA-256 read back from the card is the file's), the Qwen3-1.7B's kept as `qwen17.asmbin`, the 0.6B's as `small.asmbin`. The image is the tree's, CRC-32 `4b884b14`, sent through the loader; 2,900 MHz, the board's HDMI in a KVM not switched to it.

prompt 53.74 tok/s; decode 15.43
The first parity prompt, 33 tokens in and 64 out, the second run of two (`-a2`); the model's first figure on a board, so there is nothing it is from. The Qwen3-1.7B's image in the same test on this board, earlier the same day: 55.20 and 15.68 (`-k2`, 34 tokens in).

| Run | Prompt, tok/s | Decode, tok/s | Log |
| --- | --- | --- | --- |
| First, from power on | 53.73 | 15.46 | `-a1` |
| Second | 53.74 | 15.43 | `-a2` |
| Third, before the conversations | 53.74 | 15.44 | `-a3-hw` |

*Tokens.* The five prompts in each of the three runs and the six conversations in the third are their recordings, token for token: 3,409 reply tokens over 18 turns, the longest conversation to 1,703 positions, two ending at the context's end (`ctx=140`, `ctx=128`). So the convolution layers' kept rows, the windowed layers past their 256 positions and a later turn's prompt without its first token give on the board what they give under QEMU.

*What the figure is.* A prompt is read 2.6% slower than Qwen3-1.7B's and a reply written 1.6% slower, with 4% more bytes of layers read for a token (826 MB against 793) and that model's placing and cores taken as they were. The two models' prompts are not the same tokens, so this is one model beside another and not a change timed.

*Not done.* A start by the boot loader with this image on the card (the card's `kernel_2712.img` is the loader). The 8 GB board. A screen. The port for programs on the board. Any timing of the placing, the copies or the cores for this model. A card guide, and the licence on the card.

Logs: `tests/logs/2026-12-18-pi5-16gb-lfm3-a1.log`, `-a2.log`, `-a3-hw.log`.

**LFM3-1.7B: a 4-bit kernel of its own (18 Dec 2026; D23).** Tim Ellis, at the bench with the 16 GB board: "do as you say and then proceed to properly optimise/tune the model for this board bearing in mind the CPU and neon unit, performance without quality loss as before".

prompt 93.14 tok/s, from 53.74; decode 15.69, from 15.43
The first parity prompt, 33 tokens in and 64 out: the tree's image (CRC-32 `d7cfee47`) through the loader, the model on the card, 2,900 MHz, the board's HDMI in a KVM not switched to it (`-p2-hw`). "From" is the image before this change in the same test (`-a2`).

*Where the time was.* The image before, with the counter read around each part of a pass (a scratch image, `-b1-prof`). A decoded token: the layers' matmuls 81%, the cores reading 15.6 GB/s between them, which is about what this memory gives; the output layer 17%; all else 2%. A prompt: the 4-bit kernel, at 7.3 weights a cycle a core. So a reply waits for memory and a prompt for the kernel. The prototype with the same counters (`-e1-T-prof`) had a prompt's matmuls at 14.6 weights a cycle a core.

*The question.* LFM3 went through the Qwen3-1.7B's kernel, which keeps the oracle's arithmetic. Taking a sub-block of 32 weights as one integer sum was rejected for Qwen3 on 14 Dec 2026, and LFM3 has no oracle, so it was put to him before anything was built: "Prototype and time first". With the table below: "Yes, and keep tuning on top". It is D23 in `docs/DESIGN.md`; the tag `lfm3-qwen-kernel` is the commit before.

*What was timed.* Each a scratch image through the loader, after its own run under QEMU; the first parity prompt.

| Form | Prompt, tok/s | Decode, tok/s | Log |
| --- | --- | --- | --- |
| The image before | 53.74 | 15.43 | `-a2` |
| Integer sums, every vector on the rows as they lie in the file | 80.48 | 15.67 | `-d1-blk` |
| A chunk opened with each sub-block a lane of the dot product; two vectors at a time, one accumulator each | 87.34 | 15.72 | `-d2` |
| The same, two accumulators each | 84.69 | 15.69 | `-d3` |
| Four at a time, one accumulator each | 91.25 | 15.72 | `-d4`; again 91.32, `-f2` |
| Four at a time, two accumulators | 86.26 | 15.72 | `-d5` |
| Four at a time, four accumulators | 77.61 | 15.67 | `-d6` |
| Four at a time, the four vectors' values side by side, loaded by one instruction | 85.26 | 15.62 | `-f1` |
| Eight at a time, then four, a pair, one | 87.92 | 15.71 | `-g1` |
| Four at a time, then a pair, one, written a second time | 92.06 | 15.71 | `-g2` |

More accumulators are more instructions and no shorter a wait: the core is not held by the chain of dot products. Eight at a time has 18 KB of values to four's 9.

*In the tree.* `engine/lfm3mm.s`, in the image where `engine/matmul4.s` was, with the same export; `quant_x` (`engine/matmul.s`) writes a batch's vector a second time in the order the kernel takes it, and keeps no sum of its values in this build; `engine/matmul4.s` is the file it was before LFM3. More forms were timed on the tree's kernel, with the next entry's change in (so beside 93.29 and, for the 18-token prompt, 87.38: `-k5`): a chunk of 16,384 weights for every row, 93.41 and 87.31 (`-k1`), which is what is in; of 8,192, 89.68 (`-k2`); of 32,768, 93.27 and the 18-token prompt 85.64 (`-k3`); the values loaded two registers an instruction, 83.16 (`-k4`); the conversion to a float done by a constant added and taken off, 93.55 beside 93.44 in the same pair of runs (`-l1`, `-l2`). None of the last three is in.

*Tokens.* The arithmetic is another, so the recordings are another's: `tests/lfm3_record.py` recorded them again from the engine's plain path. Two of the five prompts' replies changed (ru-utf8-64; logic-math-96, now 54 tokens where it was 60) and all six conversations. Each pick held to the reference (`--check`, 31 minutes): 3,851 picks, 3,833 the reference's first, the other 18 within 0.21 of its largest logit (before: 3,863, 3,837, 26, 0.21). Against llama.cpp on the vendor's file, two replies are the same to the last token (64 and 192 tokens) where three were; logic-math-96 parts at its 15th token, at two logits 0.01 apart. On the board the five prompts and the six conversations are those recordings token for token (3,403 reply tokens; `-p2-hw`), the conversations' decode 18.29, 18.10, 17.93, 16.80, 14.61 and 15.59 tok/s.

*The suites.* On this state: `make MODEL=lfm3 test` (306 checks; `tests/lfm3_kernel.py` 64 cases, natively and on an emulated Cortex-A76) and `make MODEL=lfm3 test-qemu` pass. Every Qwen image is byte for byte what it was: the 38 that `BOARD=`, `MODEL=`, `DISK=`, `DISPLAY=`, `RAM=8` and `EXACT=1` make were built from the commit before and from this tree and compared. The other suites ran with the next entry's change in.

*Size.* 29,240 bytes for the card's image, 192 fewer: `engine/lfm3mm.s` 2,240 where `engine/matmul4.s` was 2,452 as LFM3 assembled it, `engine/matmul.s` 12 more, and 8 where sections are aligned. Per file under "Size".

Logs: `tests/logs/2026-12-18-pi5-16gb-lfm3-b1-prof.log`, `-d1-blk.log` to `-d6-T-a4-g421.log`, `-e1-T-prof.log`, `-f1-I-g421.log`, `-f2-T-a1-g421.log`, `-g1-T8-g8421.log`, `-g2-T8-g421.log`, `-k1-ch16.log` to `-k5-tree.log`, `-l1-magic.log`, `-l2-ch16.log`, `-p2-hw.log`.

**LFM3-1.7B: a decoded token's matmuls on two cores (18 Dec 2026).** The model had the Qwen3-1.7B's three, untimed for it. Tim Ellis had said "do as you say" to timing its own.

prompt 93.28 tok/s, from 93.14; decode 16.08, from 15.69
The first parity prompt, 33 tokens in and 64 out: the tree's image (CRC-32 `7ba2b531`) through the loader, the model on the card, 2,900 MHz, the board's HDMI in a KVM not switched to it (`-p1-hw`). "From" is the image before this change in the same test (`-p2-hw`).

*What.* `ONE4L` in `board.inc`, 2: the cores that share a decoded token's layer matmuls in LFM3's image. The output layer's first pass keeps `ONE4`, 3. Three instructions in `smp.s` under `LFM3`, 12 bytes; no Qwen image has them.

*Timed.* Each an image through the loader, the scratch ones after their own run under QEMU; the first parity prompt's decode. A prompt's figure did not move with any of them.

| Kernel | A token's matmuls | The output layer's first pass | Decode, tok/s | Log |
| --- | --- | --- | --- | --- |
| Before D23 | three | three | 15.44, and 15.45 | `-c1`, `-c4` |
| Before D23 | two | two | 15.62, and 15.56 | `-c2`, `-c5` |
| Before D23 | four | four | 14.15, and 14.15 | `-c3`, `-c6` |
| D23's prototype | three | three | 15.73, and 15.72 | `-h1`, `-h3` |
| D23's prototype | two | two | 15.93, and 15.91 | `-h2`, `-h4`; 16.03 from a second writing of it, `-i5` |
| D23's prototype | two | three | 16.08, and 16.06 | `-i1`, `-i6`; 16.01, `-j2` |
| D23's prototype | two | four | 15.88 | `-i4` |
| D23's prototype | one | three | 12.22 | `-i2` |
| D23's prototype | one | two | 12.21 | `-i3` |
| The tree's kernel | two | three | 16.10, and 16.10 | `-j1`, `-j3` |

One core is short of what memory gives, two reach it, and a third or fourth takes some back.

*Where the time is now.* The tree's image with the counter read around each part (scratch images, `-m1-prof`, `-m2-prof`). A decoded token: the feed-forward's two matmuls 63%, the output layer 18%, the convolutions' and the attention's matmuls 18%, all else 2%. The layers are 826 MB read for a token and the output layer's first pass 135 MB; at the 15.6 GB/s the cores read between them that is 16.2 tokens a second, and the image gives 16.08. So a reply is at the memory's rate, and what there is left to gain for this model is in a prompt. The first prompt's 33 tokens take 354.0 ms: the feed-forward's matmul of 15,360 rows 151.9, its matmul of 7,680 weights a row 88.8, the convolutions' first 34.4, the second matmul of either kind of layer 21.2, the attention's first 14.7, the activation 16.9, the output layer 11.7, and the rest 14; quantising the vectors, which is inside the matmuls' figures, is 8.9 of them.

*Tokens.* The five prompts and the six conversations are their recordings token for token (`-p1-hw`); the conversations' decode 18.53, 18.47, 18.15, 17.01, 15.00 and 15.99 tok/s, from 18.29, 18.10, 17.93, 16.80, 14.61 and 15.59.

*The suites.* `make MODEL=lfm3 test` (306 checks), `test-qemu`, `test-serial` and `test-a76`; `make test`, `test-qemu` and `test-serial` for the 0.6B and with `MODEL=1.7b`: all pass. The 38 Qwen images are byte for byte what they were.

*Size.* 29,240 bytes for the card's image, as before: `smp.s` is 12 more and the alignment 12 less.

Logs: `tests/logs/2026-12-18-pi5-16gb-lfm3-c1-tree.log` to `-c6-one4-4.log`, `-h1-new-3cores.log` to `-h4-new-2cores.log`, `-i1-m2h3.log` to `-i6-m2h3.log`, `-j1-tree-new.log`, `-j2-m2h3.log`, `-j3-tree-new.log`, `-m1-prof.log`, `-m2-prof.log`, `-p1-hw.log`.

**LFM3-1.7B: a batch's activation in the feed-forward's matmul job (18 Dec 2026).** The third item under Tim Ellis's "Yes, and keep tuning on top", and what the profile of the entry above pointed at.

prompt 96.64 tok/s, from 93.28; decode 16.10, from 16.08
The first parity prompt, 33 tokens in and 64 out: the tree's image (CRC-32 `4ed8fe31`) through the loader, the model on the card, 2,900 MHz, the board's HDMI in a KVM not switched to it (`-s1-hw`). "From" is the image before this change in the same test (`-p1-hw`).

*What.* The feed-forward's first matrix is 15,360 rows, a gate's 7,680 and then an up's, and after it `gate = silu(gate) * up`. For a batch that was a matmul job and then, for each token, a job of its own for the activation. Now it is one job (`par_gu` and `gu_range` in `smp.s`, under `LFM3`): a core takes 16 rows of the gate, the same 16 of the up, activates them for every vector of the batch, and goes on to the next 16. The arithmetic and its order for each value are what they were; no token moved. A decoded token alone keeps the matmul and then `par_silu`.

*Why.* A batch's rows of that matmul are 2 MB a pass (15,360 rows of 33 floats) and a core's own cache is 512 KB, so an activation that comes after the matmul takes its rows back from memory, or from the three other cores when it is shared out as a job. In the profile above the activation was 16.9 ms of the first prompt's 354.0; on the calling core alone it was 11.2, and done 16 rows at a time by the core that has just written them it is what the table shows.

*Timed.* Each an image through the loader, the scratch ones after their own run under QEMU; the first parity prompt, and the 23-token and 18-token prompts where the run had them. The tree's image and the new ones were run in turn.

| Form | Prompt, tok/s | 23 tokens | 18 tokens | Decode, tok/s | Log |
| --- | --- | --- | --- | --- | --- |
| The tree before | 93.24 | 89.55 | 87.39 | 16.09 | `-r10`; 93.36 and 93.19, `-r3`, `-r5` |
| A batch's activation as one job over its tokens, not one a token | 92.96 | 89.20 | 87.27 | 16.09 | `-q2` |
| The activation on the calling core (in the build that reads the counter) | 94.68 | | | 16.03 | `-q1` |
| That, and the quantising on the calling core too (the same build) | 93.82 | | | 16.07 | `-q4` |
| The quantising alone on the calling core (the same build) | 92.19 | | | 16.07 | `-q5` |
| One job: a core's rows of the gate, all of them, its rows of the up, then their activation | 93.19 | 89.60 | 87.57 | 16.08 | `-q6` |
| One job, 64 rows at a time | 94.83 | 90.94 | 88.60 | 16.10 | `-r9` |
| One job, 32 rows at a time | 95.65 | 91.39 | 88.75 | 16.10 | `-r8` |
| One job, 16 rows at a time: the tree now | 96.63 | 91.94 | 89.28 | 16.10 | `-r7`; 96.61, `-r12` |
| One job, 8 rows at a time | 96.29 | 91.76 | 89.06 | 16.09 | `-r11`; 96.30, `-r13` |
| 32 rows at a time, and a decoded token's alone through the job as well | 95.76 | 91.54 | 89.11 | 16.06 | `-r2`; decode 16.08 and 16.07, `-r4`, `-r6`; 16.02, `-q7` |

The whole range at once is no gain: a core's part is 3,840 rows of 33 floats, which is its cache's size. A decoded token through the job was 0.01 to 0.06 slower each time, so it is not in.

*The kernel on the bench, nothing kept.* `tests/kbench.s` has a table for this model's kernel now (`make MODEL=lfm3 BOARD=rpi5 kbench`). Cycles for 128 weights and one vector at 2,900 MHz, the weights in the cache unless said (`-n1-kbench`): one vector 18.1; four 13.4; a batch of 32 at 2,048 weights a row 8.8 and at 7,680 9.9; a batch of 32 from memory 8.9 and 10.0, of 16 9.4, of 8 10.8, of 4 14.6. The loop that does the work is 8.1 cycles and opening a chunk is 21 for 128 weights, shared by the batch. Then one thing changed at a time, the batch of 32 at 2,048 and at 7,680:

| Change | 2,048 | 7,680 | Log |
| --- | --- | --- | --- |
| The tree's kernel | 8.8 | 9.9 | `-n1` |
| The loop's top on a 64-byte line | 8.8 | 9.9 | `-n8` |
| The vectors' values prefetched: a vector's own, the next one's, or inside the loop | 9.0, 9.1, 9.6 | 11.2, 12.2, 10.3 | `-n10`, `-n11`, `-n12` |
| The conversion to a float by a constant added and taken off | 9.2 | 10.2 | `-n16` |
| A row of 7,680 taken 2,048 weights at a time, so a batch's values stay in the first cache | 8.9; from memory 9.6 for 8.9 | 9.3; from memory 9.7 for 10.0 | `-n13`; 1,024 at a time, `-n14` |
| What a file with its rows already turned and signed would leave (a chunk opened by a copy) | 8.6 | 9.7 | `-n15` |

With an instruction taken out, which gives wrong sums and is there to find the time: the conversion 8.4, the multiply of the scales 8.5, the multiply-add 8.5, the clearing of the accumulators 8.7, the pointers' adds 7.8, the loads of the values 7.4 (`-n2` to `-n7`); with every vector's values at one address, 8.1 and 8.2 (`-n9`). So the 1.1 that 7,680 costs over 2,048 is a batch's values out of the first cache (276 KB for 32 vectors), and nothing tried gets it back without costing the other matmuls more. A file written for this kernel would give a prompt of 33 tokens about 2%, a batch of 8 7% and of 4 14% (from memory: 8.7 for 8.9, 10.0 for 10.8, 12.5 for 14.6); it means the model's file in another form on every card, and is not started.

A chunk of eight rows whatever the width, which at 7,680 is 61,440 weights, so that four vectors' values stay in the first cache while the rows come from the second: on the bench the batch of 32 from memory at 7,680 was 9.5 for 10.0, and at 2,048, where eight rows are what the tree has, a larger chunk is slower (9.1 for 8.9 with 65,536 weights; `-t1` to `-t5`). In an image, with 128 KiB of stack a core, and run in turn with the tree's: prompt 96.64 and 96.51 beside 96.62 and 96.58, the 18-token prompt 87.41 beside 89.29, decode 16.06 beside 16.10 (`-u1` to `-u4`). Not in.

*What is left in a prompt.* By the profile of the entry above (`-m2-prof`), of the first prompt's 354 ms the matmuls were 311, at 8.9 to 10.0 cycles for 128 weights where the loop alone is 8.1. What lies between the matmuls was 14.6: the convolution's sum 3.4, the two norms and the add after a matmul 5.3, attention 2.5, which is a job for the pool already, its heads' norms, rotation and gates 1.9, the norms before a matmul 1.5. All but attention are done a token at a time on the calling core. They read what four cores have just written, and as written they are not a job for the pool: a token's buffers are one context's pointers, moved on from token to token. Not started.

*The board stopped once.* At 13:54, in the second turn of the `edit` conversation, in a prompt of the scratch image with 32 rows at a time (`-q7-gu32`): nothing more on serial, no answer to a carriage return (`-q9-probe`, `-q10-probe`), and the watchdog did not bring the loader back, as it had after each kernel bench that day. Tim Ellis: "repowered it", and the light had been red. That image passes under QEMU and in `make MODEL=lfm3 test`. Asked whether its sibling could go to the board: "Yes, send it". After the power cycle the tree's image and five forms of the new code made 14 runs with no stop, the same conversation in three of them (`-r1` to `-r13`, `-s1-hw`). Red is the board without power, as on 16 Dec and earlier that day; it is in "Not verified".

*Tokens.* The five prompts and the six conversations are their recordings token for token (`-s1-hw`); the conversations' decode 18.56, 18.48, 18.18, 17.04, 15.00 and 16.00 tok/s, from 18.53, 18.47, 18.15, 17.01, 15.00 and 15.99.

*The suites.* `make MODEL=lfm3 test` (306 checks), `test-qemu`, `test-serial` and `test-a76` pass. The 38 Qwen images are byte for byte what they were.

*Size.* 29,496 bytes for the card's image, 256 more: `smp.s` 1,416 for 1,172, `engine/lfm3.s` 3,060 for 3,020, and 28 less where sections are aligned. The 284 bytes buy 3.6% of a prompt; no Qwen image has them. Per file under "Size".

Logs: `tests/logs/2026-12-18-pi5-16gb-lfm3-n1-kbench.log`, `-n2-kb-a-noscvtf.log` to `-n16-kb-a-magic.log`, `-q1-prof-silu1.log` to `-q7-gu32.log`, `-q9-probe.log`, `-q10-probe.log`, `-r1-tree-after-stop.log` to `-r13-guc8.log`, `-s1-hw.log`, `-t1-kb-tree0.log` to `-t5-kb-tree0.log`, `-u1-tree.log` to `-u4-ch8.log`.

**`RAM=8` for LFM3-1.7B: its image for the 8 GB board (18 Dec 2026; D24).** Tim Ellis: "can we fix the 8G pi5 version of this, if it will work?" With him at the boards, and gone as the last run finished; the 8 GB board's boot loader 2026/12/02, 2,900 MHz, the card's loader, its HDMI in a KVM not switched to it. The tag `lfm3-16gb-only` is the commit before.

prompt 97.31 tok/s, from 94.40; decode 16.09, from 10.59
The first parity prompt, 33 tokens in and 64 out, LFM3 on the 8 GB board: the image built with `RAM=8` sent to the card's loader (`-b1-ram8-hw`). "From" is the 16 GB board's image on this board, which makes no copies there (`-a2-16gb-image`).

*What is built.* `make BOARD=rpi5 MODEL=lfm3 RAM=8`, in `build/rpi5-lfm3-8gb`: D20's three constants (`board.inc`'s `RAM8`: the model at 1 GiB, a copy every 1.5 GiB, the output layer's first pass on two cores) for this model. Its file is 1,064 MiB, so the four end at 6.5 GiB. 29,496 bytes, CRC-32 `81b01883`, three bytes from the 16 GB image (`4ed8fe31`); no instruction added, nothing chosen when it runs. The Makefile takes `RAM=8` with `MODEL=1.7b` or `MODEL=lfm3` on `BOARD=rpi5` and refuses it with anything else. Every other image is the bytes it was: LFM3's seven, and the 38 Qwen images built from the commit before the tuning and from this tree.

*The card.* One he put in the computer ("a card is in. you can erase this card"). Nothing was erased: it held the loader, the Pi's settings and the Qwen3-1.7B's file, each the tree's own. That file is kept on it as `qwen17.asmbin`; LFM3's is `model.asmbin`, its SHA-256 read back from the card after a remount.

*Timed on the 8 GB board.* Each an image through the loader, three prompts, the recorded tokens in every run; the first prompt's figures. The scratch images differ from the tree's in `board.inc` only.

| On the 8 GB board, LFM3 | Prompt, tok/s | Decode, tok/s | Log |
| --- | --- | --- | --- |
| The 16 GB image: the model at 2 GiB, the third copy past the RAM, so none (`arena : 4096 MiB`) | 94.40 | 10.59 | `-a2` |
| `RAM=8` as built: a token's matmuls on two cores, the first pass on two | 97.26 | 16.09 | `-a5`; 96.94 and 16.08, `-a8`; the first run after power-on 97.29 and 16.27, `-a1` |
| The first pass on three | 97.09 | 16.07 | `-a3`; 96.81 and 16.01, `-a6` |
| The first pass on four | 97.06 | 15.97 | `-a7` |
| A token's matmuls on three, the first pass on three | 97.10 | 14.73 | `-a4` |

Two and two, which is what `RAM8` and `ONE4L` already gave. The places are the 1.7B's on that board, where a wider spacing and the 16 GB board's were timed for that model on 17 Dec; none was timed for this one.

*Tokens.* The five prompts and the six conversations are their recordings token for token (`-b1-ram8-hw`); the five prompts are in the Speed section. The conversations' decode 18.59, 18.48, 18.19, 17.04, 14.99 and 15.98 tok/s; the 16 GB board's 18.56, 18.48, 18.18, 17.04, 15.00 and 16.00. So with this model the two boards write a reply at the same rate, where the Qwen3-1.7B's is 3 to 5% slower on this one.

*The suites.* `make MODEL=lfm3 test` passes (306 checks). `test-qemu`, `test-serial` and `test-a76` are of images and programs that are byte for byte the entry above's, where they passed; `RAM=8` changes the Pi's image alone, which QEMU does not run.

*One check took 30 s longer, and why is not known.* The fifth prompt's, 57.5 s where it takes 27, in the run of the eleven and in none of the eight before it: its tokens and rates are the recording's, and the log has the whole reply and the prompt after it. The time is from the image's sending to the prompt after the reply, and the log has no clock in it. Two things would each add about that much: the model read a second time at 50 MHz, which `fat_load` does without a word when the first read fails (about 33 s more for this file), and `tests/hw.py`'s 30 s wait for the prompt's text. Neither is shown. Not looked into further: it wants the board, and he had left.

*Not done.* This image started by the boot loader from a card, from a drive, with a screen, or on the 16 GB board. The placing timed for this model. A card guide.

Logs: `tests/logs/2026-12-18-pi5-8gb-lfm3-a1-ram8.log` to `-a8-ram8.log`, `-b1-ram8-hw.log`.

**LFM3-1.7B: the model's file in the kernel's order, `.asmbin` v6 (18 Dec 2026).** Tim Ellis: "do all the LFM optimisations that enhance overall performance that do not come at a loss of quality". On the 8 GB board, his "yep" at each card step; its boot loader 2026/12/02, 2,900 MHz, the card's loader, its HDMI in a KVM not switched to it.

prompt 99.58 tok/s, from 97.28; decode 16.16, from 16.13
The first parity prompt, 33 tokens in and 64 out, LFM3 on the 8 GB board: the tree's `RAM=8` image (CRC-32 `63c1777e`) through the loader, the new file on the card (`-n2`). "From" is the image before this change on the file as it was, which the same card keeps under another name, in the same sitting (`-n1`).

| Prompt | Prompt, tok/s | From | Decode, tok/s | From |
| --- | --- | --- | --- | --- |
| phase1-cache-64 | 99.58 | 97.28 | 16.16 | 16.13 |
| en-concise-64 | 95.51 | 92.66 | 15.61 | 15.60 |
| ru-utf8-64 | 99.74 | 97.54 | 15.17 | 15.12 |
| logic-math-96 | 101.17 | 99.55 | 16.53 | 16.31 |
| think-mode-192 | 93.73 | 90.13 | 17.08 | 16.86 |

*What changed.* The file's 4-bit rows. They held the vendor's order, a byte's two halves 32 weights apart, and a batch's chunk was turned on the way to the stack so that each lane of a dot product is one sub-block: two masks, two shifts, eight zips and four subtractions for every 64 bytes. Now the exporter writes that order: 64 bytes for each four sub-blocks, byte 16i + 4l + t holding weight 8i + t of sub-block l in its low half and weight 8i + 4 + t in its high half, the high half's code with its top bit the other way, which is code - 8 as a signed number of four bits. Opening a chunk is a mask and a subtraction for the low halves and one shift for the high. One vector, which is a decoded token, opens nothing: the low halves are multiplied as they are, their sum starting at -8 times the sum of the values they meet (taken once a call, on the stack); a byte with its low half masked off is 16 (code - 8), so the high halves' sum is 16 times too large and one shift-and-add puts it right. The sums are the same integers, so every float is the same bits: the recordings are untouched, and `tests/lfm3_kernel.py` holds the new rows to NumPy as it did the old. The scales, the row length and the file's size are as they were. The version is 6, and an image refuses a file of the other version ("not a complete .asmbin v6 LFM3 model"). SHA-256 `06144ac8...012a`.

*The kernel bench, and what the Cortex-A76 said.* Cycles for 128 weights and one vector at 2,900 MHz, the tree before and after (`-z9-kb-tree0`, `-z8-kb-treeB`):

| | Before | After |
| --- | --- | --- |
| In the cache: one vector, K 2048 | 18.1 | 13.9 |
| four | 13.2 | 10.6 |
| a pair | 20.0 | 14.8 |
| 32 | 8.8 | 8.5 |
| K 7680: four; 32 | 13.8; 9.8 | 11.2; 9.5 |
| From memory: one vector, K 2048; K 7680 | 18.5; 19.0 | 13.6; 16.6 |
| 32, K 2048; the feed-forward's first; K 7680 | 8.9; 8.9; 10.0 | 8.6; 8.6; 9.7 |
| 4; 8; 16, K 2048 | 14.5; 10.8; 9.4 | 11.5; 9.5; 8.8 |

The first form written had both halves signed, which one vector opens with three shifts a register: 19.8 where the tree's loop is 18.1 (`-x3-kb-v6`). A vector shift by a constant runs on one of the core's two vector pipes, and the rest are shared out evenly whatever is waiting, so twelve shifts for 128 weights hold that pipe. With the high half taken by a mask and the divide by 16 folded into one `ssra`: 14.5 (`-x2-kb-v7`); with single loads for the paired ones, 13.4 (`-z5-kb-v9`: a pair of 16-byte registers loads at 0.7 cycles a register here, two single loads at 0.5).

*A decoded token: where the rows are asked for.* On one core the bench wanted a row's bytes asked for 12 KiB ahead, into the nearest cache (`-y1` to `-y10`). The image decodes on two cores, and that form gave 14.87 tok/s there, from 16.13 (`-d2`). Timed in the image, first prompt, decode tok/s:

| Asked for | Bytes ahead: decode |
| --- | --- |
| Not at all | 15.45 |
| Into L1 | 768: 15.23; 1,024: 15.88; 2,048: 15.11; 3,072: 15.74; 4,096: 15.33; half a row, the tree's before: 15.69; 8,192: 13.96; 12,288: 14.87; 16,384: 13.89; 24,576: 13.94 |
| Into L1, and the next row's scales | 768: 15.05; 1,024: 15.24; 1,536: 14.97 |
| Into L1 as a stream (`pldl1strm`) | 1,024: 16.06 |
| Into L2 | 1,024: 16.02; 2,048: 15.14; 3,072: 16.19; 3,584: 16.19; 4,096: 16.22; 4,608: 16.16; 5,120: 16.18; 6,144: 15.98; 8,192: 15.26; 12,288: 15.67; 16,384: 15.12 |

Kept: into L2, 4,096 bytes ahead (`PF4`), the middle of a flat stretch. Why the rest falls where it does is not known. The loop is a quarter faster than the tree's was and the reply is not: both wait for memory. A slower loop is no better (12 and 24 `nop`: 15.87 and 15.64). One core alone gives 14.78 where the tree's kernel gave 12.22, three 14.76; two stays. A chunk of one row for four vectors or eight in place of six: 16.16 and 16.21 beside 16.22.

*Where the vector lies.* One vector now reads `g_xt`, which lay wherever the link put it. As for `g_xq` (15 Dec 2026): 0x840 after a multiple of 128 KiB gave 16.00 where it had been 15.88, with 0x40, 0x1040, 0x4040, 0x8840 and 0x10840 between 15.87 and 15.97 (`-f1`, `-f2`, `-g5` to `-g8`), and in the final form 16.16 and 16.22 with it, 16.01 without (`-n2`, `-n7`, `-n3`). It costs no byte of the image.

*A batch's loops, pinned.* In the first form the prompts with an odd vector, the 33-token one and the Russian one, gained nothing while the others gained 2 to 4%; with one instruction fewer before the loops they gained too (97.27 and 99.55 for the first prompt, `-d10`, `-d11`). It is the loop that takes a batch's odd last vector, and where it starts in a 64-byte line. Each of the three loops now starts a line (`.balign 64`). The first prompt with the loops 0 to 10 instructions into the line: 99.53, 99.50, 99.58, 99.66, 99.29, 99.08, 99.05, 99.01, 99.08, 99.03, 98.93 (`-l0` to `-l10`); again at 3, 0 and 2: 99.52, 99.49, 99.60 (`-m1` to `-m3`). The bench does not show it: its table has no line that weighs an odd vector (`-k0-kb-al0` to `-k9-kb-al9`).

*Tried and left out.* A batch's sums started from the same -8 times the values' sum, in place of the subtraction when a chunk is opened: 9.2 for 8.5 on the bench, a load more for each vector (`-z2-kb-v8`). Single stores when a chunk is opened: no change (`-z6-kb-v10`). On the kernel before this change, with the file before it: the convolution's seven passes over a row as one walk, the same operations in the same order, prompt 97.22 beside 97.25 and decode 16.09 beside 16.13 (`-c1` to `-c4`), so that step waits for the row to come from the other cores' caches and not for its instructions; a batch's quantising as one job in place of a job a vector, 97.10 beside 97.25 (`-c5`, `-c6`): the wake of the cores costs nothing that shows.

*The card.* The 8 GB board's, in the computer at his word: the file as it was renamed `model.asmbi5`, the new one copied as `model.asmbin`, both sums read back from the card. Nothing erased. The image before this change, built to read the other name, is the "from" above.

*Tokens.* The five prompts and the six conversations are their recordings token for token with the tree's image (`-p1-hw`: 99.60 and 16.16 for the first prompt; the five are in the Speed section). The conversations' decode 18.85, 18.64, 18.47, 17.33, 15.03 and 16.03 tok/s; 18.59, 18.48, 18.19, 17.04, 14.99 and 15.98 before (`-b1-ram8-hw`).

*The suites.* `make MODEL=lfm3 test` (306 checks; `tests/lfm3_kernel.py` 64 cases, natively and on an emulated Cortex-A76), `test-qemu`, `test-serial` and `test-a76` pass on the new file. The 38 Qwen images are byte for byte what they were.

*Size.* 29,304 bytes for the card's image, 192 fewer: `engine/lfm3mm.s` 2,020 for 2,240 with the three loops' padding in it, and 28 more where sections are aligned.

*The bench's own bug.* `tests/kbench.s` kept 1 MiB for a line's output, and the line of 15,360 rows by 32 vectors added with LFM3's table writes 2 MiB: on the 8 GB board the bench reset there. 2 MiB now.

*Not done.* The 16 GB board: its card holds the file as it was, which this tree's image refuses, and nothing of this is timed there. The distance and the vector's address were chosen on the 8 GB board alone.

Logs: `tests/logs/2026-12-18-pi5-8gb-lfm3-x1-kb-tree0.log` to `-z9-kb-tree0.log`, `-k0-kb-al0.log` to `-k9-kb-al9.log`, `-c1.log` to `-c6.log`, `-d1.log` to `-d11.log`, `-e1.log` to `-e4.log`, `-f1.log` to `-f4.log`, `-g1.log` to `-g8.log`, `-h1.log` to `-h5.log`, `-i1.log` to `-i10.log`, `-j1.log`, `-j2.log`, `-l0.log` to `-l10.log`, `-m1.log` to `-m3.log`, `-n1.log` to `-n7.log`, `-p1-hw.log`.

**LFM3-1.7B: a batch's steps between the matmuls on every core (18 Dec 2026).** The same word of Tim Ellis's as the entry above, the same board and sitting.

prompt 99.68 tok/s, from 99.59; decode 16.21, from 16.16
The first parity prompt, 33 tokens in and 64 out, LFM3 on the 8 GB board: the tree's `RAM=8` image (CRC-32 `7017fff2`) through the loader (`-o1`). "From" is the image before this change in the same test, straight after (`-o2`).

| Prompt | Prompt, tok/s | From | Decode, tok/s | From |
| --- | --- | --- | --- | --- |
| phase1-cache-64 | 99.68 | 99.59 | 16.21 | 16.16 |
| en-concise-64 | 95.72 | 95.59 | 15.65 | 15.61 |
| ru-utf8-64 | 100.03 | 99.82 | 15.16 | 15.16 |
| logic-math-96 | 101.68 | 101.20 | 16.54 | 16.53 |
| think-mode-192 | 94.03 | 93.76 | 17.08 | 17.08 |

*What.* Between a layer's matmuls each token's row goes through a step: a norm, the heads' norms and rotation and their keys and values into the cache, the gates, the norm and the add after a matrix. The calling core did every row, one after another, moving the context's nine row pointers as it went. For a batch they are a job now (`par_rows` in `smp.s`, `each_range` in `engine/lfm3.s`): a core takes its share of the rows with a copy of the context on its own stack, whose pointers are its own to move, and forward_n's registers that a step reads, which `each` leaves on the calling core's stack. The norm and add after the second matrix and the norm before the feed-forward are one step (`r_mid`). The convolution's step stays the calling core's, row after row: a row's sum takes the rows before it from a ring that a pass is longer than. One token, which is a decoded one, is as it was. Every row's arithmetic is what it was, on whichever core.

*What it is worth.* 0.1 to 0.5% of a prompt, on every one of the five, and nothing of a reply. The profile of the entry before last had 12 ms of a 33-token prompt's 354 in these steps, which four cores were to make 3 or 4. They do not: the time is the row's bytes coming from the caches of the cores that wrote them in the matmul, and each core still has three quarters of its rows' bytes to fetch. The entry above found the same of the convolution's step, where halving the instructions changed nothing. On the kernel and file before that entry: 97.44 and 97.39 beside 97.26 (`-c7`, `-c10`, `-c8`); with a batch's quantising as one job as well, a vector then on the core that normed it, 97.34 (`-c9`), so that stays out.

*Tokens.* The five prompts and the six conversations are their recordings token for token with the tree's image (`-q1-hw`: 99.66 and 16.22 for the first prompt; the five are in the Speed section). The conversations' decode 18.86, 18.64, 18.48, 17.34, 15.03 and 16.04 tok/s.

*The suites.* `make MODEL=lfm3 test` (306 checks, which run a batch against a token at a time at 1 to 8 threads), `test-qemu`, `test-serial` and `test-a76` pass. The 38 Qwen images are byte for byte what they were.

*Size.* 29,624 bytes for the card's image, 320 more: `engine/lfm3.s` 3,284 for 3,060, `smp.s` 1,432 for 1,416, and 80 where sections are aligned. The 240 bytes buy 0.1 to 0.5% of a prompt; no Qwen image has them.

*Not done.* The 16 GB board, as the entry above.

Logs: `tests/logs/2026-12-18-pi5-8gb-lfm3-c7.log` to `-c10.log`, `-o1.log`, `-o2.log`, `-q1-hw.log`.

**LFM3-1.7B on the 8 GB board: its copies 1.5625 GiB apart (19 Dec 2026).** The same word of Tim Ellis's as the two entries above, and of the 16 GB board "do everything else first then we go bac to 16gb". The same board and sitting, past midnight.

prompt 99.82 tok/s, from 99.73; decode 16.22, from 16.16
The first parity prompt, 33 tokens in and 64 out, LFM3 on the 8 GB board: the `RAM=8` image with this gap (CRC-32 `93690c53`) through the loader (`-b1`). "From" is the tree's image before it in the same test, straight after (`-b2`).

| Prompt | Prompt, tok/s | From | Decode, tok/s | From |
| --- | --- | --- | --- | --- |
| phase1-cache-64 | 99.82 | 99.73 | 16.22 | 16.16 |
| en-concise-64 | 95.72 | 95.66 | 15.66 | 15.65 |
| ru-utf8-64 | 100.11 | 100.02 | 15.18 | 15.17 |
| logic-math-96 | 101.75 | 101.64 | 16.53 | 16.53 |
| think-mode-192 | 94.05 | 94.03 | 17.08 | 17.08 |

*What.* Where this model's file and copies lie had not been timed: its `RAM=8` image took the Qwen3-1.7B's places, the model at 1 GiB and a copy every 1.5 GiB. `COPY_GAP` under `RAM8` is now 0x64000000 for LFM3 (`board.inc`), 64 MiB more: the four at 1.0, 2.5625, 4.125 and 5.6875 GiB, and the arena after them 1,172 MiB for 1,364. One byte of the image, none added. The 1.7B's `RAM=8` image keeps 1.5 GiB and its bytes.

*The scan.* Scratch images, not kept, one or two bytes from the tree's; the five prompts each, every token its recording's. The first prompt's figures:

| Copies apart, GiB | Prompt, tok/s | Decode, tok/s | Log |
| --- | --- | --- | --- |
| 1.5, the tree's | 99.65, again 99.73 | 16.21, again 16.16 | `-a1`, `-b2` |
| 1.125 | 97.53 | 11.06 | `-a2`: a copy would lie across 4 GiB, so none is made |
| 1.25 | 97.52 | 11.06 | `-a3`: the same |
| 1.53125 | 99.66 | 16.15 | `-b3` |
| 1.546875 | 99.45 | 16.17 | `-b4` |
| 1.5625 | 99.80, again 99.82 | 16.22, again 16.22 | `-a5`, `-b1` |
| 1.59375 | 99.90 | 16.16 | `-a7` |
| 1.625 | 99.73 | 16.19 | `-a4` |
| 1.6875 | 99.98 | 16.19 | `-a6` |
| 1.5, the model 128 MiB higher | 99.60 | 16.21 | `-a8` |

1.5625 is the one place of these where nothing is lower. Its three runs (99.80, 99.82, and 99.82 in the eleven checks) lie above each of the tree's four (99.65, 99.73, and 99.66 and 99.68 on 18 Dec); over the five prompts it is 0.1% on three and the same on two, with decode the same. 1.625 and 1.6875 read every prompt faster, by 0.1 to 0.8% and 0.3 to 0.6%, and write the short replies 0.1 to 0.3% slower and the two long ones 0.4 to 0.5% faster: mixed, so left. 1.59375 writes four of the five a little slower. Why 16 MiB more or less changes anything is not known: no cache's set and no page moves by it, and by the rule of 17 Dec every place here has each stream in a GiB of its own.

*Tokens.* The five prompts and the six conversations are their recordings token for token with the tree's image (`-c1-hw`; the five are in the Speed section). The conversations' decode 18.85, 18.65, 18.47, 17.33, 15.03 and 16.03 tok/s.

*The suites.* `make MODEL=lfm3 test`, `test-qemu`, `test-serial` and `test-a76` pass; none of them builds with `RAM8`, and QEMU's image is byte for byte what it was. So are the 38 Qwen images and LFM3's 16 GB image (`fa75ea2b`).

*Not done.* The same scan on the 16 GB board, whose image keeps the 1.7B's 2 GiB. A gap wider than 1.6875 GiB, where the arena is under 788 MiB. Three copies or two.

Logs: `tests/logs/2026-12-19-pi5-8gb-lfm3-a1.log` to `-a8.log`, `-b1.log` to `-b4.log`, `-c1-hw.log`.

**LFM3-1.7B on the 16 GB board: the new file, and that board's own distance and places (19 Dec 2026).** Tim Ellis: "do everything else first then we go bac to 16gb", and of the README's row for this board "give current performance". With him at the bench, his "yep" at each step. The 16 GB board's own card in the computer: the new file as `model.asmbin` and the one it held kept as `model.asmbi5`, each its SHA-256 read back after a remount. Then that card in the 16 GB board, the serial adapter on it, 2,900 MHz, the card's loader, no display. He asked whether the SSD was needed and was told no; whether its base was on for these runs was not asked.

prompt 99.42 tok/s, from 96.61; decode 16.27, from 16.10
The first parity prompt, 33 tokens in and 64 out, LFM3 on the 16 GB board: the tree's image (CRC-32 `235caba4`) through the loader, in the eleven checks (`-d1-hw`). "From" is the image of before 18 Dec's last three changes on the file as it was, in the same sitting (`-a5`); it gave 96.64 and 16.10 on 18 Dec.

| Prompt | Prompt, tok/s | From | Decode, tok/s | From |
| --- | --- | --- | --- | --- |
| phase1-cache-64 | 99.42 | 96.61 | 16.27 | 16.10 |
| en-concise-64 | 95.63 | 91.91 | 15.71 | 15.56 |
| ru-utf8-64 | 99.80 | 96.97 | 15.23 | 15.09 |
| logic-math-96 | 101.40 | 98.98 | 16.57 | 16.30 |
| think-mode-192 | 93.94 | 89.44 | 17.15 | 16.86 |

*Step by step,* the first prompt, every run the five prompts with every token its recording's:

| On the 16 GB board | Prompt, tok/s | Decode, tok/s | Log |
| --- | --- | --- | --- |
| Before: the old image on the old file | 96.61 | 16.10 | `-a5`; 96.98 and 16.16 as the second run after power-on, `-a2` |
| The model's file in the kernel's order (`.asmbin` v6) | 98.92 | 16.17 | `-a3` |
| And a batch's steps between the matmuls on every core | 98.98, again 98.99 | 16.18, again 16.17 | `-a4`, `-a6` |
| And a reply's rows asked for 3,072 bytes ahead, not 4,096 | 99.01, again 98.99 | 16.24, again 16.25 | `-a7`, `-b4` |
| And the copies 2.375 GiB apart, not 2: the tree's | 99.48, again 99.42 | 16.26, again 16.27 | `-c4`, `-d1-hw` |

So nothing of 18 Dec's on the 8 GB board lowers anything here: each step is up at both, on all five prompts. The first run after power-on reads high on this board (99.30 and 16.37 with the image of the third row, `-a1`), so no figure here is a first run's.

*The distance.* `PF4`, how far ahead of a decoded token's loop a row's bytes are asked for, was chosen on the 8 GB board. Here, with the prompt between 98.96 and 99.02 at every one:

| Bytes ahead | 2,048 | 2,560 | 3,072 | 3,584 | 4,096 | 5,120 |
| --- | --- | --- | --- | --- | --- | --- |
| Decode, tok/s | 15.33 | 15.87 | 16.24, 16.25 | 16.16 | 16.17, 16.18 | 16.13 |
| Log | `-b2` | `-b1` | `-a7`, `-b4` | `-b3` | `-a6`, `-a4` | `-a8` |

3,072 is 0.2 to 0.5% more reply on all five prompts, twice; the 8 GB board gave 16.19 there and 16.22 at 4,096 (18 Dec). So each board's image has its own: `engine/lfm3mm.s` has 4,096 under `RAM8` and 3,072 otherwise, and the Makefile gives the engine's files `RAM8` in a `RAM=8` build, which no other of them reads. One constant of one instruction; why either board prefers its figure is not known, and 2,560 is 2% under here.

*The places.* As on the 8 GB board (the entry above), with 3,072:

| Copies apart, GiB | Prompt, tok/s | Decode, tok/s | Log |
| --- | --- | --- | --- |
| 2, the 1.7B's | 99.01, again 98.99 | 16.24, again 16.25 | `-a7`, `-b4` |
| 2.0625 | 99.00 | 16.25 | `-c1` |
| 2.125 | 99.00 | 16.23 | `-c2` |
| 2.25 | 99.34, again 99.38 | 16.26, again 16.26 | `-c3`, `-c7` |
| 2.375 | 99.48, again 99.42 | 16.26, again 16.27 | `-c4`, `-d1-hw` |
| 2.5 | 99.04 | 16.15 | `-c5` |
| 3 | 99.40 | 16.17 | `-c6` |

2.375 GiB reads the five prompts 0.4 to 1.0% faster than 2 and writes the reply 0.1 to 0.4% faster: `COPY_GAP` is 0x98000000 for LFM3 on this board (`board.inc`), the four at 2.0, 4.375, 6.75 and 9.125 GiB, the arena 5,844 MiB for 6,996. One byte of the image. The 0.6B's and the 1.7B's images keep 2 GiB and their bytes.

*Tokens.* The five prompts and the six conversations are their recordings token for token with the tree's image (`-d1-hw`; the five are in the Speed section). The conversations' decode 18.98, 18.78, 18.60, 17.44, 15.14 and 16.15 tok/s.

*The suites.* `make MODEL=lfm3 test` (306 checks), `test-qemu`, `test-serial` and `test-a76` pass with 3,072 in their builds. The 38 Qwen images and LFM3's 8 GB image (`93690c53`) are byte for byte what they were.

*Size.* 29,624 bytes, none added.

*Not done.* A gap between 2.25 and 2.5 GiB other than 2.375, or past 3. The address of the one vector's values (`g_xt`) on this board. This image started by the boot loader from a card, from a drive or with a screen.

Logs: `tests/logs/2026-12-19-pi5-16gb-lfm3-a1.log` to `-a8.log`, `-b1.log` to `-b4.log`, `-c1.log` to `-c7.log`, `-d1-hw.log`.

**LFM3-1.7B started by the boot loader: from a card on both boards, from a stick, on a screen (19 and 20 Dec 2026).** Tim Ellis, of the list of what LFM3 had not had (a start from a card on its own, a drive, a screen, a card guide): "ok ,lets do that". With him at the bench, his word at each step. Of the two things the entry above left with him: the engine's files given `RAM8` in a `RAM=8` build, "its fine"; and the NVMe base in that entry's runs, "no nvme t this time": it was not fitted, and is not here.

prompt 95.69 tok/s, from 95.63; decode 19.01, from 18.98
The 16 GB board started from its card by the boot loader, no display: the prompt of `/bench` (the second parity prompt, 23 tokens in) and the `edit` conversation's reply over its four turns (`-e1-card`). "From" is the same image through the loader in the entry above (`-d1-hw`). `/bench` here writes 98 tokens, the card's `max_tokens` being 300, so its own decode figure is not that prompt's 64-token one.

*How.* The card or the stick in the computer; the loader kept on it as `loader.img`, the tree's image as `kernel_2712.img` (the card's `235caba4`, the stick's `DISK=usb` image `91d1ed59`, the 8 GB board's `RAM=8` image `93690c53`), and `cmdline.txt` as `threads=4 max_tokens=300 print_tokens=1`; each read back against its source after a remount. A scratch script at the console, not kept: `/bench` twice, then for each of the conversations `edit`, `email` and `maths` a `/reboot`, the lines typed, every turn's tokens compared with the recording. Afterwards the loader and the tree's `cmdline.txt` put back on each, read back.

| Started from | Board | `/bench` prompt, tok/s | `/bench` decode, 98 tokens | Conversations' decode, tok/s | `/reboot` to the prompt | Log |
| --- | --- | --- | --- | --- | --- | --- |
| Its card | 16 GB | 95.69 | 15.48 | 19.01, 18.79, 18.62 | 18 s | `-e1-card` |
| A stick in a USB 3 socket, the card out | 16 GB | 95.70 | 15.48 | 19.01, 18.79, 18.61 | 13 s | `-f2-stick` |
| Its card, the `RAM=8` image | 8 GB | 95.88 | 15.39 | 18.84, 18.65, 18.46 | 19 s | `-g1-card` |

Every turn its recording's, in every row: four starts each, one from power and three by `/reboot`. Through the loader the same prompt read at 95.63 on the 16 GB board and 95.76 on the 8 GB one, and the three conversations wrote at 18.98, 18.78 and 18.60 and at 18.85, 18.65 and 18.47: the boot loader's start costs nothing and gives nothing.

*The screen.* The 16 GB board from its card, restarted with a display on HDMI0 through a KVM switched to it: `/bench` at 95.33 and 15.24 tok/s, both runs its recording's (`-e4-screen`), where without one it is 95.67 and 15.48 (`-e2-screen`, with the display not plugged in; `-e3-screen`, 95.70 and 15.50, with the KVM switched elsewhere). So a display costs this image 0.4% of a prompt and 1.6% of a reply. Tim Ellis, asked whether the screen showed the banner, the prompt and the two replies, readable and at a sensible size: "yep".

*The stick.* It held a boot loader update (`pieeprom.upd` and its `.sig`, of 16 Dec). Renamed aside on it before the Pi was started from it, `pieeprom.up_` and `pieeprom.si_`, so that the start could write nothing to the Pi; they stay so, said to Tim Ellis. The Qwen3-1.7B's file on it is its `model.asmbin` again, and LFM3's stays there as `lfm3.asmbin`. The first listener for it had given up after 30 minutes with the board not yet powered (its log held nothing and is not kept); `-f2-stick` begins at the prompt of a board already started.

*The guide.* `docs/CARD.md`, "Other ways": a row for LFM3 on each board, what its banner reads, and that a card handed on carries Liquid AI's licence as well, the card's sheet being written for Qwen3.

*Not done.* A start from an SSD (no base fitted). The 8 GB board's image from a stick or with a screen. The images built with `DISPLAY=0`. The time from power to the prompt: the moment of power-on was not recorded. The five parity prompts and the conversations `maths-think`, `trip-full` and `hash-full` from a card: they need other settings in `cmdline.txt`, a card step each. A sheet for an LFM3 card: `sdcard/README.txt` describes Qwen3.

Logs: `tests/logs/2026-12-19-pi5-16gb-lfm3-e1-card.log`, `tests/logs/2026-12-20-pi5-16gb-lfm3-e2-screen.log` to `-e4-screen.log`, `-f2-stick.log`, `tests/logs/2026-12-20-pi5-8gb-lfm3-g1-card.log`.

**An LFM3 card's own sheet, and Liquid AI's licence on it (20 Dec 2026; D25).** Told that the sheet `make card` puts on a card describes Qwen3, so that an LFM3 card says the wrong thing about its model and carries no copy of Liquid AI's licence, and that a second sheet costs one more file and a line in the card tool, Tim Ellis: "fix the second sheet". The tag `one-sheet` is the commit before. No hardware run: no image changes by a byte, and no card was written.

*What.* `sdcard/README-lfm3.txt`: the Qwen sheet's sections for this model (its banner, its speed, both boards), with the model's file named as a changed copy of Liquid AI's and how it was changed, and what the licence asks of whoever hands the card on. `make MODEL=lfm3 model` fetches the licence beside the vendor's file from the same pinned revision and checks its SHA-256 (`4d28ca14...068c`, 10,574 bytes, the same file as in the model's main repository); it is not in this tree. `tools/mksd.sh` takes `SHEET=` and `TERMS=`; `make MODEL=lfm3 ... card` passes both, refuses if the licence is not there, and the card gets it as `MODEL-LICENSE.txt`.

*Checked on this computer.* `make MODEL=lfm3 model` end to end: the licence fetched and its sum right, the model exported again to the same SHA-256. `tools/mksd.sh` into a memory-backed directory, files removed after: for LFM3 the seven small files, the sheet LFM3's, the licence the fetched one, the image the tree's; for Qwen3 the six as before and no `MODEL-LICENSE.txt`; a missing licence stops it. `make -n` shows the 0.6B's `card` command as it was.

*Not done.* An LFM3 card made by `make ... card` and started: the cards of the entry above were filled by hand with the loader kept beside the image. The licence read by anyone who knows licences: the sheet's sentence on commercial use is this project's reading of section 5.

**The LFM3 sheet's words on commercial use (20 Dec 2026).** Shown the sentence and a longer one in its place, Tim Ellis: "fine". The sheet now says that the ten million US dollars are counted over a company together with the companies that control it or that it controls (the licence's "Legal Entity"), that below the sum and for use that is not commercial the licence allows it, and that this is the project's reading and not legal advice. "Or more" stays: section 5 says "exceeding" the threshold, and the threshold is defined as that sum "or more". Left out: the non-profit clause, which adds nothing where non-commercial use is never limited, and the end of the licence on a breach (section 11). `NOTICE` and the card's table in `docs/CARD-INTERNALS.md` say the same. Text only: no image changes by a byte. Still not read by anyone who knows licences.

**An LFM3 card made by `make ... card`, started (20 Dec 2026).** Tim Ellis, of the list of what is left: "do the first point on the list - 8gb card is in". The cards before were filled by hand.

prompt 95.49 tok/s, from 95.88; decode 18.84, from 18.84
The 8 GB board started from its card by the boot loader: the prompt of `/bench` and the `edit` conversation's reply over its four turns (`-h1-makecard`). "From" is the same image on the card filled by hand (`-g1-card`). Whether a display was on the board was not asked.

*How.* The 8 GB board's card in the computer: the loader as its `kernel_2712.img`, and beside LFM3's file an older one of it and the Qwen3-1.7B's. `make BOARD=rpi5 MODEL=lfm3 RAM=8 CARD=... card` built the image (CRC-32 `93690c53`, the one the suites passed) and wrote the eight files; each read back the same as its source after a remount, and the two other model files are as they were. Then `cmdline.txt` was changed by hand to `threads=4 max_tokens=300 print_tokens=1`, since the card's own `threads=4` prints no tokens to compare. The card in the 8 GB Pi, no stick, the serial adapter on it; powered on by Tim Ellis. The scratch script of the entry above: `/bench` three times, then `edit`, `email` and `maths` with a `/reboot` before each.

*Result.* All fifteen generations are the recording's. `/bench` 95.49 and 15.37 tok/s (98 tokens); the conversations 18.84, 18.64 and 18.45 where the hand-filled card gave 18.84, 18.65 and 18.46; 19 s from `/reboot` to the prompt. The banner: 2,900 MHz, four cores, the arena 1,172 MiB, the model 1,064 MiB and 24 layers.

*A wrong report first.* The script said that every generation differed. It had been started without `REFS=lfm3` and held them to the Qwen3-0.6B's recordings. The log was compared again with LFM3's on the computer, with the test's own functions: every `/bench` and every turn matches, and the lines typed are the same for both models. The board was not run a second time.

*Left so.* The card stays as made, with that `cmdline.txt`: it starts LFM3 by itself and no longer holds the loader.

Log: `tests/logs/2026-12-20-pi5-8gb-lfm3-h1-makecard.log`.

**LFM3's output layer quantised a second time: what it does to the logits (20 Dec 2026).** Tim Ellis, of that point on the list of what is left: "does it affect quliaty? other side effects?" D22 had it as not measured apart. On the computer, no board.

*What it is.* The vendor's file holds the embedding, which is also the output layer, as Q6_K: 6.6 bits a weight. `tools/lfm3_export.py` rounds those values to Q8_0 rows, 8 bits and a scale for each 32, which `engine/matmul.s` and `engine/head2.s` read as they are.

*How.* A scratch script, not kept, with `tests/lfm3_ref.py`: the model as shipped, and a second one whose embedding is the vendor's Q6_K values as floats, every layer shared. Both were fed the recorded tokens of the five parity prompts, 438 picks. At each pick: the shipped model's logits; the logits of the vendor's rows on the shipped model's own state, which is the output layer alone; and the second model's, which has the vendor's values as its embedding too and its own state.

| | Picks with another first | Largest difference of a logit | Root mean square |
| --- | --- | --- | --- |
| The output layer alone, the same state | 0 of 438 | 0.07 | 0.010 |
| The embedding as well | 5 of 438 | 0.84 | 0.059 |

The weights: 254,550,122 of 262,144,000 differ from the vendor's, by 0.55% of the weights' root mean square overall, 0.86% in the worst row and 0.0010 at the most, where the largest weight is 0.27. Of the recorded tokens, 5 are not the shipped model's first and 6 not the second model's, the furthest 0.09 and 0.21 behind: neither is nearer to them. The five with another first are close calls, as those between the engine and its reference are (0.38 at the most there, `docs/DESIGN.md`, section 7).

*So.* Nearly all of it comes in through the embedding and the 24 layers after it, not through the output layer's own pass. A reply can take other words from a close call on. Whether a reader would find such a reply worse was not measured: no benchmark of answers was run.

*Other effects.* The file is 63 MB larger than with the layer at 6.6 bits (278.5 MB against 215). No code: the 8-bit kernel and the two passes are the ones there were. The vendor's values kept exactly would need rows and a kernel of their own for this layer; not built, not timed. It is one of the things that part the engine's replies from llama.cpp's on three of the five prompts. The file is a changed copy under the model's licence, as the card's sheet says.

Log: `tests/logs/2026-12-20-host-lfm3-outq.log` (a line a pick, the weights, a line a prompt).

**LFM3's 8-bit activations: what they do to the logits (20 Dec 2026).** Tim Ellis, of that point on the list: "info about 8-bit activations". On the computer, no board; the method of the entry above.

*What they are.* Before each matmul the vector going in is rounded to whole numbers from -127 to 127, with a scale for each 32 values (`quant_x`). Upstream's engine does so for Qwen3, and llama.cpp on a CPU does so for 4-bit weights. With them a row is integer dot products: the 4-bit kernel's exact sums of 32 (D23) and the output layer's two passes rest on it.

*How.* `tests/lfm3_ref.py` three times over the same layers, fed the recorded tokens of the five parity prompts, 438 picks: as shipped; with the rounding left out, the vector a float; and with that and the vendor's Q6_K values as the embedding, which is the vendor's file computed in floats.

| Against the model as shipped | Picks with another first | Largest difference of a logit | Root mean square |
| --- | --- | --- | --- |
| Float activations | 4 of 438 | 0.75 | 0.044 |
| Float activations and the vendor's embedding | 3 of 438 | 0.65 | 0.045 |

At the four picks the shipped model's two best logits lay 0.001, 0.008, 0.008 and 0.088 apart; at the three, the first three of those. Of the engine's recorded tokens, 1 is not the float model's first and 2 are not the last model's, the furthest 0.03 behind.

*So.* The rounding and the output layer's second quantisation together, against the vendor's file in floats, change 3 picks of 438, each a tie to within 0.01 of a logit. A reply can take other words from such a tie on. Whether a reader would find it worse was not measured.

*Other effects.* The reference's order of adding moves a rounded value now and then, so the recordings are the engine's own (`docs/DESIGN.md`, section 7). Float activations would need a float kernel for the 4-bit rows; not built, not timed.

*A wrong sentence, put right the same day.* This entry, D22 and section 7 said that llama.cpp keeps the vector as floats. It does not on a CPU. Read in the source the reference was built from (ggml-org/llama.cpp at 3ea58b1, `ggml/src/ggml-cpu/`): the matmul turns its input into the weight type's `vec_dot_type`, which for Q4_0 is Q8_0 (`quantize_row_q8_0`: the largest of 32 over 127 as the scale, each value rounded to the nearest whole number, the scale stored as a 16-bit float) and for Q6_K is Q8_K (blocks of 256); its dot product adds a block's 32 products as integers and scales once, as `engine/lfm3mm.s` does (D23). The build compared against was for the CPU alone (`GGML_CUDA` and `GGML_VULKAN` off). A build for a graphics card multiplies floats. So:

- The rounding is the reference's own on a CPU, and not a choice of this image's. The table's first row is against a float model that llama.cpp computes only on a graphics card.
- The engine's replies are still llama.cpp's to the last token on two of the five prompts only (`docs/DESIGN.md`, section 7). What parts them is where the two differ, and which of these does it was not measured: the vector's scale (32 bits here, 16 there), the output layer (Q8_0 rows and blocks of 32 here, the file's Q6_K and blocks of 256 there; the entry above), and the order in which floats are added.

Log: `tests/logs/2026-12-20-host-lfm3-act8.log`.

**LFM3 on the 8 GB board with a screen (20 Dec 2026).** Tim Ellis, of the list of what is left: "do 8gb with screen. changing kvm in 3 seconds."

prompt 95.14 tok/s, from 95.49; decode 15.14, from 15.37
`/bench` on the 8 GB board from its card, the first after a restart with the KVM switched to the board (`-i1-screen`). "From" is the same image on the same card that morning (`-h1-makecard`), where a display was not asked about. Nothing was changed: the difference is the screen's.

*How.* The board as the entry of the card left it: its card in it with the `RAM=8` image as `kernel_2712.img` (CRC-32 `93690c53`), no stick, the serial adapter on it, powered. `/reboot` typed at the console and `/bench` twice (`-i1-screen`); a second `/reboot` with the time of each stage taken on the computer (`-i2-screen-restart`); `/bench` twice more (`-i3-screen`). The scratch script of the entries above, with `REFS=lfm3`.

*Result.* The four generations are the recording's, 98 tokens each: 95.14 and 15.14, 95.07 and 15.13, 95.12 and 15.14, 95.05 and 15.13 tok/s. Against the morning's 95.49 and 15.37 a screen costs this image 0.4% of a prompt and 1.5% of a reply, as on the 16 GB board (0.4% and 1.6%). The serial line does not say whether a display is there. Tim Ellis, asked whether the screen showed the banner, the prompt and the replies, readable and at a sensible size: "yep".

*The first restart waited.* 139 s from the script's start to the prompt, where the second took 18.9 s: the boot loader's first line after 0.9 s, its second stage at 4.3, `config.txt` read at 5.2, the firmware's first line (BL31) at 5.9, the banner and the prompt at 18.9. The first log has no times of the computer's in it; the boot loader's own stamps in it run to 5.19 s as in the second, so the wait came after `config.txt` was read: in what the boot loader does then, or in the image before its banner. Tim Ellis, asked whether the KVM was on the board before that restart or switched during it: "maybe i switched it a couple of times as there were massive delays of nothing happening". Not reproduced and not looked into: whether a start waits when the KVM is switched during it, and where.

*Not done.* A run the same hour with the KVM known to point elsewhere. The 8 GB board from a stick. The conversations with a screen.

*Read afterwards, in `drivers.s`.* The image does not wait on a display. The firmware finds it before the image starts, and `fb_init` asks the firmware three things through the mailbox; each wait there ends after 16,777,216 polls at the latest, and how long a poll takes was not measured. So the two minutes were the boot loader's before it started the image, or those bounds reached; which, is not known.

Logs: `tests/logs/2026-12-20-pi5-8gb-lfm3-i1-screen.log`, `-i2-screen-restart.log`, `-i3-screen.log`.

**What parts LFM3's replies from llama.cpp's (20 Dec 2026).** Tim Ellis, told what the 8-bit activations do: "if this changes the output we dont do it. does it?"; and, leaving for a while: "do what you can from the list without me - remember performance but not at a loss of quality". Left on the list: which of three differences parts three of the five replies from llama.cpp's. On the computer, no board.

*llama.cpp against itself.* The build of 18 Dec (this computer's own features: SVE, i8mm) and a second one for the Cortex-A76's (`-DGGML_NATIVE=OFF -DGGML_CPU_ARM_ARCH=armv8.2-a+dotprod+fp16`, in the reference folder), each fed the engine's recorded tokens of the five parity prompts, the prompt as one batch and a token at a time, with 8 threads (one prompt with 3 as well): the logits at all 438 picks are the same byte for byte in every case. So llama.cpp's output does not hang on the build or the batch here, and it could be an oracle for this model: D22 said there was none whose arithmetic could be repeated. Of the engine's recorded tokens 4 of 438 are not llama.cpp's first, 0.08 behind at the most: the three partings known (the 35th, 31st and 15th token) and one more further on in a reply that had parted.

*The NumPy model four ways*, the same tokens fed in, each pick's logits against llama.cpp's:

| The NumPy model | Picks with another first than llama.cpp | Largest difference of a logit | Root mean square |
| --- | --- | --- | --- |
| As shipped | 4 of 438 | 0.87 | 0.060 |
| The vendor's Q6_K values as embedding and output layer | 7 | 0.65 | 0.060 |
| llama.cpp's rounding of a vector (the scale a 16-bit float) | 4 | 0.83 | 0.060 |
| Both, and llama.cpp's Q8_K before the output layer | 6 | 0.73 | 0.061 |

*So.* None of the three is what parts them. With the vendor's values and llama.cpp's rounding the model is no nearer llama.cpp than as shipped: every form lies 0.06 from it, which is what the order of the float operations alone does once a rounded value falls the other way (section 7 of `docs/DESIGN.md` has 0.08 between the engine and this model, which differ in nothing else). The output layer's second quantisation moves the logits by as much (0.059, the entry of that name) and taking it out buys no pick. The replies would be llama.cpp's only if its arithmetic were repeated operation for operation, as the Qwen images repeat their oracle's: its rounding and 16-bit scales, one running sum a row in the order of the blocks, Q6_K and Q8_K at the output layer, its exponential, its norms. That is a rule 8 for LFM3 and Tim Ellis's to decide; what it costs a prompt and a reply cannot be known without the board.

*Not done.* Nothing built: no image, no source and no recording is changed. The NumPy model is not llama.cpp to the bit in any of the four forms (it multiplies floats where llama.cpp adds a block's products as integers), so the table says what these differences do in it, not that an exact repeat is out of reach. llama.cpp on a Pi itself, or on a CPU that is not Arm: not run.

Log: `tests/logs/2026-12-20-host-lfm3-llama.log` (llama.cpp against itself and the recording; a line a pick for the four forms, then the sums).

**LFM3 with llama.cpp's arithmetic, on a branch (20 Dec 2026; D26).** Tim Ellis, told that the replies would be llama.cpp's only if its arithmetic were repeated operation for operation: "try to match the llama.cpp arithmatic operation in a fork. report to me at the end results and performance so i can choose to merge it or not." While it was written: "that doesnt mean it has to be an exact copy if there is performance in the bag - output matters"; and that the image be tuned hard on the Pi afterwards, "ensuring output matches". The branch is `lfm3-llama-oracle`, from the tag `lfm3-own-arithmetic`. It is not merged; that is his to choose. On the computer, no board.

*The oracle.* llama.cpp (ggml-org/llama.cpp@3ea58b1) on the vendor's `LFM3-1.7B-QAD-Q4_0.gguf`, on a CPU alone, as GCC 13.3 builds it with `-DGGML_NATIVE=OFF -DGGML_CPU_ARM_ARCH=armv8.2-a+dotprod+fp16`, with glibc 2.39, 4 threads, a context and a batch of 2,048 and the default 512 a step; a turn's prompt one call, every token after it a call of its own; greedy. Three of these are in the numbers and not only in the speed. The compiler: GCC fuses three of a convolution's seven products and the product in the output layer's rounding, and another compiler need not. The C library: the gate's exponential is glibc's `expf` and the rotations are its `sinf` and `cosf`. The threads: from position 256 on llama.cpp splits a single token's attention into as many parts as it has threads and joins them, so 4 threads give other bits than 3 there (below 256, and in a prompt, the count does not matter, which is why the entry before saw none). `tests/lfm3_oracle.c` is the program that runs it, linked against that build; it is C, a host test tool as the Qwen oracle is, and no part of the image.

*What the engine does now.* Activations as llama.cpp's Q8_0: a scale for each 32 values, kept as a 16-bit float, and its rounding. A 4-bit row as the integer sum of each 32 weights times the product of the two scales, added in one fused chain in the order of the blocks (D23's block sums, in llama.cpp's order). The norm with its sum in doubles in order. The convolution's products as GCC leaves them. The activation with llama.cpp's vector exponential, the gate with glibc's `expf`, both rewritten in `engine/lfm3x.s`. The rotations from a table in the model's file, which the exporter makes with glibc's `sinf` and `cosf` rewritten in NumPy (8,192 positions for each of the two bases, 8,388,608 bytes; the image has neither function). Keys and values kept as 16-bit floats, as llama.cpp keeps them, and attention in its three forms: in tiles of 64 where a step has 64 tokens or more, in one pass where it has fewer and for a single token below position 256, in four parts joined for a single token from there. The embedding and the output layer the vendor's Q6_K values, the vector before the output layer llama.cpp's Q8_K. The model's file is `.asmbin` v7, 1,126,122,560 bytes (v6 was 1,115,685,952), SHA-256 `ac7b15a0...4ea2`; every weight is the vendor's, in the kernel's order. A card made for `main` has the v6 file and does not start this image, and the other way round: the header's version is checked.

*Where it is not a copy.* The output layer for a greedy pick is `engine/head2.s`'s two stages (D12) again: a first pass over a coarse copy with limits that cannot be wrong, then llama.cpp's exact sum for the rows the limits leave, which gives its largest logit, the same float in the same place. With sampling every row is llama.cpp's sum. A batch's rows go four vectors at a time and the cores share rows their own way; neither moves a bit, since a row's chain is the same chain.

*Result.* Every logit is llama.cpp's, bit for bit: the five prompts at 1, 3 and 4 threads (445 sets of 128,000 logits at each), and the six conversations at 4 threads (3,819 sets; the longest reaches position 1,700). The five prompts' reply bytes and tokens are llama.cpp's at 1, 2, 3, 4 and 8 threads through the two stages. Under QEMU the image gives llama.cpp's tokens for the five prompts at 1, 4 and 7 cores, the console session and the six conversations (3,410 reply tokens). The routines one by one, 144 cases against a NumPy model of llama.cpp's arithmetic, natively and under an emulated Cortex-A76; the five prompts' logits under that emulation as well. The port's protocol suite passes. The recordings in `tests/expected/lfm3/` are llama.cpp's now, with a SHA-256 over a number for each set of logits. Three of the five prompts' replies are other replies than `main`'s, as the entry before said they would be: the 35th, 31st and 15th token.

*Qwen.* `tests/kt.s`, `tests/run.s`, `engine/head2.s`, `engine/math.s`, `smp.s`, `kernel.s` and the `Makefile` are shared. All 44 Qwen images are the same bytes as `main`'s, and both models' suites pass.

*Size.* 31,336 bytes for a card, 1,712 more than `main`'s 29,624 ("Size" has the files and what the bytes are).

*What goes.* The NumPy model of the whole network (`tests/lfm3_ref.py`) and the check of a batch against a token at a time: llama.cpp is the reference, and its batch and its single token differ by design from position 256. `make MODEL=lfm3 kbench` builds again (`tests/kbench.s` without `engine/matmul.s` there).

*Not done.* No board has run it, so its speed is not known and this entry has none. The single-vector kernel is one chain a row, which a core cannot overlap with itself as it did four sums; attention's exponential is a call a cell; a sampled token takes all 128,000 exact rows. What that costs, and what tuning gives back with the output held, is the board's to say. llama.cpp built by another compiler, with another C library or with another count of threads is not this oracle, and was not compared.

Log: `tests/logs/2026-12-20-host-lfm3-oracle.log` (the four suites on the branch, and the Qwen suites and images with the shared files' edits).

**LFM3 with llama.cpp's arithmetic, tuned on the 8 GB board (20 Dec 2026; D26).** Tim Ellis, of the branch once it gave llama.cpp's logits: that it be tuned hard on the Pi, "ensuring output matches"; "remember its the pi 5 that matters not the host"; and, shown that its prompt was slower than `main`'s, "do everything to bring it back and surpass main without losing quality". Still the branch `lfm3-llama-oracle`, not merged.

```
prompt 111.65 tok/s, from 99.82; decode 16.41, from 16.22
```

The first parity prompt, 33 tokens in and 64 out: the branch's `RAM=8` image on the 8 GB board, sent through the loader, the model read from the card, no display (`tests/logs/2026-12-20-pi5-8gb-lfm3-m1-hw.log`). "From" is `main`'s image in the same test on that board (`tests/logs/2026-12-19-pi5-8gb-lfm3-c1-hw.log`; this day again 99.80 and 16.20, `-j1-main.log`). The branch as first committed gave 87.42 and 16.25 (`-j2-oracle.log`). Every token of every reply here is llama.cpp's recording, which each run checks; no arithmetic was changed.

*The eleven checks*, `main`'s image (19 Dec) and the branch's (`-m1-hw.log`), tok/s:

| Check | Prompt, `main` | Prompt, branch | Decode, `main` | Decode, branch |
| --- | --- | --- | --- | --- |
| phase1-cache-64 | 99.82 | 111.65 | 16.22 | 16.41 |
| en-concise-64 | 95.76 | 105.67 | 15.66 | 15.80 |
| ru-utf8-64 | 100.12 | 111.91 | 15.17 | 15.56 |
| logic-math-96 | 101.83 | 111.21 | 16.54 | 16.73 |
| think-mode-192 | 94.08 | 96.48 | 17.08 | 17.35 |
| edit, 4 turns | | | 18.85 | 19.53 |
| email, 4 turns | | | 18.65 | 18.93 |
| maths, 4 turns | | | 18.47 | 18.24 |
| maths-think, 4 turns, to position 1,703 | | | 17.33 | 17.94 |
| trip-full | | | 15.03 | 15.26 |
| hash-full | | | 16.03 | 16.18 |

A row compares two replies, not one: three of the five prompts' and the conversations' texts are llama.cpp's and not `main`'s. That is what `maths` shows. With a timer round each kind of job (`-n1-times-maths.log` the branch, `-n2-main-times-maths.log` `main`), its first turn, where both write the same tokens in the same passes, takes the branch less in every kind but one: the layers' rows for one vector 4,959 ms against 5,007, for a token with its guesses 1,280 against 1,328, attention 80 against 108, the rounding of vectors 33 against 43, the output layer's first pass 1,359 both; the coarse copy's making, once a start, is 464 against 450. From the second turn the replies part, and llama.cpp's has fewer passes in which a guess is taken (1,751 such jobs against 2,039 in that turn) and so more passes a token. A job costs the same or less: 517 µs against 516 for one vector, 1,453 against 1,490 with guesses.

*What was changed*, each timed on the board; first parity prompt, and the longest conversation's decode over its four turns:

| Step | Prompt | Decode | maths-think | Log |
| --- | --- | --- | --- | --- |
| `main` | 99.80 | 16.20 | 17.33 | `-j1-main`, `-j8-main-long` |
| The branch as committed | 87.42 | 16.25 | | `-j2-oracle` |
| A batch four vectors at a time with a lane a vector, two rows a pass, a subtraction for the conversion | 110.67 | 16.19 | | `-j6-batch2` |
| The four vectors written together by `quant_x`, so nothing is turned round; the pair's path gone | 111.61 | 16.21 | 16.39 | `-j7-batch3`, `-j9-batch3-long` |
| A decoded token's attention on the pool | 111.54 | 16.25 | 17.21 | `-j10-attnpool` |
| Two to four vectors on the rows as they lie, two rows a pass (`rows4d`) | 112.25 | 16.31 | 17.36 | `-j15-direct-times` |
| Those on three cores (`ONE4D`) | 112.37 | 16.41 | 17.87 | `-j17-guess-on-3` |
| The tree's image, with a subtraction for one vector's conversion too | 111.65 | 16.41 | 17.94 | `-m1-hw` |

The rows from `-j15` to `-j17` are of an image with the timer in it; the last is the tree's.

*The kernel alone* (`make MODEL=lfm3 RAM=8 kbench`, cycles for 128 weights and a vector at 2.9 GHz): the first eight from the cache, the rest from memory (2,048 by 32 from memory is timed over 6,144 rows and over 15,360, which agree to 0.1; the first is shown).

| K, vectors | 2,048, 1 | 7,680, 1 | 2,048, 4 | 2,048, 2 | 2,048, 32 | 2,048, 33 | 7,680, 4 | 7,680, 32 | 2,048, 1 | 7,680, 1 | 2,048, 32 | 7,680, 32 | 2,048, 4 | 2,048, 8 | 2,048, 16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `main` (`-j3-kbench-main`) | 13.9 | 15.1 | 10.8 | 15.3 | 8.5 | 8.5 | 11.4 | 9.5 | 15.5 | 17.0 | 8.6 | 9.7 | 11.7 | 9.5 | 8.8 |
| As committed (`-k1-kbench-committed`) | 17.7 | 18.9 | 12.3 | 19.0 | 10.0 | 10.1 | 14.1 | 11.5 | 21.4 | 21.5 | 10.2 | 11.6 | 13.1 | 11.0 | 10.3 |
| Now (`-k12-kbench-one-magic`) | 17.5 | 18.7 | 8.1 | 16.0 | 7.3 | 7.5 | 8.8 | 8.5 | 21.3 | 21.2 | 7.4 | 8.6 | 8.1 | 8.6 | 7.7 |

One vector is still a quarter more arithmetic than `main`'s four sums (17.5 against 13.9), and a reply does not show it: a decoded token waits for memory on two cores, and its job takes the same time in both images (above).

*What the core does* (`-k4-kbench-ops`, cycles an instruction when many are in flight): a dot product 0.5, with a sixteen or with one element; a conversion of four lanes 2, and of 16-bit floats to 32-bit 2; a load of one register 0.54 and of a pair 1.4; a move of a lane, an interleave and a product by an element 0.5. So the conversion became a subtraction (the sum starts at the bits of 2^23 + 2^15, and that number is subtracted as a float), and pairs of loads became single loads. Builds of the batch's loop with parts left out (`-k5-kbench-diag-x1` to `-x3`) showed its loads, not its chains of dot products, to be what bounds it, which is why two rows share them.

*Tried and not kept.* Two rows a pass for one vector: 20.6 cycles against 17.7, the first prompt's reply at 15.84 (`-j4-kbench-tworow`, `-j5-tworow`). A second accumulator for a batch, and a chunk of 32,768 weights: nothing (`-k3-kbench-lanevec-split`, `-k8-kbench-diag-c7`). Two to four vectors on two cores: their jobs 3,990 ms a turn against 3,777 on three (`-j16-guess-on-2`, `-j16-guess-on-3`). One vector on three cores: 14.87 (`-j18-one-on-3`). The distance a reply's rows are asked for ahead, the first prompt's decode: 2,048 15.46, 3,072 16.46, 4,096 16.41, 5,120 16.22, 8,192 15.78 (`-j19-pf2048`, `-j20-pf3072`, `-j20-pf4096`, `-j20-pf5120`, `-j19-pf8192`); 4,096 stays, 3,072 being within what two runs differ by. One vector's running sum as whole registers, and with its chain cut for a diagnosis: no faster, so its chain is not what bounds it (`-k14-kbench-one-qform`, `-k13-kbench-diag-one-nochain`).

*Checks.* `make MODEL=lfm3 test`, `test-qemu`, `test-serial` and `test-a76` pass on the tree; all 44 Qwen images are the bytes they were, and both Qwen models' `make test` pass with the shared test driver's edit (`tests/logs/2026-12-20-host-lfm3-tuned.log`). The image that ran the eleven checks is the tree's (32,200 bytes, CRC-32 488e794e).

*Size.* 32,200 bytes for a card, 864 more than the branch's first commit and 2,576 more than `main`'s 29,624: `engine/lfm3mm.s` 856 more (3,312), `smp.s` 4 more, 4 where the sections are aligned.

*Two of the changes are not llama.cpp's arithmetic.* A decoded token's attention on the pool and three cores for a token with its guesses are in `smp.s` and would build for `main`'s kernel as well; they were not timed there. The longest conversation was at 16.39 before them, 17.21 with the first and, the rows as they lie between at 17.36, 17.87 with the second.

*Not done.* The 16 GB board has not run the branch: its card has the v6 file, and what was tuned here is not timed there. The image started by the boot loader from a card, a display, a stick. One vector's kernel in the cache: 17.5 cycles where a count of its instructions on the core's two vector pipes gives about 14.5, and what holds it is not found. The left-over vector of a batch two rows a pass. Attention's cost a cell at long positions (a tenth of a turn's time at position 1,700).

Logs: `tests/logs/2026-12-20-pi5-8gb-lfm3-j1-main.log` to `-j20-pf5120.log`, `-k1-kbench-committed.log` to `-k14-kbench-one-qform.log`, `-m1-hw.log`, `-n1-times-maths.log`, `-n2-main-times-maths.log`.

**LFM3's llama.cpp arithmetic merged (20 Dec 2026; D26).** Tim Ellis, given the results and the 8 GB board's speeds (the entry before): "merge it, push, then tell me how to set you up to fix 16gb. update the readme and stuff with new benchmarks". `main` is the branch's last commit, by a fast-forward; the tag `lfm3-own-arithmetic` is the commit before it.

*With it.* The README's table and paragraph, "Speed", "Verified" and "Not verified" here, D26 and section 11 in `docs/DESIGN.md`, the card guide and its sheet say what the image is now. The 8 GB board's figures are the image's. The 16 GB board's are still the image before D26's, in the README and in "Speed": that board has not run this one.

*Found on the way.* `make MODEL=lfm3 model` checked the exported file against the v6 file's sum, so it ended in an error with the right file written: the `Makefile` has the v7 file's now (SHA-256 `ac7b15a0...4ea2`, 1,126,122,560 bytes; exported again to another place and compared), and so has `docs/CARD-INTERNALS.md`. The banner's line reads `model : 1073 MiB` with that file, which the card guide and the card's sheet now say.

*Not done.* The 16 GB board: the eleven checks with its image, its timings, and what was tuned on the 8 GB board timed there. Either board started by the boot loader with this image, from a card or a stick, and with a display.

**LFM3 with llama.cpp's arithmetic on the 16 GB board (20 Dec 2026; D26).** The merged image had run on the 8 GB board alone. The 16 GB board's card got the v7 file as `model.asmbin` (SHA-256 `ac7b15a0...4ea2`, read back from the card), the v6 file kept as `model.asmbi6`; its `kernel_2712.img` was the loader already.

```
prompt 111.95 tok/s, from 99.42; decode 16.59, from 16.27
```

The first parity prompt, 33 tokens in and 64 out: the tree's image (`make BOARD=rpi5 MODEL=lfm3`, 32,200 bytes, CRC-32 8b2c6056) on the 16 GB board, sent through the loader, the model read from the card, no display, a warm run (`tests/logs/2026-12-20-pi5-16gb-lfm3-q1-five-warm.log`). "From" is the image before D26 in the same test on that board (`tests/logs/2026-12-19-pi5-16gb-lfm3-d1-hw.log`).

*The eleven checks* match llama.cpp's recordings, every token (`-o1-hw.log`). That run was the second after power-on, when this board reads high: its first prompt gave 112.40 and 16.75. The five prompts below are the warm run's, the conversations that run's; tok/s, the image before D26 (19 Dec) and the image now:

| Check | Prompt, before | Prompt, now | Decode, before | Decode, now |
| --- | --- | --- | --- | --- |
| phase1-cache-64 | 99.42 | 111.95 | 16.27 | 16.59 |
| en-concise-64 | 95.63 | 106.19 | 15.71 | 15.89 |
| ru-utf8-64 | 99.80 | 112.29 | 15.23 | 15.66 |
| logic-math-96 | 101.40 | 111.44 | 16.57 | 16.99 |
| think-mode-192 | 93.94 | 97.22 | 17.15 | 17.80 |
| edit, 4 turns | | | 18.98 | 20.12 |
| email, 4 turns | | | 18.78 | 19.28 |
| maths, 4 turns | | | 18.60 | 18.81 |
| maths-think, 4 turns | | | 17.44 | 18.55 |
| trip-full | | | 15.14 | 15.35 |
| hash-full | | | 16.15 | 16.30 |

A row compares two replies, as on the 8 GB board; here none is lower.

*What was tuned on the 8 GB board, timed here.* One constant changed at a time, each image booted under QEMU first; the first parity prompt and the longest conversation's decode:

| Image | Prompt | Decode | maths-think | Log |
| --- | --- | --- | --- | --- |
| The tree's | 111.99, again 111.94 | 16.56, again 16.57 | 18.54, again 18.55 | `-p1-tree`, `-p8-tree` |
| Two to four vectors on four cores (`ONE4D` 4) | 112.00 | 16.43 | 17.83 | `-p2-guess-on-4` |
| On two | 112.02 | 16.32 | 17.20 | `-p3-guess-on-2` |
| A decoded token's attention on the calling core | 112.06 | 16.52 | 17.55 | `-p4-attn-own-core` |
| A reply's rows asked for 4,096 ahead, the 8 GB board's distance | 111.96 | 16.51 | 18.40 | `-p7-pf4096` |

Nothing changes: three cores, the pool, and this board's own 3,072 are the best here as well. Two more runs of the script were thrown away and run again as `-p7` and `-p8`: it had not rebuilt after putting a file back, so both were one image and neither what its name said.

*With it.* The README's 16 GB row and paragraph, "Speed", "Verified" and "Not verified", D26's last sentence, `ONE4D`'s comment in `board.inc` (no byte of an image changes) and the card's sheet.

*Not done.* Either board started by the boot loader with this image, from a card or a stick, and with a display.

Logs: `tests/logs/2026-12-20-pi5-16gb-lfm3-o0-warmup.log`, `-o1-hw.log`, `-p1-tree.log` to `-p4-attn-own-core.log`, `-p7-pf4096.log`, `-p8-tree.log`, `-q1-five-warm.log`.

**LFM3 with llama.cpp's arithmetic started by the boot loader, both boards (20 Dec 2026; D26).** The merged image had run through the loader only. Each bench card and the stick got the image as `kernel_2712.img` (the loader kept beside it as `loader.img`) and the v7 file as `model.asmbin`; `cmdline.txt` is `threads=4`, as a card has it. The 8 GB board's card had the test's settings in it and the sheet of before the merge: both are now what `make ... card` writes. On the stick the Qwen3-1.7B's file is now `qwen17.asmbin`.

With no tokens printed, the check is the banner and `/bench` twice, the reply's text against llama.cpp's recording (`en-concise-64`, 312 bytes). The text is the recording's in all ten. `/bench` at the console writes the reply to its end, 101 tokens, so its decode is not the 64-token test's; tok/s, the first of each two, and the image before D26 started the same way (19 and 20 Dec):

| Start | Prompt, before | Prompt, now | Decode, before | Decode, now | Log |
| --- | --- | --- | --- | --- | --- |
| 16 GB board, its card, no display | 95.69 | 106.18 | 15.48 | 15.69 | `-16gb-lfm3-r1-card` |
| The same after `/reboot` with a display | 95.33 | 105.68 | 15.25 | 15.45 | `-16gb-lfm3-r2-screen` |
| 16 GB board, the stick in a USB 3 socket, card out, no display | 95.61 | 106.13 | 15.48 | 15.69 | `-16gb-lfm3-r3-stick` |
| 8 GB board (`RAM=8`), its card, no display | 95.88 | 106.24 | 15.39 | 15.62 | `-8gb-lfm3-s1-card` |
| The same after `/reboot` with a display | 95.14 | 105.12 | 15.14 | 15.34 | `-8gb-lfm3-s2-screen` |

The display costs a reply 1.5% on the 16 GB board and 1.8% on the 8 GB one, as it did. On each board's monitor the banner and the replies were seen (Tim Ellis, asked after each: "yes it showed").

The script's "prompt after" times in these logs' runs are not start times: it waited for a prompt it had already read.

*Not done.* A conversation typed at a card-started image, and tokens there (`print_tokens=1` is a setting of the card's file, and the cards are left as shipped). The 8 GB board from a stick. An SSD.

Logs: `tests/logs/2026-12-20-pi5-16gb-lfm3-r1-card.log`, `-r2-screen.log`, `-r3-stick.log`, `tests/logs/2026-12-20-pi5-8gb-lfm3-s1-card.log`, `-s2-screen.log`.

**LFM3 started from a stick on the 8 GB board (20 Dec 2026).** Tim Ellis: "how about we test the USB stick on the 8GB pi first". It was the one start the entry before left out. The stick had been kept out of that board while it held a boot loader update: the two files are still renamed aside on it (16 Dec 2026; looked at again before it went in), so a start from it writes nothing to the Pi. Its `kernel_2712.img` is now the `RAM=8 DISK=usb` image (34,024 bytes, CRC-32 94ec870d), read back after a remount; the 16 GB board's is kept on it as `usb16.img`, and that board is not to be started from the stick until it is put back.

```
prompt 105.64 tok/s, from 106.24; decode 15.57, from 15.62
```

`/bench` at the console of the image the boot loader started from the stick, in a USB 3 socket of the 8 GB board, card out, no display (`tests/logs/2026-12-20-pi5-8gb-lfm3-s3-stick.log`); "from" is the same board started from its card an hour before (`-s1-card.log`). The reply's text is llama.cpp's recording both times.

*With it.* "Verified" and "Not verified", the card guide and its internals: a card and a stick on both boards. The README's point on LFM3 is cut to the SSD, at his word.

*Not done.* An SSD. A conversation typed at a card-started image.

*Joined (20 Dec 2026).* Tim Ellis, of the commits since the merge: "consolidate any logging/readme only commits as we have done previously". The four that held only the boards' results and the README's point on LFM3 (the 16 GB board; the starts by the boot loader; that point cut; the stick on the 8 GB board) are one commit with their messages, and his two of README wording are one: `main` goes from 180 commits to 176, all before these as they were. No file changed but this log; no hash is named in it or in a message. The history as it was is kept outside the repository, with the list of old and new hashes.

**Conversations typed at card-started images on the 8 GB board: LFM3, and Qwen3-1.7B's first start from a card (20 Dec 2026).** Tim Ellis: "lets do the card streamed one on the 8GB one connected, then check the last point about qwen3 since the 8GB one is plugged in now." With him at the board for each card step; the 8 GB board, 2,900 MHz, no display, no stick. They were the two things the entries above left: a conversation typed at a card-started LFM3 image, and the Qwen3-1.7B `RAM=8` image started by the boot loader, which had run through the loader only (18 Dec 2026).

```
prompt 105.60 tok/s, from 106.24; decode 15.58, from 15.62
```

LFM3: `/bench` at the console of the `RAM=8` image the boot loader started from the card, tokens printed (`tests/logs/2026-12-20-pi5-8gb-lfm3-t1-card-chats.log`). "From" is the same image and card earlier that evening with the card's settings as shipped, no tokens printed (`-s1-card.log`).

```
prompt 54.43 tok/s, from 54.55; decode 13.76, from 13.78
```

Qwen3-1.7B: `/bench` at the console of the `RAM=8` image the boot loader started from the card, tokens printed (`tests/logs/2026-12-20-pi5-8gb-u1-card-1.7b.log`). "From" is the same image and prompt sent through the loader (`tests/logs/2026-12-18-pi5-8gb-i1-ram8-hw.log`). `/bench` is the short prompt, 25 tokens in and 46 out, not the first parity prompt of the README's table (55.54 and 14.93 there): Tim Ellis asked "are the numbers slower than the benchmark?", and they are the other prompt's, within 0.2% of the loader's run of it.

*How.* The card in the computer each time, by renames and copies on the mounted volume, read back after a remount: `cmdline.txt` as `threads=4 max_tokens=300 print_tokens=1`; for the second run the Qwen3-1.7B file as `model.asmbin` and its `RAM=8` image as `kernel_2712.img` (27,960 bytes, CRC-32 aef95a78, byte for byte the image of 18 Dec), LFM3's kept beside them. A scratch script types `/bench` twice, then `/reboot` and a conversation three times, and compares each turn's tokens with the recording.

| | LFM3 (`-t1-card-chats`) | Qwen3-1.7B (`-u1-card-1.7b`) |
| --- | --- | --- |
| The banner | arena 1162 MiB, model 1073 MiB, 24 layers | arena 1322 MiB, model 1081 MiB, 28 layers |
| `/bench`, twice | 105.60 and 15.58, 105.61 and 15.58 | 54.43 and 13.76, 54.31 and 13.76 |
| Edit, four turns, decode over all | 19.52 | 16.06 |
| Email, four turns | 18.95 | 17.33 |
| Maths, four turns | 18.24 | 14.27 |
| Tokens | llama.cpp's in every turn | the reference's in every turn |
| A `/reboot` to the prompt | 19 s | 19 s |

*After.* The card is as shipped for LFM3 again: the `RAM=8` image (CRC-32 488e794e), the v7 file as `model.asmbin`, `cmdline.txt` as `threads=4`; the Qwen3-1.7B file stays on it as `qwen17.asmbin`. The stick's `kernel_2712.img` is the 16 GB board's again (040fccb7), the 8 GB board's kept as `usb8.img`; its two boot loader update files are still renamed aside.

*With it.* "Verified" (the row of the starts by the boot loader, a row for the Qwen3-1.7B `RAM=8` image) and "Not verified"; the README's point on the 8 GB board, and the card internals' line.

*Not done.* LFM3 from an SSD, left on the list at his word. The Qwen3-1.7B `RAM=8` image from a stick or an SSD. A conversation typed at the 16 GB board's LFM3 image since D26.

**The port for programs on the header's pins, and Qwen3-1.7B's `RAM=8` image from a stick (20 Dec 2026).** Tim Ellis: "lets do testing for the second serial port on the 8gb. we can also do qwen 1.7b ram=8 on the way." Nothing had been sent or received on header pins 8 and 10 on any board: the protocol had run on the debug connector's UART in a scratch build (12 and 14 Dec). The bench has one serial adapter, and he chose to move it: its three leads on pins 6, 8 and 10 of the 8 GB board, so the port is driven and no console is seen. With him at the board for each step; 2,900 MHz, no display, no SSD.

```
prompt 105.59 tok/s, from 105.60; decode 15.57, from 15.58
```

LFM3: the bench prompt asked through the header's port (`tools/llmserial.py --max-tokens 300 bench`), the `RAM=8` image started by the boot loader from the card (`tests/logs/2026-12-20-pi5-8gb-lfm3-v2-header-port.log`). "From" is the same prompt typed at that image's console (`-t1-card-chats.log`).

```
prompt 54.35 tok/s, from 54.43; decode 13.77, from 13.76
```

Qwen3-1.7B: the same through the header's port, the `RAM=8 DISK=usb` image started by the boot loader from a stick in a USB 3 socket, the card out (`tests/logs/2026-12-20-pi5-8gb-v3-stick-1.7b-header-port.log`). "From" is the `RAM=8` image started from the card, the prompt typed at its console (`-u1-card-1.7b.log`).

*How.* The tree's images as they are: the port is on the header in every image, so nothing was built for this but the Qwen3-1.7B stick image (29,784 bytes, CRC-32 f1686f93, byte for byte the one the suites passed with). `cmdline.txt` on the card and the stick as `threads=4 max_tokens=5`, which `tests/protocol.py --port` asks for; on the stick the Qwen3-1.7B file as `model.asmbin`. A scratch listener logs every byte the pins give from power-on to the first READY, then the suite runs, then the bench prompt twice.

| | LFM3, the card (`-v2`) | Qwen3-1.7B, the stick (`-v3`) |
| --- | --- | --- |
| The pins at power-on | Two zero bytes; 9.6 s later the firmware's line `RP1_UART 0000001c00030000`; READY 23.4 s after the first | The same; the line at 12.0 s, READY at 19.8 s |
| `ready`, `parity` | Protocol 1, 4 threads, context 2048; the five prompts llama.cpp's | The same; the five prompts the reference's |
| `turns`, `cancel`, `host`, `errors`, `resync`, `fuzz` | ok | ok |
| `soak` | 1,000 requests in 460 s, no framing error | 1,000 in 680 s, none |
| `lost`: 50 replies with 40 to 2,059 bytes sent into them | 161 ERRORs, each reply whole or cancelled, the port in step after | 148, the same |
| The bench prompt, twice | 105.59 and 15.57, 105.60 and 15.58 | 54.35 and 13.77, twice |

*What it shows.* RP1's UART on the header carries the protocol as the SoC's own did on the debug connector, and loses bytes and says so the same way, which was assumed until now. The image for Qwen3-1.7B on the 8 GB board starts from a stick: with no console wired, that is known from READY and from the five prompts' text.

*Found.* The firmware prints a line of its own on the pins before the image runs, and it ends in a line feed, not a zero. The image's power-on READY is whole and follows it directly, so the first zero a program sees closes 27 bytes of text and the frame together: a program that reads from power-on takes its first READY as a damaged frame. PING is answered with READY as it should be, and `tools/llmserial.py` begins with PING. The first listener here did not take the READY for that reason and was stopped by hand (the log's note); the second looks at the last ten bytes before a zero. Nothing is changed in the image: a zero sent before the power-on READY would mend it and would change every image's bytes, which is Tim Ellis's to decide.

*The first try.* The adapter was taken out of the computer to move its leads, which ended the first listener before the board was on; its two-line log was removed, and the listener now waits for the adapter.

*With it.* "Verified" (a row for the header's pins; the `RAM=8` image's row), "Not verified", and the wiring section's sentence on the pins. The README's two points on this were cut by Tim Ellis in his own edit.

*Not done.* The 16 GB board's header. The 0.6B on the header. Another rate than 115,200. `llm_port=text` and `llm_port=off` on the pins. A console wired beside the port, which wants a second adapter.

**MiniCPM5-1B and MiniCPM5-2B, on a branch (20 and 21 Dec 2026; D27).** Tim Ellis: "lets do minicpm5-1b on a branch, from scratch, take care to optimise it to this specific CPUs features and NEON", the vendor's Q4_K_M file for the weights, and "if its more efficient to do MiniCPM5-2B at the same time than separately, do that". One engine serves both, so they were done together. On the board from the first night, at his word ("we can test it in the pi anyway to save time"), the 8 GB one, each image sent through the loader and the model read from the card; with him at the board; 2,900 MHz, no display, no SSD, no stick. The branch is `minicpm5-1b`, not merged.

```
prompt 187.24 tok/s, from 179.99; decode 28.94, from 21.41
```

MiniCPM5-1B: the first parity prompt, 34 tokens in and 64 out, the tree's `RAM=8` image (`tests/logs/2026-12-21-pi5-8gb-cpm5-1b-f2-all.log`). "From" is the first image that ran on the board (`-d1-head.log`, its `base`; `2026-12-20-pi5-8gb-cpm5-1b-a1-hw.log` is its first run).

```
prompt 69.76 tok/s, from 67.33; decode 11.40, from 8.00
```

MiniCPM5-2B: the same prompt, the tree's `RAM=8` image built to read `cpm2b.asmbin` (`tests/logs/2026-12-21-pi5-8gb-cpm5-2b-b1-all.log`). "From" is its first run on the board, with the 1B's constants (`-a1-first.log`).

*What it is.* `engine/cpm5.s` and `engine/cpm5mm.s`, with `engine/lfm3x.s` shared; `tools/cpm5_export.py`; the recordings in `tests/expected/cpm5-1b` and `cpm5-2b`, from llama.cpp at 3ea58b1 by D26's tools; `tests/cpm5_kernel.py`. `docs/DESIGN.md`, section 7 ("MiniCPM5"), has the engine, the file and what holds it. Every logit is llama.cpp's, all 130,560, in seven prompts and six conversations of each model (`make MODEL=cpm5-1b test`: 300 checks; `test-qemu`: 24; the same for the 2B).

*On the board: the tokens.* Six prompts and the six conversations of each model, `tests/hw.py` with `REFS=`: llama.cpp's tokens in all twelve, for both (`-1b-f2-all.log`, `-2b-b1-all.log`). The conversations' decode over all turns, the 1B and the 2B: edit 30.47 and 12.03, email 33.08 and 13.81, maths 28.20 and 11.46, maths-think 27.44 and 11.11, trip-full 28.38 and 11.44, hash-full 28.00 and 11.17. The seventh prompt, 712 tokens in 956 characters, cannot go through the loader: its shim writes the bootargs over the firmware's own and has no room for that many, prints "!" and the image starts at its console (`-1b-f1-all.log`, stopped there by hand). That is the bench tool's limit and no fault in the image; the prompt is held on the computer.

*How the 1B got there.* The first parity prompt each time, two runs or three, the first given.

| Step | Prompt, tok/s | Decode, tok/s | Log |
| --- | --- | --- | --- |
| The first image: the output layer in two stages (`engine/head2.s`), a 6-bit value a byte | 179.99 | 21.41 | `-d1-head` |
| No two stages, the output layer on three cores | 177.79 | 24.89 | `-d1-head` |
| The output layer on two cores (four: 24.76) | 178.53 | 25.33 | `-d2-head-cores` |
| A 6-bit value six bits; the output layer a matmul like the others; a batch's chunk an even number of rows | 186.24 | 28.92 | `-e1-packed` |
| The copies 1.125 GiB apart, where they were 1.5625 | 187.44 | 28.97 | `-e5-gaps` |

- **Two stages for the output layer lose here.** The coarse copy's limits are as wide as this model's logits are spread: 25,000 to 90,000 of the 130,560 rows were taken again each token. Without it the image is 2,968 bytes smaller as well.
- **A reply waits for memory, not for the cores.** With two cores on a decoded token's matmuls 21.40, three 20.17, four 19.62, one 15.81 (`-b1-cores`, the first image); with the packed rows, three give 26.16 where two give 28.93 (`-e2-prefetch`). A token then read about 645 MB, and reads 570 MB since the 6-bit values are six bits: 12% fewer bytes, 14% more tokens a second. What the memory gives is about 16.5 GB a second in all, as it gave the other models.
- **Six bits a value cost nothing in the cache.** Four sixteens of values come out of three sixteens of bytes in six instructions (`six6`), as four times the value, and the conversion to a float takes the four off. On the kernel bench (`-c3-kbench`), cycles for 128 weights and a vector: one vector from the cache 18.8 at K = 1,536 where a byte a value took 15.3, but from memory 23.6 where it took 25.9, and a batch of 48 took 10.4 where it took 10.1.
- **A chunk of an odd number of rows had its last row done twice**, since the batch kernel takes rows in twos: at K = 4,608 a batch of 48 took 11.1 cycles for 128 weights and takes 8.5 (`-c6-kbench-kbA`, `-kbB`).

What was timed and left as it was, each with the whole model: how far ahead a row's bytes are asked for, 3,072 (1,024: 186.31 and 28.92; 2,048: 186.23 and 28.73; 4,608: 185.91 and 28.46; 8,192: 185.44 and 27.65; 12,288: 185.58 and 27.85, though one core alone on the kernel bench was fastest at 12,288; `-e1`, `-e2`, `-c4-kbench-pf*`); a 4-bit chunk of 24,576 weights (12,288: 184.67; 16,384: 182.44; 20,480: 183.68; 28,672: 186.58 in one run and no better in a second, 186.4 to 186.8 against the tree's 186.8 to 187.3; 32,768: 185.58; `-e6-chunks`, `-e7-scratch`, `-e8-chunk28672`); the chunk's room on the stack (no difference); a 6-bit chunk of 16,384 (`-c8-kbench-chunk6-*`); the sums of a 4-bit row in two parts (`-c2-kbench`, no gain).

The copies' distance for the 1B on this board, prompt and decode (`-e3-gap15`, `-e4-gaps`, `-e5-gaps`): 1.0 GiB 185.44 and 28.93; 1.0625 185.36 and 29.01; 1.09375 185.47 and 28.94; 1.125 187.44 and 28.97; 1.15625 187.78 and 28.98; 1.5 187.42 and 28.90; 1.53125 186.31 and 28.92; 1.5625 186.06 and 28.92; 1.625 185.38 and 28.91; 1.75 185.28 and 28.59. Kept: 1.125. At 1.15625 the third copy ends 39 MiB short of 4 GiB, where a range of RAM ends. The arena is then 3,046 MiB where it was 1,702.

*How the 2B got there.*

| Step | Prompt, tok/s | Decode, tok/s | Log |
| --- | --- | --- | --- |
| The 1B's constants | 67.33 | 8.00 | `-2b-a1-first` |
| The copies 1.5 GiB apart | 68.25 | 11.40 | `-2b-a2-gap15` |
| 1.516 GiB (1.531: 68.47 and 11.40) | 68.45 | 11.40 | `-2b-a3-gaps-cores` |
| A 4-bit chunk of 16,384 weights | 69.75 | 11.40 | `-2b-a4-chunk-prefetch` |

- **With LFM3's distance no copy was made.** The 2B's file is 1,498 MiB; 1.5625 GiB after its start at 1 GiB the second copy would lie across 4 GiB, and `mem_copies` makes none if one does not fit. The banner's arena said so: 4,096 MiB, and 1,061 with the copies. Four cores on one file hold each other up, which is the 8.00. At 11.40 a token's 1,406 MB come at 16.0 GB a second.
- **Two cores for a reply here too**: three 10.20, four 9.69 (`-2b-a3-gaps-cores`).
- **The chunk is this model's own.** 12,288: 69.20; 16,384: 69.75; 20,480: 68.56; 24,576, the 1B's: 68.45; 36,864: 68.98 (`-2b-a4`, `-2b-a5-chunks`), decode the same in each. The room on the stack makes no difference (`-2b-a6-scratch`). Asked for 2,048 ahead a reply is 11.30, and 4,096 ahead 11.33.

*The A76's instructions, timed on the board* (`-c5-ops`; sixteen of each in a loop, cycles for one): `sdot`, by a vector or by an element, `and`, `bit`, `tbl`, `addp`, `zip`, `ext` and a `mov` of a vector 0.5; `ldr` of a vector 0.5 and `ldp` of two 1.4; `shl`, `sri`, `uxtl`, `smull` and a scalar `fcvt` from 16 bits 1; `mul` of four words, `scvtf` of four and `fcvtl` 2. So the kernels shift as little as they can, convert once a 256, and load singly.

*Not found a way to.* The 6-bit batch kernel takes 10.4 cycles for 128 weights where the 4-bit one takes 8.1: its scale goes in by a `mla` of four words, two cycles on one pipe. A prompt's share outside the matmuls, about a quarter, has not been profiled on the board.

*Size.* 29,868 bytes for the 1B's image (CRC-32 `88e2205d` with `RAM=8`) and 29,884 for the 2B's (`e0d5f8c4`), 2,332 and 2,316 less than LFM3's; per file under "Size".

*The other images.* All 44 Qwen images are byte for byte what they were, and LFM3's two (CRC-32 `488e794e` and `8b2c6056`).

*The bench's card*, in the 8 GB board, at the end: `kernel_2712.img` is the loader; `model.asmbin` is MiniCPM5-1B's file and `cpm2b.asmbin` the 2B's; `old1b.asmbin` and `cpm5-2b.asmbin` are the two before the 6-bit values were packed, which no image reads now; LFM3's image and file stay as `lfm3-8.img` and `lfm3.asmbin`, and the Qwen3-1.7B file as `qwen17.asmbin`. Its `README.txt` and `MODEL-LICENSE.txt` are LFM3's still. It is a bench card, not one to hand on.

*With it.* D27; the design's file map, section 7 ("MiniCPM5"), sizes and tests; "Speed", "Size", "Verified" and "Not verified" here; `NOTICE`; the README's table and licence line; `sdcard/README-minicpm5.txt`, the sheet `make MODEL=cpm5-1b card` puts on a card.

*Not done.* The 16 GB board, with either model. Either image started by the boot loader, from a card or anything else. `make test-a76` and `test-serial` with these recordings. A card made with `make card` and handed to a board; `docs/CARD.md`'s rows for these models wait for that.

**MiniCPM5 started by the boot loader on the 8 GB board, from a card and from a stick (21 Dec 2026).** Tim Ellis: "lets test card and USB stick on this board then move to 16GB". Until now both models had run through the loader only. Each image as `kernel_2712.img` with nothing between, its model as `model.asmbin`, `cmdline.txt` as `threads=4 max_tokens=300 print_tokens=1`; the stick in a USB 3 socket with the card out, and the card with the stick out; 2,900 MHz, no display, no SSD. With him at the board for each of the four swaps. A scratch script types `/bench` twice, then `/reboot` and a conversation three times, and compares each turn's tokens with llama.cpp's recording.

```
prompt 183.64 tok/s, from 183.55; decode 27.57, from 27.35
```

MiniCPM5-1B: `/bench` typed at the console of the `RAM=8` image the boot loader started from the card (`tests/logs/2026-12-21-pi5-8gb-cpm5-1b-g2-card.log`). "From" is that prompt sent through the loader (`-1b-f2-all.log`), where the reply stops at 64 tokens; here it runs to its end at 83.

```
prompt 68.66 tok/s, from 68.57; decode 11.24, from 11.24
```

MiniCPM5-2B: the same, its `RAM=8` image from the card (`tests/logs/2026-12-21-pi5-8gb-cpm5-2b-c2-card.log`). "From" is that prompt through the loader (`-2b-b1-all.log`); its reply ends at 53 tokens in both.

| | 1B, the stick (`-1b-g1-stick`) | 1B, the card (`-1b-g2-card`) | 2B, the stick (`-2b-c1-stick`) | 2B, the card (`-2b-c2-card`) |
| --- | --- | --- | --- | --- |
| The image | `RAM=8 DISK=usb`, 31,628 bytes, CRC-32 c4241f05 | `RAM=8`, 29,868 bytes, 88e2205d | `RAM=8 DISK=usb`, 31,644 bytes, fa95c1db | `RAM=8`, 29,884 bytes, e0d5f8c4 |
| The banner | arena 3046 MiB, model 665 MiB, 24 layers | the same | arena 1013 MiB, model 1498 MiB, 42 layers | the same |
| `/bench`, twice | 184.20 and 27.55, 184.18 and 27.55 | 183.64 and 27.57, 183.52 and 27.56 | 68.63 and 11.24, 68.75 and 11.24 | 68.66 and 11.24, 68.67 and 11.24 |
| Edit, four turns, decode over all | 30.43 | 30.46 | 12.03 | 12.03 |
| Email, four turns | 33.04 | 33.08 | 13.80 | 13.81 |
| Maths, four turns | 28.17 | 28.20 | 11.45 | 11.45 |
| Tokens | llama.cpp's in every turn | the same | the same | the same |
| A `/reboot` to the prompt | 12 s | 14 s | 16 s | 23 s |

*What it shows.* Both images start by themselves from a card and from a stick on this board, make their copies, and give the tokens and the rates they gave through the loader. The stick images had not run anywhere before: they are the tree's, built after the suites passed.

*Twice the board was restarted by hand* while the script ran, during the 1B's and the 2B's card runs; each time before the script's own restart had finished, and the runs went on. The script's first line counts its own two-minute wait into the first prompt's time, which is not a start's.

*The media, after.* The card has the loader as `kernel_2712.img` again, the 1B's file as `model.asmbin` and the 2B's as `cpm2b.asmbin`, `cmdline.txt` as `threads=4`, and the two images kept as `cpm1b-8.img` and `cpm2b-8.img`. The stick has the 2B's stick image as `kernel_2712.img` and the 2B's file as `model.asmbin`, the 1B's kept as `cpm1b.asmbin` and `cpm1b-8.img`; LFM3's image for the 16 GB board is kept on it as `lfm3-16.img` and its file as `lfm3v7.asmbin`; its two boot loader update files are still renamed aside.

*With it.* "Verified" (a row), "Not verified" and the README's point.

*Not done.* The 16 GB board. A start from an SSD. `DISPLAY=0` builds. The port for programs with these models.

**MiniCPM5 on the 16 GB board: the first runs, and where its copies lie (21 Dec 2026).** After the starts on the 8 GB board Tim Ellis moved the bench's card and the serial adapter to the 16 GB board: the loader as `kernel_2712.img`, the 1B's file as `model.asmbin` and the 2B's as `cpm2b.asmbin`, no stick, no SSD; 2,900 MHz; the display's state on this board was not noted. Each image is a 16 GB build sent through the loader, the 2B's built to read `cpm2b.asmbin`; no `RAM=8` image went to this board. He left for the night while the last set ran, and nothing was sent to the board after it: the twelve checks and the starts by the boot loader wait for him.

```
prompt 186.33 tok/s, from 185.15; decode 28.89, from 28.90
```

MiniCPM5-1B: the first parity prompt through the loader on the 16 GB board, the copies 2.5 GiB apart, which the tree now builds (`tests/logs/2026-12-21-pi5-16gb-cpm5-1b-b2-gaps.log`, `h1ga0`, CRC-32 e96296f6). "From" is the tree's image before, with LFM3's 2.375 GiB, in the same run (`h1`); both warm.

The 2B's image is unchanged and gives 69.52 and 11.40 there (`-2b-a2-cores-chunk.log`, `h2`), llama.cpp's tokens, arena 5,541 MiB.

*The first run.* The board did not answer at first: it was not yet on (a two-line log of that was removed; `-1b-a2-listen.log` has its loader's line 28 s into a wait). Then the 1B four times, 186.20 and 29.17 the first (`-1b-a3-first.log`); minutes later the same image gives 28.90 for the reply, which is this board's known step with its temperature. The figures below are from after it.

*The 1B's copies on this board* (`-1b-b1-gaps`, `-1b-b2-gaps`), prompt and decode, two runs each, the first given: 1.125 GiB apart, the 8 GB board's: 181.93 and 20.80; 1.5: 181.27 and 20.56; 2.0: 185.51 and 28.89; 2.125: 185.23 and 28.93; 2.25: 184.64 and 28.92; 2.375: 185.15 and 28.90; 2.4375: 185.02 and 28.91; 2.5: 186.33 and 28.89 (186.24 and 28.88 at the end of the run, 186.47 and 28.89 in the run before); 2.5625: 185.31 and 28.91; 2.625: 184.62 and 28.91; 2.75: 184.53 and 28.91; 3.0: 184.69 and 28.87. Below 2 GiB two copies share 2 GiB of addresses and the cores hold each other up, as this board's memory was found to on 10 Dec. Kept: 2.5, a prompt 0.6% faster and the reply within 0.01.

*The 2B's* (`-2b-a1-gaps`, `-2b-a2-cores-chunk`): 1.5 GiB: 68.17 and 7.99; 2.0: 69.34 and 11.39; 2.125: 69.34 and 11.40; 2.25: 69.65 and 11.40; 2.375, the tree's: 69.50 and 11.40; 2.5: 69.43 and 11.39; 3.0: 69.48 and 11.38. Kept: 2.375. The 0.2% at 2.25 is one run and the tree's own runs lie 0.1% apart.

*The constants timed on the 8 GB board hold here.* Three cores for a reply: 184.81 and 27.92 for the 1B, 69.47 and 10.91 for the 2B. The other model's chunk: the 1B with 16,384, 180.51 and 28.92; the 2B with 24,576, 68.18 and 11.40.

*Against the 8 GB board.* The 1B reads the prompt 0.5% slower here and writes the reply 0.2% slower (187.24 and 28.94 there); the 2B 0.3% slower and the same (69.76 and 11.40).

*With it.* `board.inc`'s comment. Both models' `make test` and `test-qemu` again; the Qwen and LFM3 images and the other three MiniCPM5 images byte for byte what they were.

*Not done.* On this board: the six prompts and six conversations of each model, a start by the boot loader from a card and from a stick, and with them "Speed" and the README's rows for it.

**MiniCPM5: the port's suite, an emulated Cortex-A76 and the card guide, on the computer (21 Dec 2026).** With no one at the bench, nothing went to a board. What the entries above left as not run:

- `make MODEL=cpm5-1b test-serial` and with `MODEL=cpm5-2b`: 11 checks each, all pass. The port's code is the other models'; the recordings are these models'.
- `make MODEL=cpm5-1b test-a76` and with `MODEL=cpm5-2b`: 14 checks each, all pass: the seven prompts at 4 threads on `qemu-aarch64 -cpu cortex-a76`, the 712-token one among them, their bytes and tokens and every logit llama.cpp's.
- `make BOARD=rpi5 MODEL=cpm5-1b RAM=8 card` into a scratch FAT32 volume on the computer: seven files, the image the 8 GB board's starts used (CRC-32 88e2205d), the model's file with its sum, `sdcard/README-minicpm5.txt` as `README.txt`. No board has started from a card made this way; the starts above were from files copied by hand, the same bytes.

Log: `tests/logs/2026-12-21-host-cpm5-serial-a76.log`.

*With it.* `docs/CARD.md`, "Other ways": a row for each model on an 8 GB Pi, what the banner reads, and that the 16 GB image has not been started from a card. `docs/CARD-INTERNALS.md`: the two `make model` rows with the vendor's revisions and sums, the exporter, the sheet and whose the file is. "Verified" and "Not verified" here.

*Not done.* As the entry above: the 16 GB board's twelve checks and its starts by the boot loader. The port for programs on a board's pins with these models.

**MiniCPM5: a batch's 6-bit rows two at a time (21 Dec 2026).** On the 16 GB board through its loader, no display, warm; the first parity prompt (34 tokens, a 64-token reply), three runs an image one after another, the first given. Logs `tests/logs/2026-12-21-pi5-16gb-cpm5-…`.

*Where a prompt's time goes.* A scratch image that times each step (`-1b-g2-prof.log`): of 179.5 ms for the 34 tokens, the feed-forward's gate and up take 78.4, its way down 23.0 in the twelve layers where that is 6-bit rows and 18.4 in the twelve where it is 4-bit, q and k 17.9, attention's output 15.5, the output layer for the last token 10.3, quantising the vectors 4.8, attention 2.8. The same rows cost a quarter more as 6-bit ones: the kernel bench has 10.4 cycles for 128 weights against the 4-bit kernel's 8.1 (`-1b-g7-kbench-base1.log`).

*The kernel.* `rows6x4` took a row at a time and gave each sixteen's sum its scale, 16 `mla` a 256. It now takes two rows, each sixteen of the vectors' values read once for both, and a lane's sum runs on through the four sixteens that come to it in a 256: after each it goes by that sixteen's scale less the next one's into the 256's sum, the last by its own. The whole number is the same, so every bit is. `open6` writes the differences, CHUNK6 on in the opened chunk, with d as a float. 8.6 cycles (`-1b-g7-kbench-k6.log`), and 208 bytes fewer.

| | Prompt | Decode |
|---|---|---|
| 1B, the tree's | 186.65 | 28.88 |
| 1B, two rows | 194.16 | 28.94 |
| 2B, the tree's | 69.53 | 11.40 |
| 2B, two rows | 72.04 | 11.41 |

(`-1b-g3-cands.log`, `-2b-g6-cands.log`; the tree's again at the end of each run, 186.54 and 69.57.)

*Tried and left.* The four quarters of a 256 written out, not looped: 8.4 cycles and a prompt at 195.02, for 752 bytes (`-1b-g7-kbench-k6x.log`, `k6x` in `-1b-g3-cands.log`). A 6-bit chunk of 20,480 and of 24,576 weights: 193.81 and 193.70 where 16,384 gives 194.13 (`-1b-g4-chunks.log`).

*With it.* `make test` and `make test-qemu` for both models, 300 and 24 checks each, every logit llama.cpp's. The Qwen and LFM3 images byte for byte. The images are 29,660 and 29,676 bytes. Not timed on the 8 GB board, whose figures the README has.

**MiniCPM5: one job quantises a matmul's vectors; the 1B's feed-forward 32 rows a step (21 Dec 2026).** The same board and test as the entry above, over its kernel.

*One job.* A matmul's vectors were quantised a pool job each: 192 jobs a layer for a batch of 48. One job now, a core its blocks of every vector (`quant_n` in `smp.s`, 64 bytes, in these images only). With the step below, twice in turn (`-1b-g14-q1.log`): 197.63 and 28.93 with it, 197.18 and 28.92 without. Over the kernel alone 194.48 against 194.16, and the 2B 72.10 against 72.04 (`-1b-g3-cands.log`, `-2b-g6-cands.log`).

*The step.* `GU_ROWS`, the rows of the gate and of the up a core takes before it multiplies them, was LFM3's 16:

| Rows a step | 1B prompt | 2B prompt |
|---|---|---|
| 8 | | 71.78 |
| 16 | 194.28 | 72.04 |
| 24 | 192.38 | 71.10 |
| 32 | 197.19 | 71.37 |
| 48 | 191.55 | 69.14 |
| 64 | 190.14 | |

(`-1b-g11-gu.log`, `-2b-g6-cands.log`, `-2b-g15-gu8.log`, where 16 is 72.00; decode 28.92 to 28.95 and 11.40 to 11.41 throughout.) Kept: 32 for the 1B, 16 for the 2B, which is two of its 4-bit chunks for each. On the tree's kernel the 1B gave 185.23 with 8 and 192.01 with 32 (`-1b-g4-chunks.log`).

*With it.* The image of this commit booted under QEMU, two prompts with llama.cpp's tokens; its parts through both suites in scratch copies (the kernel with the one job: 300 and 24 for each model). The Qwen and LFM3 images byte for byte. 29,724 bytes for the 1B and 29,740 for the 2B. Not timed on the 8 GB board.

**MiniCPM5: attention's sums of values in registers through a run of cells (21 Dec 2026).** The same board, no display, warm. Besides the first parity prompt: the 712-token prompt typed at the console with its 32-token reply, and the longest recorded conversation (`maths-think`, four turns, context 1,707 at its end), every token llama.cpp's in each run.

*Where the time is at length.* The timing image through the conversation (`-1b-g12-profconv.log`): attention is 2.7, 44.6, 73.4 and 88.6 ms of the four turns' prompts (33, 26, 22 and 18 tokens with some 0, 440, 870 and 1,290 cells behind them; 172.4, 186.0, 198.1 and 197.0 ms in all), 3.8 µs a token a cell at every length, and 0.50, 1.47, 2.53 and 3.47 s of the four replies' 13.5, 14.3, 15.4 and 16.2 s. So it is arithmetic and not memory, and a fifth of a reply at the end.

*Tried first and dropped: a batch's tokens through blocks of 64 cells*, so a block's keys and values are read once for all of them. The last turn's prompt 197.20 ms against 197.61, the 712-token prompt 4,149.84 ms against 4,128.09, the first prompt 185.67 against 186.65 (`-1b-g8-conv.log`, `-1b-g9-long.log`, `at2` in `-1b-g3-cands.log`).

*A bench of the routine.* A scratch kernel bench calls `attn_range` for one four of heads, keys and values in the cache. Cycles a cell, the four heads together:

| | One chunk | Split | Tiled |
|---|---|---|---|
| The tree's | 457.6 | 462.5 | 329.1 |
| without the values' sums | 259.4 | 264.7 | |
| without the dot products | 269.6 | 272.8 | |
| without the exponentials | 398.6 | 404.9 | |
| `madn`, 4 cells a run | 410.4 | 414.0 | 282.8 |
| 8 | 402.2 | 406.7 | 282.9 |
| 16 | 400.3 | 404.3 | 282.9 |
| 64 | 396.7 | 400.7 | 282.8 |

(`-1b-g16-attn-*.log`, `-1b-g17-attn-*.log`, `-1b-g19-attn-*.log`.) `mad4` read and wrote each of a cell's 128 vectors of sums: 198 cycles a cell, which is its 128 stores. `madn` keeps eight elements of each head's sum in registers through a run of cells and gives each element its cells in the order `mad4` did, fused, so every bit is the same; the tiled path gives it a tile's cells at once. A part hands it the cells since the last one, at most RUN of them, and at a new maximum those in hand go in before the sums are scaled.

*What is left in a cell* (`-1b-g18-mix-abmx.log`): eight `fmla` a turn of a loop take 4.00 cycles, a load and two `fcvtl` 4.00, and the three together 7.88: a conversion from half floats holds both pipes for two cycles. A cell's 48 of them are 96 cycles and its 256 `fmla` 128. The exponentials, 59, are four scalar calls.

*The run's length, in the image* (the tree's image with `madn` only):

| Cells a run | Reply after the 712-token prompt | The conversation's last turn: prompt, reply |
|---|---|---|
| the tree's, `mad4` | 24.86 | 197.57 ms, 25.04 |
| 1 | 24.76 | |
| 2 | 24.96 | 192.13 ms, 25.35 |
| 4 | 25.00 | 188.59 ms, 25.51 |
| 8 | 24.96 | 186.96 ms, 25.46 |
| 16 | 24.94 | |
| 64 | 24.75 | |

(`-1b-g24-pfv-long.log`, `-1b-g25-run-long.log`, `-1b-g27-run2-long.log`, `-1b-g28-run-conv.log`; the 712-token prompt itself 4,022 to 4,024 ms with any of them, 4,131 with the tree's; the first prompt's reply 28.92 with 4, 8 and 16, 28.89 with the tree's, `-1b-g26-run.log`.) With 64 the first prompt's reply was 28.86 (`-1b-g20-n1.log`): a reply's keys and values come from memory, and the values of 64 cells come a run later than their keys. Asking for a cell's value row while its key is scored did not mend it: 24.78, four cells ahead 24.81, with runs of 8 24.95 (`-1b-g24-pfv-long.log`). Kept: 4, no prefetch.

*The three entries' changes together*, the tree before them and after:

| | 1B before | 1B after | 2B before | 2B after |
|---|---|---|---|---|
| First prompt | 186.34 | 197.91 | 69.57 | 72.16 |
| its reply | 28.91 | 28.96 | 11.40 | 11.41 |
| The 712-token prompt, ms | 4,129.31 | 3,750.28 | 10,513.99 | 10,015.51 |
| its reply | 24.87 | 25.05 | 10.32 | 10.37 |
| The conversation's last turn: prompt, ms | 197.56 | 183.84 | 448.95 | 424.60 |
| its four replies | 29.91, 28.28, 26.32, 25.03 | 30.10, 28.65, 26.83, 25.63 | 12.12, 11.37, 10.67, 10.41 | 12.19, 11.48, 10.82, 10.59 |

(`-1b-g30-final.log`, `-1b-g31-final-long.log`, `-1b-g32-final-conv.log`, `-2b-g33-final.log`, `-2b-g34-final-long.log`, `-2b-g35-final-conv.log`. The 2B's bench image reads its file from the card under another name; the bytes are otherwise the tree's.)

*With it.* `make test` and `make test-qemu` for both models on the tree: 300 and 24 checks each, every logit llama.cpp's. GNU `as` and clang agree. The 44 Qwen images and LFM3's two byte for byte: `engine/lfm3x.s` is LFM3's file too, and its image keeps `mad4`; whether it takes `madn` waits for its own timing. The images are 29,500 bytes each, 368 and 384 fewer than before the three entries; "Size" and `docs/DESIGN.md` have the files.

*Not done.* None of the three timed on the 8 GB board, whose figures the README has: its rows stay until it is. On this board: the six prompts and six conversations of each model, a start by the boot loader, "Speed" and the README's rows for it.

**MiniCPM5 on the 16 GB board: the six prompts and the six conversations (21 Dec 2026).** The tree's images after the three entries above, sent through the loader, the models read from the card, no display, 2,900 MHz; the 2B's built to read `cpm2b.asmbin`.

```
prompt 197.73 tok/s, from 186.33; decode 28.97, from 28.89
```

MiniCPM5-1B: the first parity prompt (`tests/logs/2026-12-21-pi5-16gb-cpm5-1b-h1-all.log`, CRC-32 716b1fbd). "From" is the tree's image before the three entries (`-1b-b2-gaps.log`).

```
prompt 72.13 tok/s, from 69.52; decode 11.41, from 11.40
```

MiniCPM5-2B: the same prompt (`tests/logs/2026-12-21-pi5-16gb-cpm5-2b-h2-all.log`, c6f0cf47). "From" is its image before them (`-2b-a2-cores-chunk.log`).

All twelve of each model give llama.cpp's tokens: six prompts and the conversations `edit`, `email`, `maths`, `maths-think`, `trip-full` and `hash-full`. "Speed" has the six prompts' figures.

*With it.* "Speed", "Verified" and "Not verified" here; the README's two rows for this board.

*Not done.* A start by the boot loader on this board. The 8 GB board with these images: its twelve checks, its starts and the README's rows for it.

**MiniCPM5: the three changes on the 8 GB board (21 Dec 2026).** Tim Ellis moved the bench's card and the serial adapter to the 8 GB board: "on. push commits". The `RAM=8` images through the loader, the models read from the card, no display, 2,900 MHz; the 2B's built to read `cpm2b.asmbin`.

```
prompt 198.85 tok/s, from 187.24; decode 29.00, from 28.94
```

MiniCPM5-1B: the first parity prompt in the twelve checks (`tests/logs/2026-12-21-pi5-8gb-cpm5-1b-m7-all.log`, CRC-32 a91e046d). "From" is the same in the images' twelve before the changes (`-1b-f2-all.log`).

```
prompt 72.45 tok/s, from 69.76; decode 11.41, from 11.40
```

MiniCPM5-2B: the same (`tests/logs/2026-12-21-pi5-8gb-cpm5-2b-m8-all.log`, 5c7b70e4; from `-2b-b1-all.log`).

*Old and new in one run each*, three runs an image twice in turn, the first given: the 1B 187.69 and 29.20, then 199.33 and 29.27 (`-1b-m1-final.log`; the reply drifts with the board's temperature, 29.04 for both an hour on); the 2B 69.74 and 11.40, then 72.44 and 11.41 (`-2b-m4-final.log`). The 1B's 712-token prompt: 4,105.12 ms and a reply at 25.01, then 3,729.20 ms and 25.08 (`-1b-m2-final-long.log`). Its longest conversation's last turn: the prompt 197.13 ms and the reply 25.13, then 183.37 ms and 25.73; the four replies 30.02, 28.40, 26.43, 25.13, then 30.21, 28.77, 26.93, 25.73 (`-1b-m3-final-conv.log`).

*The constants tuned on the 16 GB board hold here* (`-1b-m5-consts.log`, `-1b-m6-consts-long.log`). The 1B's step of 32 rows: 199.40 and 29.04, with 16 196.20 and 29.03. Runs of 4 cells: the reply after the 712-token prompt 25.07, with 8 25.03, with 2 25.04; the first prompt 199.40, 199.48 and 199.47.

All twelve of each model give llama.cpp's tokens.

*With it.* "Speed", "Verified" and "Not verified" here; the README's two rows for this board.

*Not done.* A start by the boot loader of these images on either board. LFM3 with `madn`.

**LFM3 takes `madn` (21 Dec 2026).** Tim Ellis: "lets briefly tie up lfm3 by testing the new attention code on the connected device". The 8 GB board, the `RAM=8` image through the loader, built to read the card's `lfm3.asmbin`, no display, 2,900 MHz.

```
prompt 111.66 tok/s, from 111.65; decode 16.42, from 16.41
```

The first parity prompt in the eleven checks (`tests/logs/2026-12-21-pi5-8gb-lfm3-n6-all.log`); "from" is the same in the image's before (`2026-12-20-pi5-8gb-lfm3-m1-hw.log`). A short prompt has little attention in it; the gain is at length. The longest conversation, its four replies and its last turn's prompt, one run each (`-n3-madn-conv.log`; 16 in `-n4-run-conv.log`, where 4, 8 and the tree's come again within 0.01):

| Cells a run | The four replies, tok/s | The last turn's prompt |
|---|---|---|
| the tree's, `mad4` | 18.10, 17.18, 17.45, 18.95 | 202.92 ms |
| 2 | 18.12, 17.23, 17.50, 19.03 | 201.58 ms |
| 4, MiniCPM5's | 18.16, 17.31, 17.65, 19.31 | 199.33 ms |
| 8 | 18.17, 17.34, 17.71, 19.43 | 198.71 ms |
| 16 | 18.18, 17.36, 17.73, 19.46 | 199.17 ms |

Kept: 16 for LFM3. The first prompt with it, twice in turn against the tree's (`-n5-run16.log`): 111.52 and 16.43, the tree's 111.61 and 16.40; with 4, 8 and 2 in `-n2-madn.log`.

*With it.* `engine/lfm3x.s` has no `mad4` and none of the conditions that kept it for LFM3; RUN is 4 with MiniCPM5 and 16 without. `make MODEL=lfm3 test` and `test-qemu`: 280 and 20 checks, every logit llama.cpp's. The four MiniCPM5 images and the 44 Qwen images byte for byte. LFM3's image is 31,960 bytes, 240 fewer ("Size"). The eleven checks on the 8 GB board give llama.cpp's tokens. "Speed", "Size", "Not verified", the README's row for this board.

*Not done.* The 16 GB board with this image: its row in the README and its table in "Speed" are the image's before. A start by the boot loader of it on either board.

**LFM3's `madn` on the 16 GB board (21 Dec 2026).** Tim Ellis: "yep, 16gb pi is on". The 16 GB board, the image through the loader, built to read the card's `lfm3.asmbin` (CRC-32 450ec2ee; the tree's, c6d12bdd, in every byte but that name's 14), no display, 2,900 MHz.

```
prompt 111.99 tok/s, from 111.95; decode 16.58, from 16.59
```

The first parity prompt in the eleven checks (`tests/logs/2026-12-21-pi5-16gb-lfm3-p5-all.log`); "from" is the same in the image's before, a day earlier (`2026-12-20-pi5-16gb-lfm3-q1-five-warm.log`). The 0.01 of decode is the day and not the image: the two in turn today, three runs each and twice over, once the board had settled (`-p4-madn-settled.log`):

| Image | Prompt and decode, tok/s, run by run |
|---|---|
| the one before, `mad4` | 111.98 and 16.56, 111.99 and 16.56, 111.97 and 16.56 |
| with `madn` | 111.92 and 16.58, 111.95 and 16.58, 111.97 and 16.60 |
| the one before, again | 111.96 and 16.56, 112.00 and 16.57, 111.98 and 16.56 |
| with `madn`, again | 111.97 and 16.59, 112.02 and 16.58, 112.03 and 16.59 |

Settled matters here: after power-on this board read 16.75 on its first run and 16.56 from the tenth (`-p1-warm.log`, `-p2-madn.log`), so that pass's pairs are not compared.

The longest conversation, its four replies and its last turn's prompt, one run each (`-p3-madn-conv.log`):

| Cells a run | The four replies, tok/s | The last turn's prompt |
|---|---|---|
| the image's before, `mad4` | 18.59, 17.71, 18.11, 19.72 | 200.91 ms |
| 4, MiniCPM5's | 18.76, 17.95, 18.46, 20.23 | 197.09 ms |
| 8 | 18.68, 17.89, 18.41, 20.28 | 196.57 ms |
| 16 | 18.68, 17.90, 18.43, 20.30 | 197.04 ms |

4 and 16 in turn, twice, since that left them apart by less than a run is (`-p6-run-conv.log`): 16 gave 18.79, 18.00, 18.55, 20.41 and 18.68, 17.90, 18.43, 20.30; 4 gave 18.66, 17.85, 18.34, 20.13 both times. Kept: 16, on this board as on the other.

*With it.* The eleven checks on the 16 GB board give llama.cpp's tokens. "Speed" has this board's table from them, "Verified" the two runs, the README's row for this board the image's size and the first row.

*Not done.* A start by the boot loader of this image on either board.

**MiniCPM5 merged (21 Dec 2026; D27).** Tim Ellis, given LFM3's figures on the 16 GB board (the entry before): "update the metrics in the README. merge into main". `main` is the branch's last commit, by a fast-forward; the tag `no-minicpm5` is the commit before the branch.

*Before it.* On the branch, on the computer: both Qwen models' `make test` and `make test-qemu` pass (304 and 20 checks for the 0.6B, 308 and 20 for the 1.7B) and all 44 Qwen images are byte for byte the baseline's (`tests/logs/2026-12-21-host-qwen-before-cpm5-merge.log`). MiniCPM5's and LFM3's suites passed on this tree with the last change to an image (the entries of `madn`): 300 and 24 for each MiniCPM5 model, 280 and 20 for LFM3. On the boards through the loader: MiniCPM5's twelve checks for each model on each board, LFM3's eleven on each.

*The README's table.* Every row is the image `main` now builds, each board's own run: the Qwen rows are images that did not change, the MiniCPM5 and LFM3 rows are of 21 Dec 2026 ("Speed" names each log).

*Not done.* "Not verified" has it: the MiniCPM5 and LFM3 images since 21 Dec 2026's changes started by the boot loader (MiniCPM5 on the 16 GB board not at all), an SSD, the port for programs on a board's pins with MiniCPM5.

**A candidate on a branch, not in the tree: the 6-bit batch kernel's quarters written out (21 Dec 2026).** Tim Ellis, told why it had been left out: "save the 6 bit kernel idea somewhere we can come back to it". The branch is `k6-written-out` (`282b591`), one commit on `main`: `rows6x4` in `engine/cpm5mm.s` with the four quarters of a 256 as a macro used four times, the first a `mul` where the loop cleared eight registers and used `mla`, and no loop counter.

```
prompt 195.02 tok/s, from 194.16; decode 28.91, from 28.94
```

MiniCPM5-1B's first parity prompt on the 16 GB board through the loader, no display, the first of three runs each; "from" is the looped kernel, the tree's, in the same run of candidates (`tests/logs/2026-12-21-pi5-16gb-cpm5-1b-g3-cands.log`, `k6x` and `k6`). The other two runs: 195.15 and 28.92, 195.16 and 28.92, for 194.27 and 28.93, 194.16 and 28.92. That was before the day's two later changes (one job quantising a matmul's vectors, attention's `madn`), which the branch has.

*Why it was left.* 752 bytes (2.5% of the image) for 0.44% of a prompt, about 0.8 ms of the 34-token one, and nothing for decode, whose rows are not this kernel's. The two rows a turn it builds on gave 4% and took 208 bytes off.

*The branch.* Both models' images 30,252 bytes for 29,500 (the 1B's CRC-32 `4eca703a`, with `RAM=8` `5fc44194`; the 2B's `c5d7e6e0` and `8898dcfa`); `engine/cpm5mm.s` 6,544 for 5,792. `make test` and `test-qemu` pass for both models, 300 and 24 checks each, every logit llama.cpp's (`tests/logs/2026-12-21-host-cpm5-k6-written-out.log`, on the branch). No other image is touched: the file is in MiniCPM5's two only.

*Not done.* The branch's images on a board. To go in it needs its timing on this tree, both models on both boards, the prompt up and decode not lower; and his word. "Possible later improvements that wait for a decision" has the row.

**LFM3: a prompt that was stopped left the next turn other inputs (21 Dec 2026).** Found by a check written on the branch `qwen35` for Qwen3.5's states (the next entry). Tim Ellis, told of it: "fix lfm3 too", and "we should benchmark and optimise the fix when we get there if it lowers performance".

*What was wrong.* `generate` takes back a prompt that is stopped: the position goes back to where the turn began, and the turn is as if never given. A cache is cut back by that. LFM3's convolutions keep their inputs for the last 16 positions of a layer, a position at its low four bits, and read the six before a token's own; a prompt of 11 tokens or more has written over the six before the turn by then. The next turn's first six tokens then got other inputs than llama.cpp gives them, and through attention every token after them did: on the computer a prompt of 10 tokens taken back before a conversation's last turn leaves every logit as it was, and one of 11 does not. It has been so since the model was added (D22, 18 Dec 2026). What stops a prompt is the port for programs' CANCEL, which `generate` looks for before each batch. The port's own check of it (`tests/protocol.py`) looks at positions and counts, which were right.

*The fix.* `engine/lfm3.s` keeps the six positions' inputs before a turn, every layer's, when the turn's first pass comes, and puts them back when a first pass comes at that position again, which only a turn begun again is. 1.2 MB copied at a turn's first pass, and at each of the two or three tokens that close a reply, which are passes of their own; nothing in a decoded token's pass. (Replaced the same day by a table of places, with nothing copied: the entry after the next.)

*What holds it.* `tests/run.s` takes a prompt that is taken back (an exclamation mark where a part ends), and `tests/lfm3_record.py --verify` runs two conversations again with two in them, one of 7 tokens before the first turn and one of 130 before the last, for the same hash of logits. LFM3 failed both and passes both; MiniCPM5, with no such inputs, passed as it was. `make MODEL=lfm3 test`, `test-qemu` and `test-serial`: 282, 20 and 11 checks (`tests/logs/2026-12-21-host-lfm3-turn-again.log`). The 44 Qwen3 images and the 28 of MiniCPM5 are byte for byte as before.

*Size.* 152 bytes in `engine/lfm3.s` (2,812 from 2,660): the image is 32,104 bytes from 31,960, and 1.2 MB more of the arena. They buy a conversation that is llama.cpp's after a cancelled prompt.

*Not done.* The image on a board. Its prompt and its reply are to be timed against the image before it, on both boards, and the copy made smaller if the prompt is slower by it: the 13 layers that are convolutions alone would halve it. "Not verified" has it.

**Qwen3.5-0.8B, -2B and -4B: three more images, on the computer (21 Dec 2026; D28).** Tim Ellis: "lets add qwen 3.5 support for 0.8B, 2B and 4B (4B might not fit on 8GB) before we do all the boot-loader starts. lets do it in a branch. again while doing this if existing qwen support is reused review this for cpu/neon/platform specific optimisations, add the new support. performance but not at a loss of quality." The weights are unsloth's Q4_K_M files, his choice of the three offered, and the 0.8B's too. The branch is `qwen35`; the tag `no-qwen35` is the commit before it. `docs/DESIGN.md` has the model and the engine (D28, and section 7, "Qwen3.5").

*What is new.* `engine/q35.s`, the forward pass: three recurrent layers and one of gated attention in every four. `engine/q35x.s`, what no other model has: a head's state through a token, the convolution, the 8-bit rows, the gates and the decay, the rotation. In `engine/cpm5mm.s`, 5-bit rows beside MiniCPM5's two kinds, and an embedding row from a 6-bit one; in `engine/lfm3x.s`, attention over heads of 256; in `smp.s`, the value heads of a pass as a job. `tools/q35_export.py` writes `.asmbin` v9. The Qwen3 images' own files (`engine/matmul.s`, `matmul4.s`, `transformer.s`, `head2.s`) are not in these: what they share with the others is MiniCPM5's and LFM3's, whose arithmetic is llama.cpp's already.

*What holds it.* llama.cpp at 3ea58b1 on unsloth's files. For each model seven prompts and six conversations: the tokens at 1, 2, 3, 4 and 8 threads, and every logit, 248,320 a token: 560, 554 and 560 sets for the prompts at each of 1, 3 and 4 threads, and 4,115, 4,402 and 4,393 for the conversations, the longest to position 1,710. Two conversations again with prompts taken back, which is what holds the four states a recurrent layer keeps; that check is the one that found LFM3's fault (the entry before). The image under KVM: the prompts as boots, the session, the conversations typed, the refusals. Each routine against NumPy, natively and on an emulated Cortex-A76. `make test` and `test-qemu`: 312 and 24 checks for each model; the 0.8B's `test-serial`, 11 (`tests/logs/2026-12-21-host-q35.log`). The tokenizer against llama.cpp's on 1,500 made-up texts of the 0.8B's: none differs; the table of classes is llama.cpp's for every code point.

*Found on the way.* The 4B's file, 2.74 GB, is more than QEMU 8.2 reads as an initrd: `tests/qemu.py` gives it to QEMU in parts of 1 GiB by the loader device, with a device tree that says where it lies. LFM3's and MiniCPM5's tables of character classes are Python's (Unicode 15.0) and differ from llama.cpp's (15.1) in 622 ideographs, U+2EBF0 to U+2EE5D; Qwen3.5's has them. Those two models' files are as they were: a file with the table changed has another checksum, and that is not decided.

*The other images.* The 44 Qwen3 images and the 28 of MiniCPM5 are byte for byte as before the branch; LFM3's 14 changed with the entry before and not with this. `make MODEL=0.6b test` 304 checks, `MODEL=1.7b` 308, `MODEL=cpm5-1b` 302 with the two new ones; the port for programs with the 0.6B and with MiniCPM5-1B, 11 each.

*Size.* 35,880 bytes for each of the three, as a card's and with `RAM=8`. Per file: `boot.s` 900, `fdt.s` 1,053, `drivers.s` 992, `runtime.s` 1,112, `smp.s` 1,328, `kernel.s` 3,612, `serial.s` 876, `sd.s` 840, `fat.s` 492, `fbcon.s` 1,716, `fan.s` 312, `engine/math.s` 2,256, `engine/cpm5mm.s` 7,472, `engine/lfm3x.s` 6,292, `engine/q35x.s` 1,580, `engine/tokenizer.s` 1,400, `engine/q35.s` 3,568. "Size" says what the 6,380 over MiniCPM5's buy. The models' files: 534,925,760 bytes, 1,283,244,480 and 2,743,340,736; a decoded token reads 522 MB, 1,270 MB and 2,730 MB of them.

*Not done.* Any board. Every constant a board decides is MiniCPM5's or a first guess, and `docs/DESIGN.md` names them: where the file and its copies lie (the 4B's one copy on the 8 GB board among them), the chunks, the cores a decoded token takes, attention's run. There are no speeds, and the README's table has no row for these models until a board gives one. "Not verified" has the rest.

**LFM3: the turn that begins again, with nothing copied (21 Dec 2026).** The fix two entries before was to be timed; Tim Ellis: "start testing something on device in parallel". It was slower on a prompt, and it was wrong in a second way. This entry replaces it.

*The first form on the board.* The 16 GB board, each image sent through the loader on its card and built to read the card's `lfm3.asmbin`, the model read from the card, five prompts a run, the runs one after another, all warm. Prompt and decode, tok/s:

| Run | Image | phase1-cache-64 | en-concise-64 | ru-utf8-64 | logic-math-96 | think-mode-192 |
| --- | --- | --- | --- | --- | --- | --- |
| u1 | before the fix | 111.99, 16.59 | 106.17, 15.91 | 112.27, 15.68 | 111.51, 17.01 | 97.24, 17.84 |
| u2 | the copy | 111.92, 16.58 | 106.05, 15.91 | 112.14, 15.68 | 111.37, 17.01 | 97.07, 17.75 |
| u3 | before the fix | 111.97, 16.58 | 106.21, 15.90 | 112.21, 15.68 | 111.45, 17.01 | 97.30, 17.75 |
| u4 | the copy | 111.84, 16.59 | 106.06, 15.91 | 112.18, 15.68 | 111.39, 17.01 | 97.10, 17.75 |
| u5 | before the fix | 111.93, 16.58 | 106.17, 15.91 | 112.22, 15.69 | 111.42, 17.01 | 97.17, 17.76 |
| v1 | the table, its first form | 112.01, 16.59 | 106.22, 15.91 | 112.26, 15.68 | 111.41, 17.01 | 97.26, 17.75 |
| v2 | before the fix | 111.96, 16.59 | 106.17, 15.91 | 112.24, 15.68 | 111.40, 17.01 | 97.22, 17.75 |
| v3 | the table, its first form | 111.99, 16.58 | 106.22, 15.91 | 112.26, 15.68 | 111.47, 17.01 | 97.21, 17.75 |
| v4 | before the fix | 111.96, 16.58 | 106.14, 15.91 | 112.22, 15.68 | 111.42, 17.08 | 97.21, 17.84 |
| v5 | the table, its first form | 112.01, 16.58 | 106.19, 15.91 | 112.18, 15.68 | 111.42, 17.08 | 97.24, 17.84 |
| v6 | the copy | 111.95, 16.58 | 106.04, 15.91 | 112.15, 15.68 | 111.33, 17.01 | 97.10, 17.75 |
| w1 | the table | 112.06, 16.58 | 106.21, 15.91 | 112.23, 15.68 | 111.49, 17.01 | 97.19, 17.75 |
| w2 | before the fix | 111.95, 16.59 | 106.11, 15.93 | 112.11, 15.69 | 111.44, 17.02 | 97.19, 17.75 |
| w3 | the table | 111.99, 16.58 | 106.18, 15.91 | 112.25, 15.68 | 111.48, 17.01 | 97.25, 17.75 |
| w4 | before the fix | 111.97, 16.59 | 106.11, 15.93 | 112.17, 15.69 | 111.41, 17.01 | 97.14, 17.85 |
| w5 | the table | 111.88, 16.61 | 106.22, 15.91 | 112.26, 15.68 | 111.49, 17.01 | 97.18, 17.75 |
| w6 | the table | 111.98, 16.58 | 106.24, 15.91 | 112.25, 15.68 | 111.52, 17.01 | 97.21, 17.75 |

Run w6 is the first five of the eleven checks. The logs are `tests/logs/2026-12-21-pi5-16gb-lfm3-u1-lt0.log` to `-w6-all.log`, named by run. The image that copied (32,104 bytes, crc32 `0c04af12`) is lower on the prompt in every row of u2 and u4 than the runs of the image before the fix (31,960, `450ec2ee`) beside them, and the same on decode.

*What else was wrong with it.* `each_range` gives each core a copy of the context in its frame, and the frame had 400 bytes for it by a number written there. The fix made the context 408: the turn's first position lay in the eight bytes above the frame, which are the caller's. Every check passed and the board ran with it. It showed when the context grew again and every logit was wrong.

*The fix now.* A layer keeps its inputs at 22 places, where it kept 16 and six apart. A table of 22 bytes in the context says which place is whose: six for the positions before the turn, and sixteen that the turn's positions go round. A turn's first pass brings the places of the six before it to the table's head, by six swaps; one that comes at the position the last one came at leaves the table, and the turn begins again with what it had; one further back begins a conversation, where nothing before it is read. Nothing is copied. `each_range`'s frame is the context's size by its name, here and in `engine/cpm5.s`, whose bytes are the same by it. A first form made the table again from a mask of the places taken: 96 bytes more (the image 32,200, `ee439be0`), and no faster.

prompt 111.98 tok/s, from 111.97; decode 16.58, from 16.59
The first parity prompt in the run of the eleven checks (w6, the image of 32,104 bytes, `fabbc16b`); "from" is the last run of the image before the fix (w4). The display's state was not looked at: the decode is what this board gives with none.

The table's two forms have six runs with a run of the image before the fix beside them, thirty rows. The prompt is lower than in a run beside it in three (v3's last by 0.01, v5's third by 0.04, w5's first by 0.09) and no lower in the rest; decode is the same.

*What holds it.* `make MODEL=lfm3 test`, `test-qemu` and `test-serial`: 282, 20 and 11 checks, and a prompt of 0, 1, 5, 6, 9, 10, 11, 16, 17, 21, 22, 48 and 130 tokens taken back before a conversation's last turn leaves every logit (`tests/logs/2026-12-21-host-lfm3-places.log`). On the board the eleven checks, every token llama.cpp's (`tests/logs/2026-12-21-pi5-16gb-lfm3-w6-all.log`). The 44 Qwen3 images, the 28 of MiniCPM5 and the 42 of Qwen3.5 are byte for byte as before.

*Size.* `engine/lfm3.s` is 2,804 bytes: 8 less than with the copy, 144 more than before the fix. The image is 32,104, as with the copy, and every other form is as "Size" had it; the arena has the same 1.2 MB more.

*With it.* Qwen3.5's seven prompts on an emulated Cortex-A76, which the entry before had as not run: 14 checks for each of the three models (`tests/logs/2026-12-21-host-q35-a76.log`). "Speed" (LFM3's table on the 16 GB board), "Size", "Verified", "Not verified", the convolution's point in `docs/DESIGN.md`, and the README's 16 GB cell.

*Not done.* The 8 GB board, whose figures are of the image before the fix. The image started by the boot loader. A prompt stopped on a board. Asked whether this gains elsewhere (Tim Ellis: "can the no copy thing improve performance elsewhere too", "i mean for other models"): Qwen3.5 keeps the three inputs before a turn by a copy of the same kind (`engine/q35.s`), and a table there is to be timed when those images reach a board; Qwen3 and MiniCPM5 copy nothing at a turn.

**Qwen3.5 on the 16 GB board: the first starts (21 Dec 2026).** Tim Ellis: "stick now in pi", then "pi on and stick in".

*How.* The stick LLMUSB in a blue socket, the card left in. The board takes the stick before the card, so the stick's `kernel_2712.img` was made the loader (the MiniCPM5 image that was there is kept on it as `cpm1b-16.img`), and the three files are on it as `q3508.asmbin`, `q352b.asmbin` and `q354b.asmbin` (their SHA-256 the tree's). Each image is the tree's `DISK=usb` one built to read its file's name, the tree's in every other byte: 37,640 bytes, crc32 `239bbbc9`, `ab54aff4` and `b513c5da`. The first try went before the stick was in and ended `fatal: no model` (`tests/logs/2026-12-21-pi5-16gb-q35-08-x1-first.log`).

*What came.* Each started, and the first parity prompt's tokens are llama.cpp's with each. Prompt and decode, tok/s, the first run after a start, nothing tuned, the display's state not looked at:

| Model | Arena | Prompt | Decode | Log |
| --- | --- | --- | --- | --- |
| 0.8B | 6,145 MiB | 152.62 | 19.69 | `tests/logs/2026-12-21-pi5-16gb-q35-08-x2-first.log` |
| 2B | 5,816 MiB | 74.79 | 10.08 | `tests/logs/2026-12-21-pi5-16gb-q35-2b-x3-first.log` |
| 4B | 3,527 MiB | 30.40 | 4.66 | `tests/logs/2026-12-21-pi5-16gb-q35-4b-x3-first.log` |

The 0.8B's prompts again, a second run (`tests/logs/2026-12-21-pi5-16gb-q35-0.8b-y1-all.log`): six of the seven, every token llama.cpp's, 152.38 and 19.67 for the first. The seventh, of 956 characters, never ran: the shim writes a sent image's bootargs over the firmware's own, they were longer, and the image started with none (the `!` in the log). `tests/hw.py` now types a prompt of more than 300 characters at the console; that has not run on a board. The run was stopped there, Tim Ellis being away: the conversations, and the 2B's and the 4B's other prompts, are not run.

*What the reply's time is, on the computer.* The pass timed part by part in a scratch build (a Cortex-X925, so the shares are not the Pi's): of a decoded token of the 0.8B the output layer is 34%, the feed-forward's two matmuls 29%, a recurrent layer's three 25%, its state 4% and attention's 5%; of the 2B's, 29%, 43%, 21%, 2% and 4%.

*Looked at and left: the output layer in two stages.* `engine/head2.s`'s coarse copy (one scale a row, 64 columns as they are, 4-bit codes) would have about 110,000 of the 248,320 rows done again for the middle one of 189 tokens of the 0.8B, its limits being as wide as the logits are spread, as with MiniCPM5. With the rows' own scales and 4-bit codes, 16,000 a token on average with the 0.8B and 57,000 with the 2B; with 5-bit codes 430 and 790, but that copy is 85% of the rows' own bytes. So these images keep every row for every token.

*Not done.* Everything a board decides (the entry before the last names it), the conversations, the 8 GB board, a start by the boot loader.

**LFM3 and MiniCPM5: the tokenizer's classes are llama.cpp's, and LFM3's merges past 2^18 are made (22 Dec 2026).** Found while Qwen3.5's exporter was written (D28): its classes had to be llama.cpp's table's, and LFM3's and MiniCPM5's were Python's. Tim Ellis: "push yes, what is class table fix?", then "yes, and assess the performance impact and report on that directly".

*What was wrong.* Two faults in the tokenizer, neither reached by a recorded prompt, so every recorded token was and is llama.cpp's.

1. The classes. A text is split into pieces by each code point's class, and the exporter took the classes from Python's `unicodedata`, Unicode 15.0. llama.cpp's table is 15.1's, in which 622 ideographs more are letters (U+2EBF0 to U+2EE5D). After one of them an apostrophe's piece is another: `\U0002ebf0's` gave other tokens than llama.cpp's with LFM3 and with both MiniCPM5 files. Qwen3.5's files had them already.
2. LFM3's merges. `engine/tokenizer.s` keeps a pair's key as its rank and its place in 32 bits, the top one for "no merge": 18 bits of rank. LFM3 has 293,320 merges, and the 31,176 of rank 262,144 and above were never made (six full stops, a per cent sign before an empty line, Hebrew points among them). In `main` since D22. MiniCPM5 has 129,794 merges and Qwen3.5 247,587.

*The fix.* `tools/lfm3_export.py` sets those ideographs as letters whatever the Python, and refuses a file with more merges than the image can tell apart. In the LFM3 image alone a rank is 19 bits, and all of them set is the empty rank (`RANK19`): 4 bytes in `engine/tokenizer.s`, 1,528 from 1,524, and the image's size as before, 32,104. The three model files are new, each 256 bytes more (its table of classes):

| File | Bytes | SHA-256 |
| --- | --- | --- |
| `models/lfm3-1.7b-q4_0.asmbin` | 1,126,122,816 | `d536699c...3771` |
| `models/minicpm5-1b-q4_k_m.asmbin` | 697,997,632 | `eb60ebf6...1707` |
| `models/minicpm5-2b-q4_k_m.asmbin` | 1,571,241,408 | `22ccfe66...27b1` |

*How it is held.* `tests/lfm3_record.py` records four texts' ids from llama.cpp besides the prompts, for the tokenizer alone, and `tests/parity.py` compares them: those ideographs before an apostrophe; pairs of rank 2^18 and above; marks and numbers; what follows an apostrophe. With the old file the first fails for LFM3 and both MiniCPM5; with the old tokenizer the second fails for LFM3. All six llama.cpp models were recorded again (llama.cpp built for the Cortex-A76, `--build build-a76`): every recording byte for byte but `MANIFEST.json`, which has the texts and the new file's sum. Against llama.cpp's tokenizer on random texts of mixed scripts, marks, numbers and punctuation (a scratch script): LFM3 44 of 600 differed before, 41 with the classes alone, none with both; then 1,500 more, none for LFM3 and none for either MiniCPM5 (4 of 600 before).

Suites, on the computer (`tests/logs/2026-12-22-host-tokenizer-classes.log`): `make test` for LFM3 286 checks, MiniCPM5-1B and -2B 306 each, Qwen3.5's three 316 each, Qwen3-0.6B 304 and -1.7B 308; `test-qemu` for LFM3 20 and MiniCPM5 24 each; `test-serial` for LFM3 11; `test-a76` for the six llama.cpp models. No failure.

*Images.* Qwen3's 44, MiniCPM5's 28 and Qwen3.5's 42 are byte for byte what they were. LFM3's 14 are other bytes of the same sizes (37 symbols move by 4): the card's 32,104 crc32 `92f4a35f`, `RAM=8` `e9e81dc6`, `DISPLAY=0` 30,240 `4ca88f00`, `DISK=usb` 33,928 `e17e5c5c`, `DISK=nvme` 33,536 `6d5aecdd`, `BOARD=virt` 28,196 `d17afe00`.

*On the 16 GB board (21 Dec 2026).* Through the loader, the model on the stick LLMUSB, old and new side by side on it, each image the tree's `DISK=usb` one built to read its file's name; five prompts and the conversation `maths`, in turn, twice round; the display's state not looked at. Every token llama.cpp's in every run. Prompt and decode, tok/s; the last column the conversation's decode:

| Run | What | `phase1-cache-64` | `en-concise-64` | `ru-utf8-64` | `logic-math-96` | `think-mode-192` | `maths` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| LFM3 `ta4` | image and file before | 111.95 / 16.54 | 106.17 / 15.85 | 112.20 / 15.62 | 111.39 / 16.94 | 97.18 / 17.69 | 18.94 |
| LFM3 `ta5` | new image, new file | 112.02 / 16.53 | 106.17 / 15.86 | 112.21 / 15.64 | 111.45 / 16.96 | 97.21 / 17.79 | 18.95 |
| LFM3 `ta6` | new image, old file | 111.97 / 16.53 | 106.18 / 15.85 | 112.20 / 15.64 | 111.41 / 16.95 | 97.23 / 17.70 | 18.93 |
| MiniCPM5-1B `tb3` | file before | 197.95 / 28.93 | 190.88 / 27.35 | 204.07 / 28.12 | 209.09 / 27.81 | 178.17 / 28.30 | 28.31 |
| MiniCPM5-1B `tb4` | new file | 197.87 / 28.95 | 190.82 / 27.37 | 203.93 / 28.12 | 209.11 / 27.80 | 178.33 / 28.30 | 28.32 |
| MiniCPM5-2B `tc3` | file before | 72.06 / 11.41 | 70.24 / 11.24 | 74.90 / 11.39 | 76.21 / 11.33 | 66.30 / 11.56 | 11.55 |
| MiniCPM5-2B `tc4` | new file | 72.12 / 11.41 | 70.27 / 11.24 | 74.93 / 11.39 | 76.26 / 11.33 | 66.25 / 11.56 | 11.55 |

The first round reads the same (`ta1` to `ta3`, `tb1`, `tb2`, `tc1`, `tc2`). No direction: where a figure is lower it is by less than two runs of one image differ. MiniCPM5's images are the bytes they were. Logs: `tests/logs/2026-12-21-pi5-16gb-lfm3-ta1-cl_o.log` to `-ta6-cl_x.log`, `-cpm5-1b-tb1-c1_o.log` to `-tb4-c1_n.log`, `-cpm5-2b-tc1-c2_o.log` to `-tc4-c2_n.log`.

*Not done.* The 8 GB board: not timed with the new files or LFM3's new image. A start by the boot loader. A card or stick written before this has the old file: the image reads it as before, and those ideographs and LFM3's late merges give other tokens than llama.cpp's until its file is replaced.

**Qwen3.5 on the 16 GB board: every prompt and conversation (22 Dec 2026).** Tim Ellis, of the stick: "in and on".

*How.* As the first starts: the stick LLMUSB in a blue socket of the 16 GB board, the card left in, the stick's start file the loader, each image the tree's `DISK=usb` one with its file's name on the stick in the place of `model` (37,640 bytes, crc32 `239bbbc9`, `ab54aff4` and `b513c5da`; five bytes from the tree's). `tests/hw.py` with each model's recordings, 4 cores at 2.9 GHz, the display's state not looked at.

*What came.* Thirteen checks for each model, seven prompts and six conversations, every token llama.cpp's (`tests/logs/2026-12-22-pi5-16gb-q35-0.8b-y2-all.log`, `-2b-y2-all.log`, `-4b-y2-all.log`). The prompt of 711 tokens, which the shim cannot pass, was typed at the console by `tests/hw.py` and gives llama.cpp's tokens with each. The prompts' rates are in "Speed". Decode over a whole conversation, tok/s:

| Conversation | 0.8B | 2B | 4B |
| --- | --- | --- | --- |
| edit, 4 turns | 19.45 | 10.24 | 4.38 |
| email, 4 turns | 21.41 | 11.11 | 4.76 |
| maths, 4 turns | 18.59 | 10.13 | 4.25 |
| maths-think, 4 turns | 18.93 | 10.09 | 4.31 |
| trip-full, 1 turn | 19.48 | 10.31 | 4.66 |
| hash-full, 1 turn | 19.92 | 10.11 | 4.52 |

*Not done.* Nothing is tuned on a board: these are the rates of the images as the computer left them. The 8 GB board, a card, a start by the boot loader.

**Qwen3.5 with the head: two more images, on a branch (22 Dec 2026; D29).** Tim Ellis: "do we have MTP available? this has a speedup in ollama", "wouldnt this have a big effect on the 4B and possibly the 2B?", and when the files had been looked at: "maybe we should fix separate MTP version of 4B and 2B to start with and make it optional or a separate model in the list? in a branch". The branch is `q35-mtp`, off `qwen35`; the tag `no-mtp` is the commit before it.

*What is new.* `MODEL=q35-2b-mtp` and `q35-4b-mtp`: images for unsloth's files that carry the model's head for multi-token prediction, each a model of its own beside the plain one, with other weights in the trunk and so other replies. A decoded token goes through the trunk with the two tokens the head guesses after it, and a guess that is the token the pick comes to needs no pass of its own. A guess is only a token to try: the reply is llama.cpp's tokens whatever the head says. `docs/DESIGN.md`, section 7, has the head, its cache and what changes in a pass. `tools/q35_export.py` writes `.asmbin` v10 for such a file, `tests/run.s` decodes as `generate` does and counts the guesses, and `tests/parity.py` holds that half of them are right.

*What holds it.* llama.cpp without its draft on the same file, as D28: `make MODEL=q35-2b-mtp test` 319 checks, `test-qemu` 24, `test-a76` 19, `test-serial` 11; the 4B's 319, 24, 19 and 11 (`tests/logs/2026-12-22-host-q35-mtp.log`). Every logit of every row of every pass is llama.cpp's. The head has no oracle, since llama.cpp's own guesses are not recorded and a wrong one costs time and no token: over the seven prompts at five thread counts 1,585 of the 2B's 2,360 guesses are the token that came, and 1,635 of the 4B's 2,260.

*Found on the way.*

1. The last layer. llama.cpp takes a call's last token alone through the last layer after its attention, and the other images leave the other rows there too. With the head every row goes on, and the last row was then summed as one of a four: the first logits after a prompt whose length is a multiple of four differed in 7 of the 2B's 29 logit checks and 8 of the 4B's, every token still llama.cpp's. Eight instructions after the last layer's attention take that four out of the call's fours, and all 29 pass for both.
2. Three guesses and four gave wrong tokens in a scratch build: a recurrent layer keeps the states after a pass's last three rows, which is a token and two guesses. `engine/q35.s` does not assemble with more than two.
3. `tests/q35_kernel.py`'s cases for the head's first matrix made the 4B's input more than the test driver reads (96 MB). They are smaller, and the 4B's width is among them.

*On the board: the 2B on the 16 GB Pi, not a gain yet.* As the entry before: the stick LLMUSB in a blue socket, the card left in, each image through the loader, the plain 2B's stick image (37,640 bytes, crc32 `ab54aff4`) and the one with the head (38,808 bytes, crc32 `370f01a8`: the tree's `DISK=usb` image built to read `q352bm.asmbin`) in turn, twice round; the display's state not looked at. Every token is llama.cpp's for its file in all four runs (`tests/logs/2026-12-22-pi5-16gb-q35-2b-ma1-qu2b.log`, `-mtp-ma2-qc2.log`, `-ma3-qu2b.log`, `-mtp-ma4-qc2.log`). Prompt and decode, tok/s, the first round; the second is within 1% of it in every figure:

| Check | Plain, prompt | Plain, decode | With the head, prompt | With the head, decode |
| --- | --- | --- | --- | --- |
| phase1-cache-64 | 74.74 | 10.08 | 71.79 | 7.93 |
| en-concise-64 | 68.52 | 10.08 | 65.59 | 8.36 |
| ru-utf8-64 | 73.34 | 9.97 | 70.87 | 8.42 |
| logic-math-96 | 78.50 | 9.86 | 74.91 | 11.23 |
| think-mode-192 | 63.62 | 9.86 | 61.65 | 11.60 |
| maths, 4 turns | | 10.13 | | 11.39 |

The two are different files and write different replies, so this compares tokens a second and not one reply's time. A pass with the head takes 227 ms in the first prompt's reply (its 7,943 ms over the 35 passes the computer counts for it) where a token alone takes 98: three rows through the trunk, the head's layer, and the head's two reads of the output layer, one for each guess. So a reply is faster where most guesses are right and slower where under half are; and a prompt is read 4% slower, for the head's rows at its end. The arena is 5,769 MiB where the plain image's is 5,816.

*On the computer: what there is to tune.* Scratch builds, none of them in the tree; each gives llama.cpp's tokens and logits. Guesses that are the token that came and tokens a pass, over the seven prompts and each conversation's first turn at 4 threads:

| | 2B, right | 2B, tokens a pass | 4B, right | 4B, tokens a pass |
| --- | --- | --- | --- | --- |
| One guess | 76.8% | 1.76 | 83.5% | 1.82 |
| Two, as the tree has | 66.1% | 2.30 | 72.7% | 2.43 |
| Three, a state more kept | 54.6% | 2.61 | 64.0% | 2.88 |
| Four, two more | 46.0% | 2.80 | 54.3% | 3.12 |
| Five, three more | 39.7% | 2.94 | 46.8% | 3.29 |
| Two, a guess from the output layer's first 98,304 rows | 64.5% | 2.27 | 70.0% | 2.38 |
| Two, from its first 64,000 | 62.4% | 2.23 | 66.4% | 2.31 |
| Two, from its first 32,000 | 59.9% | 2.18 | 64.2% | 2.27 |
| Three, from its first 64,000 | 51.2% | 2.51 | 57.9% | 2.70 |
| Four, from its first 98,304 | 45.0% | 2.76 | not run | not run |
| Five, from its first 32,000 | 34.8% | 2.70 | 39.0% | 2.91 |

A guess from the first rows alone would leave most of the head's two reads of the output layer out, and a wrong guess still costs no token; it is not built into the tree, and is Tim Ellis's to decide, since a coarser first pass of the output layer is among what was rejected for Qwen3. unsloth's files have no list of the tokens a guess may be (llama.cpp reads one where a file has it). The head given only the reply's positions, and not the prompt's, guesses worse: 58.1% and 2.14 tokens a pass for the 2B, and that is dropped. For the board there is a scratch image that takes the guesses, the rows and the cores of a pass's matmuls as boot arguments and prints a turn's time in the head and in the pass; none of that goes into the tree, where each would be an option without a user (rule 3), until a figure picks one value.

*Size.* 36,984 bytes for each of the two, as a card's and with `RAM=8`: 1,104 more than the plain images'. Per file: `boot.s` 900, `fdt.s` 1,053, `drivers.s` 992, `runtime.s` 1,112, `smp.s` 1,348, `kernel.s` 3,616, `serial.s` 876, `sd.s` 840, `fat.s` 492, `fbcon.s` 1,716, `fan.s` 312, `engine/math.s` 2,256, `engine/cpm5mm.s` 7,472, `engine/lfm3x.s` 6,292, `engine/q35x.s` 1,808, `engine/tokenizer.s` 1,400, `engine/q35.s` 4,444. With `DISK=usb` 38,808, `DISK=nvme` 38,352, `DISPLAY=0` 35,136.

*The other images.* Qwen3's 44, LFM3's 14, MiniCPM5's 28 and Qwen3.5's 42 are byte for byte what they were, each built from the commit before and from this one. With the changed tests, `make test`: Qwen3-0.6B 304 checks, -1.7B 308, LFM3 286, MiniCPM5-1B and -2B 306 each, Qwen3.5's three 316 each.

*Not done.* Anything tuned on a board: how many guesses, the rows a guess is read from, the cores a pass's matmuls take. The 4B on a board, where a token costs the most and a guess that is right saves the most. The 8 GB board, a card, a start by the boot loader. The 0.8B, which waits for these two. The README says nothing of these models.

**Qwen3.5: two states where there were four, the head's guesses tuned on the board, and the 0.8B with the head (22 Dec 2026; D28, D29).** Tim Ellis, of the 0.8B: "we should do 0.8B properly." And of work that is ready: "if stuff is ready to be committed it should be. if stuff is available to be pushed it should be."

*What changed.* `docs/DESIGN.md`, section 7, has each in full.

1. **Two states** (all six Qwen3.5 images). A recurrent layer kept four buffers of its state: the turn's start and the states after a pass's last three rows. It keeps two: the turn's start and the state in hand. A decoded token's guesses go through a state of the core's own, and what the state took of each is kept, so the next pass does the ones that stood again. Half the memory (36 MiB for the 0.8B and the 2B, 96 MiB for the 4B), no bound of three rows on a pass, and faster, most in a prompt.
2. **The head's guesses** (the images for a file with the head). Three at most where there were two. A guess is sent only where its logit leads the second largest by 1.25, or by 0.5 after the first, and the guesses end at the first that does not. A guess is read from the output layer's first 32,000 rows and those after them whose tokens are of a script the conversation has, where it was read from all 248,320. And a decoded token with one guess goes through the kernel for one vector, each row in turn, 16,384 weights' rows at a time.
3. **`MODEL=q35-0.8b-mtp`**, a third image with the head, for unsloth's `Qwen3.5-0.8B-MTP-GGUF` at revision `cf8a611f`: `.asmbin` v10, 552,106,496 bytes. Its recordings are llama.cpp's on that file, as the other two's.
4. `tests/qemu.py`: the boot that must refuse for too little RAM is given a size the model's buffers do not fit beside the file. The 0.8B's file with the head is small enough that the old rule gave it room, and it started.

*How the values were picked.* On the board, with scratch images that take the guesses and the bounds as boot arguments and print a pass's time; none of that is in the tree. A pass on the 2B over the first prompt's reply, by the guesses sent with the token (`tests/logs/2026-12-22-pi5-16gb-q35-2b-mtp-ne1-tune.log` to `-ne6-tune.log`; the 4B's are `-q35-4b-mtp-nf1-tune.log` to `-nf4-tune.log`: 217.3, 335.5, 347.0 and 354.9 ms):

| Guesses | A pass, ms | Of it the output layer |
| --- | --- | --- |
| None | 95.5 | 26.0 |
| 1 | 142.6 | 37.4 |
| 2 | 148.0 | 38.0 |
| 3 | 153.1 | 38.2 |
| 4 | 177.8 | 50.8 |
| 5 | 188.6 | 51.5 |

A pass of more than one row goes through the prompt's kernel, four rows at a time: half as much again as a token alone whatever the count up to four, and a fifth row begins a second four. So the first guess must be right about half the time to pay and a second or a third about one time in seven, which is the two bounds; and four guesses or five do not pay. Bounds of 2.0 and 1.25, 1.25 and 0.5, 1.25 and none, 1.0 and none and 0.5 and none were timed on the 2B and the 4B (`-ne7-tune.log` to `-ne13-tune.log`, `-nf5-tune.log` to `-nf9-tune.log`), and three of them as whole images on the 2B in one sitting (`-q35-2b-mtp-qd2-qm2b.log`, `-qd3-qf2b.log`, `-qd4-qg2b.log`, and the fourteen languages in `-lh2-qf2b-lang.log`, `-lh3-qg2b-lang.log`). A bound that follows how the last guesses did was simulated from the recorded leads and the measured costs, and gives nothing over the fixed two.

The kernel for one vector, for each row of a decoded token's pass in turn (`-q35-2b-mtp-re1-tune.log` to `-re5-tune.log`): with one guess a pass is 130.4 ms where it is 142.6; with two, 159.8 where it is 148.0; with three, 194.2 where it is 153.1. So it is taken for one guess and no more.

The rows a guess is read from: the first 32,000 are 59.9% right on the computer where all are 66.1% (the entry before), and read in an eighth of the time; the rows of the conversation's own scripts give other languages their tokens back: with the first 32,000 alone the 2B wrote Russian at 9.08 tok/s and Hindi at 8.28, and with the scripts' rows 10.29 and 11.04 (`-q35-2b-mtp-la2-qz2b-lang.log`, `-la3-qs2b-lang.log`).

*On the board.* The 16 GB board, the stick LLMUSB in a blue socket and the card left in, each image through the loader: the tree's `DISK=usb` image built to read its file's name on the stick and the tree's in every other byte. Plain: 37,864 bytes, crc32 `c54a630c`, `0a63efd3` and `6f3afc76` for the 0.8B, the 2B and the 4B. With the head: 39,896 bytes, `211c0aee`, `eb7793cc` and `4db667cc`. No display connected (Tim Ellis: "none of the qwen 3.5 was done with a display connected"). From 17:31 the board is on another power supply (Tim Ellis: "new PSU in case of stability issues"): a token alone on the 2B is 95.5 ms before it and 95.4 after. Every token in every run is llama.cpp's for its file. Prompt and decode, tok/s; a model's two images in one sitting:

| Check | 0.8B plain | 0.8B with the head | 2B plain | 2B with the head | 4B plain | 4B with the head |
| --- | --- | --- | --- | --- | --- | --- |
| phase1-cache-64 | 179.36 / 21.64 | 155.00 / 28.34 | 81.11 / 10.26 | 77.40 / 12.20 | 33.42 / 4.69 | 32.30 / 6.47 |
| en-concise-64 | 164.05 / 20.23 | 144.44 / 25.39 | 75.76 / 10.26 | 72.62 / 12.84 | 31.61 / 4.53 | 30.53 / 6.48 |
| ru-utf8-64 | 177.13 / 20.19 | 153.10 / 21.94 | 80.77 / 10.18 | 77.08 / 12.14 | 33.35 / 4.63 | 32.21 / 5.43 |
| logic-math-96 | 187.42 / 21.29 | 160.62 / 29.05 | 84.68 / 10.36 | 80.12 / 15.53 | 34.76 / 4.53 | 33.56 / 7.97 |
| think-mode-192 | 150.96 / 22.55 | 136.51 / 33.89 | 71.92 / 10.81 | 69.37 / 17.65 | 30.34 / 4.82 | 29.38 / 8.09 |
| maths, 4 turns, decode | 23.03 | 33.04 | 11.25 | 17.35 | 4.87 | 8.15 |

(`-q35-0.8b-sc1-qn08.log`, `-q35-0.8b-mtp-sc3-fa08.log`, `-q35-2b-sa1-qn2b.log`, `-q35-2b-mtp-sh2-fa2b.log`, `-q35-4b-se1-qn4b.log`, `-q35-4b-mtp-se3-fa4b.log`.) What they were as the entries before have them, the first check: the plain 0.8B 152.60 / 19.67, the 2B 74.74 / 10.08, the 4B 30.42 / 4.66; the 2B with the head 71.79 / 7.93 and the 4B with it 29.58 / 4.76 (`-q35-0.8b-qc1-qu08.log`, `-q35-4b-qb1-qu4b.log`, `-q35-4b-mtp-mb2-qc4.log`). A plain image and the one with the head are different files and write different replies, so the columns compare tokens a second and not one reply's time.

Fourteen prompts of one sentence, each in its language, 96 tokens of reply; decode, tok/s (`-sd1-qn08-lang.log`, `-sd2-fa08-lang.log`, `-sb1-qn2b-lang.log`, `-sb3-fa2b-lang.log`, `-sf1-qn4b-lang.log`, `-sf2-fa4b-lang.log`). The prompts and llama.cpp's recordings for them are not in the tree: a scratch list, the driver's check the same.

| Prompt | 0.8B plain | 0.8B with the head | 2B plain | 2B with the head | 4B plain | 4B with the head |
| --- | --- | --- | --- | --- | --- | --- |
| Swedish | 20.52 | 21.16 | 10.47 | 10.75 | 4.61 | 5.38 |
| German | 20.32 | 20.31 | 10.48 | 10.06 | 4.63 | 5.23 |
| French | 20.52 | 26.97 | 10.42 | 11.75 | 4.49 | 5.84 |
| Spanish | 20.73 | 21.74 | 10.36 | 11.05 | 4.59 | 5.35 |
| Polish | 21.72 | 19.56 | 10.54 | 9.98 | 4.63 | 5.00 |
| Russian | 20.53 | 19.88 | 10.40 | 11.73 | 4.57 | 6.14 |
| Chinese | 20.28 | 20.36 | 10.47 | 11.72 | 4.57 | 6.27 |
| Japanese | 21.16 | 22.15 | 10.43 | 10.64 | 4.57 | 5.17 |
| Korean | 20.77 | 22.53 | 10.61 | 12.88 | 4.61 | 5.48 |
| Arabic | 20.89 | 23.22 | 10.66 | 12.92 | 4.61 | 6.44 |
| Hindi | 22.36 | 24.00 | 10.69 | 12.19 | 4.63 | 6.07 |
| Turkish | 20.58 | 20.50 | 10.31 | 10.76 | 4.51 | 5.27 |
| English | 20.41 | 23.23 | 10.40 | 12.14 | 4.55 | 6.14 |
| English, code | 20.50 | 27.11 | 10.35 | 18.08 | 4.57 | 7.97 |

*Where the head is the slower.* A prompt, in every check: 3% for the 4B, 4% for the 2B and 14% for the 0.8B, for the head's rows at every position of it. The 0.8B's is more than its arithmetic: on the computer the same prompt is read 0 to 3% slower with the head, and what the rest is on the board is not found. And a reply where the head guesses badly: the 2B's German and Polish, the 0.8B's Polish and Russian. The kernel for one vector brought the 2B's German from 9.95 to 10.06 and its Polish from 9.78 to 9.98 (`-sb2-qf2b-lang.log`), not to the plain image's.

*The session.* The computer ran out of memory at 18:25, for a job that was not this one's, in the middle of a run (`-q35-2b-mtp-sg1-fa2b.log`, four checks of six, each llama.cpp's). The board was at the image's prompt after it and went on; the run was made again (`-sh2-fa2b.log`).

*What holds it.* On the computer (`tests/logs/2026-12-22-host-q35-two-states.log`): `make test`, `test-qemu`, `test-a76` and `test-serial` for each of the three with the head, 319, 24, 19 and 11 checks; `make test` and `test-qemu` for each of the three plain, 316 and 24, and the plain 0.8B's `test-a76` and `test-serial`, 18 and 11; `test-qemu` with the changed `tests/qemu.py` for Qwen3-0.6B and -1.7B, LFM3 and MiniCPM5's two, 20, 20, 20, 24 and 24. Of the head's guesses over the seven prompts at five thread counts, the token that came: 1,490 of the 0.8B's 2,090, 1,485 of the 2B's 2,095, 1,620 of the 4B's 2,150. On the board: every check of each of the six images, seven prompts and six conversations, thirteen of thirteen (`-q35-0.8b-ua1-qn08-all.log`, `-q35-0.8b-mtp-ua2-fa08-all.log`, `-q35-2b-ua3-qn2b-all.log`, `-q35-2b-mtp-ua4-fa2b-all.log`, `-q35-4b-ua5-qn4b-all.log`, `-q35-4b-mtp-ua6-fa4b-all.log`); the Speed section has their rates. The images that ran are this commit's in every byte but the file's name: built from its sources they have the crc32s above.

*Size.* 36,104 bytes for each plain image, as a card's and with `RAM=8`, 224 more than before: `engine/q35.s` 3,792 where it was 3,568. 38,136 for each with the head, 1,152 more than before and 2,032 more than the plain ones': `engine/q35.s` 5,188 where it was 4,444 (the list of rows by script, the lead and its bounds, a guess's rows of the output layer), `engine/cpm5mm.s` 7,824 where it is 7,472 in the plain images (a decoded token and one guess), `smp.s` 1,368 (a job more). The other files are as the entry before has them. With `DISK=usb` 37,864 and 39,896, with `DISK=nvme` 37,472 and 39,504. What the bytes buy is the table above.

*The other images.* Qwen3's 44, LFM3's 14 and MiniCPM5's 28 are byte for byte what they were, each built from the commit before and from this one.

*Not done.* The 8 GB board, a card, a start by the boot loader, for any of the six. The constants a board decides (where the file and its copies lie, the chunks, the cores a decoded token takes) are still MiniCPM5's or first guesses. Why the 0.8B with the head reads a prompt 14% slower on the board. German and Polish. Whether a file with the head writes better or worse replies than the plain file: only speed is measured. The fourteen prompts in the tree's own tests.

**Qwen3-4B: a sixth image, on MiniCPM5's engine and held to llama.cpp (22 Dec 2026).** Tim Ellis: "can you background task adding Qwen3 4B while this stuff is happening too"; on the board, "probably it only fits on 16GB board"; and, told that the jpr5 engine has no importance matrix for this model, "to help it choose it should do it optimally. if that means doing it another way to 1.7B, so be it." That is D30. All of it on the computer: nothing went to a board, and no speed here is measured. The branch is `qwen3-4b`; the tag `no-qwen3-4b` is the commit before it.

*The two ways.* The 1.7B's way is the jpr5 engine's Q4_K rows. Its exporter at 251f38d takes this model's sizes, but `scripts/imatrix/` has a matrix for the 0.6B and the 1.7B only, and so has its newest commit (ecd0506, 21 Dec 2026); one could be made here with its `scripts/make_imatrix.py`, and the file would then be this bench's own quantisation, which no one has weighed. The other way is MiniCPM5's (D27): llama.cpp at 3ea58b1 in D26's build as the oracle, on the Qwen team's own `Qwen3-4B-Q4_K_M.gguf` (`Qwen/Qwen3-4B-GGUF` at revision `bc64014`, 2,497,280,256 bytes, SHA-256 `7485fe6f...fdf5`). Counted from the 16 GB board's figures for the other images, expected and not measured:

| | The 1.7B's way | MiniCPM5's way |
| --- | --- | --- |
| What a prompt's kernel takes, measured on another model | 78 thousand million weights a second (the 1.7B, 55.22 tok/s) | 143 (MiniCPM5-2B, 72.13 tok/s) |
| A prompt, this model's 3.63 thousand million layer weights: expected | about 21 tok/s | about 39 tok/s |
| Read for a decoded token | about 2,330 MB | 2,491 MB |
| A reply, at the 16 GB a second both read: expected | about 6.9 tok/s | about 6.4 tok/s |

The second was taken: a prompt nearly twice as fast for a reply expected about 7% slower, and weights that are the Qwen team's as published. The 7% is the six bits of half the layers' v and down rows and of the output layer. Whether the output layer in two stages (`engine/head2.s`) would win some of it back for this model was not tried: it lost for MiniCPM5 (D27) and wins for the other Qwen3 images.

*What was built.* `MODEL=4b`: `engine/cpm5.s`, `engine/cpm5mm.s`, `engine/lfm3x.s` and the tokenizer assembled with `Q3_4B` beside MiniCPM5's symbols. A norm for each head of q and k (18 instructions in `r_qk`); `rope_apply` where MiniCPM5 has `rope_pairs`; four heads to a key head; the embedding as the output layer's 6-bit rows, a row made floats by `emb_row6`, new, where `emb_row4` was; `MAX_K` 9,728 and both chunks 24,576; `GU_ROWS` 16 and `RUN` 16. `tools/qwen3_export.py` writes `.asmbin` v11, 2,505,535,936 bytes (SHA-256 `120e615c...4e91`, CRC-32 `20c22467`), in 12 seconds. `board.inc`: the file at 1 GiB, a copy every 3 GiB. The Makefile refuses `RAM=8` with it. The first run of the whole engine against llama.cpp gave its logits bit for bit.

*The tokenizer.* The plan was the other Qwen3 images' tokenizer, which merges a text whole (D4). Against llama.cpp's tokenizer on this model's file it gave other tokens for 103 of 178 texts: the parity prompts and plain sentences agree, and text with runs of spaces, tabs, indents or source code does not. So this image has LFM3's split into pieces with Qwen's rule as llama.cpp reads it (`qwen2`): a number a piece, no piece looked up whole, no long s. With it 2,128 of 2,131 texts give llama.cpp's tokens: the recorded prompts and conversations' lines, hand-made ones (apostrophes in both cases, marks, ideographs of Unicode 15.1, white space of every kind), 600 pieces of this tree's files and 1,500 strings of characters at random. The three that differ have `<think>` typed out: llama.cpp makes that tag, and five more, its own token wherever it is written, and the images take typed text as text. The 0.6B and the 1.7B are as they were, without the split (D4).

*Checks, all on the computer.* The recordings are llama.cpp's: eight prompts and the six conversations (3,602 reply tokens, the longest to position 1,702).

| Suite | Passed | Failed |
| --- | --- | --- |
| `make MODEL=4b test` | 308 | 0 |
| `make MODEL=4b test-qemu` | 26 | 0 |
| `make MODEL=4b test-serial` | 11 | 0 |
| `make MODEL=4b test-a76` | 16 | 0 |
| `make test`, `test-qemu`, `test-serial` (the 0.6B) | 335 | 0 |
| `make MODEL=1.7b test`, `test-qemu`, `test-serial` | 339 | 0 |
| `make MODEL=lfm3 test`, `MODEL=cpm5-1b test`, `MODEL=cpm5-2b test` | 880 | 0 |

`make MODEL=4b test` has every logit: the eight prompts at 1, 3 and 4 threads (1,749 sets of 151,936) and each conversation to its last turn (4,013 sets). Log: `tests/logs/2026-12-22-host-4b.log`. QEMU 8.2 would not take the file as an initrd (`rom: file models/qwen3-4b-q4_k_m.asmbin: read error: rc=2147479552 (expected 2505535936)`: it reads an initrd with one call, and Linux gives a call 2 GiB less a page), so `tests/qemu.py` now gives a file that long as pieces of 1 GiB by loader devices, 132 MiB up in RAM, with QEMU's own device tree for the machine dumped and its two initrd addresses changed; a shorter file is the initrd as before, and `make run` asks `tests/qemu.py` for the same arguments. The image is not changed for it. `fat.s` as a Linux program loaded this model's file, 2.3 GiB in two pieces out of order, from a card's image of 3 GiB and gave its bytes back; `sd.s`, `usb.s` and `nvme.s` were read for a file past 2 GiB and count in 64 bits throughout.

*Every other image is the bytes it was.* 64 images built at `7f9ab27` and on the branch, there from nothing in a directory of their own, the same size and CRC-32 each: the 0.6B's eight, and the 1.7B's, LFM3's and each MiniCPM5's fourteen (`BOARD=virt`, `virt-llm`, and `rpi5` with each `DISK=`, with and without the screen, with and without `RAM=8`).

*Size.* `make BOARD=rpi5 MODEL=4b size`:

| File | Qwen3-4B | Qwen3-1.7B | MiniCPM5-2B |
| --- | --- | --- | --- |
| `smp.s` | 1,300 | 1,160 | 1,300 |
| `kernel.s` | 3,612 | 3,633 | 3,674 |
| `engine/math.s` | 2,256 | 3,300 | 2,256 |
| `engine/cpm5mm.s` | 5,568 | | 5,792 |
| `engine/lfm3x.s` | 4,676 | | 4,592 |
| `engine/tokenizer.s` | 1,368 | 608 | 1,572 |
| `engine/cpm5.s` | 2,060 | | 1,984 |
| `engine/matmul.s`, `matmul4.s`, `head2.s`, `transformer.s` | | 10,888 | |
| The platform's other files, the same in each | 8,293 | 8,293 | 8,293 |
| **Image**, the card's | **29,164** | **27,960** | **29,500** |

1,204 bytes more than the 1.7B's and 336 fewer than MiniCPM5-2B's. Against MiniCPM5's: `emb_row6` is 224 fewer than `emb_row4` and `rope_pairs`, `engine/lfm3x.s` 84 more for `rope_apply`, `engine/cpm5.s` 76 more for the heads' norms, the tokenizer 204 fewer than the 2B's without the whole pieces' table and the first token. The other forms: `DISPLAY=0` 27,316; `DISK=usb` 30,988 and 29,140; `DISK=nvme` 30,596 and 28,684; `BOARD=virt` 25,256.

*Not done, and what is a guess.* The image has not run on a board. First guesses, none timed: the file at 1 GiB and the copies 3 GiB apart; the chunks of 24,576; `GU_ROWS` 16; `RUN` 16; a decoded token on two cores; rows asked for 3,072 bytes ahead. The two expected rates above are counts. Not built: an image for the 8 GB board, where the file and one copy would fit and three would not. `make MODEL=4b probe` does not link, as LFM3's and MiniCPM5's do not. For the bench: `models/qwen3-4b-q4_k_m.asmbin` as `model.asmbin` on the card or stick, 2,505,535,936 bytes, and `build/rpi5-4b/image.img` (the card's) or `build/rpi5-4b-usb/image.img`, on the 16 GB board.

**Qwen3.5: a pass's buffers lie about a line of RAM's addresses, and a supply that sagged under a long prompt (23 Dec 2026; D28, D29).** Tim Ellis, of what the Qwen3.5 entry before left open: "all these should really be fixed by now. fix them FIRST before merging". And of each board's supply: "boosted 0.2v, power cycled, go", "16gb boosted 0.2v, power cycled, go".

*What was found.* The Qwen3.5 entry before could not say why the 0.8B with the head reads a prompt 14% slower on the board than the plain 0.8B. It is where a pass's buffers lie. `model_init` takes the 48 rows (BATCH) of a pass's buffers from the arena after the last copy of the file, so a file of another size puts them elsewhere; and the lines of D11, within which two streams hold each other up, count for the buffers as for the weights: every 2 GiB from an even GiB on the 16 GB board, every 1 GiB on the 8 GB one. The plain 0.8B's rows on the 16 GB board lay with 20.6 of the 48 below the 10 GiB line, by where its file ends; the head's lay all on one side. The plain image built with its rows where the head's lie reads the first prompt at 162.67 tok/s where it reads 179.24 (`tests/logs/2026-12-22-pi5-16gb-q35-0.8b-xe1-xu1.log`), and odd lines and half lines do nothing (`-xh1-yd1.log`, `-xh2-yd2.log`).

The plain 0.8B with a given count of its 48 rows below the line, scratch builds that take the count as a constant; the first prompt (34 tokens) and the long one (711), prompt tok/s, and the long one's decode. The 16 GB board, the 10 GiB line (`-xg1-yb1.log` to `-xg7-yc2.log`; 20.6 is the tree before this, `-xf1-ya0.log`); the 8 GB board, a 1 GiB line (`tests/logs/2026-12-23-pi5-8gb-q35-0.8b-wt1-v8-r4.log` to `-wt11-v8-a6.log`):

| Rows below | 16 GB: 34 tokens | 711 tokens | decode | 8 GB: 34 tokens | 711 tokens | decode |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 163.24 | 188.40 | 19.25 | 164.18 | 189.56 | 19.47 |
| 4 | | | | 168.60 | 194.18 | 19.81 |
| 8, 9 on the 16 GB | 173.37 | 199.37 | 19.59 | 172.84 | 198.39 | 19.76 |
| 12 | | | | 176.82 | 202.93 | 19.73 |
| 16, 15 on the 16 GB | 178.19 | 204.69 | 19.57 | 179.13 | 207.21 | 19.72 |
| 20.6 | 179.38 | 208.97 | 19.59 | 180.74 | 210.81 | 19.72 |
| 24 | 178.59 | 210.56 | 19.54 | 180.15 | 212.30 | 19.71 |
| 28, 29 on the 16 GB | 176.11 | 210.32 | 19.63 | 178.61 | 212.58 | 19.69 |
| 34, 37 on the 16 GB | 171.30 | 206.00 | 19.55 | 173.80 | 210.36 | 19.71 |
| 40 | | | | 173.33 | 205.50 | 19.74 |
| 47, 48 on the 16 GB | 171.26 | 195.73 | 19.74 | 173.91 | 199.69 | 19.84 |

A prompt of a few rows is best with about 20 below, a long one with 24 to 28; a reply is the same for any count but none.

*The rule* (`engine/q35.s`, all six Qwen3.5 images; `SPLIT` and `LINE`). Before the 48 rows are taken, `model_init` steps the arena on by whole pages, so that 20 of them lie below the next line and 28 above: a line every 2 GiB, every 1 GiB with `RAM=8`. Where the arena has no such line with 512 MiB after it nothing is stepped over, which is the emulator's memory and the tests' (`tests/run.s` gives `g_arena` no end). Whole pages, so a buffer's place in its page is what it was.

*On the boards.* Prompt and decode, tok/s, the tree before and with the rule; no display connected to either board. The 16 GB board: the tree's `DISK=usb` image built to read its file's name, through the loader, the stick LLMUSB in a blue socket; the 0.8B's and the 2B's `-xi1-zc08m.log` to `-xi8-zg2b.log` (22 Dec), the 4B's with a line of the board's state after each reply, the firmware's throttled word 0x0 in every one (`tests/logs/2026-12-23-pi5-16gb-q35-4b-xo1-zs4b.log`, `-xo7-zi4b.log`, `-q35-4b-mtp-xo2-zs4bm.log`, `-xo8-zi4bm.log`).

| 16 GB | phase1-cache-64 | think-mode-192 | long-prompt-32 |
| --- | --- | --- | --- |
| 0.8B | 179.24 / 21.65 | 150.70 / 22.56 | 209.10 / 19.58 |
| with the rule | 179.20 / 21.64 | 150.64 / 22.56 | 208.73 / 19.55 |
| 0.8B with the head | 154.95 / 28.39 | 136.38 / 33.87 | 177.17 / 27.95 |
| with the rule | 171.23 / 29.26 | 146.07 / 35.00 | 197.38 / 28.84 |
| 2B | 81.00 / 10.26 | 71.90 / 10.80 | 93.92 / 10.19 |
| with the rule | 85.61 / 10.34 | 74.37 / 10.93 | 98.77 / 10.27 |
| 2B with the head | 77.19 / 12.17 | 69.33 / 17.66 | 87.96 / 11.71 |
| with the rule | 81.58 / 12.37 | 71.34 / 17.97 | 93.02 / 11.83 |
| 4B | 33.38 / 4.69 | 30.37 / 4.82 | 37.25 / 4.39 |
| with the rule | 34.57 / 4.74 | 31.36 / 4.87 | 38.71 / 4.44 |
| 4B with the head | 32.26 / 6.48 | 29.32 / 8.10 | 35.70 / 6.44 |
| with the rule | 33.39 / 6.58 | 30.36 / 8.23 | 37.13 / 6.54 |

The plain 0.8B there lay at 20.6 rows already and is what it was. The 4B's other four prompts, before and with the rule: plain en-concise-64 31.66 / 4.53 and 32.75 / 4.58, ru-utf8-64 33.38 / 4.63 and 34.65 / 4.67, logic-math-96 34.77 / 4.53 and 35.98 / 4.58, numbers-48 35.64 / 4.78 and 37.02 / 4.83; with the head 30.52 / 6.48 and 31.62 / 6.58, 32.19 / 5.44 and 33.38 / 5.50, 33.53 / 7.98 and 34.84 / 8.12, 34.25 / 8.95 and 35.54 / 9.13.

The 8 GB board, the first time these models ran on it: scratch builds of the tree's `RAM=8` image for a card, with two frames added to the port for programs (one restarts the board, one returns the temperature, the clock, the firmware's throttled word and the fan's turns), sent over the header's pins to a loader on the card LLMASM; so the tree's code and not its bytes. Every text is llama.cpp's, the throttled word 0x0 after every prompt (`tests/logs/2026-12-22-pi5-8gb-q35-0.8b-ws1-s808.log` to `2026-12-23-pi5-8gb-q35-4b-mtp-ws12-f1h-4bm.log`, the odd numbers the tree before, the even with the rule).

| 8 GB | phase1-cache-64 | think-mode-192 | long-prompt-32 |
| --- | --- | --- | --- |
| 0.8B | 161.86 / 21.51 | 139.64 / 22.24 | 186.81 / 19.46 |
| with the rule | 179.93 / 21.86 | 150.99 / 22.77 | 209.93 / 19.74 |
| 0.8B with the head | 153.58 / 28.51 | 134.15 / 34.14 | 175.64 / 28.28 |
| with the rule | 171.41 / 29.41 | 143.92 / 35.46 | 197.50 / 29.04 |
| 2B | 81.22 / 10.29 | 71.86 / 10.81 | 93.94 / 10.22 |
| with the rule | 85.89 / 10.38 | 74.37 / 10.94 | 99.58 / 10.31 |
| 2B with the head | 77.34 / 12.11 | 69.02 / 17.52 | 87.71 / 11.61 |
| with the rule | 81.67 / 12.27 | 71.21 / 17.81 | 93.61 / 11.77 |
| 4B | 33.41 / 4.43 | 30.21 / 4.59 | 37.38 / 4.16 |
| with the rule | 34.66 / 4.50 | 31.25 / 4.66 | 38.86 / 4.22 |
| 4B with the head | 32.34 / 6.16 | 29.24 / 7.72 | 35.85 / 6.16 |
| with the rule | 33.49 / 6.27 | 30.20 / 7.86 | 37.22 / 6.28 |

What is left of the head's cost on a prompt, with the rule: 3% for the 4B, 4% for the 0.8B and 5% for the 2B, which is the head's rows at every position of it.

*The supply.* The 4B's long prompt did not repeat on the 16 GB board: 36.04 and 30.54 tok/s from one image, run after run (`tests/logs/2026-12-23-pi5-16gb-q35-4b-xm1-zs4b.log`, `-xm2-zs4b.log`). The image was given a line of the board's state after a reply, from the firmware's mailbox: 57 C, the clock 2.9 GHz as set and as measured, the fan turning, and the throttled word 0x50000, which is an under-voltage and a throttling since the start. The 8 GB board had shown the same the evening before, the 2B's long prompt at 76.93 tok/s with that word (`tests/logs/2026-12-22-pi5-8gb-q35-2b-we3-s82c.log`), and was cured by 0.2 V more at the supply, 93.96 and the word 0x0 (`-wh1-s82c.log`); so was this one: 37.25 twice, the word 0x0 (`-xn1-zs4b.log`, `-xn2-zs4b.log`). A reply is held by memory and hides it, and so does a short prompt: 33.37 / 4.69 before and 33.40 / 4.69 after for the first (`-xm3-zs4b.log`, `-xn3-zs4b.log`). So the 4B's long prompt in the entries and the table before this, 33.89 / 4.39 and with the head 33.56 / 6.43, was read through a sag: it is 37.25 / 4.39 and 35.70 / 6.44 for that tree. The other models' long prompts were not touched: 209.34 / 19.56, 176.66 / 28.04, 94.05 / 10.18 and 87.64 / 11.70 after the raise for the 0.8B, the 0.8B with the head, the 2B and the 2B with it (`-xo5-zs08.log`, `-xo6-zs08m.log`, `-xo3-zs2b.log`, `-xo4-zs2bm.log`), which is what they were. `tests/hw.py` does not read the word; a prompt's figure from either board counts with it read.

*What holds it.* On the computer, a tree of the commit before with the change: `make test` 316 checks for each plain model and 319 for each with the head, `make test-qemu` 24 for each of the six, none failed. Every image built from the commit before and from this one: Qwen3's 44, LFM3's 14 and MiniCPM5's 28 byte for byte what they were.

*Size.* 64 bytes on each Qwen3.5 image: 36,168 for a plain one and 38,200 with the head, as a card's and with `RAM=8`. `engine/q35.s` 3,860 where it was 3,792, and 5,256 where it was 5,188 with the head. It buys 3 to 12% of a prompt on the images whose rows lay on one side of a line, which is every one but the plain 0.8B on the 16 GB board, and 1 to 3% of a reply.

*Not done.* The README's speeds and the table by prompt above are the tree's before this and wait for one timing of the tree's images when the other open items are in. A prompt pass placed by its own length (the long prompt would take 24 rows or more): tried in three forms, each lowered some figure of some image, not in. Whether LFM3's, MiniCPM5's and the 1.7B's buffers lie well was never asked: their images are not touched. The 8 GB board with the tree's own bytes, a card, a start by the boot loader.

**Qwen3.5: a short prompt's pass lies about the line too (23 Dec 2026; D28, D29).** Tim Ellis, of placing a pass by its length: "lets do it as if it gains it gains. if it doesnt we leave it out. it has to be an overall gain. performance but not at a loss of quality."

*What changed* (`engine/q35.s`, `mid`; all six Qwen3.5 images). The entry before puts 20 of a pass's 48 rows of buffers below a line of RAM's addresses. A pass takes its rows from the first, so a prompt of 20 tokens or fewer lay wholly below the line, as every pass did before the rule. Such a pass now takes the rows of which 9 in 16 lie below the line. A longer pass, and a decoded token's with its guesses, lie where they did.

*Tried first and not in.* Every pass centred on the line, and 9 in 16 of every prompt pass's rows below it: each gained the short prompt and the long one, and each lowered some figure twice over, the 0.8B with the head's decode by up to 2% (think-mode-192 at 34.66 tok/s where it is 35.24: `tests/logs/2026-12-23-pi5-16gb-q35-0.8b-mtp-xk1-zg08m.log`, `-xk2-za08m.log`, `-xk3-zb08m.log`) and its prompt of 69 tokens by 0.4% (`tests/logs/2026-12-23-pi5-16gb-q35-0.8b-mtp-xp1-zi08m.log` and `-xp3-zi08m.log` against `-xp2-zd08m.log`: 187.52 and 187.21 tok/s, 186.61 with the form). So only the passes the rule had left on one side are moved.

*On the boards.* think-mode-192, whose prompt is 20 tokens; prompt and decode, tok/s, the commit before and with the change, runs one after another, no display, the throttled word 0x0 in every one. The 16 GB board: the tree's `DISK=usb` image built to read its file's name and to print a line of the board's state, through the loader (`tests/logs/2026-12-23-pi5-16gb-q35-0.8b-mtp-xt1-zi08m.log` to `-q35-4b-xt14-zf4b.log`, `zi` the commit before and `zf` the change; the 4B's before are `-q35-4b-mtp-xp15-zi4bm.log` and `-q35-4b-xp16-zi4b.log`). The 8 GB board: scratch builds of the `RAM=8` image as the entry before describes (`tests/logs/2026-12-23-pi5-8gb-q35-0.8b-va1-f1-08.log` to `-q35-4b-mtp-va16-f3h-4bm.log`, `f1` the commit before and `f3` the change).

| think-mode-192 | 16 GB before | 16 GB with it | 8 GB before | 8 GB with it |
| --- | --- | --- | --- | --- |
| 0.8B | 151.15 / 22.56 | 156.19 / 22.55 | 151.51 / 22.77 | 156.49 / 22.78 |
| 0.8B with the head | 146.43 / 35.22 | 150.24 / 35.25 | 144.90 / 35.45 | 149.58 / 35.42 |
| 2B | 74.51 / 10.93 | 76.11 / 10.90 | 74.39 / 10.94 | 76.14 / 10.94 |
| 2B with the head | 71.26 / 17.93 | 72.92 / 17.93 | 71.18 / 17.81 | 73.12 / 17.82 |
| 4B | 31.38 / 4.88 | 31.61 / 4.88 | 31.20 / 4.65 | 31.44 / 4.66 |
| 4B with the head | 30.29 / 8.23 | 30.44 / 8.24 | 30.19 / 7.86 | 30.37 / 7.86 |

The other six prompts are the commit before's to within what it reads against itself, 0.2% on either board, and no figure is the lower in both of two pairs. The 0.8B's were run twice on each board; the first run of a session reads high (the plain 0.8B's first prompt on the 8 GB board: 181.30 and then 179.79 with the change, 180.26 and 180.28 in the second pair).

*What holds it.* On the computer, a tree of the commit before with the change: `make test` 316 checks for each plain model and 319 for each with the head, `make test-qemu` 24 for each of the six, none failed. Qwen3's 44 images, LFM3's 14 and MiniCPM5's 28 are byte for byte what they were.

*Size.* 80 bytes on each Qwen3.5 image: 36,248 for a plain one and 38,280 with the head. `engine/q35.s` 3,936 where it was 3,860, and 5,332 where it was 5,256 with the head. It buys 2 to 4% of a prompt of 20 tokens or fewer on the 0.8B and the 2B and under 1% on the 4B: a turn of a conversation after the first is seldom longer.

*Not done.* A long prompt, which would take 24 rows or more below the line: both forms that gave it that lowered something else.

**Qwen3.5 with the head: the 6-bit rows opened 12,288 at a time (23 Dec 2026; D29).** Tim Ellis: "all these should really be fixed by now. fix them FIRST before merging".

*What changed* (`engine/cpm5mm.s`, `CHUNK6` and `SCR6`; the 0.8B's and the 2B's images with the head). The prompt's kernel opens the rows packed six bits to the weight a chunk at a time: 16,384 weights, MiniCPM5's value, taken over untimed. With the head a decoded token's pass has up to four rows and goes through that kernel, so the chunk is in every token of a reply. It is 12,288 in those two images, which is two of the 2B's widest rows, and the scratch 16,384 where it was 24,576. The plain images keep theirs, the 4B's two keep 20,480 (two of its rows), and every one of them is byte for byte.

*On the boards.* Prompt and decode, tok/s, before and with the change, runs one after another on the code of the commit before the short pass's, no display, the throttled word 0x0 in every one. The 16 GB board (`tests/logs/2026-12-23-pi5-16gb-q35-0.8b-mtp-xu1-zi08m.log`, `-xu2-w8c6am.log`, again `-xu4-zi08m.log`, `-xu5-w8c6am.log`; the 2B `-q35-2b-mtp-xu6-zi2bm.log`, `-xu7-w2c6am.log`, again `-xv9-zi2bm.log`, `-xv8-w2c6am.log`) and the 8 GB one (`tests/logs/2026-12-23-pi5-8gb-q35-0.8b-mtp-vb1-f1h-08m.log`, `-vb2-c6h-08m.log`, again `-vb3-f1h-08m.log`, `-vb4-c6h-08m.log`; the 2B `-q35-2b-mtp-vb5-f1h-2bm.log`, `-vb6-c6h-2bm.log`):

| 0.8B with the head | 16 GB before | 16 GB with it | 8 GB before | 8 GB with it |
| --- | --- | --- | --- | --- |
| phase1-cache-64 | 171.08 / 29.23 | 171.64 / 29.50 | 171.09 / 29.44 | 172.12 / 29.69 |
| en-concise-64 | 157.75 / 25.97 | 159.02 / 26.26 | 156.16 / 26.25 | 158.17 / 26.46 |
| ru-utf8-64 | 168.87 / 22.41 | 170.92 / 22.72 | 168.67 / 22.60 | 170.27 / 22.80 |
| logic-math-96 | 178.53 / 30.28 | 179.06 / 30.69 | 178.50 / 30.44 | 179.27 / 30.87 |
| think-mode-192 | 145.93 / 35.02 | 147.01 / 35.66 | 144.76 / 35.45 | 146.04 / 35.94 |
| numbers-48 | 186.96 / 35.31 | 188.22 / 35.65 | 186.98 / 35.49 | 188.21 / 35.88 |
| long-prompt-32 | 196.86 / 28.87 | 197.52 / 29.08 | 197.55 / 29.03 | 198.15 / 29.30 |

| 2B with the head | 16 GB before | 16 GB with it | 8 GB before | 8 GB with it |
| --- | --- | --- | --- | --- |
| phase1-cache-64 | 81.37 / 12.38 | 81.77 / 12.46 | 81.70 / 12.25 | 81.97 / 12.34 |
| en-concise-64 | 76.06 / 13.06 | 76.34 / 13.15 | 75.74 / 12.97 | 76.02 / 13.06 |
| ru-utf8-64 | 81.21 / 12.29 | 81.40 / 12.36 | 81.36 / 12.18 | 81.43 / 12.26 |
| logic-math-96 | 84.74 / 15.79 | 84.92 / 15.93 | 85.15 / 15.65 | 85.49 / 15.78 |
| think-mode-192 | 71.36 / 17.97 | 71.72 / 18.16 | 71.22 / 17.81 | 71.42 / 18.00 |
| numbers-48 | 87.67 / 18.01 | 88.20 / 18.25 | 88.08 / 17.90 | 88.38 / 18.10 |
| long-prompt-32 | 93.39 / 11.86 | 93.60 / 11.92 | 93.65 / 11.78 | 93.87 / 11.81 |

The repeats say the same: no figure of either image is the lower with the change in any pair, on either board.

*What holds it.* On the computer, this tree: `make test` 319 checks and `make test-qemu` 24 for each of the two, none failed. Every image built from the commit before and from this one: the 28 of the 0.8B and the 2B with the head differ, at the same length; Qwen3's 44, LFM3's 14, MiniCPM5's 28, the plain Qwen3.5 images' 42 and the 4B with the head's 14 are byte for byte.

*Size.* No byte.

*Not done.* 8,192 for the 0.8B, two of its own rows: higher again on the 16 GB board (171.08 / 29.23 to 172.16 / 29.74 on the first prompt, think-mode-192's decode 36.13; `-q35-0.8b-mtp-xu3-w8c6cm.log`), but `tests/q35_kernel.py` gives every model's kernel rows of the 2B's width, which a chunk of 8,192 does not hold, so it waits for a word on narrowing that check to the model's own widths. The 4B at 18,432 does not assemble (an immediate out of range) and is left at 20,480. The two changes of this morning on one board together: with the README's timing.

**Qwen3.5: the tree's images timed on both boards for the README (23 Dec 2026; D28, D29).** Tim Ellis, of what the branch still owed: "all these should really be fixed by now. fix them FIRST before merging", and of timing again after a change of code: "yes". Three changes went in on 23 Dec (the three entries before); the README's rows and the tables under Speed were the tree's of 22 Dec.

*The 16 GB board.* The six images of the commit before, each the tree's `DISK=usb` image built to read its file's name (38,008 bytes, and 40,040 with the head), sent through the loader, the model read from the stick LLMUSB, no display connected: the seven prompts and the six conversations, every token llama.cpp's (`tests/logs/2026-12-23-pi5-16gb-q35-0.8b-ya3-rd08.log`, `-q35-0.8b-mtp-ya4-rd08m.log`, `-q35-2b-ya5-rd2b.log`, `-q35-2b-mtp-ya6-rd2bm.log`, `-q35-4b-ya7-rd4b.log`, `-q35-4b-mtp-ya8-rd4bm.log`). The tree's images do not read the firmware's throttled word, so a scratch build of the 4B that prints the board's state ran the long prompt before the six and after them: 0x0 both times, 38.70 and 38.74 tok/s (`-q35-4b-ya1-zf4b.log`, `-q35-4b-ya9-zf4b.log`). The first prompt, which is the README's row, prompt and decode, tok/s:

| phase1-cache-64, 16 GB | 22 Dec | 23 Dec |
| --- | --- | --- |
| 0.8B | 178.73 / 21.61 | 179.80 / 21.65 |
| 0.8B with the head | 154.78 / 28.31 | 171.93 / 29.33 |
| 2B | 81.14 / 10.26 | 85.65 / 10.34 |
| 2B with the head | 77.43 / 12.20 | 81.79 / 12.47 |
| 4B | 33.41 / 4.69 | 34.62 / 4.74 |
| 4B with the head | 32.31 / 6.47 | 33.49 / 6.57 |

Every prompt and conversation is under Speed, in place of the figures of 22 Dec; no figure of the thirteen is lower by more than the tree reads against itself, on any of the six. The 0.8B with the head built without the display's code, as the six of 22 Dec were not, reads the same: 171.86 / 29.50 and 171.88 / 29.49 (`-q35-0.8b-mtp-ya10-rd08m.log`, `-ya11-rd08m.log`).

*The fourteen languages*, the same six images after the thirteen, 96 tokens of reply, every token llama.cpp's, the throttled word 0x0 before and after (`-q35-0.8b-yb1-rd08.log`, `-q35-0.8b-mtp-yb2-rd08m.log`, `-q35-2b-yb3-rd2b.log`, `-q35-2b-mtp-yb4-rd2bm.log`, `-q35-4b-yb5-rd4b.log`, `-q35-4b-mtp-yb6-rd4bm.log`; the word `-q35-4b-yb7-zf4b.log`, `-yb8-zf4b.log`); the table is under Speed. Three cells of it have the image with the head slower than the plain one, where the table of 22 Dec had six: Polish on the 0.8B, 20.05 tok/s against 21.77 (19.56 on 22 Dec), and on the 2B German, 10.22 against 10.56, and Polish, 10.18 against 10.63. German, Russian and Turkish on the 0.8B are no longer among them: 20.85 against 20.32, 20.56 against 20.50 and 21.22 against 20.55.

*The 8 GB board, the tree's images.* Tim Ellis, of the README's rows for that board: "ok i can help, do it properly", and on the day: "start the 8gb job. i will have to reset it in passing." The six `RAM=8` images for a card of the commit before, each built to read its file's name on the bench's card and the tree's in every other byte (36,248 bytes, and 38,280 with the head). A tree's image has no frame that restarts the board, so each was started by a power cycle of his: sent over the header's pins to the loader on the card LLMASM, then the seven prompts and four conversations over the port for programs, no display connected; every token llama.cpp's (`tests/logs/2026-12-23-pi5-8gb-q35-0.8b-vf1-tree.log`, `-q35-0.8b-mtp-vf2-tree.log`, `-q35-2b-vf3-tree.log`, `-q35-2b-mtp-vf4-tree.log`, `-q35-4b-vf5-tree.log`, `-q35-4b-mtp-vf6-tree.log`). The first prompt, prompt and decode, tok/s, beside the scratch build of the same code that morning, which has the frames and the board's state (`tests/logs/2026-12-23-pi5-8gb-q35-0.8b-ve8-e5-08.log`, `-q35-0.8b-mtp-ve2-e5h-08m.log`, `-q35-2b-ve3-e5-2b.log`, `-q35-2b-mtp-ve4-e5h-2bm.log`, `-q35-4b-ve5-e5-4b.log`, `-q35-4b-mtp-ve6-e5h-4bm.log`):

| phase1-cache-64, 8 GB | The scratch build | The tree's image |
| --- | --- | --- |
| 0.8B | 180.32 / 21.85 | 181.35 / 21.91 |
| 0.8B with the head | 171.50 / 29.68 | 173.47 / 29.72 |
| 2B | 86.06 / 10.38 | 86.23 / 10.38 |
| 2B with the head | 81.88 / 12.35 | 81.99 / 12.35 |
| 4B | 34.63 / 4.50 | 34.86 / 4.50 |
| 4B with the head | 33.47 / 6.26 | 33.60 / 6.27 |

Every prompt and the four conversations are under Speed, and the six first rows are the README's. The tree's images do not read the firmware's throttled word; the scratch builds read 0x0 after every reply, and again on the 4B's prompt of 711 tokens at the end of the morning (`-q35-4b-ve15-e5-4b.log`: 38.86 tok/s). The plain 0.8B's load was one in the higher state (think-mode-192's decode 22.77). trip-full and hash-full need a load of their own each, two more power cycles an image, and ran on the scratch builds only: decode 20.69 and 20.50 tok/s on the 0.8B (`-ve1-e5-08.log`), 28.70 and 28.70 with the head, 10.52 and 10.35 on the 2B, 13.20 and 13.80 with the head; trip-full 4.46 on the 4B and 6.35 with the head.

*The 8 GB board, the plain 0.8B from one load to the next.* Timing the short pass's change there, the plain 0.8B read 0.6% lower on decode in some loads, with the change and without it. Nine loads one after another, the tree's code of the commit before (`e5`) and the code before the short pass's change (`f1`), scratch builds of the `RAM=8` image as in the entries before, no display, the throttled word 0x0 after every reply (`tests/logs/2026-12-23-pi5-8gb-q35-0.8b-ve1-e5-08.log`, `-ve7-f1-08.log` to `-ve14-e5-08.log`); think-mode-192's decode, tok/s:

| Load | ve1 | ve7 | ve8 | ve9 | ve10 | ve11 | ve12 | ve13 | ve14 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Code | e5 | f1 | e5 | f1 | e5 | f1 | e5 | f1 | e5 |
| think-mode-192, decode | 22.63 | 22.77 | 22.77 | 22.76 | 22.76 | 22.63 | 22.78 | 22.64 | 22.77 |
| phase1-cache-64, decode | 21.83 | 21.86 | 21.85 | 21.85 | 21.86 | 21.79 | 21.86 | 21.80 | 21.86 |

Three loads of nine are in the lower state, one of the five with the change and two of the four without: it is the load, not the code. A load in the lower state is lower on the other prompts' decode too. Where the state comes from is not found, and it was looked for on the plain 0.8B only. A figure of the plain 0.8B on that board is held against a load in the higher state.

*Checks, on the code of the commit before.* On the computer, each of the six models: `make test` (316 checks, and 319 with the head), `make test-qemu` (24), `make test-a76` (18, and 19 with the head) and `make test-serial` (11), none failing (`tests/logs/2026-12-23-host-q35-suites.log`).

*Not done.* The six have not started from a card or through the boot loader on either board. What was timed on the boards and left out of the tree is the entry after.

**Qwen3.5: timed on both boards and not in the tree (23 Dec 2026; D28, D29).** Tim Ellis, of the guess rule: "i dont know if the c3r image is an overall benefit in general usage", and of closing the branch without it and without the 4B's part: "do your recommended points". What follows was built outside the tree, timed, and left out; the diffs are kept outside the tree.

*The head's guesses by another rule.* German and Polish on the 2B and Polish and Russian on the 0.8B are written slower with the head than by the plain image (the entry of 22 Dec). Four changes to how a guess is read and sent, as one image:

1. The rows of the output layer a guess is read from are the first 32,000 and those of the conversation's scripts; the tokens the conversation has itself held join them.
2. A guess is sent where its logit leads by 1.25, or 0.5 after the first. With a low logit it must lead by more: half the logit's distance under 17 for the first, a quarter of it under 14 after.
3. A row of the conversation's own that was wrongly a look's largest three times is read no more.
4. Listed rows that lie scattered are asked for two entries ahead; a run of rows one after another goes through the kernel as it did.

1,008 bytes on each image with the head. A first form asked for bytes 3,072 ahead of every listed row and lost 1.2 to 2.3% on every language but English for it (`tests/logs/2026-12-23-pi5-8gb-q35-2b-mtp-wx1-s82bm.log` against `-wx3-pp-2bm.log`); a form that asked two entries ahead for every row lost Chinese (`-wz2-c2sh-2bm.log` against `-wz3-c3h-2bm.log`: 11.65 and 11.49 tok/s), whose rows are one after another already.

Decode, tok/s, the tree of 22 Dec and the four changes, runs one after another, no display, the throttled word 0x0 after every reply, every token llama.cpp's. The 8 GB board, scratch builds of the `RAM=8` image (`-q35-2b-mtp-vd1-s82bm.log` and `-vd3-c3rh-2bm.log`, `-q35-0.8b-mtp-vd4-s808m.log` and `-vd6-c3rh-08m.log`, `-q35-4b-mtp-vd7-s84bm.log` and `-vd9-c3rh-4bm.log`); the 16 GB board says the same of every line (`tests/logs/2026-12-23-pi5-16gb-q35-0.8b-mtp-xz1-hb08m.log` on, ten runs):

| 8 GB | 0.8B with the head | with the rule | 2B with the head | with the rule | 4B with the head | with the rule |
| --- | --- | --- | --- | --- | --- | --- |
| logic-math-96 | 29.30 | 31.92 | 15.40 | 17.81 | 7.64 | 8.21 |
| German | 20.45 | 20.98 | 10.02 | 11.05 | 4.86 | 5.13 |
| Polish | 19.72 | 20.60 | 9.93 | 10.77 | 4.67 | 5.05 |
| Spanish | 21.89 | 24.29 | 10.98 | 11.86 | | |
| Swedish | 21.30 | 21.99 | 10.72 | 10.81 | 4.99 | 5.15 |
| Russian | 20.05 | 20.76 | 11.64 | 12.02 | 5.69 | 5.78 |
| Turkish | 20.62 | 21.82 | 10.72 | 11.13 | 4.89 | 4.78 |
| Chinese | 20.41 | 20.46 | 11.65 | 11.69 | 5.79 | 5.77 |
| maths, 4 turns | 32.98 | 35.02 | 17.14 | 18.00 | | |
| trip-full | 27.60 | 27.77 | 12.93 | 12.81 | 6.24 | 6.06 |
| hash-full | 27.76 | 27.37 | 13.54 | 13.55 | | |

Of 27 prompts and conversations the 0.8B writes 21 faster by half a percent or more and one slower, the 2B 17 and one; of the 4B's 14, 7 and two. What is slower is a guess or two in one reply held back that would have been right: 177 settings of the rule on the recordings left some line 1 to 3% under at every one. A prompt is read 0.3 to 1% faster with the rule on both boards, which a rule for guesses should not do and which is not explained. So it is a trade and not a change that lowers nothing.

*The rule on English as people type it.* The 27 are few and half of them one sentence in a language. Fifty prompts of users', from Open Assistant's and Aya's (15 and 35; none among the 27), ten with turns after them and ten again with thinking on: 83 replies a model, recorded with llama.cpp. An account on the computer of the guesses and of what a pass costs has the rule 2.2 to 2.3% faster on decode on each model: of the 0.8B's 83 replies 62 faster by half a percent or more and 5 slower, of the 2B's 65 and one, of the 4B's 63 and 5. Eleven single replies of them on the 16 GB board, the account's four losses among them: the tree's rule, the rule, the tree's again, on the code as the rule for the line left it with the board's state printed, each prompt in the boot arguments (a twelfth, of 465 characters, does not fit them), no display, every token llama.cpp's, the throttled word 0x0 at all 198 readings (`tests/logs/2026-12-23-pi5-16gb-q35-0.8b-mtp-yc1-hb08m.log`, `-yc2-hr08m.log`, `-yc3-hb08m.log`; `-q35-2b-mtp-yc4-hb2bm.log`, `-yc5-hr2bm.log`, `-yc6-hb2bm.log`; `-q35-4b-mtp-yc7-hb4bm.log`, `-yc8-hr4bm.log`, `-yc9-hb4bm.log`; the twelfth `-q35-0.8b-mtp-yc0-hb08m.log`). Decode time over the eleven, the tree's rule and the other: 68.34 s and 66.65 s on the 0.8B, 130.58 s and 127.36 s on the 2B, 283.04 s and 275.93 s on the 4B, which is 2.5% faster on each, and the account had each reply to within 1%, most within 0.2%. Its losses are the board's: two replies of the 0.8B 1.8% slower (25.56 to 25.09 tok/s, 27.40 to 26.92) and two of the 4B 2.6 to 2.7% (7.66 to 7.46, 5.83 to 5.68); the 2B has none. The prompts were read faster again, 1.3%, 0.9% and 0.5%. Whether it goes in is Tim Ellis's to say, and not before that gain on a prompt has a cause.

*The 4B's first 768 MiB a third time, on the 8 GB board.* The 4B's file is 2.56 GiB and the 8 GB board has room for one copy, so two of the four cores read one copy and hold each other up. A copy of the file's first 768 MiB for one of them, in the two `RAM=8` images of the 4B only (256 bytes on the plain one, 192 with the head): decode 1.3 to 1.8% faster on every prompt and conversation, the plain 4B's first prompt 4.57 tok/s from 4.50 and with the head 6.36 from 6.26; the plain image's prompts the same, and the head image's lower on all seven prompts in each of three pairs, by 0.1 to 0.3% (33.42 from 33.48), with no cause found (`tests/logs/2026-12-23-pi5-8gb-q35-4b-wy1-f1-4b.log` to `-q35-4b-mtp-wy6-p2h-4bm.log`, `-q35-4b-mtp-vc1-f1h-4bm.log` to `-q35-4b-vc8-p1-4b.log`). Not in: it lowers a figure.

*The 0.8B with the head, its 6-bit rows 8,192 at a time.* The entry before has it: higher than 12,288 on every prompt, and `tests/q35_kernel.py` would have to leave out rows wider than the model has. Not in: a check is not narrowed without a word.

*The constants a board decides*, on the code with the rule for the line, the 0.8B and the 4B, plain and with the head, three prompts each, the commit's own figures before and after each group (`tests/logs/2026-12-23-pi5-16gb-q35-0.8b-xq1-zi08.log` on, twenty runs; `-q35-4b-xr1-zi4b.log` on, twenty; `-xs1` on, eighteen). How far ahead the kernels ask for bytes (2,048 and 4,096 for the 4-bit and the 6-bit rows), the 4-bit rows' chunk (20,480 and 28,672) and the rows a pass with guesses gives each core (12,288 and 20,480): nothing, each within 0.3%. Three cores for a decoded vector where there are four: lower, the 4B's decode 4.53 from 4.74. Two cores and four for a token with its guesses: lower, the 0.8B with the head 28.15 and 27.76 from 29.26. The 6-bit rows' chunk: the entry before. And on 22 Dec, before the rule for the line, the same constants on the 16 GB board with nothing that paid on every prompt (the 2B, `tests/logs/2026-12-22-pi5-16gb-q35-2b-va1-base.log` on, ten runs).

**Qwen3-4B on the 16 GB board: the first start, every prompt and conversation (23 Dec 2026; D30).** Tim Ellis: "i can move the stick on the 16gb for qwen3-4b when you are ready", then "stick back in 16gb pi, power cycled, go". The stick in the computer: the file copied to it as `qw34b.asmbin` beside the other models' files, 2,505,535,936 bytes, the SHA-256 read back after a remount the file's (`120e615c...4e91`); the stick's start file left as it was, the development loader. The image is the branch's `DISK=usb` one built to read that name (30,988 bytes, CRC-32 `547726f8`; the tree's, `b285a764`, in every byte but the name's), sent through the loader; no display, 2,900 MHz, four threads.

It started at the first send (`tests/logs/2026-12-23-pi5-16gb-4b-za1-q34u.log`): `Qwen3 on bare metal`, `model : 2389 MiB, 36 layers, ctx=2048`, and the first prompt's tokens llama.cpp's. Then every check (`-za2-q34u-all.log`), each llama.cpp's tokens:

| Prompt | Tokens in, out | Prompt, tok/s | Decode, tok/s |
| --- | --- | --- | --- |
| `phase1-cache-64` | 34, 64 | 36.73 | 6.02 |
| `en-concise-64` | 25, 64 | 36.35 | 6.17 |
| `ru-utf8-64` | 33, 64 | 37.71 | 6.29 |
| `logic-math-96` | 39, 86 | 37.64 | 6.03 |
| `think-mode-192` | 18, 192 | 32.94 | 6.05 |
| `source-32` | 75, 32 | 38.25 | 6.31 |
| `numbers-48` | 68, 48 | 38.71 | 6.35 |
| `long-prompt-32` (below) | 711, 32 | 27.60 | 6.45 |

| Conversation | Decode over its turns, tok/s |
| --- | --- |
| `edit` | 6.52 |
| `email` | 7.30 |
| `maths` | 6.11 |
| `maths-think` | 5.95 |
| `trip-full` | 6.17 |
| `hash-full` | 6.22 |

The entry of 22 Dec expected about 39 and 6.4 by count.

*The long prompt.* In `-za2-q34u-all.log` it is a FAIL, and the bench driver's: this branch's `tests/hw.py` gives a prompt in the start arguments, 956 bytes is more than the shim takes (it prints `!` and leaves them out), and the image waited at its prompt until the driver's time ran out, 933 s. It answered `/reboot`, and the conversations after it are llama.cpp's. Run again with the `tests/hw.py` of the branch `q35-mtp`, which does not put a long prompt there (`-za3-q34u-long.log`): llama.cpp's tokens. Nothing in this tree is changed for it; that driver comes with that branch.

*The long prompt again, the supply raised (23 Dec 2026).* The 27.60 was not the image's. That run's image had no line of the board's state, so its throttled word was not read; but the Qwen3.5 entry of 23 Dec above ("a supply that sagged under a long prompt") found this board's supply sagging under a long prompt that day, Qwen3.5-4B's read at 30.54 and 36.04 tok/s from one image with the firmware's throttled word 0x50000, and at 37.25 with 0x0 once the supply had 0.2 V more. After that, this model again (`tests/logs/2026-12-23-pi5-16gb-4b-xw1-q34s.log`): MiniCPM5's seven prompts by that branch's `tests/hw.py`, each llama.cpp's tokens, the throttled word 0x0 after every reply.

| Prompt | Tokens in, out | Prompt, tok/s | Decode, tok/s |
| --- | --- | --- | --- |
| `phase1-cache-64` | 34, 64 | 37.08 | 6.02 |
| `en-concise-64` | 25, 64 | 36.45 | 6.17 |
| `ru-utf8-64` | 33, 64 | 37.81 | 6.28 |
| `logic-math-96` | 39, 86 | 37.84 | 6.02 |
| `think-mode-192` | 18, 192 | 33.10 | 6.05 |
| `numbers-48` | 68, 48 | 38.96 | 6.34 |
| `long-prompt-32` | 711, 32 | 35.80 | 6.45 |

The long prompt is read at 35.80 tok/s, with the short ones. That image was not the tree's: a scratch build of this branch's `DISK=usb` code, built to read the stick's file's name, with the line of the board's state the Qwen3.5 entry describes added after each reply (CRC-32 `b839bd19`); this branch's code and not its bytes.

*Not done.* Nothing is tuned: every constant is the first guess the entry of 22 Dec lists. A card, a start by the boot loader, a display.

*With `main` (23 Dec 2026).* `main` was merged into this branch after these runs, with Qwen3.5's images (D28, D29) and its `tests/hw.py`. The images of this entry are the tree's still: all eight of `MODEL=4b`'s build to the bytes they had before the merge (the Pi's 29,164 bytes, CRC-32 `28208525`; `DISK=usb` 30,988, `b285a764`). Two things both branches had written are one now, `main`'s: how `tests/qemu.py` gives QEMU a file past 2 GiB, and the tokenizer's conditions for Qwen's pieces (`Q3TOK`, `engine/constants.inc`). A 6-bit row as floats is still two routines, each image with its own `emb_row6` (`engine/cpm5mm.s`): with `main`'s in this model's image, and `main`'s way to the buffer after `g_xs`, it was 29,548 bytes, 384 more, and Qwen3.5's images are held to `main`'s bytes here, so neither was changed for the other.

**Qwen3-4B on the 8 GB board: an image for it, the first start, every prompt and conversation (23 Dec 2026; D30).** Tim Ellis, of the 8 GB board: "you cvould put qwen3 4b on it too right"; told that the file and three copies do not fit in 8 GB and that the file and one would, as Qwen3.5-4B has there: "lets try". D30 had the 16 GB board alone; `make BOARD=rpi5 MODEL=4b RAM=8` is the other. Logs: `tests/logs/2026-12-23-pi5-8gb-4b-vg5-q48a.log`, `-vg6-q48b.log`, `-vg7-q48a.log`, `-vg8-q48b.log`, `-vg9-q48a.log`, `-vg10-q48t.log`; on the computer `tests/logs/2026-12-23-host-4b-8gb-suites.log`.

*The layout.* The 8 GB board's RAM is three ranges: below 1 GiB, 1 GiB to 4, 4 GiB to 8. The file is 2,505,535,936 bytes, 2.33 GiB: the second range holds it and the third holds one copy and not two. So the file is read to 1 GiB and one copy made at 4 GiB, 3 GiB after it (`COPIES` 1, `COPY_GAP`, `board.inc`), which is where Qwen3.5-4B's file and copy lie on that board, and a byte's two places are never within one of that board's lines of 1 GiB. Core 1 reads the copy and the others the file: a decoded token is on cores 0 and 1, one stream each. The arena is the 1.67 GiB after the copy, of which this model takes 310 MB.

*The rule for the line.* `model_init` (`engine/cpm5.s`, with `Q3_4B` and `RAM8` only) steps the arena on so that 20 of a pass's 48 rows of buffers lie below the 7 GiB line and 28 above: Qwen3.5's rule of the same day (`engine/q35.s`; the entry "a pass's buffers lie about a line of RAM's addresses"), 17 instructions of it. It is taken on the 4B that has run on that board: Qwen3.5-4B, the same kernels with its file and copy in the same places, reads a prompt 3.7% faster with it there and decodes 1.5% faster, on every prompt. Left out: that model's second rule for a pass of 20 rows or fewer (80 bytes, under 1% of a short prompt with its 4B), and a copy of part of the file for a third core (tried with it and not in: it lowered a figure). The 16 GB board's image has none of this and is what it was: its rows lie all on one side of a line of 2 GiB, which that board is to time.

*Size.* The `RAM=8` image is 29,244 bytes as a card's (CRC-32 `39c3be10`), 80 more than the 16 GB board's 29,164: `engine/cpm5.s` 2,128 for 2,060, and 12 where the read-only data after the code is aligned to 16. The other files are the same sizes. `DISPLAY=0` 27,396; `DISK=usb` 31,068 and 29,220; `DISK=nvme` 30,676 and 28,764. The 68 bytes buy 3.7% of a prompt on that board, and nothing of a reply (below).

*On the computer first.* Every other image is what it was, byte for byte: 288 built from the commit before and from this tree (each model, `virt` and the Pi, card, stick and SSD, with and without a display, `RAM=8` and `EXACT=1` where they exist), the 16 GB board's for this model among them (29,164 bytes, CRC-32 `28208525`). `make MODEL=4b test` 310 checks and `make MODEL=4b test-qemu` 26, none failed; those are the `virt` image and the test driver, in which `RAM8` is not set, and no emulator runs a `RAM=8` image of any model. So before the board the rule's instructions were run once in a scratch build of the test driver, assembled with `RAM8` and given an arena from 4 MiB below a line to 1 GiB after it: the step asked of the arena is 1,409,024 bytes, which puts the rows 20 below the line to the byte.

*On the board.* The 8 GB Pi 5, the card LLMASM with the model as `qw34b.asmbin` (sha256 `120e615c...7a204e91`, checked on the card), the header-pin loader, no display, 2,900 MHz, four threads, the supply as below. Three builds of this tree, each reading that file's name: the image as it is (`q48t`, 29,244 bytes, CRC-32 `43c3227f`); with the bench's restart and status frames, 192 bytes (`q48a`, 29,436, `48c69203`); and that without the rule (`q48b`, 29,356, `d01b7a17`). The model is read and copied in 27.6 s. Every reply is llama.cpp's: the eight prompts' bytes in each of five runs, and the six conversations' tokens a turn and text.

| Prompt | Tokens in, out | With the rule (`vg7`) | Without (`vg8`) | The image as it is (`vg10`) |
| --- | --- | --- | --- | --- |
| `phase1-cache-64` | 34, 64 | 37.93 / 5.61 | 36.53 / 5.61 | 38.02 / 5.61 |
| `en-concise-64` | 25, 64 | 37.29 / 5.74 | 36.37 / 5.74 | 37.28 / 5.74 |
| `ru-utf8-64` | 33, 64 | 38.97 / 5.85 | 37.80 / 5.85 | 39.04 / 5.85 |
| `logic-math-96` | 39, 86 | 39.08 / 5.64 | 37.46 / 5.64 | 39.09 / 5.65 |
| `think-mode-192` | 18, 192 | 32.99 / 5.67 | 32.78 / 5.66 | 32.95 / 5.67 |
| `source-32` | 75, 32 | 39.73 / 5.88 | 38.06 / 5.87 | 39.71 / 5.88 |
| `numbers-48` | 68, 48 | 40.11 / 5.97 | 38.67 / 5.96 | 40.14 / 5.97 |
| `long-prompt-32` | 711, 32 | 36.66 ¹ / 6.07 | 35.34 / 6.06 | 36.71 / 6.08 |

Prompt and decode, tok/s. ¹ Taken with the firmware's under-voltage flag set (below); the same prompt with the flag clear, in the first run (`vg5`), is 36.78.

*The rule stays.* Four runs in turn, with, without, with, without (`vg5` to `vg8`): the eight prompts' 1,003 tokens take 26,872.7 and 26,936.8 ms with the rule and 27,919.2 and 27,931.0 without, 3.6 to 3.7% less; their replies' 582 tokens 99,954.0 and 99,985.9 ms against 100,076.1 and 100,084.5, 0.1% less. Every prompt is faster with it and no reply slower, which is what it was taken for from Qwen3.5-4B, where it was 3.7% and 1.5%.

*The conversations* (`vg9`, with the rule and the bench's frames; decode over the turns, tok/s): `edit` 6.12, `email` 6.82, `maths` 5.79, `maths-think` 5.76 (four turns of 400 tokens), `trip-full` 5.70 and `hash-full` 5.74 (each at its own small context, which fills). A later turn's prompt is read slower than a first, 22.40 tok/s for the fourth of `maths-think`: it is a few tokens after a long cache.

*Against the forecast and the other board.* From Qwen3.5-4B's ratios the forecast was about 38 tok/s and 5.8; the board gives 38.02 and 5.61. The 16 GB board's image is 36.73 and 6.02 on the same prompt: the 8 GB board reads a prompt 3.5% faster, with the rule that the other board has not timed, and decodes 6.8% slower, with one copy for two cores' streams where the other has a copy a core.

*The supply.* The firmware's throttled word was read before and after every prompt and turn in the five runs with the status frame, 60 readings: 0x0 at 59, and 0x50000 once, after the long prompt of `vg7`, which is an under-voltage and a throttling since the reading before. The board was at 67 °C with its fan at 8,000 rpm. Tim Ellis: "PSU cannot do more voltage.", "let it throttle as other psuS MAybe better", and "make a note on affected benchmarks as footnote": "affects Pi5-5V5APD with jumper attached", one for each Pi 5, each on a 60 W PSU of its own. So the figure is in the table with its mark, the README's row has the note, and the run with the image as it is (`vg10`), which cannot read the word, is trusted on the first prompt because the four runs that could read it there found it clear.

*Not done.* A card's or the boot loader's start, a display, a stick. Any other constant on this board, each a first guess: the chunks, the cores a decoded token takes, a row's bytes asked for ahead. The rule on the 16 GB board, whose image does not have it.

**Qwen3.5-0.8B on unsloth's 8-bit file: an image for it, on the computer (23 Dec 2026; D32; the branch `qwen35-q8`).** Tim Ellis: "can we do a Q8 of some kind for qwen 3.5-0.8b in the background. remember existing unfinished tasks and ongoing concerns"; asked whether to download `Qwen3.5-0.8B-Q8_0.gguf` (812 MB) from unsloth on Hugging Face: "yep get it please". No board has run it: both were in use, and this entry is the computer's.

*The file.* 811,843,840 bytes, sha256 `0ad885ffd4bb022fc4f0d33a3308fa108ef8613159d3b3a67e23abca056b7a6c`, at the revision the 4-bit file is fixed at. 187 tensors are Q8_0, every matrix: the embedding, which is the output layer, each layer's matrices, a recurrent layer's beta and alpha. 133 are floats: the norms and a recurrent layer's a, dt, convolution and norm, as in the 4-bit file. `tools/q35_export.py` writes it as `.asmbin` v12 (flags 2511), 814,252,480 bytes, sha256 `685a519a75d6ea96d7917463a0d851019502b7d25572c92f46e4c861b878028c`: v9's layout with every matrix as 8-bit rows. The exporter was run again on the six other Qwen3.5 files, and each came out to the sum the Makefile has.

*What was written.* `engine/q35q8.s`, 1,936 bytes: `quant_x`, the vector rounded per 32; `matmul8_range`, 8-bit rows on one vector and on a batch's in fours; `emb_row8`, a row as floats. `engine/q35.s` with `Q35_Q8`: a row's bytes K + K/16 whatever the matrix, beta and alpha a matmul as the others (the vector lies quantised from the two before it), the embedding by `emb_row8`. `smp.s` sends the rows to `matmul8_range`, the feed-forward's two halves too. Nothing of it is assembled into another image.

*The arithmetic* is the one `q8_rows` has for the 4-bit file's beta and alpha: llama.cpp's Q8_0 rows laid four side by side on a core with `sdot`. The first build took a pass's one vector as it would a batch's, the product rounded first where the vector lay in one of the call's fours. The tokens were llama.cpp's; the logits were not for one prompt of the seven, the one of 20 tokens, and for four of the six conversations: where a call is a multiple of four tokens its last is in a four. llama.cpp keeps only the call's last token after the last layer's attention, before the output matrix (`build_layer_attn`), so the one vector this engine has there is alone in llama.cpp too. One vector is always fused, and every logit is llama.cpp's.

*What holds it.* `make MODEL=q35-0.8b-q8 test`: exit 0, 310 checks; `test-qemu`: exit 0, 24; `test-serial`: exit 0, 11; `test-a76`: exit 0, 18 (`tests/logs/2026-12-23-host-q35-q8.log`). The recording is `tests/expected/q35-0.8b-q8/`: the seven prompts (34, 25, 31, 39, 20, 69 and 711 tokens in; 560 out) and the six conversations (606, 417, 844, 1,600, 118 and 109 tokens).

*The other images.* Every image of main's tree and of this one built from nothing, 300 each (twelve models, QEMU's two boards, and for the Pi each disk with and without the screen, both boards' layouts, both kernels): the same size and CRC, each. The new model's 26 are besides.

*The 8 GB board's copies.* The file is 0.76 GiB. From 1 GiB and MiniCPM5-1B's 1.125 GiB apart the third of the four would end at 4.008 GiB, across the end of the range of RAM below 4 GiB, and `mem_copies` makes none if one does not fit: four cores on one file, with which MiniCPM5-2B wrote a reply at 8.00 tok/s where it writes 11.40 (21 Dec). So this image has 1.109 GiB (`0x47000000`): the four at 1.0, 2.109, 3.219 and 4.328 GiB, the third ending at 3.977. Not timed; 1.5 GiB has each in GiB of its own and is the other to try.

*Not done.* Any board. The constants are first guesses: `CHUNK8` 16,384 and `PF8` 3,072 in `engine/q35q8.s`, the cores a decoded token's matmuls take, the copies' places on both boards, where a pass's buffers lie. The forecast, from the bytes a token reads (801 MB where the 4-bit file's is 522): a prompt about as fast as the 4-bit file's, a reply about a third slower. A board needs `models/qwen3.5-0.8b-q8_0.asmbin` on its stick or card, 0.81 GB.

**Qwen3.5-0.8B on unsloth's 8-bit file on the 8 GB board: the first start, and two constants timed (23 and 24 Dec 2026; D32).** Tim Ellis: "lets publish jthe new q8 one first then add mtp probably"; and of the 16 GB board, which has not run it: "ok just list it for 8GB in the README until 16GB has been tested".

Prompt 199.73 tok/s, from 199.15; decode 15.13, from 14.35. That is the seven parity prompts totalled, 929 prompt tokens and 560 decoded, with the bench's image; "from" is the image as first built.

*The runs.* The Pi 5 with 8 GB, no display connected, four threads at 2,900 MHz, the model on the card LLMASM as `q35q8.asmbin` (814,252,480 bytes, sha256 `685a519a75d6ea96d7917463a0d851019502b7d25572c92f46e4c861b878028c`). The bench's images are the branch's at `0e40289` built with `RAM=8` to read that name, with the bench's restart and status frames, 30,376 bytes, each sent over the header's pins to the loader on the card: 79 runs, `tests/logs/2026-12-23-pi5-8gb-q35-0.8b-q8-vi1-q8s.log` to `tests/logs/2026-12-24-pi5-8gb-q35-0.8b-q8-vi79-v8-qp37c8.log`, the name's last part the variant (two of them the 4-bit file's image, `-q35-0.8b-vi2-e5-08.log` and `-vi4-`). Every reply's tokens were llama.cpp's in every run. The firmware's throttled word was 0x0 at every reading, eight in a run of the prompts and 24 in one of the conversations.

*The first start* (`vi1`). READY 10.1 s after the image was sent, and the seven prompts' replies llama.cpp's at the first try. The six conversations (`vi5`), decode over the turns, tok/s: edit 15.42, email 15.70, maths 14.84, maths-think 16.67, trip-full 14.08, hash-full 13.73.

*Beside the 4-bit file.* The bench's image for the 4-bit 0.8B, run between (`vi4`): 202.75 and 21.74 (its replies are 559 tokens), where this one as first built gives 199.15 and 14.35 (`vi78`). A prompt is read 1.8% slower and a reply written 34% slower: a token reads 801 MB of weights where the 4-bit file's reads 522, and a reply waits for memory. The forecast was a third.

*The constants.* Each variant is the first image with one constant changed, held to `make test-qemu` (24 checks) before the board had it, and run twice or more in chains with the first image between. The figures are each variant's last run. The first image ran seventeen times: its prompts 199.03 to 199.28, its decode 14.35 every time. A variant's decode repeats to 0.03; its prompts' total moves by as much as 0.54 between runs (`PF8` 4,608: 199.26 and 198.72), so a difference in the prompts below that says nothing.

| `CHUNK8`, with `PF8` 3,072 | Prompt | Decode | Run |
| --- | --- | --- | --- |
| 4,096 | 198.86 | 14.27 | `vi31` |
| 8,192 | 199.40 | 14.42 | `vi14` |
| 12,288 | 198.64 | 14.37 | `vi32` |
| 16,384, as first built | 199.15 | 14.35 | `vi78` |
| 32,768, the scratch 4,096 | 195.40 | 14.27 | `vi15` |

| `PF8`, with `CHUNK8` 16,384 | Prompt | Decode | Run |
| --- | --- | --- | --- |
| 1,024 | 198.63 | 13.97 | `vi16` |
| 2,048 | 198.86 | 14.03 | `vi17` |
| 3,072, as first built | 199.15 | 14.35 | `vi78` |
| 3,200 | 199.10 | 14.33 | `vi63` |
| 3,328 | 198.77 | 14.33 | `vi64` |
| 3,456 | 199.14 | 14.52 | `vi65` |
| 3,584 | 199.65 | 14.99 | `vi62` |
| 3,712 | 199.56 | 15.05 | `vi76` |
| 3,840 | 199.51 | 14.98 | `vi67` |
| 4,032 | 199.42 | 14.92 | `vi46` |
| 4,096 | 199.54 | 14.90 | `vi44` |
| 4,096, by two adds | 199.69 | 14.90 | `vi47` |
| 4,608, by two adds | 198.72 | 14.45 | `vi48` |
| 5,120, by two adds | 198.72 | 13.96 | `vi49` |
| 6,144, by two adds | 198.15 | 13.35 | `vi50` |
| 8,192 | 197.65 | 13.05 | `vi29` |
| 12,288 | 198.82 | 13.89 | `vi30` |

`PF8` is one vector's, so it is the reply's: 4.9% from 3,072 to 3,712. Decode rises between 3,328 and 3,584 and falls again past 4,096. A distance over 4,095 that is not a multiple of 4,096 takes two instructions; 4,096 was timed both ways and decodes the same. `CHUNK8` is a batch's, and of the prompts': 8,192 is the best of the five, by less than the prompts' total moves between runs, and decode has 0.07 from it, which is not a batch's and is not explained.

| Together | Prompt | Decode | Run |
| --- | --- | --- | --- |
| `PF8` 4,096 and `CHUNK8` 8,192 | 199.66 | 14.98 | `vi51` |
| `PF8` 3,584 and `CHUNK8` 8,192 | 199.66 | 15.07 | `vi75` |
| `PF8` 3,712 and `CHUNK8` 8,192 | 199.73 | 15.13 | `vi77` |

The last is the tree's since `5e62902`. Its two runs read the prompts at 199.64 and 199.73, above each of the first image's seventeen. With the chunk at 8,192 the prompt of 711 tokens is read 0.1% slower (208.28 tok/s in `vi77` against 208.47 in `vi78`) while the six short prompts are read 0.6% to 3.0% faster and every reply is written faster: the pair was taken on the totals. The six conversations with it (`vi79`): edit 16.20, email 16.52, maths 15.66, maths-think 17.50, trip-full 14.84, hash-full 14.48.

*The copies' distance stays.* 1.5 GiB apart (`COPY_GAP` `0x60000000`, each copy in GiB of its own): 198.86 and 14.30 (`vi19`), against 199.15 and 14.35 at the tree's 1.109.

*The tree's own image* (`vi80`, `tests/logs/2026-12-24-pi5-8gb-q35-0.8b-q8-vi80-q8t.log`). `make BOARD=rpi5 MODEL=q35-0.8b-q8 RAM=8` at `5e62902`, 30,184 bytes, CRC `c85ec3db`, with the file's name changed to `q35q8.asmbin` and nothing else, sent through the bench image's restart frame. READY after 10.1 s and all seven replies llama.cpp's; the first prompt is read at 174.81 tok/s and its reply written at 15.10, which is the README's row, and the seven are in "Speed". It has no status frame, so the throttled word was not read in this run; the bench's runs before it read 0x0 throughout.

*Size.* The image is 30,184 bytes with `RAM=8` and without, the two constants being numbers in instructions. Per file, `.text` and `.rodata`: `boot.s` 900, `fdt.s` 1,053, `drivers.s` 992, `runtime.s` 1,112, `smp.s` 1,312, `kernel.s` 3,613, `serial.s` 876, `sd.s` 840, `fat.s` 492, `fbcon.s` 1,716, `fan.s` 312, `engine/math.s` 2,256, `engine/q35q8.s` 1,936, `engine/lfm3x.s` 6,292, `engine/q35x.s` 1,196, `engine/tokenizer.s` 1,400, `engine/q35.s` 3,860.

*On the computer, with the constants.* `make MODEL=q35-0.8b-q8 test`: exit 0, 310 checks; `test-qemu`: exit 0, 24; `test-serial`: exit 0, 11; `test-a76`: exit 0, 18. The 300 other images, built from nothing from this tree: the same size and CRC as main's, each (`tests/logs/2026-12-24-host-q35-q8.log`).

*Not done.* The 16 GB board: its image is built (30,184 bytes) and has not run, with these two constants, which that board has not timed, and its copies as MiniCPM5-1B's. A start from a card by the boot loader, without the loader. A display, a stick, a drive. The cores a decoded token's matmuls take and where a pass's buffers lie, for this image. Why 3,712. A variant with the head: he said "probably", and no file is fetched for it.

**Qwen3.5-0.8B on unsloth's 8-bit file on the 16 GB board: the first start (24 Dec 2026; D32).** Tim Ellis, the stick back in the board with the file on it: "stick back in 16gb pi, power cycled, go".

prompt 174.45 tok/s, from 179.80; decode 15.04, from 21.65
The first parity prompt with the tree's image for a stick, the second of its two runs; "from" is the 4-bit file's image on this board, the README's row. No display connected.

*The runs.* The Pi 5 with 16 GB, four threads at 2,900 MHz, the model on the stick LLMUSB as `q35q8.asmbin` (814,252,480 bytes, sha256 `685a519a…`, the same after a remount), each image sent through the development loader. `3c47180` built with `DISK=usb`, its file's name changed and nothing else (31,960 bytes), and the same with the bench's status line (32,168): status, tree, status, tree on the seven prompts (`yf1` to `yf4`), then the six conversations with the status build (`yf5`). All 34 replies llama.cpp's; the throttled word 0x0 at each of 52 readings.

| Run | Image | Prompt, 929 tokens | Decode, 560 tokens |
| --- | --- | --- | --- |
| `yf1` | status line | 4,707.7 ms, 197.34 tok/s | 36,721.5 ms, 15.25 tok/s |
| `yf2` | tree | 4,687.3 ms, 198.20 | 36,715.7 ms, 15.25 |
| `yf3` | status line | 4,706.1 ms, 197.41 | 36,724.0 ms, 15.25 |
| `yf4` | tree | 4,690.5 ms, 198.06 | 36,725.8 ms, 15.25 |

The conversations' decode, tok/s over a conversation's turns: edit 16.26, email 16.62, maths 15.57, maths-think 17.47, trip-full 14.90, hash-full 14.57; 3,694 tokens in 223,527.9 ms, 16.53. On the 8 GB board with the same constants (`vi79`): 16.20, 16.52, 15.66, 17.50, 14.84, 14.48.

*Not done.* `CHUNK8` and `PF8` are the 8 GB board's and were not timed against others on this board. A start by the boot loader. A display, a drive.

**Qwen3.5-0.8B on unsloth's 8-bit file with the head: a second image, on the computer (24 Dec 2026; D32; the branch `qwen35-q8-mtp`).** Tim Ellis, of the 8-bit image: "lets publish jthe new q8 one first then add mtp probably"; and on 24 Dec 2026, of the file: "ok to download q8 with head download". No board has run it: this entry is the computer's.

*The file.* The `Qwen3.5-0.8B-Q8_0.gguf` of unsloth's `Qwen3.5-0.8B-MTP-GGUF`, 833,592,736 bytes, sha256 `c54f8b67069c70085b98440de696b44da8250250ac69a961b41133def876e262`, at the revision the 4-bit file with the head is fixed at, `cf8a611f6ed2c2060046219a19f12cd3d5ecd67c`; Apache-2.0. It is kept beside the tree and linked into `models/`, not copied. 335 tensors: 195 Q8_0 and 140 floats. Q8_0 is every matrix: the embedding, each layer's, a recurrent layer's beta and alpha, which are floats in the 4-bit files with the head, and the head's eight: `eh_proj`, 1,024 rows of 2,048, and its layer's q with its gate, k, v, output, and the feed-forward block's three. The floats are the norms, the head's three and its layer's four among them, and a recurrent layer's a, dt, convolution and norm.

*It is the plain 8-bit file with a head added.* All 320 tensors of `Qwen3.5-0.8B-Q8_0.gguf` as D32 first took it are in this file, the same bytes each, and it has 15 more, all of block 24. So llama.cpp without its draft gives the same on both: the recording made for this file is the plain one's in every token of the seven prompts and the six conversations and in every hash of the logits; only the files' two sums in the manifests differ. The 4-bit pairs are not so: their trunks are other rows and other tokens (D29). So this image writes the replies the image without the head writes, and the two differ in speed and in 21.7 MB of file. **Whether both should stay is put to Tim Ellis and not answered:** D29 has a head image beside the plain one as a model of its own, and this one is not.

*What was written.* Nothing new for the arithmetic. `engine/q35.s` assembles with `Q35_MTP` and `Q35_Q8` together: the output layer's rows for a guess and for a decoded token's pass are 8-bit (`out`, `outs`, `gl_range`), the head's token's embedding is `emb_row8`'s, and `eh_proj` is a matmul as any other, K 2,048 (`eh`: 9 instructions where the 4-bit images have `q8v`, `q8_dots`, `par_eh` and `eh_range`). `f32_rows` is not assembled: beta and alpha are a matmul as in the image without the head. `tools/q35_export.py` writes the file as `.asmbin` v14 (flags 3023), 836,000,256 bytes, sha256 `5015a2318ccab30d5142612efc0a0e81730a08cfdecc76920d80d8c503ae415c`: v12's layout with v10's u32 for the head's place and the head after the last layer. 13 is taken by the branch `cpm5-ngram`. The exporter gives the seven other Qwen3.5 files the sums the Makefile has. `tests/parity.py` asks the half of the guesses of any `REFS` with `-mtp` in it, not at its end.

*What holds it.* `make MODEL=q35-0.8b-mtp-q8 test`: exit 0, 311 checks; `test-qemu`: exit 0, 24; `test-serial`: exit 0, 11; `test-a76`: exit 0, 19 (`tests/logs/2026-12-24-host-q35-q8-mtp.log`). Every logit llama.cpp's: 560 sets for the prompts at 1, 3 and 4 threads, 4,106 for the conversations, the reply decoded a token with the head's guesses a pass. The head's guesses over the seven prompts at five thread counts: 2,125 made, 1,515 the token that came (71%; the 4-bit file's head, 1,490 of 2,090).

*The other images.* Every image of main's tree (`3c47180`) and of this one built from nothing, 326 each (thirteen models, QEMU's two boards, and for the Pi each disk with and without the screen, both boards' layouts, both kernels): the same size and CRC, each, the image without the head's 26 among them. The new model's 26 are besides: a card's 31,496 bytes, CRC `1cccdd5e`, and with `RAM=8` `32f71619`.

*On the computer, the work.* A prompt's row passes 536.5 MB of rows where the image without the head's passes 514.8, 4.2% more: the last layer's output matrix and feed-forward block for every row, which the other image has for a call's last alone (13.9 MB), and the head's `eh_proj`, its q with the gate and k, and its v (7.8 MB). The computer reads the long prompt's 677 tokens past a short prompt's at 853.2 tok/s with the head and at 896.9 without, 4.9% slower (the best of 21 runs each, four threads). It writes the thinking prompt's reply at 178.4 tok/s with the head and 58.1 without. That is this computer, where a pass of two to four rows has three cores and a token alone two (`ONE4D`, `ONE4L`) and neither waits for memory as on the Pi: it is no forecast for a board, and no board figure.

*The 8 GB board's copies.* The file is 0.779 GiB. With the image without the head's distance, 1.109 GiB (`0x47000000`), the four lie at 1.0, 2.109, 3.219 and 4.328 GiB and the third ends at 3.9973 GiB: 2,860,544 bytes short of 4 GiB, where that board's second range of RAM ends by the device tree as it was read on 17 Dec. `mem_copies` makes none if one does not fit: four cores on one file, which a board shows as a reply written far slower, and the distance then wants to be this image's own.

*Not done.* Any board. Nothing is timed: the guesses' bounds and the rows a guess reads are the 4-bit head images', `CHUNK8` and `PF8` the image without the head's; a decoded token with one guess takes the batch's kernel, and a guess's listed row the kernel for one vector alone. A board needs `models/qwen3.5-0.8b-mtp-q8_0.asmbin` on its stick or card, 0.84 GB. The README is not changed.

**Qwen3.5-0.8B on unsloth's 8-bit file with the head on both boards: the first starts, and both 8-bit images kept (24 Dec 2026; D34; the branch `qwen35-q8-mtp`).** Tim Ellis, asked "Do you want all three done as recommended: two 8-bit images kept, the 448-entry table put on its branch, and the 20-byte form applied to the 0.8B and 2B images only?": "yes do all three as recommended". The first of the three is this entry's.

On the 16 GB board: prompt 169.87 tok/s, from 174.51; decode 19.89, from 15.04. On the 8 GB board: prompt 171.51 tok/s, from 174.94; decode 20.02, from 15.12. That is the first parity prompt with the tree's image (`yf33`, `vk44`); "from" is the image without the head, run just before it on the same board (`yf32`, `vk43`). No display connected.

*The file.* `models/qwen3.5-0.8b-mtp-q8_0.asmbin` (836,000,256 bytes, sha256 `5015a2318ccab30d5142612efc0a0e81730a08cfdecc76920d80d8c503ae415c`) as `q35q8m.asmbin`, on the stick LLMUSB for the 16 GB board, its sum the same after a remount, and on the card LLMASM for the 8 GB. The image without the head read `q35q8.asmbin` beside it.

*The 16 GB board.* Four threads at 2,900 MHz, each image built with `DISK=usb` and sent through the development loader, the image without the head and the one with it by turns: main's tree for the first, `ba534d4` for the second. The bench's builds have the file's name changed and the status line (32,168 and 33,480 bytes; CRC `1394df87` and `f7fbcaee`): the seven prompts (`yf24` to `yf27`), then the six conversations (`yf28` to `yf31`). The last two runs are the tree's images with the name changed and nothing else (31,960 bytes, CRC `89eb79b3`; 33,288, CRC `7414720b`). Every reply's tokens llama.cpp's, 42 replies to the prompts and 72 turns, and so the same with the head and without. The throttled word 0x0 at each of 152 readings (`yf24` to `yf31`); the tree's images cannot read it. Logs: `tests/logs/2026-12-24-pi5-16gb-q35-0.8b-q8-yf24-q8s.log` to `tests/logs/2026-12-24-pi5-16gb-q35-0.8b-mtp-q8-yf33-m8t.log`.

| Run, 16 GB | Image | Prompt, 929 tokens: ms, tok/s | Decode, 560 tokens: ms, tok/s |
| --- | --- | --- | --- |
| `yf24` | without, status line | 4,707.3 ms, 197.35 | 36,729.2 ms, 15.25 |
| `yf25` | with the head, status line | 4,858.8 ms, 191.20 | 24,911.0 ms, 22.48 |
| `yf26` | without, status line | 4,708.7 ms, 197.29 | 36,728.5 ms, 15.25 |
| `yf27` | with the head, status line | 4,860.5 ms, 191.13 | 24,951.5 ms, 22.44 |
| `yf32` | without, the tree's | 4,689.1 ms, 198.12 | 36,773.4 ms, 15.23 |
| `yf33` | with the head, the tree's | 4,856.4 ms, 191.29 | 24,916.8 ms, 22.47 |

| Run, 16 GB | Image | Prompt, 475 tokens: ms, tok/s | Decode, 3,694 tokens: ms, tok/s |
| --- | --- | --- | --- |
| `yf28` | without | 3,069.1 ms, 154.77 | 223,337.0 ms, 16.54 |
| `yf29` | with the head | 3,155.9 ms, 150.51 | 150,251.3 ms, 24.59 |
| `yf30` | without | 3,067.8 ms, 154.83 | 223,356.9 ms, 16.54 |
| `yf31` | with the head | 3,157.7 ms, 150.43 | 150,271.5 ms, 24.58 |

*The 8 GB board.* Four threads at 2,900 MHz, each image built with `RAM=8` and sent over the header's pins to the loader on the card, the two images by turns as on the other board. The bench's builds have the name changed and the restart and status frames (30,376 and 31,688 bytes): the seven prompts (`vk9` to `vk12`), then the six conversations (`vk13` to `vk16`). `vk41` to `vk44` are the tree's images with the name changed and nothing else (30,184 bytes, CRC `49e8bc49`; 31,496, CRC `a59e4279`), each restarted by `/reboot` typed at the image's console on the debug port's adapter. **The image's first start on any board was `vk10`:** READY 10.3 s after the image was sent, where the image without the head takes 10.1, and the seven replies llama.cpp's at the first try. Every reply llama.cpp's in every run. The throttled word 0x0 at each of 128 readings (`vk9` to `vk16`). Logs: `tests/logs/2026-12-24-pi5-8gb-q35-0.8b-q8-vk9-j1s.log` to `tests/logs/2026-12-24-pi5-8gb-q35-0.8b-mtp-q8-vk44-j2a.log`.

| Run, 8 GB | Image | Prompt, 929 tokens: ms, tok/s | Decode, 560 tokens: ms, tok/s |
| --- | --- | --- | --- |
| `vk9` | without, status frames | 4,650.3 ms, 199.77 | 36,531.3 ms, 15.33 |
| `vk10` | with the head, status frames | 4,821.8 ms, 192.66 | 24,692.4 ms, 22.68 |
| `vk11` | without, status frames | 4,653.1 ms, 199.65 | 36,531.3 ms, 15.33 |
| `vk12` | with the head, status frames | 4,822.9 ms, 192.62 | 24,698.4 ms, 22.67 |
| `vk41` | without, the tree's | 4,660.2 ms, 199.35 | 36,524.0 ms, 15.33 |
| `vk42` | with the head, the tree's | 4,820.7 ms, 192.71 | 24,703.7 ms, 22.67 |
| `vk43` | without, the tree's | 4,658.6 ms, 199.41 | 36,523.9 ms, 15.33 |
| `vk44` | with the head, the tree's | 4,822.6 ms, 192.63 | 24,702.5 ms, 22.67 |

| Run, 8 GB | Image | Prompt, 475 tokens: ms, tok/s | Decode, 3,694 tokens: ms, tok/s |
| --- | --- | --- | --- |
| `vk13` | without | 3,031.9 ms, 156.67 | 221,904.2 ms, 16.65 |
| `vk14` | with the head | 3,121.9 ms, 152.15 | 148,916.8 ms, 24.81 |
| `vk15` | without | 3,031.7 ms, 156.68 | 221,918.1 ms, 16.65 |
| `vk16` | with the head | 3,121.3 ms, 152.18 | 148,978.4 ms, 24.80 |

A rate in these four tables is the tokens over the time; a reply's own figure, as the image prints it and as the tables under Speed have it by prompt and by conversation, leaves its first token out.

*What the head costs and gives.* Over the seven prompts a prompt is read 3.4% slower with the head and a reply written 48% faster, on each board; over the six conversations a reply is written 49% faster. Every prompt is read slower, from 1.6% (the thinking prompt's 20 tokens, 16 GB) to 3.8% (the long prompt's 711): each row of a prompt goes on through the last layer and the head's first matrices, 4.2% more rows read by count (the entry above). Every reply of the seven and every conversation of the six is written faster on both boards: the Russian prompt's least (14.80 tok/s from 14.29, 16 GB), the numbers prompt's most (25.90 from 14.62). The computer's figures in the entry above forecast the prompt's cost and not the reply's gain.

*The 8 GB board's copies.* Its rates are the 16 GB board's, a little above: 560 tokens in 24,702.5 ms against 24,916.8. With four cores on one copy of the file a reply would be written far slower, so the copies are made, the third 2.7 MiB short of 4 GiB as counted. They were not read back from the board.

*Both stay (D34).* The two images write the same replies, and neither is the faster in both figures. That is an option in rule 3's sense, where D29's pairs are models each; it is kept as an exception on the word above, and D34 has the question, the answer and what it costs.

*What holds it.* After main was merged into the branch (`8f7e49a`), on the computer, one suite at a time: `make MODEL=q35-0.8b-mtp-q8 test`: exit 0, 311 checks; `test-qemu`: exit 0, 24; `test-serial`: exit 0, 11; `test-a76`: exit 0, 19; the head's guesses 1,515 of 2,125 the token that came, as before. Every image of main's tree (`a26e6ff`) and of the branch's built from nothing, 326 and 352: the 326 that are not this model's the same size and CRC, each, and the same as `3c47180`'s; this model's 26 the same as before the merge (`tests/logs/2026-12-24-host-q35-q8-mtp-merge.log`).

*Not done.* A start from a card by the boot loader on either board; a display, a drive. No constant is timed for this image: the guesses' three, their leads and rows, `CHUNK8` and `PF8`, the cores a token takes. Other languages than the prompts'. The README has a row for each board.

**Qwen3.5-0.8B and -2B: a core's frame begins on a line of 64 bytes (23 and 24 Dec 2026; D28, D29; the branch `q35-frame`).** Tim Ellis, asked whether the form below should be timed against the tree on the 16 GB board: "yes run the 20-byte form on the 16gb"; and asked whether it goes into the 0.8B's and the 2B's images only: "yes do all three as recommended".

prompt 203.02 tok/s, from 201.67; decode 21.80, from 21.80: the 0.8B
prompt 193.09 tok/s, from 191.38; decode 30.86, from 30.86: the 0.8B with the head
prompt 96.45 tok/s, from 96.05; decode 10.72, from 10.72: the 2B
prompt 91.51 tok/s, from 90.73; decode 15.29, from 15.29: the 2B with the head
The seven parity prompts' 929 tokens over the time they took and their replies' tokens over theirs, on the 16 GB board: each image's last pair of adjacent runs, the tree's code and then the change, both built with the bench's status line (`ye176` and `ye177`, `ye180` and `ye181`, `ye170` and `ye171`, `ye184` and `ye185`). No display connected. The tree's own images, and the README's rows from them, are further down.

*What changed* (`engine/q35.s`, `each_range`; the images for `MODEL=q35-0.8b`, `q35-0.8b-mtp`, `q35-2b` and `q35-2b-mtp`). A batch's steps between the matmuls are jobs: each core runs `each_range`, which takes 112 bytes and a copy of the context on that core's stack (512 bytes, 560 with the head) and calls the step's routine for its rows from there. The frame's foot was wherever the caller's stack left it. It is now on a multiple of 64: the stack pointer less the frame's size, rounded down, and the caller's stack pointer kept in the frame's one free word. That is five instructions more, 20 bytes. They are assembled where neither `Q35_4B` nor `Q35_Q8` is defined, the Makefile's symbols for the 4B's two images and for the two images of the 8-bit file, so those four are the bytes they were and nothing is chosen at run time. No arithmetic is touched.

*Where it came from.* The guess rule that was timed on 23 Dec and left out of the tree read a prompt 1.2 to 1.7% faster, which a rule about a reply's guesses has no way to do. Its context is 48 bytes longer. The tree's code of that day (`cfa37b6`) with the context made longer and nothing else, the 0.8B with the head, the seven prompts' time in ms: 4,875.2 to 4,878.2 as it was, in six runs; 4,843.7 and 4,817.9 at 576 bytes; 4,832.6 and 4,819.6 at 592; 4,828.1 and 4,850.8 at 608, the rule's; 4,875.9 and 4,877.3 at 624, which is 64 more than it was (`tests/logs/2026-12-23-pi5-16gb-q35-0.8b-mtp-yd1-hb08m.log` to `-yd30-hb08m.log`, the lengths from `yd17` on). The plain 0.8B: 4,611.5, 4,609.9 and 4,613.9 at its 512; 4,575.9 and 4,573.4 at 528; 4,585.8 and 4,587.1 at 544; 4,574.5 and 4,577.5 at 560 (`-q35-0.8b-yd31-rb08.log` to `-yd39-rb08.log`). The rest of what that rule did for a prompt, 0.45%, was the 476 bytes it has ahead of `rows6x4`, the kernel for a batch's 6-bit rows, which move it (`yd2` to `yd11`: 4,853.1 and 4,855.3 with as many bytes of no-ops there and nothing else). That was not followed.

*What it is, as far as found* (the plain 0.8B on the 16 GB board, the seven prompts' time in ms; `tests/logs/2026-12-23-pi5-16gb-q35-0.8b-ye1-e08b.log` to `-ye19-e08b.log`). The tree's: 4,610.6, 4,603.5, 4,607.6. The frame 16 bytes longer with the copy where it was in it: 4,575.0 and 4,573.9, as with the context 16 longer (4,575.9 and 4,573.4), so it is not where the copy lies. The frame 64 longer with the copy 16 lower in it: 4,607.2 and 4,606.3; frame and copy both 64 lower: 4,604.6 and 4,606.2; so it is not an address either, but the stack pointer's place in a line of 64 bytes while the step's routines run under the frame. With the foot placed: on the line 4,569.5 and 4,575.6; 16 below it 4,571.6 and 4,571.9; 32 below 4,574.7 and 4,574.8; 48 below 4,609.2 and 4,608.1, and 48 below is where the caller's stack leaves a plain image's frame. One place in four is slow. Which load or store under the frame is the slow one, and why, was not found.

*The four places on the six images* (the 16 GB board; `ye1` to `ye104`, each image's runs in rounds, the tree's before, between and after; `2026-12-23-pi5-16gb-q35-0.8b-mtp-ye25-e08mb.log` to `-q35-4b-mtp-ye104-e4bmb.log`).

| The seven prompts, ms | The tree's | On a line | 16 below | 32 below | 48 below |
| --- | --- | --- | --- | --- | --- |
| 0.8B | 4,610.6, 4,603.5, 4,607.6, 4,604.2 | 4,569.5, 4,575.6, 4,572.0 | 4,571.6, 4,571.9, 4,573.0 | 4,574.7, 4,574.8, 4,572.5 | 4,609.2, 4,608.1, 4,609.8 |
| 0.8B with the head | 4,855.8, 4,855.8, 4,853.7, 4,857.1 | 4,809.7, 4,810.1, 4,789.7 | 4,795.6, 4,804.2, 4,817.3 | 4,856.0, 4,859.7, 4,855.3 | 4,806.6, 4,805.8, 4,826.8 |
| 2B | 9,670.4, 9,667.8, 9,668.6, 9,666.6 | 9,636.8, 9,631.9, 9,630.6 | 9,639.0, 9,640.8, 9,682.6 | 9,679.2, 9,639.4, 9,640.3 | 9,718.1, 9,680.2, 9,673.8 |
| 2B with the head | 10,240.9, 10,238.5, 10,237.6, 10,238.8 | 10,155.2, 10,172.6, 10,164.7 | 10,169.7, 10,172.2, 10,159.7 | 10,237.3, 10,272.8, 10,235.4 | 10,184.9, 10,165.6, 10,184.7 |
| 4B | 24,567.5, 24,578.2, 24,579.9, 24,575.5 | 24,576.1, 24,576.7, 24,575.0 | 24,582.8, 24,579.0, 24,580.2 | 24,573.9, 24,584.4, 24,586.5 | 24,587.3, 24,585.3, 24,587.1 |
| 4B with the head | 25,610.7, 25,614.3, 25,600.8, 25,605.6 | 25,598.2, 25,599.4, 25,588.1 | 25,599.4, 25,595.3, 25,602.3 | 25,603.3, 25,607.6, 25,618.0 | 25,604.4, 25,597.0, 25,595.4 |

The slow place is 48 below a line without the head and 32 below with it, and the tree's frame is on it in each. On the line is the best or level with the best on the 0.8B and the 2B, with the head and without. The 4B's two read the same from all four. The replies' time moved by no more than 0.23% between any two of an image's runs, the tree's among them.

*With one store for two, and why that form was left.* The form first written kept the caller's stack pointer and the routine's address with one `stp`: 16 bytes, not 20. The tree's code and it, twice, on the 16 GB board (`2026-12-24-pi5-16gb-q35-0.8b-ye129-e08b.log` to `-q35-4b-mtp-ye152-e4bmf.log`) and on the 8 GB one (`2026-12-23-pi5-8gb-q35-0.8b-vh1-e5-08.log` to `-q35-4b-mtp-vh24-f8-4bm.log`):

| The seven prompts, ms | 16 GB: the tree's | with the one store | the tree's | with it | 8 GB: the tree's | with it | the tree's | with it |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.8B | 4,604.0 | 4,575.1 | 4,609.2 | 4,573.1 | 4,582.7 | 4,557.3 | 4,583.9 | 4,556.7 |
| 0.8B with the head | 4,852.6 | 4,784.8 | 4,851.7 | 4,810.0 | 4,846.2 | 4,806.2 | 4,846.2 | 4,810.6 |
| 2B | 9,709.6 | 9,679.0 | 9,673.1 | 9,680.2 | 9,642.2 | 9,610.5 | 9,645.8 | 9,611.6 |
| 2B with the head | 10,237.2 | 10,142.9 | 10,240.7 | 10,156.4 | 10,212.2 | 10,162.9 | 10,210.5 | 10,165.2 |
| 4B | 24,563.9 | 24,569.1 | 24,570.7 | 24,592.4 | 24,517.9 | 24,519.9 | 24,514.8 | 24,523.0 |
| 4B with the head | 25,606.4 | 25,589.7 | 25,596.5 | 25,588.0 | 25,551.3 | 25,541.0 | 25,544.4 | 25,542.8 |

It reads as the form with two stores everywhere but the plain 2B on the 16 GB board, where it is the tree's or slower in three runs of four: 9,679.0 and 9,680.2 above, and 9,679.2 (`ye172`) with 9,638.2 (`ye169`) when it was run again beside the other form, which read 9,635.4 and 9,632.2 there (`ye168`, `ye171`) and 9,636.8, 9,631.9 and 9,630.6 in the rounds above. The 2B with its frame placed has two levels on that board, about 9,635 and about 9,680: the rounds' 16, 32 and 48 below show both. Four bytes of code ahead of what follows decide which one the image mostly has, and why was not found. On the 8 GB board both forms gain with the 2B. So the tree has the form with two stores: four bytes for the 2B's 0.4% on one board. The replies with the one store are level but for one run: the 0.8B with the head's second on the 8 GB board wrote 0.6% slower (18,150.6 ms for 18,033.5), and three pairs more had it level (`vh25` to `vh30`: 18,037.6, 18,037.2 and 18,034.9 with it, 18,033.9, 18,034.5 and 18,038.1 without).

*The conversations, and the low ones that were not the frame's.* The six conversations on each image of the 16 GB board: the tree's, on the line, 16 below, the tree's (`ye105` to `ye128`). On five images the replies' time is within 0.1% of the tree's. On the plain 0.8B maths-think was written at 23.76 tok/s with the foot on the line where the tree's two runs have 23.95 and 23.94, and 16 below it edit, maths and maths-think were at 22.85, 22.86 and 23.76 for 22.97, 23.00 and 23.95. So those three were run again, every form in turn and twice round (`2026-12-24-pi5-16gb-q35-0.8b-ye153-e08b.log` to `-ye166-e08b.log`); a conversation's decode, tok/s over its turns:

| Run | The frame's foot | edit | maths | maths-think |
| --- | --- | --- | --- | --- |
| `ye153` | the tree's | 22.96 | 23.00 | 23.95 |
| `ye154` | on the line | 22.85 | 23.00 | 23.96 |
| `ye155` | on the line | 22.97 | 23.00 | 23.96 |
| `ye156` | 16 below | 22.98 | 23.01 | 23.96 |
| `ye157` | 32 below | 22.98 | 23.00 | 23.97 |
| `ye158` | 48 below | 22.97 | 23.01 | 23.95 |
| `ye159` | on the line, one store | 22.98 | 23.00 | 23.96 |
| `ye160` | the tree's | 22.97 | 22.99 | 23.76 |
| `ye161` | on the line | 22.97 | 22.85 | 23.96 |
| `ye162` | 16 below | 22.97 | 22.86 | 23.96 |
| `ye163` | 32 below | 22.85 | 22.86 | 23.96 |
| `ye164` | 48 below | 22.97 | 23.01 | 23.96 |
| `ye165` | on the line, one store | 22.98 | 23.01 | 23.96 |
| `ye166` | the tree's | 22.97 | 23.00 | 23.95 |

The low step is the tree's as well (`ye160`), five placed runs one after another had none, and it comes to runs next to each other whatever the image (`ye160` to `ye163`): it is from run to run and not the frame's. The 8 GB board has it too, in the tree's first run and in the one-store form's second (`2026-12-24-pi5-8gb-q35-0.8b-vj10-e5-08.log` to `-vj13-f8-08.log`: edit 22.91 where the other three runs have 23.03, maths 22.96 where they have 23.10). What it is was not found. The prompts of these three conversations, 345 tokens, ms: the tree's 2,078.1, 2,081.9, 2,079.3; on the line 2,073.6, 2,069.1, 2,073.1; with one store 2,069.5, 2,070.2; 48 below 2,081.3, 2,080.8.

*The form in the tree on both boards.* The tree's code and the form, twice, the seven prompts: the 16 GB board (`2026-12-24-pi5-16gb-q35-0.8b-ye174-e08b.log` to `-q35-4b-mtp-ye193-e4bmd0.log`; the 2B's are `-q35-2b-ye167-e2bb.log`, `-ye168-e2bd0.log`, `-ye170-e2bb.log` and `-ye171-e2bd0.log`) and the 8 GB one (`2026-12-24-pi5-8gb-q35-0.8b-vk17-e5-08.log` to `-q35-4b-mtp-vk40-k8-4bm.log`), whose rates are from the times its image gives the port for programs.

| Prompt / decode, tok/s | 16 GB: the tree's | with the form | the tree's | with the form | 8 GB: the tree's | with the form | the tree's | with the form |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.8B | 201.67 / 21.80 | 203.17 / 21.81 | 201.67 / 21.80 | 203.02 / 21.80 | 202.70 / 22.02 | 203.86 / 22.03 | 202.85 / 22.02 | 203.84 / 22.03 |
| 0.8B with the head | 191.30 / 30.86 | 194.18 / 30.87 | 191.38 / 30.86 | 193.09 / 30.86 | 191.57 / 30.87 | 192.92 / 31.05 | 191.71 / 31.05 | 193.21 / 31.04 |
| 2B | 96.09 / 10.72 | 96.42 / 10.72 | 96.05 / 10.72 | 96.45 / 10.72 | 96.32 / 10.75 | 96.64 / 10.75 | 96.37 / 10.75 | 96.63 / 10.75 |
| 2B with the head | 90.70 / 15.29 | 91.44 / 15.29 | 90.73 / 15.29 | 91.51 / 15.29 | 90.97 / 15.18 | 91.15 / 15.14 | 90.96 / 15.17 | 91.64 / 15.17 |
| 4B | 37.81 / 4.78 | 37.80 / 4.78 | 37.79 / 4.78 | 37.80 / 4.78 | 37.89 / 4.55 | 37.86 / 4.55 | 37.88 / 4.55 | 37.86 / 4.55 |
| 4B with the head | 36.28 / 7.42 | 36.29 / 7.42 | 36.27 / 7.43 | 36.29 / 7.42 | 36.36 / 7.06 | 36.37 / 7.06 | 36.35 / 7.06 | 36.36 / 7.06 |

A prompt is read faster with it on the 0.8B and the 2B, with the head and without, in both pairs on both boards: by 0.75% and 0.67% (the 0.8B), 1.51% and 0.89% (with the head), 0.34% and 0.41% (the 2B), 0.82% and 0.86% (with the head) on the 16 GB board, and by 0.58% and 0.49%, 0.71% and 0.78%, 0.33% and 0.27%, 0.19% and 0.75% on the 8 GB one. The replies are level, with two runs a step apart on the 8 GB board as above: the 2B with the head's first with the form (15.14 for 15.18, and 15.17 for 15.17 in the second pair) and the 0.8B with the head's first of the tree's (30.87, where that image's three other runs, with the form and without, have 31.05, 31.05 and 31.04).

*The 4B's two are as they were.* On the 16 GB board the form is level with the tree's on both. On the 8 GB board the plain 4B read the prompts 0.08% and 0.06% slower with it, in both pairs (24,537.4 ms for 24,516.7, and 24,536.2 for 24,521.8), and with the head 0.03% faster twice. Nothing to gain and one figure lower twice over: the condition leaves them out. The two images of the 8-bit file were not timed with the form and are left out with them.

*The tree's own images on both boards.* Main's image (`4f0664c`) and the branch's, each built with its file's name changed and nothing else: main's, the branch's, main's, the branch's on the seven prompts. The 16 GB board from the stick through the loader (`tests/logs/2026-12-24-pi5-16gb-q35-0.8b-yf38-tb08.log` to `-q35-2b-mtp-yf53-tf2bm.log`; the images 38,008 bytes and 38,024, and 40,040 and 40,056 with the head). The 8 GB board from the card with `RAM=8`, each run begun by `/reboot` typed at the image's console (`tests/logs/2026-12-24-pi5-8gb-q35-0.8b-vk49-tb08.log` to `-q35-2b-mtp-vk64-tf2bm.log`; 36,248 and 36,264, and 38,280 and 38,296). No display. All 224 replies are llama.cpp's. These images cannot read the throttled word; the bench's images earlier in the day read 0x0 throughout. The seven prompts' tokens over their time and the replies' over theirs, as in the table before:

| Prompt / decode, tok/s | 16 GB: main's | the branch's | main's | the branch's | 8 GB: main's | the branch's | main's | the branch's |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.8B | 201.84 / 21.82 | 203.27 / 21.82 | 201.71 / 21.81 | 203.31 / 21.82 | 202.75 / 22.03 | 204.24 / 22.03 | 202.62 / 22.03 | 204.33 / 22.03 |
| 0.8B with the head | 191.50 / 30.82 | 193.80 / 30.84 | 191.71 / 30.84 | 193.79 / 30.78 | 192.12 / 31.07 | 194.84 / 31.05 | 192.20 / 31.06 | 194.46 / 31.05 |
| 2B | 96.07 / 10.71 | 96.45 / 10.72 | 96.07 / 10.73 | 96.43 / 10.72 | 96.73 / 10.75 | 97.07 / 10.75 | 96.71 / 10.75 | 97.08 / 10.75 |
| 2B with the head | 90.85 / 15.29 | 91.61 / 15.28 | 90.87 / 15.29 | 91.43 / 15.28 | 91.09 / 15.18 | 91.64 / 15.18 | 91.10 / 15.18 | 91.45 / 15.18 |

A prompt is read faster by the branch's image in every pair: by 0.71% and 0.80% (the 0.8B), 1.20% and 1.08% (with the head), 0.39% and 0.37% (the 2B), 0.83% and 0.62% (with the head) on the 16 GB board, and by 0.73% and 0.84%, 1.42% and 1.17%, 0.35% and 0.38%, 0.60% and 0.38% on the 8 GB one. The replies are level. The 0.8B with the head on the 16 GB board has the low step again, in main's image as in the branch's, a prompt at a time: ru-utf8-64's reply at 22.59 tok/s in main's first run (`yf42`) where the other three runs have 22.71 to 22.74, the first prompt's at 29.31 in main's second (`yf44`) for 29.45 to 29.47, and in the branch's second (`yf45`) think-mode-192's at 35.42 for 35.64 to 35.68 and long-prompt-32's at 28.89 for 29.04 to 29.11, so that that run's replies took 18,195.3 ms where the other three took 18,156.2 to 18,168.2.

The README's rows are the first parity prompt as the image prints it, a reply's tokens after its first over its time, from the branch's second run of each; prompt and decode, tok/s:

| First prompt, prompt / decode | The README's before | Main's image today | The branch's | Main's | The branch's, the README's now |
| --- | --- | --- | --- | --- | --- |
| 16 GB, 0.8B | 179.80 / 21.65 | 179.43 / 21.65 | 180.82 / 21.65 | 179.43 / 21.64 | 180.85 / 21.67 |
| 16 GB, 0.8B with the head | 171.93 / 29.33 | 171.80 / 29.46 | 173.74 / 29.45 | 171.67 / 29.31 | 172.95 / 29.47 |
| 16 GB, 2B | 85.65 / 10.34 | 85.61 / 10.34 | 86.06 / 10.35 | 85.67 / 10.35 | 85.64 / 10.34 |
| 16 GB, 2B with the head | 81.79 / 12.47 | 81.89 / 12.46 | 82.27 / 12.46 | 81.82 / 12.46 | 82.41 / 12.46 |
| 8 GB, 0.8B | 181.35 / 21.91 | 180.49 / 21.87 | 181.07 / 21.87 | 180.11 / 21.88 | 181.28 / 21.88 |
| 8 GB, 0.8B with the head | 173.47 / 29.72 | 172.32 / 29.70 | 174.31 / 29.70 | 172.62 / 29.69 | 174.24 / 29.70 |
| 8 GB, 2B | 86.23 / 10.38 | 86.26 / 10.38 | 86.45 / 10.38 | 86.19 / 10.38 | 86.48 / 10.38 |
| 8 GB, 2B with the head | 81.99 / 12.35 | 81.95 / 12.36 | 82.59 / 12.36 | 82.04 / 12.36 | 82.41 / 12.36 |

The move from the README's cells of 23 Dec to these is not the frame's. Main's own image run today reads apart from them, on the 8 GB board the 0.8B at 180.49 and 180.11 where the cell was 181.35 and with the head at 172.32 and 172.62 where it was 173.47, and a reply by up to 0.13 tok/s (the 0.8B with the head on the 16 GB board, 29.46 where the cell was 29.33). Main's images of these four are byte for byte those of 23 Dec, so that much is one day's session against another's. The frame's part is a column against the one before it. Two prompt cells are below the old ones: the 8 GB board's 0.8B (181.28 for 181.35, with main's image at 180.49 and 180.11 beside it) and the 16 GB board's 2B (85.64 for 85.65). The second is the one pair where the first prompt does not show the gain: 85.64 with the branch's image after main's 85.67, where the first pair has 86.06 after 85.61, and the seven prompts of that same second pair took 9,634.0 ms after 9,669.6. The README has the run's figure as it is. In "Speed" the 0.8B's and the 2B's columns of the seven prompts are these runs'; the conversations and the languages there were not run again and are the images' of 23 Dec.

*The runs.* Both boards with four threads at 2,900 MHz and no display, each image sent through a loader, the model read from the stick on the 16 GB board and from the card on the 8 GB one. Every bench image of the `ye`, `vh` and `vj` runs and of `vk17` to `vk40` is the tree's code of `ea51a21`, whose six images are main's byte for byte until this, built to print a line of the board's state and, for the stick, to read its file's name, with the routine changed and nothing else; the `yd` runs' are `cfa37b6`'s made the same way. All 1,532 prompts and conversations of the 16 GB board's 232 runs with the bench's images and all 402 of the 8 GB board's 58 gave llama.cpp's tokens, and the throttled word was 0x0 at each of 3,474 readings on the one and 528 on the other.

*What holds it.* On the computer (`tests/logs/2026-12-24-host-q35-frame.log`): the four models, two suites at a time. On `a26e6ff` with the change: `make test` exit 0 with 316 checks for each plain model and 319 for each with the head, `test-qemu` 24 for each, `test-serial` 11 for each, `test-a76` 18 and 19. Main then took the 8-bit file's image with the head (`4f0664c`); with the change moved onto it and built from nothing the same sixteen again, each exit 0 with the same counts, and the four models' images are the bytes of the builds before. The routine in the tree's four images is, instruction for instruction, the bench images' that were timed (46 instructions, read back from the objects). GNU as and clang assemble the file to the same bytes for each of the four (the build's own check, which `make test` runs on every file of the engine). Of the 366 images built from main (`4f0664c`) and from the branch (fourteen models: the emulator's two boards and the Pi's for a card, a stick and a drive, with the screen and without, for 16 GB and with `RAM=8`, and each but the port's again with `EXACT=1`), 258 are the same bytes, CRC and size, and the 108 that are not are these four models' 27 each, 16 bytes more.

*Size.* 20 bytes of `engine/q35.s`: 3,956 where it was 3,936, and 5,352 where it was 5,332 with the head. An image is 16 more, the sections' alignment having had 4 to spare: 36,264 as a card's and with `RAM=8`, 38,024 for `DISK=usb`, 37,632 for `DISK=nvme`, 34,416 with `DISPLAY=0`; with the head 38,296, 40,056, 39,664 and 36,384. They buy 0.19 to 1.51% of a prompt on four images, by the pairs above.

*Not done, not found.* The conversations and the languages with the tree's images. A start from a card by the boot loader, as before. Which instruction under the frame is slow from that place in a line, and why one place in four. Why the 2B has two levels on the 16 GB board. What makes a conversation read 0.5 to 0.8% low in some runs. `engine/cpm5.s` and `engine/lfm3.s` have the same routine with the same frame and were not timed with the foot placed: MiniCPM5's, Qwen3-4B's and LFM3's images are byte for byte. The two images of the 8-bit file with the form. A display.

**MiniCPM5-1B: a table of likely next tokens, on the computer (24 Dec 2026; D33; the branch `cpm5-ngram`).** Tim Ellis, of speculative decoding: "are there other such things which we have overlooked?", and of the list put to him, "we should plan it here and background it"; then, of the figure first counted for this model on the computer (3.6% to 5.4% of a reply's time): "the minicpm5 1b one sounds like its worth having too". Nothing in this entry ran on a board, and every figure of time in it is counted from a model of a pass's cost.

*What became of it.* Both boards ran this table later the same day, and a table of 448 entries took its place, chosen with another cost for a pass: the next entry. What follows is as it was written, before a board had run.

*What is built.* Where `generate` finds that the conversation has not had the last two tokens together before, MiniCPM5-1B's image looks the last three up in a table in the model's file (`engine/ngram.s`: three tokens, then two, then one, by halving), and the pass takes the token with what the table has after it: one guess, two, or none. A guess stands only if it is the token the model then picks, as a repeat's does, so no reply's token changes. The table is behind the embedding in a file of a version of its own, v13; the count it is made from and the table as text are in the tree (`tools/ngram/`), so a build runs no model. Only this model's image and file change: the 2B's file from the same exporter has its recorded sum (`22ccfe66`), and the 1B's without a table is main's (`eb60ebf6`).

*A pass's cost on the board.* `tools/ngram_table.py fit` on the tree's logs of this model from the 16 GB board (21 Dec 2026: `tests/logs/2026-12-21-pi5-16gb-cpm5-1b-g30-final.log`, `-g31-final-long.log`, `-g32-final-conv.log`): for each of the 32 turns of eight tokens or more, the decode time the image printed against the passes `generate` took for those tokens, which the tool counts with its model of the loop (5,060 passes, 4,584 rows more than one a pass). By least squares on each turn's share of error: a pass of one row without its logits 25.53 ms, each more row 6.07 ms, and a row's attention 0.00396 ms for each position before it; a turn's time from these is off by 0.57% in the mean and 1.67% at the most. A row's logits are not fitted, since nearly every pass of three rows has one guess right and the two cannot be told apart in these turns: 10.3 ms, the profile's figure (`-g2-prof.log`). The 8 GB board's logs (`tests/logs/2026-12-21-pi5-8gb-cpm5-1b-m1-final.log`, `-m2-final-long.log`, `-m3-final-conv.log`, 24 turns) give 25.21, 5.90 and 0.00411, off by 0.57% and 2.04%. So a pass of one row is 35.83 ms at a conversation's start and one of three 47.97; a guess costs 6.07 ms and a right one saves 25.53, each with the attention's part, and it pays when it is right more than 0.24 of the time at the start, 0.34 at position 1,000 and 0.42 at 2,000. The figure first put to Tim Ellis used the 0.6B's ratios (three rows 1.24 of one, a right guess 0.19), which this model's logs do not bear out: its output layer is every row for every token, 10.3 of the 35.8 ms, and a right guess still pays for it.

*The corpus.* 2,000 prompts of 46 kinds (`tools/ngram_corpus.py`: templates and lists of words written for this, seed 20261224; 400 asked in think mode), none a recorded prompt, though the kinds were written by someone who had read those: a trip, an email, an explanation are among them. The replies are llama.cpp's at 3ea58b1 on the vendor's file, greedy, 4 threads, through `tests/lfm3_oracle.c`, cut at 192 tokens (832 of them are): 276,599 tokens, `tools/ngram/cpm5-1b.jsonl`, 1.75 MB. Held out of the count: every reply of eight kinds (analogy, checklist, days, job, quiz, shell, uses, yesno: 215 replies, 36,395 tokens) and every tenth of the others (179 replies, 25,505 tokens). Counted: 1,606 replies, 214,699 tokens.

*The rule, in the order it was reached, each step judged on the held-out replies alone.* (1) As a repeat has it, always two guesses, for a context whose two guesses were right 1.1 times a time: 1.02% less time on the unseen kinds with a third of the corpus made, 20 of 104 replies slower. (2) The same, but an entry has to hold without the kind of prompt that gave it most: 1.40% less, with fewer than a quarter of the entries. (3) One guess where the second is not likely, and an entry with none where a shorter context's guess is wrong after a longer one: 2.58% less, 6 of 158 slower. A pass of two rows costs half of what three do over one, and most of what the table knows is one token. (4) Two ways into the table, across kinds or often enough within one: the same on the unseen kinds, and the kinds counted gain 7% where they had 4%. The last search, on the whole corpus: 768 settings (a context seen 2 or 3 times; a first guess right 0.3 to 0.6 of them across kinds, or 0.6 to 0.8 within one, or never; a second at 0.5 or 0.6 across kinds, 0.7 to 0.9 within, or never; the entries with no guess or none of them), each with the held-out replies costed at a conversation's start and as if 1,000 positions in. Every one of the 768 takes less time on the unseen kinds, 2.13% to 2.85% at the start. The least is with a first guess at 0.3 across kinds or 0.6 within (14,339 entries): 9 of 215 replies slower, the worst by 1.13%, and as if 1,000 positions in 1.64% less with 35 slower, the worst by 2.95%. The setting in the tree is chosen for the reply that loses most: over the four columns (the unseen kinds and the others, at the start and 1,000 positions in) the smallest worst reply any setting has is 0.68% more time, twelve settings have it, and of those the tree's takes the least time on both parts: seen twice; first guess 0.6 across kinds or 0.8 within; second guess 0.9 within a kind and none across; entries with no guess where the shorter context's guess came less than a quarter of the times. Without the way within a kind: 2.32% on the unseen kinds and 4.15% on the others, where the tree's has 2.38% and 7.04%. *No guess after a digit* was looked at as a rule, the numbers prompt having been the loser in the first count: on the unseen kinds the tree's table's guesses after a digit are right 0.95 a row, its best class (after a word 0.57, after a new line 0.63), so there is no such rule.

*The table.* 4,211 entries: 733 of one token, 2,022 of two, 1,456 of three; 512 with two guesses, 3,360 with one, 339 with none. 67,392 bytes; the file is 698,065,024 bytes, sha256 `af9409a083b902fec43fef5b91633e45332de3d98a732e5e0e3b36955d0303e3`. The text, `tools/ngram/cpm5-1b.tsv`, is 223 KB.

*Counted, with the repeats rule alone as the base* (`tools/ngram_table.py held`, `score`; time is the passes' cost as fitted above, so 2.38% less time is 2.4% more tok/s):

| Replies | Tokens | A pass, tokens | Time | The table's passes | First guess right | Slower replies | The worst |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 215 to the eight kinds never counted | 36,395 | 1.144, then 1.211 | 2.38% less | 2,682, 8.9% of all | 65.0% | 4 | 0.47% more |
| the same, as if 1,000 positions in | | | 1.94% less | | | 10 | 0.68% |
| 179 held out of the kinds counted | 25,505 | 1.146, then 1.336 | 7.04% less | 3,412, 17.9% | 86.8% | 3 | 0.43% |
| the same, 1,000 positions in | | | 6.27% less | | | 3 | 0.66% |
| the 25 recorded replies, scored once, after the rule was fixed | 4,185 | 1.397, then 1.523 | 3.51% less | 334, 12.2% | 70.7% | 2 | 0.58% |
| the same, 1,000 positions in | | | 3.12% less | | | 2 | 0.84% |
| the 1,606 replies counted, which is no test | 214,699 | 1.146, then 1.363 | 8.02% less | 30,423, 19.3% | 92.1% | 8 | 1.72% |

On the unseen kinds a reply's median is 2.26% less time, the quarters 3.07% and 1.52%, the best 7.60%; one reply is unchanged and the four slower are all of the kind "job" (0.12% to 0.47%; that kind's mean is 0.26% less, each other kind's 2.29% to 2.78%). Every reply's line is in `tests/logs/2026-12-24-host-cpm5-1b-ngram.log`, with the fit and the last search's 768 lines; the steps before it were counted with earlier forms of the tool and are in this entry only.

The recorded replies, time against the repeats rule alone, and the table's passes with how many had the first guess right: phase1-cache-64 **0.58% more** (2, 0); en-concise-64 0.84% less (1, 1); ru-utf8-64 3.18% less (5, 4); logic-math-96 4.93% less (14, 10); think-mode-192 10.55% less (36, 33); numbers-48 **0.37% more** (1, 0); long-prompt-32 6.30% less (4, 4). The conversations' turns: edit 0.78% less, 0.78% less, no change, no change; email 10.29%, 1.94%, 1.42% less, no change; maths 3.12%, 4.42%, 1.71%, 2.19% less; maths-think 2.76%, 4.91%, 2.30%, 1.92% less; trip-full 12.26% less; hash-full 3.99% less. The first parity prompt's reply is the README's decode figure: its two table guesses both miss ("is" after " the CPU", where "'s" came; " change" after " how much", where " data" came, a turn of phrase the corpus's prompts about change brought), and 0.58% more time would be 28.80 tok/s where the README has 28.97. The numbers prompt's one guess misses (" the" after "Add").

*Size, and where it lies.* The Pi's image is 29,724 bytes, 224 more, with `RAM=8` the same: `engine/ngram.s` 184, in `.late`, and `kernel.s` 40, in `.last`. `.text` is the same size and nothing in it moves: of its instructions 12 differ from main's image, the one branch in `generate`, the version's immediate and ten references to routines in `.last`, which lie 184 bytes further on. `.rodata` is the same size and differs in five words, the message for a file of another version, kept at its length. `.late`, which has both, is 648 bytes where it was 424.

*On the computer.* `make MODEL=cpm5-1b test`: exit 0, 357 checks; `test-qemu`: exit 0, 24; `test-serial`: exit 0, 11; `test-a76`: exit 0, 19. They run with the table's guesses taken: every token and every logit of the seven prompts and the six conversations is llama.cpp's, and of the 1,075 guesses the parity prompts' passes take at five thread counts, 510 are the token that came. `tests/ngram.py`: 58,954 contexts asked of the tree's table and 14 small tables, natively and on an emulated Cortex-A76, every answer its model's; the file's table where the image looks and the text's bytes; nineteen replies decoded as `generate` does, each with the guesses the model counts. The 178 images the Makefile builds for the thirteen models (virt and virt-llm, the two verification builds, and the Pi's for a card, a stick and a drive, with the screen and without, with `RAM=8` and without), built from this tree and from main at `3c47180`: the 14 that are MiniCPM5-1B's differ, the other 164 are the same bytes. The Pi's two: `build/rpi5-cpm5-1b/image.img`, CRC `90b8fcc2`, and with `RAM=8` `44ec6d74`.

*Not done, not known.* Any run on a board: the image has never started on one. What a pass of two rows costs there: the fit has passes of one row and of three, and takes two as one row more. Three rows' cost is fitted from turns, not measured. The first parity prompt's reply, which the count has slower. Replies late in a long conversation: the corpus is first turns, and "1,000 positions in" is the same replies costed there, not replies made there. The thresholds are chosen on 394 held-out replies to prompts of this tree's own kinds; what people type is neither. A first guess that is the reply's end, and contexts longer than three tokens, are not in the format.

**MiniCPM5-1B's table of likely next tokens on both boards: the first table timed, a pass's cost fitted again, and a table of 448 entries in its place (24 Dec 2026; D33; the branch `cpm5-ngram`).** Tim Ellis, asked three things at once, one of them whether the table of 448 entries should go on the branch in place of the first: "yes do all three as recommended".

prompt 197.85 tok/s, from 197.88; decode 28.95, from 28.95
The first parity prompt on the 16 GB board with the branch's image for a stick and the 448 entries, the second of its two runs; "from" is main's image in the run before it. No display connected.

prompt 198.62 tok/s, from 198.58; decode 28.99, from 28.97
The same on the 8 GB board, the images built with `RAM=8`, the model on the card.

*The first table on the boards.* The table of 4,211 entries (the entry before this) ran on both boards the morning it was built, main's image and the branch's in turn, twice round: the seven prompts (`tests/logs/2026-12-24-pi5-16gb-cpm5-1b-yf6-c1s.log` to `-yf9-n1s.log`; `tests/logs/2026-12-24-pi5-8gb-cpm5-1b-vj2-g1s.log` to `-vj5-g2s.log`) and the six conversations (`-yf10-c1s.log` to `-yf13-n1s.log`; `-vj6-g1s.log` to `-vj9-g2s.log`). The images are the bench's builds with a status line, which read the throttled word after each reply: zero in every one. On the 16 GB board the model is on the stick LLMUSB and the images are for a stick, sent through the development loader; on the 8 GB board it is on the card and the images are built with `RAM=8`. No display. Every reply is llama.cpp's on both boards with both images: the 16 GB board's logs have each reply's tokens, which are the recordings' in all of this entry's (242 replies); the 8 GB board's have the seven prompts' replies as text, the recordings' in all 84, and for the conversations' turns the bench's own word that they are llama.cpp's. Decode, tok/s, the second pair of each board; a prompt's figure is the image's own, which leaves out the reply's first token, and a total is all the tokens over all the time:

| Prompt | 16 GB, main's `yf8` | 16 GB, the table `yf9` | 8 GB, main's `vj4` | 8 GB, the table `vj5` |
| --- | --- | --- | --- | --- |
| phase1-cache-64 | 28.94 | 28.62 | 28.97 | 28.66 |
| en-concise-64 | 27.37 | 27.52 | 27.37 | 27.52 |
| ru-utf8-64 | 28.14 | 28.66 | 28.13 | 28.70 |
| logic-math-96 | 27.80 | 28.55 | 27.85 | 28.65 |
| think-mode-192 | 28.29 | 30.77 | 28.36 | 30.90 |
| numbers-48 | 27.54 | 27.35 | 27.58 | 27.39 |
| long-prompt-32 | 25.03 | 26.23 | 25.07 | 26.29 |
| 560 tokens, ms | 19,832.3 | 19,124.0 | 19,802.6 | 19,074.1 |
| tok/s | 28.24 | 29.28 | 28.28 | 29.36 |

The six conversations, 3,625 reply tokens: 124,210.5 ms, then 121,546.6 on the 16 GB board (29.18 tok/s, then 29.82; `yf12`, `yf13`), and 123,859.5, then 121,082.3 on the 8 GB board (29.27, then 29.94; `vj8`, `vj9`). What the prompts read did not move: 916 tokens in 4,775.3 ms, then 4,776.2, and in 4,754.8, then 4,753.9. The first pairs agree with these to 0.01 tok/s on the 16 GB board; the 8 GB board's first run (`vj2`) reads high and is left out. The tree's own image for a stick on the 16 GB board, one pair (`-yf14-c1t.log`, `-yf15-n1t.log`): 28.95, then 28.62 for the first prompt, and 19,823.5 ms, then 19,120.6 for the seven.

So on the 16 GB board the table gave 3.6% less time over the seven prompts and 2.1% less over the conversations, 2.3% over the 25 replies where 3.51% was counted, and it lowered two replies by twice what was counted: the first parity prompt's by 1.1% on both boards, where 0.58% was counted, and the numbers prompt's by 0.7%, where 0.37% was. The first is the README's decode figure. The table is asked twice in the first and once in the other, has one guess each time, and is wrong each time.

*A pass's cost, fitted again.* `tools/ngram_table.py fit` now takes the logs of both images, each turn's passes counted with the table its image's file had, and fits a pass of two rows apart from a pass of three. On the runs above (16 GB: `yf6` to `yf15`, 114 turns of eight tokens or more, 7,151 passes of one row, 653 of two, 4,642 of three; 8 GB: `vj2` to `vj9`, 100 turns):

| | One row | Two rows | Three rows | A right guess's logits | A row's attention, a position | A turn's time from these, off by |
| --- | --- | --- | --- | --- | --- | --- |
| 16 GB | 35.68 ms | 47.84 | 47.64 | 10.50 | 0.00383 | 0.31% in the mean, 2.01% at the most |
| 8 GB | 35.75 | 47.36 | 47.63 | 10.30 | 0.00377 | 0.18%, 0.93% |
| 16 GB, two rows and three as one | 35.68 | 47.74 | | 10.45 | 0.00382 | 0.31%, 2.02% |
| 8 GB, the same | 35.75 | 47.51 | | 10.36 | 0.00379 | 0.19%, 0.92% |

A pass with one guess costs what a pass with two does, 12 ms more than a pass without. The first fit had the logs of main's image only (21 Dec 2026), where a pass has one row or, by the repeats rule, three: it gave 35.83 ms and 47.97, which were right, and took a pass of two rows as half way between, 41.90, which was not. So a wrong first guess costs 12.1 ms and not 6.1, and a right one saves 13.2 (two tokens in 47.74 and 10.45 where two passes are 71.36), not 19.5: a first guess pays when it is right 0.48 of the times, where a quarter was counted, and a second guess costs nothing more at a conversation's start. The first table had 3,360 entries of one guess, taken where it was right 0.6 of the times across kinds or 0.8 whatever the kind. The costs in the tool are now the 16 GB board's third line. The same fit on the later runs of the 448 entries (`yf16` to `yf23`; `vk1` to `vk8`; 100 turns a board, with 34 passes of two rows): 35.72, 47.96, 10.33 and 0.00380; 35.80, 47.72, 10.26 and 0.00378.

*The thresholds again* (`tools/ngram_table.py search`: 1,035 settings on the held-out replies as before, with those costs, and this time on the 25 recorded replies too; a reply counts as slower when it is more than 0.1% slower). Every setting takes less time on the unseen kinds, 0.72% to 1.76% less at a conversation's start. The first table with the new costs: 1.15% less time on the unseen kinds with 26 of 215 replies slower (the worst by 1.02%), 5.00% less on the unseen replies of the kinds counted (4 of 179, 0.91%), 2.24% less on the recorded replies with three slower (1.14%). Settings with a count of two, a second guess where both came 0.2 of the times and the stop at a quarter, by the first guess's two thresholds; each cell is the time, the replies slower, and the worst:

| First guess right, across kinds / whatever the kind | Entries | Unseen kinds, 215 | The same, 1,000 positions in | Kinds counted, 179 | The same, 1,000 in | Recorded, 25 | The same, 1,000 in |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.95 / never | 73 | -0.74%, 0, 0.00% | -0.60%, 0, +0.03% | -1.29%, 0, 0.00% | -1.10%, 0, +0.04% | -0.62%, 0, 0.00% | -0.50%, 0, 0.00% |
| **0.9 / 0.95** | 448 | -1.10%, 5, +0.48% | -0.88%, 7, +0.62% | -3.13%, 2, +0.37% | -2.73%, 5, +0.49% | -1.63%, 0, 0.00% | -1.41%, 0, +0.03% |
| 0.9 / 0.9 | 1,229 | -1.18%, 8, +0.48% | -0.88%, 20, +0.81% | -4.85%, 3, +0.43% | -4.21%, 4, +0.62% | -2.11%, 0, 0.00% | -1.83%, 0, 0.00% |
| 0.7 / 0.9 | 1,644 | -1.35%, 14, +0.74% | -0.94%, 27, +1.47% | -5.53%, 5, +1.22% | -4.77%, 7, +2.15% | -2.61%, 0, 0.00% | -2.25%, 0, 0.00% |
| 0.6 / 0.95 | 1,977 | -1.76%, 10, +0.94% | -1.20%, 30, +1.35% | -5.00%, 10, +0.84% | -4.24%, 14, +1.73% | -2.60%, 2, +0.74% | -2.14%, 4, +1.06% |

In 45 settings no reply is slower anywhere, all of them 0.95 across kinds and nothing else: about 73 entries and 0.74% on the unseen kinds. In 506 no recorded reply is slower. Of those, the second line takes the least time on the unseen kinds without more held-out replies slower than its 19 (5 and 7, 2 and 5); every setting that takes less has 35 or more. It was reported with the first line and the first table beside it, and at his word above it is the tree's: `RULE = (2, 0.9, 9, 0.95, 0.2, 0.25)`. The recorded replies took part in this choice, so they are no longer a test of it; the boards' runs below are.

*The table.* 448 entries: 66 of one token, 243 of two, 139 of three; 381 with two guesses, 58 with one, 9 with none. 7,184 bytes; the file is 698,004,864 bytes, 7,232 more than v8, sha256 `b07548fd33a7245d1feaf43b3d093d047c7e69197dac5523c97667f142d0ec55`. The text, `tools/ngram/cpm5-1b.tsv`, is 26 KB. Nothing of the image changes: the format had one guess, two and none already, and the image is the 29,724 bytes it was, CRC `90b8fcc2`, and `44ec6d74` with `RAM=8`.

*Counted* (`tools/ngram_table.py held`, `score`), against the repeats rule alone:

| Replies | Tokens | A pass, tokens | Time | The table's passes | First guess right | Slower replies | The worst |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 215 to the eight kinds never counted | 36,395 | 1.144, then 1.176 | 1.10% less | 764, 2.5% of all | 90.1% | 5 | 0.48% more |
| the same, as if 1,000 positions in | | | 0.88% less | | | 7 | 0.62% |
| 179 held out of the kinds counted | 25,505 | 1.146, then 1.231 | 3.13% less | 1,119, 5.4% | 97.3% | 2 | 0.37% |
| the same, 1,000 positions in | | | 2.73% less | | | 5 | 0.49% |
| the 25 recorded replies, which took part in the choice | 4,185 | 1.397, then 1.459 | 1.63% less | 104, 3.6% | 88.5% | 0 | |
| the same, 1,000 positions in | | | 1.41% less | | | 0 | 0.03% |
| the 1,606 replies counted, which is no test | 214,699 | 1.146, then 1.239 | 3.45% less | 9,894, 5.7% | 98.9% | 8 | 0.40% |

The recorded replies, time against the repeats rule alone, and the table's passes with how many had the first guess right: phase1-cache-64 the same (0); en-concise-64 the same (0); ru-utf8-64 2.29% less (2, 2); logic-math-96 1.92% less (7, 5); think-mode-192 4.00% less (13, 12); numbers-48 the same (0); long-prompt-32 4.57% less (1, 1). The conversations' turns: edit 0.40% less, then the same three times; email 7.14% less, the same, 1.40% less, the same; maths 1.56%, 1.97%, the same, 2.17%; maths-think 1.96%, 2.26%, 0.06%, 0.35%; trip-full 6.57%; hash-full 1.32%. In nine of the 25 the table is never asked. For the 16 GB board that is 19,785.3 ms, then 19,343.0 for the seven prompts, and 124,154.9, then 122,256.7 for the conversations.

*The 448 entries on the boards, the bench's builds with a status line* (the seven prompts: `-yf16-c1s.log` to `-yf19-n3s.log`, `-vk1-g1s.log` to `-vk4-g3s.log`; the conversations: `-yf20-c1s.log` to `-yf23-n3s.log`, `-vk5-g1s.log` to `-vk8-g3s.log`). The branch's code is what ran with the first table, built to read the new file's name; the file is the tree's, on the bench's stick and card beside main's. Main's image and the branch's in turn, twice round, as above; every reply llama.cpp's; the throttled word zero after every reply; no display. Decode, tok/s, the second pair of each board:

| Prompt | 16 GB, main's `yf18` | 16 GB, the table `yf19` | 8 GB, main's `vk3` | 8 GB, the table `vk4` |
| --- | --- | --- | --- | --- |
| phase1-cache-64 | 28.93 | 28.94 | 28.97 | 28.94 |
| en-concise-64 | 27.36 | 27.35 | 27.38 | 27.38 |
| ru-utf8-64 | 28.12 | 28.78 | 28.13 | 28.77 |
| logic-math-96 | 27.79 | 28.35 | 27.85 | 28.41 |
| think-mode-192 | 28.29 | 29.45 | 28.37 | 29.55 |
| numbers-48 | 27.54 | 27.55 | 27.59 | 27.58 |
| long-prompt-32 | 25.04 | 26.22 | 25.06 | 26.28 |
| 560 tokens, ms | 19,835.0 | 19,395.2 | 19,801.0 | 19,359.7 |
| tok/s | 28.23 | 28.87 | 28.28 | 28.93 |

| Conversation, tokens | 16 GB, main's `yf22` | 16 GB, the table `yf23` | 8 GB, main's `vk7` | 8 GB, the table `vk8` |
| --- | --- | --- | --- | --- |
| edit, 454 | 30.59 | 30.58 | 30.67 | 30.69 |
| email, 720 | 33.26 | 34.17 | 33.37 | 34.29 |
| maths, 625 | 28.32 | 28.71 | 28.38 | 28.79 |
| maths-think, 1,600 | 27.76 | 28.05 | 27.85 | 28.15 |
| trip-full, 117 | 28.38 | 30.37 | 28.39 | 30.39 |
| hash-full, 109 | 28.00 | 28.37 | 28.00 | 28.38 |
| 3,625 tokens, ms | 124,202.8 | 122,419.8 | 123,868.2 | 122,034.8 |
| tok/s | 29.19 | 29.61 | 29.26 | 29.70 |

The first pairs: 19,837.6 ms, then 19,396.6, and 124,205.6, then 122,433.5 on the 16 GB board; 19,803.0, then 19,368.2, and 123,871.8, then 122,042.1 on the 8 GB board. What the prompts read: 916 tokens in 4,775.2 ms, then 4,774.6 (`yf18`, `yf19`), and in 4,755.5, then 4,755.5 (`vk3`, `vk4`). The first parity prompt's reply, in which the table is never asked, is the same on the 16 GB board and reads 0.1% lower on the 8 GB board in both pairs of these builds (28.98, then 28.96; 28.97, then 28.94); the cause was not found, and the tree's own images do not show it.

*The tree's own images* (`-yf34-c1t.log` to `-yf37-n3t.log`; `-vk45-g1a.log` to `-vk48-g3a.log`): each the tree's image with the name of the file it reads changed and nothing else, the seven prompts, main's and the branch's in turn, twice round, no display, every reply llama.cpp's. These images cannot read the throttled word; the bench's builds, run beside them, read zero throughout. On the 16 GB board the images for a stick, sent through the development loader: main's 31,324 bytes, CRC `c5e3d45a`, which is the tree's as it is, and the branch's 31,548, CRC `20374887`. On the 8 GB board the images built with `RAM=8`, each run after `/reboot` typed at the console and sent through the loader on the card: main's 29,500 bytes, CRC `12008c27`, and the branch's 29,724, CRC `44c81666`. Prompt and decode, tok/s, the second pair of each board:

| Prompt | 16 GB, main's `yf36` | 16 GB, the table `yf37` | 8 GB, main's `vk47` | 8 GB, the table `vk48` |
| --- | --- | --- | --- | --- |
| phase1-cache-64 | 197.88 / 28.95 | 197.85 / 28.95 | 198.58 / 28.97 | 198.62 / 28.99 |
| en-concise-64 | 191.00 / 27.38 | 190.88 / 27.37 | 191.53 / 27.40 | 191.68 / 27.38 |
| ru-utf8-64 | 203.84 / 28.12 | 203.96 / 28.74 | 204.83 / 28.16 | 204.80 / 28.81 |
| logic-math-96 | 209.12 / 27.81 | 208.98 / 28.36 | 210.14 / 27.87 | 209.94 / 28.43 |
| think-mode-192 | 178.08 / 28.30 | 178.05 / 29.46 | 178.93 / 28.38 | 178.93 / 29.56 |
| numbers-48 | 201.40 / 27.58 | 201.42 / 27.57 | 202.16 / 27.61 | 202.24 / 27.59 |
| long-prompt-32 | 189.85 / 25.03 | 189.82 / 26.24 | 190.60 / 25.07 | 190.62 / 26.25 |
| 916 and 560 tokens, ms | 4,776.1 / 19,824.7 | 4,776.8 / 19,389.0 | 4,757.2 / 19,790.1 | 4,756.8 / 19,347.7 |
| tok/s | 191.79 / 28.25 | 191.76 / 28.88 | 192.55 / 28.30 | 192.57 / 28.94 |

The first pairs: 19,829.8 ms, then 19,384.0 (`yf34`, `yf35`); 19,788.2, then 19,350.5 (`vk45`, `vk46`), with the first prompt at 28.94, then 28.96, and at 28.98, then 28.98. So in the tree's own images the README's decode figure is not lower on either board, and the 0.1% on the 8 GB board was the status-line builds' alone. The README's rows and the tables under Speed have the second pairs' figures for this branch: 197.85 and 28.95, 198.62 and 28.99. They stood at 197.73 and 28.97, 198.85 and 29.00, from 21 Dec 2026, when the 16 GB board read the model from its card: main's image in the runs beside these reads 197.88 and 28.95, 198.58 and 28.97, so what moved from the old cells is not the table's.

*Counted against timed.* The seven prompts on the 16 GB board: 442.3 ms less counted, 439.8 less timed in the bench's builds (`yf18`, `yf19`) and 435.7 in the tree's own (`yf36`, `yf37`). The conversations: 1,898.2 ms less counted, 1,783.0 timed (`yf22`, `yf23`). For main's image the costs are 0.25% under the board's over the prompts and 0.04% over the conversations.

*On the computer.* `make MODEL=cpm5-1b test`: exit 0, 357 checks; `test-qemu`: exit 0, 24; `test-serial`: exit 0, 11; `test-a76`: exit 0, 19, each with the file of 448 entries. Every token and every logit of the seven prompts and the six conversations is llama.cpp's with the table's guesses taken; of the 980 guesses the parity prompts' passes take at five thread counts, 380 are the token that came. All 178 images the Makefile builds, from this tree and from main's at `a26e6ff`: 164 the same size and CRC, and the 14 that are MiniCPM5-1B's the bytes the branch had before the table changed. The table's text and the file come out the same from a second run of the tools (`tests/logs/2026-12-24-host-cpm5-1b-ngram-448.log`, with the fits, the search's 1,035 lines and every reply's line).

*Not done, not known.* Why a pass of two rows costs what a pass of three does, and 12 ms more than a pass of one: not looked into, and a cheaper pass of two rows would change which guesses pay. Why the status-line build read the first parity prompt 0.1% lower on the 8 GB board. The conversations in the tree's own images: timed in the bench's builds only. A start by the boot loader, a display, a drive, with this image. The 8 GB board's costs in the search: the 16 GB board's were used, and the two boards' differ by less than 1%. Replies late in a long conversation beyond the six recorded ones: the corpus is first turns. Settings between the search's steps. Not merged: main has no table.

**MiniCPM5-1B's table of likely next tokens: main brought in, and merged (24 Dec 2026; D33).** Tim Ellis, given the figures of the entry before and the case for and against: "yes merge q35-frame then cpm5-ngram". Main had moved since the branch was timed: the 8-bit file's image with the head (D34), the frame on a line, and the README's benchmarks as two tables. Main (`bac3273`) was brought into the branch; the Makefile, `tests/parity.py`, the decisions' table and this log each took both sides, and the README's two MiniCPM5-1B rows went into the two tables. On the computer, built from nothing with `MODEL=cpm5-1b` (`tests/logs/2026-12-24-host-cpm5-ngram-on-main.log`): `make test` exit 0 with 357 checks, `test-qemu` 24, `test-serial` 11, `test-a76` 19. Of the 361 images main builds, 335 are main's bytes and the 26 that differ are MiniCPM5-1B's, every one of them; its card image is 29,724 bytes, as timed. Nothing ran on a board for this entry: the image is the one the entry before timed, with nothing of main's change in it.

*Not done.* The README's two MiniCPM5-1B rows are this image's own runs of the entry before, not timed again beside main's cells of an earlier day: 28.95 tok/s where main had 28.97 on the 16 GB board, and side by side that day the two images read 28.95 and 28.95.

**Qwen3.5-0.8B and -2B with the head: a guess's listed rows read two ahead, and the 0.8B's 6-bit rows opened 8,192 at a time (24 Dec 2026; D29; the branch `q35-list-chunk`).** Tim Ellis: "update any candidates out of the tree that are likely to be more useful after changes since they were tested and try them again". Asked "Do you allow narrowing `tests/q35_kernel.py` for the 0.8B head image so the 8,192 chunk can go on the branch?", he answered: "yep". Given the boards' figures: "looks like q35-list-chunk is worth merging at least for those two examples. does it not work for 4B?" Not merged.

prompt 194.80 tok/s, from 193.75; decode 31.26, from 30.83: the 0.8B with the head, the 16 GB board
prompt 91.78 tok/s, from 91.36; decode 15.33, from 15.27: the 2B with the head, the 16 GB board
prompt 195.20 tok/s, from 194.30; decode 31.45, from 31.06: the 0.8B with the head, the 8 GB board
prompt 91.83 tok/s, from 91.78; decode 15.22, from 15.18: the 2B with the head, the 8 GB board
The seven parity prompts' 929 tokens over the time they took and their replies' 560 tokens over theirs: the tree's own images, main's (`356c3fd`) and then the branch's, the second of two such pairs on each board (`yf108` and `yf109`, `yf112` and `yf113`, `vk117` and `vk118`, `vk121` and `vk122`). No display connected. Both pairs, the README's rows from them and every figure that is lower in one are further down.

*What changed*, in the images for `MODEL=q35-0.8b-mtp` and `q35-2b-mtp`. No arithmetic is touched, no guess and no token changes, and nothing is chosen at run time.

*The listed rows* (`engine/q35.s`, `gl_range`; `engine/cpm5mm.s`, `rows6l`; `engine/constants.inc`, `GUESS_AHEAD`). A guess is the largest of the output layer's first 32,000 rows and of the rows past them whose tokens are of a script the conversation has, which are a list (section 7 of the design). `gl_range` read the list a row a call, through the kernel that reads the first 32,000, and that kernel asks memory for the bytes `PF6` past the ones it is reading: at the end of a listed row those are the file's next rows, which nothing reads, while the next row of the list lies elsewhere and is waited for. Now entries that are rows one after another in the file, and go on so for two more, go to `rows6` in one call, as the first 32,000 do; and a row that lies apart goes to `rows6l`, which is `rows6` assembled a second time to ask for the same place in the row of the entry two further down the list, with that row's scales asked for by `gl_range` before the call. A thread's last two entries ask for their own bytes. The same instructions sum the same bytes, so a guess's logits are the bits they were. That is 656 bytes an image: 480 of `engine/cpm5mm.s` and 168 of `engine/q35.s`, and the sections' alignment.

*The chunk* (`engine/cpm5mm.s`, `CHUNK6` and `SCR6`; the 0.8B's image alone). The prompt's kernel opens the 6-bit rows a chunk at a time, and with the head a decoded token's pass with two guesses or three goes through it. The chunk was 12,288 weights in both images since 23 Dec, two of the 2B's widest rows; the 0.8B's is now 8,192, two of its own, and its scratch 12,288 where it was 16,384. No byte.

*The kernel test, narrowed for one image* (`tests/q35_kernel.py --narrow`, which the Makefile passes for `MODEL=q35-0.8b-mtp` and for no other). The test gave every image batches on 6-bit rows 6,144 wide, the 2B's widest, and a chunk of 8,192 does not hold two of those; no matrix of the 0.8B's file is that wide. For that image the six such cases are left out: 78 of the 84 on 6-bit rows run, its own widths of 1,024 and 3,584 among them. A check is not narrowed without a word, and the question and its answer are at the head of this entry and in the Makefile.

*Where they came from.* Both were timed on 23 Dec and left out of the tree. The chunk waited for the word on the test (the entry "Qwen3.5 with the head: the 6-bit rows opened 12,288 at a time"). The listed rows read two ahead were the fourth part of the guess rule that was timed that day and not put in (the entry "Qwen3.5: timed on both boards and not in the tree"), and had not been timed apart from the rule's three other parts, which change the guesses that are sent and made some replies slower; those three are not here. The tree has moved since: a core's frame is on a line of 64 bytes (the entry of 24 Dec). Both diffs applied to main as they stood. One thing was added: the listed rows' code is assembled where `GUESS_AHEAD` is defined, which is not for the 4B's image and not for the two of the 8-bit file, whose kernel is another.

*The parts, one at a time, on both boards.* The bench's builds: the code of `741014d` (the branch `q35-frame`, whose images with the head are main's byte for byte), built to read its file's name and to give the board's state, a status line on the 16 GB board and the restart and status frames on the 8 GB one. For the 0.8B five builds: the code before; with the chunk of 8,192; with the listed rows; with 476 bytes of padding where the listed rows' kernel would lie and nothing else, so that the kernels after it are where that build has them and no instruction that runs is changed; and with the chunk and the listed rows, which is the branch's code for the 0.8B. For the 2B and the 4B three: before, the listed rows, the padding. Each round is the builds one after another. The 21 prompts are the seven and a sentence in each of fourteen languages with a reply of 96 tokens (llama.cpp's recordings of them were made on the computer; they are not in the tree's tests): 1,271 prompt tokens and 1,904 reply tokens. The six conversations are 3,708 reply tokens for the 0.8B and 4,296 for the 2B. A rate here is the tokens over the time (`tests/logs/2026-12-24-pi5-16gb-q35-0.8b-mtp-yf74-j16-b08m.log` to `-q35-2b-mtp-yf105-j16-p2bm.log`; `tests/logs/2026-12-24-pi5-8gb-q35-0.8b-mtp-vk65-j8-b08m.log` to `-q35-4b-mtp-vk114-j8-p4bm.log`).

| The 0.8B, 21 prompts, prompt / decode, tok/s | The code before | The chunk of 8,192 | The listed rows | The padding | The chunk and the listed rows |
| --- | --- | --- | --- | --- | --- |
| 16 GB, `yf74` to `yf78` | 183.14 / 24.91 | 183.85 / 25.10 | 183.65 / 25.17 | 183.86 / 24.91 | 184.52 / 25.34 |
| 16 GB, `yf79` to `yf83` | 182.95 / 24.92 | 183.80 / 25.10 | 184.03 / 25.16 | 183.91 / 24.91 | 184.28 / 25.33 |
| 8 GB, `vk65` to `vk69` | 181.45 / 25.08 | 183.43 / 25.23 | 183.87 / 25.37 | 183.27 / 25.08 | 183.62 / 25.53 |
| 8 GB, `vk70` to `vk74` | 182.54 / 25.07 | 182.59 / 25.23 | 182.75 / 25.25 | 183.56 / 25.08 | 182.75 / 25.42 |
| 8 GB, `vk97` to `vk100` | 182.24 / 25.07 | 182.42 / 25.23 | 183.29 / 25.37 | not run | 183.05 / 25.53 |
| 8 GB, `vk101` to `vk104` | 182.20 / 24.95 | 183.87 / 25.23 | 182.86 / 25.25 | not run | 184.26 / 25.52 |
| 8 GB, `vk105` to `vk108` | 182.06 / 25.07 | 183.44 / 25.23 | 183.04 / 25.36 | not run | 183.16 / 25.53 |

| The 0.8B, six conversations, decode, tok/s | The code before | The chunk of 8,192 | The listed rows | The padding | The chunk and the listed rows |
| --- | --- | --- | --- | --- | --- |
| 16 GB, `yf84` to `yf88` | 33.27 | 33.63 | 33.28 | 33.19 | 33.64 |
| 16 GB, `yf89` to `yf93` | 33.27 | 33.62 | 33.28 | 33.27 | 33.62 |
| 8 GB, `vk75` to `vk79` | 33.42 | 33.75 | 33.44 | 33.41 | 33.78 |
| 8 GB, `vk80` to `vk84` | 33.42 | 33.75 | 33.44 | 33.43 | 33.70 |

| The 2B and the 4B, prompt / decode, tok/s | The code before | The listed rows | The padding |
| --- | --- | --- | --- |
| 2B, 21 prompts, 16 GB, `yf94` to `yf96` | 86.65 / 12.81 | 87.06 / 12.92 | 86.94 / 12.81 |
| 2B, 21 prompts, 16 GB, `yf97` to `yf99` | 86.76 / 12.81 | 87.01 / 12.92 | 87.17 / 12.81 |
| 2B, 21 prompts, 8 GB, `vk85` to `vk87` | 86.72 / 12.73 | 86.85 / 12.84 | 87.12 / 12.73 |
| 2B, 21 prompts, 8 GB, `vk88` to `vk90` | 86.62 / 12.73 | 86.90 / 12.84 | 86.98 / 12.73 |
| 2B, six conversations, decode, 16 GB, `yf100` to `yf102` | 17.23 | 17.24 | 17.24 |
| 2B, six conversations, decode, 16 GB, `yf103` to `yf105` | 17.24 | 17.23 | 17.24 |
| 2B, six conversations, decode, 8 GB, `vk91` to `vk93` | 17.08 | 17.10 | 17.08 |
| 2B, six conversations, decode, 8 GB, `vk94` to `vk96` | 17.08 | 17.10 | 17.10 |
| 4B, 21 prompts, 8 GB, `vk109` to `vk111` | 34.85 / 5.90 | 34.99 / 5.91 | 34.98 / 5.90 |
| 4B, 21 prompts, 8 GB, `vk112` to `vk114` | 34.85 / 5.90 | 34.98 / 5.91 | 34.97 / 5.90 |

*The chunk* writes the 0.8B's replies sooner in every round on both boards: the 21 prompts' in 0.62 to 0.77% less time (1.12% against `vk101`, a low run, below) and the conversations' in 0.98 to 1.07% less, and every single reply of every round sooner than the code before's.

*The listed rows* write the 21 prompts' replies sooner and leave the conversations where they were, which are in English and have no list: the 0.8B's 21 in 0.95 to 1.16% less time (0.71% in `vk72`, a low run, below), its conversations in 0.04 to 0.06% less; the 2B's 21 in 0.85 to 0.88% less on both boards, its conversations between 0.09% less and 0.01% more. With the chunk as well the 0.8B's 21 take 1.60 to 1.79% less (1.34% in `vk74`, and 2.24% against `vk101`, low runs both) and its conversations 0.83 to 1.12% less, and no reply of any round is slower than the code before's.

*The padding* leaves the replies where they were (the 21 prompts' within 0.06% of the code before's in every round) and reads the prompts faster, as the listed rows' build does: the 21 prompts' 1,271 tokens in 0.39 to 0.99% less time for the 0.8B and 0.33 to 0.47% less for the 2B and the 4B. So what a build with the listed rows gains on a prompt is where its code lies and not what the code does. Every build but the code before read the prompts in less time in every round, by 0.03% (the chunk, `vk71`) to 1.32% (the listed rows, `vk67`).

*By language.* The second round's replies as the image prints them, a reply's tokens after its first over its time (`yf79` and `yf83`, `vk105` and `vk107`, `yf97` and `yf98`, `vk88` and `vk89`, `vk112` and `vk113`). "With both" is the chunk and the listed rows, the branch's code for the 0.8B; the listed rows alone are the branch's code for the 2B.

| Decode, tok/s | 0.8B, 16 GB: before | with both | 0.8B, 8 GB: before | with both | 2B, 16 GB: before | the listed rows | 2B, 8 GB: before | the listed rows | 4B, 8 GB: before | the listed rows |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| phase1-cache-64 | 29.48 | 29.73 | 29.69 | 29.94 | 12.46 | 12.46 | 12.35 | 12.37 | 6.26 | 6.26 |
| en-concise-64 | 26.23 | 26.30 | 26.43 | 26.61 | 13.14 | 13.14 | 13.07 | 13.06 | 6.26 | 6.27 |
| ru-utf8-64 | 22.72 | 23.40 | 22.80 | 23.52 | 12.35 | 12.58 | 12.27 | 12.49 | 5.07 | 5.09 |
| logic-math-96 | 30.69 | 31.11 | 30.85 | 31.21 | 15.91 | 15.91 | 15.80 | 15.79 | 7.79 | 7.79 |
| think-mode-192 | 35.70 | 35.86 | 35.90 | 36.33 | 18.16 | 18.16 | 18.02 | 18.03 | 7.86 | 7.86 |
| Swedish | 21.83 | 22.29 | 21.96 | 22.48 | 10.94 | 11.08 | 10.88 | 11.02 | 5.07 | 5.09 |
| German | 20.81 | 21.24 | 21.00 | 21.42 | 10.22 | 10.35 | 10.18 | 10.31 | 4.94 | 4.95 |
| French | 28.01 | 28.69 | 28.17 | 28.93 | 11.97 | 12.13 | 11.87 | 12.03 | 5.55 | 5.57 |
| Spanish | 22.42 | 22.90 | 22.58 | 23.11 | 11.25 | 11.40 | 11.18 | 11.34 | 5.09 | 5.11 |
| Polish | 20.08 | 20.47 | 20.20 | 20.66 | 10.18 | 10.34 | 10.09 | 10.25 | 4.74 | 4.76 |
| Russian | 20.59 | 21.15 | 20.71 | 21.34 | 11.87 | 12.11 | 11.82 | 12.01 | 5.78 | 5.81 |
| Chinese | 20.94 | 21.13 | 21.06 | 21.27 | 11.95 | 11.98 | 11.87 | 11.92 | 5.87 | 5.86 |
| Japanese | 22.81 | 23.07 | 22.95 | 23.23 | 10.79 | 10.85 | 10.80 | 10.85 | 4.84 | 4.83 |
| Korean | 23.17 | 23.51 | 23.31 | 23.68 | 13.14 | 13.26 | 13.03 | 13.16 | 5.21 | 5.23 |
| Arabic | 24.05 | 24.59 | 24.13 | 24.74 | 13.13 | 13.29 | 13.03 | 13.20 | 6.15 | 6.17 |
| Hindi | 24.78 | 25.25 | 24.88 | 25.40 | 12.39 | 12.53 | 12.31 | 12.44 | 5.77 | 5.79 |
| Turkish | 21.24 | 21.76 | 21.36 | 21.95 | 10.96 | 11.13 | 10.89 | 11.05 | 4.96 | 4.97 |
| English | 24.10 | 24.28 | 24.27 | 24.43 | 12.40 | 12.36 | 12.30 | 12.30 | 5.94 | 5.94 |
| English, code | 28.27 | 28.52 | 28.46 | 28.72 | 18.59 | 18.59 | 18.43 | 18.45 | 7.79 | 7.79 |
| numbers-48 | 35.64 | 36.01 | 35.86 | 36.18 | 18.23 | 18.25 | 18.09 | 18.11 | 8.77 | 8.77 |
| long-prompt-32 | 28.88 | 29.11 | 29.28 | 29.50 | 11.91 | 11.92 | 11.83 | 11.83 | 6.28 | 6.28 |

The gain is where the conversation's scripts have a list. For the 0.8B, with the chunk's part in it: 2.7 to 3.2% on the two Russian prompts, 1.9 to 2.8% in Swedish, German, French, Spanish, Polish, Arabic, Hindi and Turkish, and 0.9 to 1.6% in Chinese, Japanese and Korean. For the 2B, the listed rows alone: 1.6 to 2.0% on the Russian prompts, 1.1 to 1.6% in those eight languages, and 0.3 to 1.0% in Chinese, Japanese and Korean. In English there is no list to read, and the 0.8B's gain there is the chunk's.

*What is lower with the listed rows.* On the 16 GB board the 2B's reply to the English one of the fourteen is 0.3% slower in both rounds: 7,683.1 and 7,683.2 ms, where the code before has 7,658.7 and 7,661.0 and the padding 7,654.3 and 7,655.8 (12.36 tok/s for 12.40). The 8 GB board has it level, 7,723.3 and 7,722.1 for 7,720.7 and 7,720.6, and the 0.8B has it level on both. Why is not found. No other reply of the 0.8B or the 2B is slower by more than 0.1% in every round on either board.

*The 4B's image is left out.* Timed on the 8 GB board alone, the 21 prompts twice round (`vk109` to `vk114`): its replies took 0.19% and 0.21% less time with the listed rows (322,239.0 and 322,244.3 ms for 322,855.3 and 322,917.9), and two of them were slower in both rounds, the Chinese prompt's by 0.31% and 0.18% (16,221.9 and 16,213.7 ms for 16,171.1 and 16,184.5) and the Japanese by 0.19% and 0.17% (19,668.0 and 19,664.7 for 19,630.6 and 19,630.4), where the padding has both level with the code before. Its prompts were read 0.42% and 0.37% faster, and 0.39% and 0.33% faster with the padding alone. A fifth of a percent of a reply with two replies lower is not what 656 bytes are spent for (rule 2), so one conditional leaves the 4B out and its image is main's byte for byte. It was not timed on the 16 GB board.

*A run that reads low.* `vk101`, the code before, and `vk102`, the listed rows, one after the other in the third chain's second round, wrote the 21 replies 0.48% and 0.47% slower than the same builds' other runs: 76,306.1 ms where `vk65`, `vk70`, `vk97` and `vk105` have 75,922.8 to 75,941.3, and 75,411.0 where `vk67`, `vk98` and `vk106` have 75,053.4 to 75,067.5. That is what `vk72` (the listed rows, 75,400.1) and `vk74` (both, 74,916.4 where its four other runs have 74,578.3 to 74,596.0) were in the first chain. It comes to a build and to the code before alike, so it is the board's from run to run, as the entries before have found and not explained. The 16 GB board has one, the padding's first conversations (`yf87`, 33.19 tok/s where its second run and the code before have 33.27).

*The tree's own images on both boards.* Main's image (`356c3fd`) and the branch's, each built with its file's name changed and nothing else: main's, the branch's, main's, the branch's on the seven prompts. The 16 GB board from the stick through the loader (`tests/logs/2026-12-24-pi5-16gb-q35-0.8b-mtp-yf106-tm08m.log` to `-q35-2b-mtp-yf113-tl2bm.log`; the images 40,056 bytes and 40,712). The 8 GB board from the card with `RAM=8`, `/reboot` typed at the image's console after each run (`tests/logs/2026-12-24-pi5-8gb-q35-0.8b-mtp-vk115-tm08m.log` to `-q35-2b-mtp-vk122-tl2bm.log`; 38,296 and 38,952). No display. All 112 replies are llama.cpp's. These images cannot read the throttled word; the bench's builds the same day read 0x0 at every reading. The seven prompts' tokens over their time and the replies' over theirs:

| Prompt / decode, tok/s | 16 GB: main's | the branch's | main's | the branch's | 8 GB: main's | the branch's | main's | the branch's |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.8B with the head | 193.62 / 30.84 | 194.67 / 31.24 | 193.75 / 30.83 | 194.80 / 31.26 | 193.56 / 31.06 | 195.38 / 31.45 | 194.30 / 31.06 | 195.20 / 31.45 |
| 2B with the head | 91.30 / 15.28 | 91.98 / 15.32 | 91.36 / 15.27 | 91.78 / 15.33 | 91.66 / 15.18 | 91.84 / 15.22 | 91.78 / 15.18 | 91.83 / 15.22 |

The 0.8B's replies took 1.29% and 1.39% less time with the branch's image on the 16 GB board (17,923.9 ms after 18,159.0, and 17,912.3 after 18,164.4) and 1.26% and 1.23% less on the 8 GB one (17,804.0 after 18,031.6, and 17,805.9 after 18,027.1); its prompts 0.54% and 0.54% less, and 0.93% and 0.46%. On the 16 GB board every one of its seven replies and seven prompts is higher in both pairs. On the 8 GB board every reply is higher in both, and in the second pair two prompts are lower: ru-utf8-64 at 172.33 tok/s for 172.88 and think-mode-192 at 152.12 for 152.40, which the first pair has at 172.91 for 172.34 and 153.26 for 151.79.

The 2B's replies took 0.26% and 0.38% less time on the 16 GB board (36,556.7 ms after 36,650.6, and 36,530.6 after 36,670.1) and 0.24% and 0.32% less on the 8 GB one (36,794.0 after 36,884.0, and 36,784.9 after 36,901.2); its prompts 0.74% and 0.46% less, and 0.19% and 0.06%. Of the seven prompts only the Russian one has a list, and the 2B's gain in the replies is that reply's: 5,007.4 ms for 5,100.2 and 5,099.1 on the 16 GB board and 5,048.7 and 5,047.5 for 5,135.3 and 5,139.5 on the 8 GB; the six others together are level (31,549.3 after 31,550.3 and 31,523.2 after 31,571.0; 31,745.4 after 31,748.7 and 31,737.4 after 31,761.7). **Lower with the branch's image:** on the 8 GB board two of the 2B's replies read 0.01 tok/s lower in both pairs, en-concise-64 at 13.06 for 13.07 twice (4,822.7 ms after 4,818.8, and 4,822.1 after 4,821.8) and long-prompt-32 at 11.81 for 11.82 and 11.82 for 11.83 (2,624.7 after 2,623.4, and 2,621.7 after 2,621.4). On the 16 GB board think-mode-192's reply is 18.11 for 18.15 in the first pair, with its prompt 73.70 for 73.71, and 18.15 for 18.09 in the second.

The README's rows are the first parity prompt as the image prints it, a reply's tokens after its first over its time, from the branch's second run on each board; prompt and decode, tok/s:

| First prompt, prompt / decode | The README's before | Main's image | The branch's | Main's | The branch's, the README's now |
| --- | --- | --- | --- | --- | --- |
| 16 GB, 0.8B with the head | 172.95 / 29.47 | 173.17 / 29.47 | 175.22 / 29.58 | 172.42 / 29.46 | 176.00 / 29.75 |
| 16 GB, 2B with the head | 82.41 / 12.46 | 81.88 / 12.41 | 82.42 / 12.47 | 82.30 / 12.46 | 82.72 / 12.47 |
| 8 GB, 0.8B with the head | 174.24 / 29.70 | 174.10 / 29.68 | 174.74 / 29.96 | 174.58 / 29.70 | 175.07 / 29.94 |
| 8 GB, 2B with the head | 82.41 / 12.36 | 82.39 / 12.36 | 82.70 / 12.37 | 82.63 / 12.35 | 82.68 / 12.38 |

Main's image today reads apart from the README's cells of earlier in the day, which were from the same bytes: 173.17 and 172.42 on the 16 GB board where the 0.8B's cell was 172.95, and 81.88 and 82.30 where the 2B's was 82.41. A column against the one before it is the change. In "Speed" the two columns with the head of the seven prompts are these runs' on each board; the conversations and the languages there were not run with the tree's images and are the images' of 23 Dec.

*The runs.* Both boards with four threads at 2,900 MHz and no display, each image sent through a loader, the model read from the stick on the 16 GB board and from the card on the 8 GB one. All 432 prompts and conversations of the 16 GB board's 32 runs with the bench's builds and all 810 of the 8 GB board's 50 gave llama.cpp's tokens, and the throttled word was 0x0 at each of 1,056 readings on the one and 1,132 on the other.

*What holds it.* On the computer (`tests/logs/2026-12-24-host-q35-list-chunk.log`), on main (`356c3fd`) with the change, each of the two models built from nothing: `make test` exit 0 with 319 checks, `test-qemu` 24, `test-serial` 11, `test-a76` 19. The head's guesses over the prompts are the counts they were, 1,490 of the 0.8B's 2,090 the token that came and 1,485 of the 2B's 2,095. GNU as and clang assemble the files to the same bytes (the build's own check). Of the 361 images built from main and from the branch (fourteen models: the emulator's two boards and the Pi's for a card, a stick and a drive, with the screen and without, with `EXACT=1` and without, for 16 GB and with `RAM=8`; and the probe, the kernel bench, the loader, its shim and the stage at EL3), 309 are the same bytes, CRC and size, and the 52 that are not are these two models' 26 each, 656 bytes more; the 4B's image with the head and the two of the 8-bit file are among the same. `test-qemu` passes in each of the four trees the boards' images were built from. `gl_range` has no case of its own in the kernel test: the listed rows are held by the recordings' tokens and by the guess counts, and a guess read wrongly costs time and no token.

*Size.* 656 bytes for each of the two images: `engine/cpm5mm.s` 8,304 where it was 7,824, `engine/q35.s` 5,520 where it was 5,352. 38,952 as a card's and with `RAM=8`, 40,712 for `DISK=usb`, 40,320 for `DISK=nvme`, 37,040 with `DISPLAY=0`. They buy 0.85 to 1.16% of the replies' time over the 21 prompts on the two models, more in a language whose script has a list and nothing in an English conversation. The chunk is no byte.

*Not done, not found.* The conversations and the fourteen languages with the tree's images: they are timed with the bench's builds. The 4B with the listed rows on the 16 GB board. Why the 2B's reply to the English sentence is 0.3% slower with the listed rows on the 16 GB board and level on the other. Any distance but two entries ahead. A chunk for the 2B below 12,288, which is two of its rows and the least that holds a batch. What a prompt gains by the listed rows' bytes is where the kernels after them lie: which lines of them matter is not found, and another change that moves them may take it back. The image of the 8-bit file with the head reads a listed row a call through its own kernel and was not timed another way. A start from a card by the boot loader, as before. A display.

**MiniCPM5: the 6-bit batch kernel written out, timed again on today's tree and left out (24 Dec 2026; D27; the branch `k6-written-out`).** Tim Ellis: "update any candidates out of the tree that are likely to be more useful after changes since they were tested and try them again".

prompt 191.26 tok/s, from 191.81; decode 28.25, from 28.24: MiniCPM5-1B
prompt 191.26 tok/s, from 191.82; decode 28.87, from 28.87: MiniCPM5-1B with the table of 448 likely next tokens
prompt 70.12 tok/s, from 71.41; decode 11.50, from 11.50: MiniCPM5-2B
The seven parity prompts' tokens (916, the 2B 912) over the time they took and their replies' over theirs, on the 16 GB board: each one's second pair of adjacent runs, the code as it is and then with the change, both built with the bench's status line (`yf56` and `yf57`, `yf60` and `yf61`, `yf72` and `yf73`). No display connected.

*What it is.* The candidate kept on its branch since 21 Dec: `rows6x4` (`engine/cpm5mm.s`), the kernel a batch's 6-bit rows go through, with its loop of four quarters written out, 752 bytes. Timed then on the 16 GB board with the 1B it read a prompt at 195.02 tok/s for 194.16 and wrote a reply at 28.91 for 28.94, and it was not timed on the 2B. Its change was put onto main's code and onto the code with MiniCPM5-1B's table of 448 entries, which main has since; under the emulator `test-qemu` passed with 24 checks for the 1B on each and for the 2B (`tests/logs/2026-12-24-host-cpm5-k6-retry.log`).

*On the board* (`tests/logs/2026-12-24-pi5-16gb-cpm5-1b-yf54-c1s.log` to `-yf65-k5s.log`, `-cpm5-2b-yf70-c2s.log` to `-yf73-k2s.log`; the stick, the loader, no display, the bench's builds with a status line, 31,516 bytes and 32,268, and 31,740 and 32,492 with the table). The seven prompts, the code as it is and with the change, twice round, ms:

| The seven prompts, ms | The prompts, as it is | with the change | as it is | with the change | The replies, as it is | with the change | as it is | with the change |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MiniCPM5-1B, `yf54` to `yf57` | 4,775.7 | 4,789.5 | 4,775.6 | 4,789.2 | 19,834.7 | 19,830.2 | 19,831.8 | 19,826.5 |
| MiniCPM5-1B with the table, `yf58` to `yf61` | 4,778.2 | 4,790.4 | 4,775.2 | 4,789.3 | 19,394.1 | 19,396.0 | 19,400.0 | 19,399.1 |
| MiniCPM5-2B, `yf70` to `yf73` | 12,770.8 | 12,993.0 | 12,771.2 | 13,006.7 | 44,954.4 | 44,938.5 | 44,952.5 | 44,939.0 |

A prompt is read slower with it in every pair: by 0.29% and 0.28% on the 1B, 0.26% and 0.30% with the table, and 1.74% and 1.84% on the 2B. The replies are level, within 0.04%. With the table the six conversations' 3,625 reply tokens took 122,364.8 ms with the change (`yf63`) after 122,477.0 without (`yf62`), and 122,429.3 without again (`yf64`). The kernel it writes out is the prompt's, and the prompt is what it lowers on today's tree, on both models: it stays out, on its branch. Every one of the 84 prompts' replies and of the 23 conversations that ran through was llama.cpp's, and the throttled word was 0x0 at each of 262 readings. It was not timed on the 8 GB board.

*The run that stopped the chain.* `yf65`, the conversations a second time with the change, failed on `maths`: after its second turn the log shows the console's prompt, an empty line and the prompt again, and then the driver's `/reboot`. The conversation's third line did not reach the image. The driver waited for a reply, timed out (the conversation is marked at 324.2 s), restarted the board and went on to the next. The two turns before it were llama.cpp's, as were edit and email earlier in the run, and maths-think, trip-full and hash-full passed after the restart. Whether the line was lost in the adapter, in the driver or at the image's console is not found, and the run was not made again; the chain that followed began with the 2B's four runs, which passed.

**LFM3 on the 8 GB board: a pass of two to four vectors asks for a row's bytes 3,072 ahead, not 4,096 (25 Dec 2026; D24).** One constant of the `RAM=8` image; the 16 GB board's image does not change by a byte. Tim Ellis, 25 Dec 2026, of this constant, found while timing a branch: "is prefix distance separate and mergable or not? if so do it".

*What it was.* A decoded token's matmuls ask for a row's bytes some way ahead (`PF4`, `engine/lfm3mm.s`): 3,072 on the 16 GB board and 4,096 on the 8 GB one, each timed on its board on 18 and 19 Dec with one vector a pass on two cores. A pass of two to four vectors, a token with the guesses the rule after a repeat sends, goes two rows at a time on three cores (`rows4d`) and took the same number, which had not been timed for it.

*On the 8 GB board*, the bench's builds of the tree's code (a status line, the file's name on the card), `RAM=8` from the card, with 4,096 and with 3,072 for that pass, one after the other, twice round; no display, throttled word 0x0 at every reading, every reply llama.cpp's. The five prompts (`tests/logs/2026-12-25-pi5-8gb-lfm3-vk195-h1p.log`, `-vk196-h10p.log`, `-vk200-h1p.log`, `-vk201-h10p.log`): replies at 16.64 and 16.61 tok/s with 4,096, 16.64 and 16.64 with 3,072. The eleven lines, five prompts and six conversations, 3,854 decoded tokens (`-vk210-h1p.log`, `-vk211-h10p.log`, `-vk215-h1p.log`, `-vk216-h10p.log`), by the bench's totals: 215.1 s in both rounds with 4,096; 214.0 and 214.1 s with 3,072, 18.00 tok/s from 17.92. The five prompts' 145 tokens are read in 1.336 s in all four runs. Each line, decode tok/s, round 1 and round 2:

| | 4,096 | 3,072 |
|---|---|---|
| phase1-cache-64 | 16.43, 16.42 | 16.44, 16.45 |
| en-concise-64 | 15.81, 15.80 | 15.81, 15.81 |
| ru-utf8-64 | 15.59, 15.59 | 15.59, 15.59 |
| logic-math-96 | 16.74, 16.67 | 16.73, 16.74 |
| think-mode-192 | 17.37, 17.32 | 17.38, 17.37 |
| edit | 19.20, 19.20 | 19.30, 19.29 |
| email | 18.77, 18.77 | 18.82, 18.82 |
| maths | 18.31, 18.31 | 18.45, 18.41 |
| maths-think | 18.12, 18.12 | 18.22, 18.23 |
| trip-full | 15.15, 15.14 | 15.15, 15.16 |
| hash-full | 16.05, 16.07 | 16.06, 16.07 |

No line is lower than its own two rounds with 4,096 show: one line of round 1 reads 16.73 against 16.74, and that line's two rounds with 4,096 are 16.74 and 16.67.

*The 16 GB board keeps 3,072*, which is its value already. The pass with 2,048, 2,560 and 4,096 was timed there with the image of the branch `lfm3-head-v2` (LFM3 with a head that guesses tokens, not in this tree), whose replies are mostly such passes; from the stick through the loader, the five prompts twice round, no display, throttled word 0x0, every reply llama.cpp's (`tests/logs/2026-12-25-pi5-16gb-lfm3-mtp-yf370-h9b.log`, `-yf372-h11a.log`, `-yf373-h11b.log`, `-yf374-h11c.log`, `-yf377-h9b.log`, `-yf379-h11a.log`, `-yf380-h11b.log`, `-yf381-h11c.log`). Decode ms for 444 tokens: 3,072: 17,796.9 and 17,821.1; 2,048: 18,073.5 and 18,107.9; 2,560: 17,715.9 and 17,765.6; 4,096: 18,031.3 and 18,015.5. 2,560 is 0.3 to 0.5% ahead in total with single prompts either way by 0.6%: not a gain to change a constant for.

*The change.* `PF4D` in `engine/lfm3mm.s`, 3,072 on both boards, is what `rows4d` asks ahead; `PF4` is one vector's, as before. The `RAM=8` image is 32,104 bytes as it was (crc32 `08e46c3e`, from `e9e81dc6`): two instructions' numbers.

*The README's row for LFM3 on the 8 GB board.* The tree's `RAM=8` image with the file's name on the card in place of its own and nothing else changed (32,104 bytes, crc32 `01fe3f19`), from the card through the loader, no display, restarted at the console between runs; this form has no status line, so the throttled word was not read in these runs. Three runs of the five prompts, each reply the text it has in the runs above (`tests/logs/2026-12-25-pi5-8gb-lfm3-vk271-t10p.log`, `-vk272-t10p.log`, `-vk273-t10p.log`); the first prompt is the README's: prompt 111.57, 111.54 and 111.70 tok/s, decode 16.45, 16.45 and 16.44. The row takes the last: prompt 111.70 tok/s, from 111.66; decode 16.44, from 16.42.

*What holds it.* The constant is in the `RAM=8` build alone, which the computer does not run: the board's replies above are the check of it. On the computer (`tests/logs/2026-12-25-host-lfm3-rows4d-ahead.log`): `make MODEL=lfm3 test`, `test-qemu`, `test-serial` and `test-a76`, 286, 20, 11 and 14 checks, none failed, every token llama.cpp's. All 361 images of the list built from this tree and from main's: 349 are byte for byte main's, the 16 GB board's LFM3 images among them, and the 12 that differ are LFM3's built with `RAM=8`, each the size it was.

*To come.* The image of `lfm3-head-v2` takes the same constant when that branch is merged: on the 8 GB board its eleven lines were 0.8% faster with it in one round and 1.0% in the other.

**LFM3 with our own head for multi-token prediction: an image, on a branch (23 Dec 2026; D31).** Tim Ellis: "i think the head of lfm3 is a derivative. we should be able to use normal LFM3 or LFM3 MTP. remember that and add enginer support for LFM3 head in brandh now." The head was trained on the computer in a repository of its own (`lfm3-mtp-head`); this is the image that runs it, `MODEL=lfm3-mtp`, beside the plain one. The branch is `lfm3-mtp`, off `q35-mtp`; the tag `no-lfm3-mtp` is the commit before it. Nothing here ran on a board.

*What it is.* Section 7 of `docs/DESIGN.md` ("LFM3 with our head") has it whole. The head is two blocks of the model's convolution layer's kind after a matrix that joins a token's embedding with the stream it was picked from. In the file its matrices are 4-bit rows and each block is laid out as a layer, so `engine/lfm3.s`'s loop runs them as layers 24 and 25 with the routines a layer has, and no kernel is new. `generate` sends a decoded token through the model with the head's guesses after it, three at most, each only where its logit leads by 1.25 (0.5 after the first), in the place of the two the plain image looks for in the conversation. The model in the file is the plain file's, and a guess stands only where the model's own pick is the same token: every reply is the plain image's.

*The file.* `.asmbin` v12, `models/lfm3-1.7b-mtp-q4_0.asmbin`, 1,203,136,000 bytes, 77,013,184 more than the plain file, sha256 `792c8d5f...b0302d` (the Makefile has it whole), from the vendor's file and the head's release: `head.safetensors` (sha256 `14401f7e...f7ef159`) and `tokens.txt` (`cff08e32...23445a2`). `make MODEL=lfm3-mtp model HEAD_DIR=<the release>` makes it and checks the three.

*A guess is read from 16,384 rows, or from every row.* The image reads a guess's logits from the rows of the tokens the model picked most often in training's replies, the first 16,384 of the file's list. `make MODEL=lfm3-mtp GUESS=all` builds the other form, every row through the two stages a pick has. Both are in the tree so that a board can time them and Tim Ellis choose; the other is deleted then.

*What holds it.* On the computer (`tests/logs/2026-12-23-host-lfm3-mtp.log`): `make MODEL=lfm3-mtp test`, `test-qemu`, `test-serial` and `test-a76`, 293, 20, 11 and 18 checks, every token llama.cpp's against the plain model's recordings; with `GUESS=all` `test`, `test-qemu` and `test-a76`, 293, 20 and 18; the plain `MODEL=lfm3` the same four, 286, 20, 11 and 14. The head itself has no oracle. `tests/lfm3_head.py` (new) runs it on 96 recorded positions of two replies: the engine's guesses and the vector it gives the output layer are, every bit, those of the head written in NumPy on the file's numbers with the layers' arithmetic, natively and under an emulated Cortex-A76, and the same again with the positions as rows of a pass; against the head as trained (floats, nothing rounded) 83 of the 90 guesses it sends are that one's, all 67 where that one's lead is 1.0 or more (with `GUESS=all` 103 of 103). The first form of that check allowed a difference and found one of up to 0.05 in a value: not an error but two roundings of the same sum, since a vector is rounded to 8 bits before every matrix and a last bit's difference before it moves a rounding after it. So the check was written again with the engine's operations in their order, and it is exact.

*The head's guesses on the computer.* Over the five parity prompts at five thread counts 985 of 1,590 guesses are the token that came (1,000 of 1,520 with `GUESS=all`). At one thread count: 318 made and 197 right, so the 444 tokens of the five replies take 247 passes; the plain image's rule (a repeat of the conversation), counted on the same tokens in NumPy and not by the image, makes 138 and has 45 right, 399 passes.

*What to expect, and it is a model.* From the plain image's timings on the 16 GB board (a token alone 61 ms; a pass with guesses about 20 ms more whatever their number; a guess's two blocks about 5 ms, every row of the output layer 11.5 ms, 16,384 listed rows about 3) and the head's guesses on llama.cpp's replies to seventeen of the Pi's prompts (1,534 tokens): 56.7 ms a token where the plain image's rule gives 60.0, so about 6% faster, give or take 5; with every row read 66.2 ms, about 10% slower. No board has run it.

*Size.* 33,096 bytes for a card's image and with `RAM=8`, 992 more than the plain image's 32,104: `engine/lfm3.s` 3,708 where it is 2,804 (a row's start, the blocks as two more layers, a convolution's floor, the listed rows, the lead and its bounds), `smp.s` 1,420 where it is 1,408 (the listed rows' job by another name), `kernel.s` 3,709 where it is 3,690 (the message for a file without the head). With `DISK=usb` 34,856, with `DISK=nvme` 34,464. With `GUESS=all` 32,872: `engine/lfm3.s` 3,544, `engine/head2.s` 2,984 where it is 2,968, `smp.s` as the plain image's. What the bytes buy is not measured yet.

*The other images.* All 86 that were built (each of the eleven models for QEMU, for the LLM port's test, and for the Pi from a card, a stick, a drive, without a screen, and with `RAM=8` from a card and a stick where there is one) are byte for byte what they were, from the commit before and from this tree; the log has the list.

*Not done.* Any board. The bounds are Qwen3.5's and 16,384 is a first choice; both are constants for a board to decide (`LEAD_FIRST`, `LEAD_NEXT`, `GUESS_ROWS` in `engine/constants.inc`). Whether the file and its copies fit where each board's image puts them is arithmetic so far. The head is not published, so `make MODEL=lfm3-mtp model` needs its release at hand.

**LFM3-1.7B with our own head on the 8 GB board: the first runs, and not a gain as it stands (23 Dec 2026; D31).** Tim Ellis: "maybe we should put LFM3 on the 8gb if it is not doing anything", and with the card in the computer for the two files, "card in 8gb and repowered". Of what follows from it: "lets publish LFM3 head stuff on huggingface in my account publicly, and try and do a good job of documenting it. i will then work this out separately as a separate project - so save the work and we can reapply it "soon"."

*What ran.* Scratch builds of this branch's `RAM=8` image for a card at the merge with main, with the bench's two frames for the port for programs (one restarts the board, one returns its state: 192 bytes) and the file's name on the bench's card, nothing else changed: the plain image (`MODEL=lfm3`, 32,296 bytes), the image with the head reading a guess from the 16,384 listed rows (33,288) and the one reading every row (`GUESS=all`, 33,064). The branch's own plain `RAM=8` image is main's, byte for byte. Each passed `make test-qemu` on the computer first, 20 checks, in the tree they were built from. On the board through the loader on the card LLMASM, the files `lfm3p.asmbin` and `lfm3h.asmbin` copied to it and held to their sums after a remount; the plain image, the listed rows, every row, the plain image again, one after another, no display; LFM3's five prompts and six conversations, every reply of all three held to llama.cpp's recording for the plain file (the head has none of its own and needs none: its replies are the plain image's); the firmware's throttled word 0x0 at all thirty readings of each run (`tests/logs/2026-12-23-pi5-8gb-lfm3-vg1-l3-plain.log`, `-lfm3-mtp-vg2-l3-list.log`, `-lfm3-mtp-vg3-l3-all.log`, `-lfm3-vg4-l3-plain.log`). The constants are the branch's: three guesses, a lead of 1.25 and of 0.5 after the first.

*The figures.* Decode, tok/s; the plain image's second run is within 0.06 of its first on every line:

| 8 GB | Plain | The head, listed rows | Against plain | The head, every row | Against plain |
| --- | --- | --- | --- | --- | --- |
| phase1-cache-64 | 16.42 | 16.05 | -2.3% | 12.74 | -22.4% |
| en-concise-64 | 15.81 | 15.96 | +0.9% | 12.81 | -19.0% |
| ru-utf8-64 | 15.59 | 14.48 | -7.1% | 11.61 | -25.5% |
| logic-math-96 | 16.73 | 20.52 | +22.7% | 17.16 | +2.6% |
| think-mode-192 | 17.37 | 20.18 | +16.2% | 17.44 | +0.4% |
| edit, 4 turns | 19.20 | 16.56 | -13.7% | 13.43 | -30.1% |
| email, 4 turns | 18.77 | 15.32 | -18.4% | 12.43 | -33.8% |
| maths, 4 turns | 18.31 | 19.05 | +4.0% | 16.48 | -10.0% |
| maths-think, 4 turns | 18.12 | 16.65 | -8.1% | 14.23 | -21.5% |
| trip-full | 15.15 | 14.72 | -2.8% | 11.71 | -22.7% |
| hash-full | 16.06 | 16.79 | +4.5% | 14.90 | -7.2% |

A prompt is read the same by all three: the first at 111.61, 111.72 and 111.83 tok/s, and none of the head's lower than the plain image's.

*What it says.* Of the two ways to read a guess the board takes the listed rows, on every line by 13 to 26%: that question of D31's is answered, and `GUESS=all` can go when the work is taken up. With the listed rows it is a trade, five lines up and six down, where the model of the passes' costs had 6% up. The two worst are conversations whose later turns repeat the conversation: the plain image is not without guesses, it sends the two tokens that followed the last pair the last time it came (`kernel.s`'s `generate`), and the image with the head has the head's guesses in their place. By turn, decode: edit, the plain image 17.03, 18.26, 20.03, 23.78 and the listed rows 17.00, 16.33, 15.96, 16.94; email 15.79, 17.37, 25.12, 21.12 and 15.25, 15.76, 15.75, 13.46. That reading is from the source and the turns' figures and no build has confirmed it.

*Left as it is.* Nothing was tuned, and the work stops here at his word. The head was published the same day, at his word ("lets publish LFM3 head stuff on huggingface in my account publicly"): https://huggingface.co/FyrbyAdditive/LFM3-1.7B-MTP-head, ten files, `head.safetensors` sha256 `14401f7e...f7ef159`; its card names Liquid AI's own draft models for this model, found that day (D31's correction). For when it is taken up: the repeat's guesses kept and the head's sent where there is no repeat; the bounds on a lead, which are Qwen3.5's; fewer guesses than three; the count of rows; a frame that returns how many guesses were sent and how many stood, which the bench could not read. The 16 GB board has not run it (the stick lacks its file). The head is to be published on Hugging Face from its own repository, whose card has this table.

**LFM3's head, version 2.1, in the `MODEL=lfm3-mtp` image, on a branch (24 Dec 2026; D36).** Tim Ellis: "2.1 is published on the hub with more info. get cracking. 2.2 comes later maybe but lets try it out and bench it." And of the plan (`docs/PLAN.md`, "LFM3's head, version 2"): "this plan must work with the normal and draft model optimally". This is the plan's step H3. The branch is `lfm3-head-v2`, off `lfm3-mtp` with main merged in; the tag `no-lfm3-head-v2` is the commit before the engine changed. Nothing here ran on a board.

*What it is.* Section 7 of `docs/DESIGN.md` ("LFM3 with our head") has it whole. Version 2.1 guesses from one position, once a pass, and keeps nothing between passes: the newest token's embedding, the model's stream after the final norm and after layers 18 and 22 on the row that token was picked from, and the token that followed the longest earlier run of the conversation that ends as it ends now. One block of the model's convolution kind, run by the layers' loop as layer 24; a guess read from 64 rows of the model's output layer that a narrow table of the head's own chooses among 32,768, with the copy candidate's row and a vector for "none of the listed"; two matrices 1,024 wide for each of the two guesses after. A guess is sent where its share of the softmax over what was read is 0.35, or 0.10 after the first; where the conversation's end repeats 8 tokens of before, the three that followed are sent and the head is not run. Version 1 is out of the tree with what only it had: `par_list` in `smp.s` and the `GUESS=all` build, which the 8 GB board answered on 23 Dec. `smp.s` and `engine/head2.s` are main's again.

*The file.* `.asmbin` v15, `models/lfm3-1.7b-mtp-v2.1-q4_0.asmbin`, 1,171,203,584 bytes, sha256 `fa1ee217...95bfc2` (the Makefile has it whole): 45,080,768 more than the plain file, whose every byte after the header it has, and 31,932,416 less than version 1's. The `RAM=8` layout held version 1's and holds this one: nothing of `board.inc` changed. `make MODEL=lfm3-mtp model` fetches the head's release from the Hub at revision `b07b54af` and checks each file's sum: `head.safetensors` (317,091,940 bytes, sha256 `6d3a617f...`), `tokens.txt` and the four files of `vectors/`. **The fetch itself has not been run**: the files were at hand, and the rule found them present and checked the sums.

*The image.* 34,356 bytes as a card's (crc32 `e56ae885`) and with `RAM=8` (`82158a85`); version 1's was 33,096 and the plain image is 32,104. `engine/lfm3.s` is 2,233 bytes more than the plain image's, `kernel.s` 19.

*What holds it.* On the computer (`tests/logs/2026-12-24-host-lfm3-head-v2.1.log`): `make MODEL=lfm3-mtp test`, `test-qemu`, `test-serial` and `test-a76`, 295, 20, 11 and 19 checks, none failed, every token llama.cpp's against the plain model's recordings; the plain `MODEL=lfm3` `test` and `test-qemu`, 286 and 20. The head has no oracle. `tests/lfm3_head.py` (written again) holds it on the release's 180 recorded positions: the engine's guesses, the vector it reads them from, the 64 tokens it keeps and their logits are, every bit, those of the head written in NumPy on the file's numbers with the engine's arithmetic, natively at all 180 and under an emulated Cortex-A76 (24 in `make test`, all in `make test-a76`); against the release's reference, 509 of 510 guesses are its token, the leads within 0.065 of its and the shares within 0.009; what the two bounds and a repeat of 8 send is NumPy's, 433 of 480 guesses and 23 positions of a repeat; and four of the conversations go through the model itself, whose three streams come within 0.013 of the recorded ones' size, with the first guess the reference's wherever its lead is 1.0 or more.

*The one guess that is not the reference's.* Position 32 of the vectors, the third guess. The reference's token there (16905, lead 2.70) is the 70th by the engine's narrow table, at 4.217 where the 64th has 4.256, so its row is not read and the engine guesses nothing. The cause is arithmetic and not a fault found: the reference sums a matrix's row another way than the 4-bit kernel, which is llama.cpp's, a last bit of a product moves an 8-bit rounding, and the table's scores differ by up to 0.04. The head in NumPy with the engine's arithmetic says what the engine says. No token of a reply can change by it. The plan's accept line had every guess the reference's, free only in a lead or a share where rows tie for the 64th place; the test allows a reference's token missing from the 64 kept at one position in a hundred. **Put to Tim Ellis:** keep the kernel's arithmetic, which costs a guess at such a position; or read more rows than 64, which H4 times anyway.

*The head's guesses on the computer.* Over the five parity prompts at five thread counts 1,190 of 2,365 guesses sent are the token that came. At one thread count: 473 sent and 238 right, so the 444 tokens of the five replies take 206 passes; version 1 sent 318, had 197 right and took 247; the plain image's rule takes 399.

*The other images.* All 361 that are built for the list (each model for QEMU, for the LLM port's test, and for the Pi from a card, a stick, a drive, without a screen and with `RAM=8` where there is one; the plain LFM3 image's 26 among them) are byte for byte main's at `356c3fd`.

*H1, beside it.* The plan's four scratch builds of version 1's image were made from the branch before this change, for both boards, each passing `make MODEL=lfm3-mtp test-qemu` (20 checks) in the source it was built from. They are not in the tree; their timings are the boards'.

*Not done.* Any board: the two bounds, 32,768 and 64 are the card's, from a replay. The fetch from the Hub. H2, the one read of the output layer for a pass's rows, is the next step.

**LFM3 with our head: a prompt keeps its last row's two streams, not every row's (24 Dec 2026; D36).** The first runs of version 2.1's image on the 16 GB board (the bench's builds of the commit before this one, `h3`, beside the plain image and version 1's; their logs are the bench's and not in this branch yet) wrote every one of five replies faster than the plain image and read every one of the five prompts about 1% slower: 145 prompt tokens in 1,345.3 ms against the plain image's 1,331.5 and version 1's 1,333.4. Nothing lowers a prompt's figure, and the image with the head is held to that as the plain one is.

*What a prompt did that it had not.* One thing, found by reading: after layers 18 and 22 the calling core copied every row's stream to where the head finds it (`taps`, `engine/lfm3.s`), for every pass that logits are wanted of, which a prompt's last batch is. That is two copies of 8 KB for each of the batch's rows, 48 at most, out of the caches of the cores that had just made those rows and back into them for the next layer, where version 1 copied one stream at a prompt's end. The head reads the two streams of one row, the row the last pick is of. In a decoded token's pass that row is known only after the picks, so each of its four rows at most keeps its own; in a prompt it is the last row and no other.

*The change.* `taps` copies the last row's stream alone unless the pass is a decoded token's (want_logits 4): 6 instructions, the image 34,388 bytes from 34,356 (crc32 `060b1764`, and `45c6cc32` with `RAM=8`). A prompt now does three copies of a stream for the head, whatever its length. No guess changes: the head's test's fourth check sends conversations through the model as prompts and holds the three streams the head is given.

*What holds it.* On the computer: `make MODEL=lfm3-mtp test` and `test-qemu`, 295 and 20 checks, none failed: every token llama.cpp's, the head's 180 positions every bit NumPy's natively and 24 under an emulated Cortex-A76, 473 guesses sent over the five prompts and 238 right, as before the change. The other images are not touched: the change is inside `LFM3_MTP`.

*Not known.* Whether this is all of the 1%. The copies are the only work a prompt had more than version 1's image did, and their cost was not measured apart; where the image's code and buffers lie also changed with version 2.1, and that is not ruled out. The bench's build of this commit beside the one before it on the same board says which: `h3t` against `h3`.

**LFM3's head: version 2.2 in version 2.1's place (24 Dec 2026; D36).** Tim Ellis, that evening: "there is an improved 2.2 on the hub we should directly use instead".

*What it is.* Version 2.1 trained again from the start on twice the rows, 35,901,754 positions for 18,767,686: the same tensors, the same layout of the file and the same listed tokens, other weights. It is on the Hub beside the two before it, `v2.2/` of `FyrbyAdditive/LFM3-1.7B-MTP-head` at revision `7e5a2beced192a3bb350ed2d7367e5f296ccfdfb`. Its card has the first guess right at 76.4% of the positions of this bench's eleven lines where 2.1 has 75.7%, and its replay of those lines at 37.8% over the plain image where 2.1's was 36.4%; none of that is a board's.

*What changed in the tree.* The Makefile: the release's address, the sums of `head.safetensors` and of the vectors' `MANIFEST.json`, and the file's name and sum. `make MODEL=lfm3-mtp model` now writes `models/lfm3-1.7b-mtp-v2.2-q4_0.asmbin`: 1,171,203,584 bytes, version 2.1's size to the byte, sha256 `916d019dd06f18d70b687214e85fd8d280baa49b40167a69b1f8dae689f3b1d2`. Nothing of the engine: the image is the bytes it was, 34,388 (crc32 `060b1764`, and `45c6cc32` with `RAM=8`), and it reads either version's file. Comments, `NOTICE` and the README's line name 2.2.

*The test holds every guess now.* The release's vectors are made with the kernels' sums in their order, which is what the entry of the head's first image asked of the head's session ("the one guess that is not the reference's"): the manifest says the order in words and has, for each read, the tokens whose rows of the output layer were read. `tests/lfm3_head.py` no longer lets one guess in a hundred off, holds each read's tokens kept to the release's, and has the leads within 0.0001 and the shares within 0.00001 where it allowed 0.1 and 0.02. On version 2.2's 180 positions: 515 reads, every guess the reference's and every read's tokens kept the release's, the leads within 0.000005 and the shares within 0.0000005, which is the digits the release writes them with.

*The setting is 2.1's still.* Which guesses a pass sends is the engine's, not the weights': the image sends a first guess at a share of 0.35 and later ones at 0.10, and after a repeat of 8 tokens the three that followed it, without the head. Version 2.2's card has 0.30 for the first and no such rule, and says its sets do not tell the two apart (37.8% against 37.4% in its replay). On the computer, over the five parity prompts' 444 tokens: with the image's setting 451 guesses are sent and 243 are the token that came, so 201 passes; with the card's, in a scratch build, 464 and 245, 199 passes; version 2.1 with its own had 473 and 238, 206 passes. Taking the rule out takes 64 bytes off the image. Both are built for the boards (the plan's H4), and the tree keeps what it has until they have said.

*What holds it.* On the computer (`tests/logs/2026-12-24-host-lfm3-head-v2.2.log`): `make MODEL=lfm3-mtp test`, `test-qemu`, `test-serial` and `test-a76`, 295, 20, 11 and 19 checks, none failed: every token llama.cpp's and every one of the prompts' logits, the head's 180 positions every bit NumPy's natively and under an emulated Cortex-A76. The plain `MODEL=lfm3` `test` and `test-qemu`, 286 and 20. All 361 images of the list are byte for byte main's at `5232a82`.

*Not in this branch.* Version 2.2's figures on the boards: the bench ran it on both that night in scratch builds, with the image's setting and with the card's, and they come in with what they decide. `make MODEL=lfm3-mtp model`'s fetch from the Hub: the release's files were at hand, each checked against the Makefile's sums.

**LFM3 with our head: the prompt's 1% found on the calling core's stack, and 0.6% given back on both boards (24 Dec 2026; D36).** The entry of the streams' copies left most of the loss where it was: on the 16 GB board the five prompts' 145 tokens took 1,344.4 ms in the image with the head and 1,331.3 in the plain one, a reply's tokens untouched. Nothing lowers a prompt's figure, in this image as in the plain one.

*The loss is a row's.* By prompt it was 3.1, 1.8, 3.0, 4.1 and 1.4 ms for 33, 23, 33, 38 and 18 tokens. The timer stops after a prompt's last pass, before the head runs. The rows' routines are the plain image's instructions, and a layer has one call more, which returns at once.

*What lay elsewhere.* Read under QEMU with gdb's hardware breakpoints, in the plain image, version 1's and this one (`tests/logs/2026-12-24-host-lfm3-stack-fix.log`): every buffer of the arena is at the same offset from its start, the arena starts at the same place in a page, and `.bss` is where it was. The kernels (`engine/lfm3mm.s`, `lfm3x.s`, `head2.s`, `smp.s`) are at the plain image's addresses. One thing had moved: `forward_n`'s frame is 208 bytes with the head's fields, 128 in the plain image, so everything the calling core has on its stack under a pass lay 80 bytes deeper; the other three cores' stacks start from their tops and had not moved. The matmul's kernel keeps its working bytes on its core's stack: a batch's opened chunk, 20,480 bytes written and read for every chunk of every matrix (`open4`, `rows4x4`). On the calling core that chunk had moved by 80 bytes against the pages and lines it was timed in. (The same was found of the plain image's buffers on 12 Dec: a buffer's place in its page was worth 2.8% of a reply.)

*The first controls, which did not decide it.* Builds with the head's code where version 1 had it, and with frames of 224, 240 and 256 bytes, five prompts twice round on the 16 GB board (`tests/logs/2026-12-24-pi5-16gb-lfm3-yf200-h1p.log` to `-lfm3-mtp-yf211-h3i.log`; the stick, the loader, no display, throttled word 0x0), prompt ms and decode ms:

| | round 1 | round 2 |
|---|---|---|
| the plain image | 1,331.3 / 26,026.4 | 1,331.2 / 26,021.2 |
| with the head (frame 208) | 1,344.4 / 18,193.9 | 1,344.7 / 18,189.7 |
| its code where version 1's was | 1,343.6 / 18,186.7 | 1,344.8 / 18,242.4 |
| frame 224 | 1,340.1 / 18,274.8 | 1,340.1 / 18,271.5 |
| frame 240 | 1,340.1 / 18,294.0 | 1,339.8 / 18,267.2 |
| frame 256 | 1,336.3 / 18,238.5 | 1,336.5 / 18,280.1 |

The code's place is nothing. The frame is most of it, and every frame that helped a prompt wrote a reply 0.3 to 0.5% slower, which the rule does not allow: a decoded token's matmuls were timed where the frame of 208 had put them.

*The second controls, which did* (version 2.2's weights; `-lfm3-mtp-yf240-h4a.log`, `-yf243-h5s.log` to `-yf246-h4a.log` and `-yf249-h5s.log` to `-yf251-h5k.log`, twice round in a chain of six builds, of which two are another change's; the plain image in the chain before, `-lfm3-yf234-h1p.log`, 1,331.6 / 26,036.1). `forward_n`'s fields in `.bss` and 128 bytes on the stack as the plain image has, so that all the calling core has under a pass is where the plain image has it; the same with every matmul's job 80 bytes deeper again, so that the matmuls alone are back where this image had them; and the same with that for a pass of four rows or fewer only, a decoded token and its guesses:

| | round 1 | round 2 |
|---|---|---|
| with the head, as it was | 1,344.2 / 17,874.2 | 1,344.3 / 17,847.6 |
| the fields in `.bss` | 1,336.0 / 17,879.7 | 1,336.2 / 17,901.3 |
| and every matmul's job 80 deeper | 1,343.8 / 17,876.2 | 1,344.6 / 17,875.5 |
| and a small pass's matmuls only | 1,336.6 / 17,829.6 | 1,336.6 / 17,874.1 |

The second row gives 8 ms back and the third loses them again: it is the matmul's bytes on the calling core's stack and nothing else under the pass. The fourth keeps the 8 ms and has a reply where it was.

The 8 GB board, the same four builds with `RAM=8` from the card, restarted at the console between runs, no display, throttled word 0x0 at every reading, the eleven lines twice round (`tests/logs/2026-12-24-pi5-8gb-lfm3-mtp-vk149-h4a.log`, `-vk152-h5s.log` to `-vk155-h4a.log`, `-vk158-h5s.log` to `-vk160-h5k.log`, in a chain with the two builds of another change; the plain image `-lfm3-vk146-h1p.log`, 1.336 / 215.1), all 88 replies llama.cpp's. The five prompts' 145 tokens, s, and the eleven lines' 3,854 decoded tokens, s, by the bench's totals:

| | round 1 | round 2 |
|---|---|---|
| with the head, as it was | 1.347 / 158.2 | 1.347 / 158.1 |
| the fields in `.bss` | 1.338 / 158.2 | 1.338 / 158.2 |
| and every matmul's job 80 deeper | 1.347 / 158.1 | 1.347 / 158.2 |
| and a small pass's matmuls only | 1.338 / 158.0 | 1.338 / 158.2 |

The same on that board.

*The change* is the fourth: `forward_n`'s fields in `.bss` (`g_fr`) and its frame the plain image's 128 bytes, and `matmul` and `gu` (`engine/lfm3.s`) put the job 80 bytes deeper for a pass of `KEEP` rows or fewer. In `LFM3_MTP` alone; the plain image has not a byte of it. The image is 34,436 bytes from 34,388 (crc32 `5c27262e`, and `5354c95c` with `RAM=8`), and the bench's fourth build is its code byte for byte. A prompt on the 16 GB board at 108.48 tok/s, from 107.86, and on the 8 GB board at 108.34, from 107.66; a reply's figure on each board within the spread of the unchanged build's own two rounds.

*What remains* is 5 ms of the 13 on the 16 GB board, 0.4% (1.2, 0.6, 1.3, 1.6 and 0.3 ms by prompt: a row's still), and 2 ms on the 8 GB one. After the change the kernels, `.bss`, the arena and every core's stack are the plain image's. `engine/lfm3.s`'s own routines for a row, `each_range` and those beside it, stand 2,268 bytes further on than in the plain image, the head's code before them. Whether that is the rest is not known: a build with the head's routines after them is made and not timed.

*What holds it.* On the computer (`tests/logs/2026-12-24-host-lfm3-stack-fix.log`): `make MODEL=lfm3-mtp test`, `test-qemu`, `test-serial` and `test-a76`, 295, 20, 11 and 19 checks, none failed; the plain `MODEL=lfm3` `test` and `test-qemu`, 286 and 20; all 361 images of the list byte for byte main's at `5232a82`. The places read again under QEMU in the changed image: a batch's matmuls on the calling core at the plain image's addresses, a small pass's where they were.

*Not done.* The tree's own image on a board: the builds timed are the bench's, with a status line and the file's name on its stick.

**LFM3 with our head: version 2.2's own setting, a first guess sent at a share of 0.30 and no rule after a repeat (24 Dec 2026; D36; the plan's H4).** Tim Ellis, shown what follows and asked whether version 2.2's own setting should go into the tree: "yep".

*The two settings.* Which guesses a pass sends is the engine's, not the weights'. The image had version 2.1's: a first guess where its share is 0.35 or more, later ones at 0.10, and where the conversation's end repeats 8 tokens of before, the three tokens that followed them, without the head. Version 2.2's card has 0.30 for the first and no such rule, and says its own sets do not tell the two apart.

*On the boards*, the bench's builds of the tree's code before the entry above (`af58f6e`) with version 2.2's weights, one with each setting, a status line and the file's name on its stick; no display; throttled word 0x0 at every reading; every reply llama.cpp's. The eleven lines are the five prompts and the six conversations, 3,854 decoded tokens.

The 16 GB board from the stick through the loader, the second round (`tests/logs/2026-12-24-pi5-16gb-lfm3-mtp-yf236-h4a.log`, `-yf237-h4b.log` for the prompts, `-yf266-h4a.log`, `-yf267-h4b.log` for the conversations; the plain image `-lfm3-yf234-h1p.log`, `-yf265-h1p.log`): the eleven lines in 151,256.2 ms with version 2.1's setting and 150,977.2 with version 2.2's own, 25.48 and 25.53 tok/s; the plain image 208,394.9 ms, 18.49. The 8 GB board with `RAM=8` from the card (`tests/logs/2026-12-24-pi5-8gb-lfm3-mtp-vk147-h4a.log`, `-vk148-h4b.log`; the plain image `-lfm3-vk146-h1p.log`): 158.2 s with each, 24.37 and 24.35 tok/s by the bench's totals; the plain image 215.1 s, 17.92. Each line, tok/s:

| | 16 GB, 2.1's | 16 GB, 2.2's own | 8 GB, 2.1's | 8 GB, 2.2's own |
|---|---|---|---|---|
| phase1-cache-64 | 22.45 | 22.36 | 21.70 | 21.26 |
| en-concise-64 | 20.06 | 20.55 | 19.33 | 19.71 |
| ru-utf8-64 | 20.98 | 20.98 | 20.34 | 20.30 |
| logic-math-96 | 27.54 | 27.77 | 26.41 | 26.38 |
| think-mode-192 | 28.16 | 28.16 | 27.00 | 26.99 |
| edit | 26.37 | 25.79 | 24.85 | 24.27 |
| email | 24.93 | 24.94 | 23.71 | 23.52 |
| maths | 27.50 | 27.57 | 26.38 | 26.40 |
| maths-think | 25.30 | 25.35 | 24.27 | 24.29 |
| trip-full | 18.06 | 18.47 | 17.36 | 17.68 |
| hash-full | 24.54 | 24.56 | 23.15 | 23.31 |

*What decided it.* The totals are level on both boards. With version 2.2's own setting the slowest line, `trip-full`, is 2% faster on both; `edit` is 2% slower on both, which is what the rule after a repeat was for, a reply that copies a long stretch of the conversation; the image is 64 bytes smaller and has one rule less. It is cheap to put back.

*The change.* `SHARE_FIRST` is 30, and `TRUST` and its lines in `head_n` are gone (`engine/constants.inc`, `engine/lfm3.s`); `tests/lfm3_head.py` no longer models the rule. The image is 34,372 bytes from 34,436 (crc32 `33ef837c`, and `162cacbb` with `RAM=8`). On the computer, over the five parity prompts' 444 tokens, 464 guesses are sent and 245 are the token that came, so 199 passes; with the setting before, 451 and 243, 201.

*What holds it.* On the computer (`tests/logs/2026-12-24-host-lfm3-head-setting.log`): `make MODEL=lfm3-mtp test`, `test-qemu`, `test-serial` and `test-a76`, 295, 20, 11 and 19 checks, none failed: every token llama.cpp's, and what the engine sends at the head's 180 positions NumPy's, 467 of 489 guesses. The plain `MODEL=lfm3` `test` and `test-qemu`, 286 and 20. All 361 images of the list are byte for byte main's at `5232a82`.

*Not done.* The tree's own image with this setting and the change of the entry above on a board: the builds timed have neither together.

**LFM3's head: the plan's four scratch builds of version 1's image, timed on both boards (25 Dec 2026; D36; the plan's H1).** Nothing in the tree changes. The builds were for two prices that the replay behind version 2's settings assumed and no log could give: a guess that is made and not sent, and a row of the output layer that was not read a moment before.

*The builds.* Version 1's image at the tag `no-lfm3-head-v2` (`7759d60`) in the bench's form (a status line, the file's name on its medium), with the plain image and version 1's as they are beside them; each passed `make test-qemu` (20 checks) in its source. They are scratch builds and not in the tree.

| Build | Change |
|---|---|
| 1 | `LEAD_FIRST` 2000 in `engine/constants.inc`, which is 250 logits: a guess made at every token and none sent, so every pass is one row |
| 2 | Build 1 with `GUESS_ROWS` 4,096, and with 32,768 (build 1 has 16,384) |
| 3 | `GUESSES` 1: passes of one row and of two |
| 4 | Build 1 reading 64 listed rows a guess, another 64 at every guess: the list as 256 sets of every 256th entry (22 lines in `engine/lfm3.s`) |

The images are 35,048 bytes for the 16 GB board (build 4: 35,128) and 33,288 with `RAM=8` (33,368); crc32, the 16 GB board's then the 8 GB board's: version 1 `b84ef072`, `7995006f`; build 1 `ecde064e`, `babf7979`; build 2 `3f34ca9a`, `e19d55d2` and `0c4c59a9`, `175c2391`; build 3 `62f95f1e`, `ed1d4492`; build 4 `c62ae49d`, `d817321f`; the plain image `d88cee57`, `a6151b10`.

*On the boards.* No display; throttled word 0x0 at every reading; every reply llama.cpp's tokens. The 8 GB board with `RAM=8` from the card: the eleven lines (3,854 decoded tokens) twice round, the seven images one after another (`tests/logs/2026-12-24-pi5-8gb-lfm3-vk123-h1p.log`, `-lfm3-mtp-vk124-h1v.log`, `-vk125-h11.log`, `-vk126-h12a.log`, `-vk127-h12b.log`, `-vk128-h13.log`, `-vk129-h14.log`; the second round `-vk130-h1p.log` to `-vk136-h14.log`, whose figures these are; the first is within 0.1% of it). The 16 GB board from the stick through the loader: the five prompts (444 tokens) once (`tests/logs/2026-12-24-pi5-16gb-lfm3-yf114-h1p.log`, `-lfm3-mtp-yf115-h1v.log` to `-yf120-h14.log`), and the six conversations (3,410 tokens) once for the plain image, version 1 and builds 1 and 2 (`-lfm3-yf121-h1p.log`, `-lfm3-mtp-yf122-h1v.log`, `-yf176-h11.log`, `-yf177-h12a.log`, `-yf178-h12b.log`). Decode; the 8 GB board's seconds and tok/s are the bench's totals, which reckon a reply at the rate the image prints, its first token left out, and ms a token is on both boards a log's own times over its tokens, 0.6% less than those totals make it:

| | 8 GB, eleven lines: s | tok/s | ms a token | 16 GB, five prompts: ms | ms a token | 16 GB, conversations: ms | ms a token |
|---|---|---|---|---|---|---|---|
| Plain | 215.1 | 17.92 | 55.48 | 25,870.4 | 58.27 | 182,012.0 | 53.38 |
| Version 1 as it is | 225.3 | 17.10 | 58.11 | 23,554.2 | 53.05 | 190,967.6 | 56.00 |
| 1 | 278.4 | 13.84 | 71.79 | 31,464.8 | 70.87 | 246,314.1 | 72.23 |
| 2, 4,096 rows | 267.0 | 14.43 | 68.86 | 30,137.0 | 67.88 | 236,067.0 | 69.23 |
| 2, 32,768 rows | 291.7 | 13.21 | 75.24 | 33,029.4 | 74.39 | 258,330.1 | 75.76 |
| 3 | 227.8 | 16.92 | 58.75 | 24,253.9 | 54.63 | not run | |
| 4 | 263.0 | 14.65 | 67.83 | 29,652.9 | 66.79 | not run | |

*The four numbers.*

| | 8 GB, eleven lines | 16 GB, five prompts | 16 GB, conversations |
|---|---|---|---|
| A listed row, from build 2's two: microseconds | 0.222 | 0.227 | 0.228 |
| That line at no rows, ms a token | 67.95 | 66.95 | 68.30 |
| Build 1 above the line at its 16,384 rows, ms | 0.19 | 0.20 | 0.21 |
| Build 4 against the line at no rows, ms | -0.12 | -0.16 | not run |
| Build 1 over the plain image, ms a token | 16.31 | 12.60 | 18.86 |
| Build 3 over version 1 as it is, ms a token | 0.64 | 1.58 | not run |

A listed row costs the same on both boards. Build 4's 64 rows, never the ones read the guess before, cost nothing either board can see, so the microsecond a chosen row that the replay assumed is on the safe side. Build 1 over the plain image is not the price of a guess as it stands: the plain image's rule after a repeat sends guesses of its own (the five replies' 444 tokens take it 399 passes), and its passes have to be taken apart first. The head's session did that with its replay (`docs/PLAN.md`, "H1's builds against the replay"): scaled to the plain image, the replay has each of these builds on the 16 GB board's five prompts within 3%, and they put the head's weights at about 0.044 ms for a million weights a row, between the replay's two readings.

*The two boards side by side.* The five prompts are the same text on both; the 8 GB board's five, out of its eleven lines, are 59.54, 55.52, 70.79, 67.87, 74.20, 57.86 and 66.83 ms a token in the table's order. Against the 16 GB board's that is -0.1%, -0.0%, -0.3% and +0.1% for builds 1, 2 and 4, where every pass is one row; +2.2% for the plain image, +4.7% for version 1 and +5.9% for build 3, which send guesses. The six conversations: -0.4%, -0.3% and -0.5% for builds 1 and 2, +2.9% for the plain image, +4.4% for version 1. The boards are level where every pass is one row, the head's guess and its listed rows included: build 2's line at no rows is 66.96 ms a token over the 8 GB board's five prompts and 66.95 over the other's. They are apart where passes have several rows, and further the more of those there are: that points at those passes, not at the head or at a one-row pass, for what the 8 GB board loses with a head. The 16 GB board's five prompts are one round; a later chain has the plain image's at 26,036.1 ms (`-lfm3-yf234-h1p.log`), which makes its +2.2% here +1.5%.

*Not run, and not needed.* The plan asked for both boards. The 16 GB board had one round of the five prompts, and builds 3 and 4 did not run its conversations. Nothing waits for them: the builds were for the replay's prices and the replay has them from these; no constant of the tree is taken from them (H4's are timed themselves, on both boards); and the replay, with nothing fitted again, was then held to the boards with version 2. The 16 GB board's five prompts over the plain image: +42.1% in the replay for version 2.1 and +42.6% on the board, +45.5% and +45.7% for version 2.2; the 8 GB board's eleven lines with version 2.2: +37.4% and +36.0% (the branch `plan-lfm3-head-v2` at `7a9eea5`).

*Not done.* The replay's costs fitted to these logs a turn at a time: the head's session's.

**LFM3 with our head: the tree's code over the eleven lines, both boards, a line at a time against the plain image (25 Dec 2026; D36; the plan's H3).** Nothing in the tree changes. H3's accept asks for the eleven lines on both boards; the entries before this one timed the parts as they went in, and this is the whole: version 2.2's weights, a pass's frame in `.bss`, version 2.2's own setting.

*The builds.* The bench's form of the tree's code (a status line, the file's name on its medium), the image with the head and the plain image: 36,388 bytes for the 16 GB board (crc32 `42066e7f`; the plain image's `d88cee57`) and 34,564 with `RAM=8` (`1d3b8e67`; `a6151b10`). The tree's own image is 34,372.

*On the boards.* No display; throttled word 0x0 at every reading; every reply llama.cpp's tokens. The eleven lines are the five prompts and the six conversations, 586 prompt tokens and 3,854 decoded; each image in turn, twice round, and the figures are the second round's.

The 16 GB board from the stick through the loader (`tests/logs/2026-12-24-pi5-16gb-lfm3-yf323-h1p.log` and `-lfm3-mtp-yf325-h9b.log` for the prompts, `tests/logs/2026-12-25-pi5-16gb-lfm3-yf349-h1p.log` and `-lfm3-mtp-yf351-h9b.log` for the conversations; the first round `-yf320-h1p.log`, `-yf322-h9b.log`, `-yf346-h1p.log`, `-yf348-h9b.log`): decode 151,401.4 ms, 25.46 tok/s, where the plain image has 208,796.4 ms, 18.46; the prompts 5,652.4 ms and 5,639.3. The first round: 151,080.6 ms and 208,694.1. One run is not counted: `tests/logs/2026-12-24-pi5-16gb-lfm3-yf340-h1p.log`, the plain image's conversations, where the third line of the email conversation did not reach the image (the bench's, as `yf65` on 24 Dec); the chain was started again as `yf346`.

The 8 GB board with `RAM=8` from the card (`tests/logs/2026-12-25-pi5-8gb-lfm3-vk188-h1p.log`, `-lfm3-mtp-vk190-h9b.log`; the first round `tests/logs/2026-12-24-pi5-8gb-lfm3-vk185-h1p.log`, `tests/logs/2026-12-25-pi5-8gb-lfm3-mtp-vk187-h9b.log`), by the bench's totals: decode 158.1 s, 24.38 tok/s, where the plain image has 215.1 s, 17.92; the five prompts' 145 tokens in 1.338 s and 1.336. The first round is the same to 0.1 s.

Each line, decode tok/s. The 16 GB board's five prompts are the rate the image prints and its conversations their tokens over their turns' times; the 8 GB board's are the bench's.

| | 16 GB, plain | 16 GB, with the head | | 8 GB, plain | 8 GB, with the head | |
|---|---|---|---|---|---|---|
| phase1-cache-64 | 16.58 | 22.10 | +33.3% | 16.42 | 21.29 | +29.7% |
| en-concise-64 | 15.91 | 20.73 | +30.3% | 15.80 | 19.73 | +24.9% |
| ru-utf8-64 | 15.67 | 20.99 | +34.0% | 15.58 | 20.33 | +30.5% |
| logic-math-96 | 16.99 | 27.51 | +61.9% | 16.69 | 26.39 | +58.1% |
| think-mode-192 | 17.83 | 28.14 | +57.8% | 17.32 | 27.01 | +55.9% |
| edit | 20.17 | 25.97 | +28.8% | 19.20 | 24.30 | +26.6% |
| email | 19.35 | 24.75 | +27.9% | 18.76 | 23.54 | +25.5% |
| maths | 18.96 | 27.56 | +45.4% | 18.31 | 26.43 | +44.3% |
| maths-think | 18.61 | 25.22 | +35.5% | 18.12 | 24.31 | +34.2% |
| trip-full | 15.36 | 18.46 | +20.2% | 15.14 | 17.69 | +16.8% |
| hash-full | 16.33 | 24.56 | +50.4% | 16.07 | 23.41 | +45.7% |
| The eleven | 18.46 | 25.46 | +37.9% | 17.92 | 24.38 | +36.0% |

No line is slower than the plain image on either board. A prompt is 0.4% under the plain image's on the 16 GB board over the five prompts (145 tokens in 1,336.2 ms and 1,331.3) and 0.2% on the 8 GB one, as the frame's entry left it.

*Against version 1's image* (the entry before this one): its eleven lines were 17.10 tok/s on the 8 GB board, under the plain image, and on the 16 GB board its five prompts and six conversations took 214,521.8 ms, 17.97 tok/s, where the plain image beside it took 207,882.4.

*Against the replay.* The head's session's replay, fitted to the 8 GB board before any of version 2 ran, has +37.4% for these eleven lines there with version 2.1's setting, where the board had +36.0% (the branch `plan-lfm3-head-v2` at `7a9eea5`).

*Not done.* The tree's own image on a board: these are the bench's builds. The one read of the output layer for a pass's rows (the plan's H2) is not in this code.

**LFM3 with our head: one read of the output layer's coarse copy for a pass's rows, on three cores on both boards (25 Dec 2026; D36; the plan's H2).** A pick reads the output layer in two stages (D12): a first pass over the coarse copy of its 128,000 rows, 135 MB, then the few rows that pass lists. Each row of a pass had both when its pick was wanted, so a pass that gave three tokens read the coarse copy three times, and that read is held by memory. Now a pass's rows have the first stage together. On the 8 GB board it costs a prompt 2 ms in 1,338, which Tim Ellis accepted: below, "The 8 GB board".

*What changed.* A decoded token's pass with guesses, two to four rows, ends with the first stage for all its rows (`outs`, `engine/lfm3.s`): each row's final norm where it lies and its vector's digits (`head2_prep`), then `head2_range` once (`par_head2a`, `smp.s`). That routine takes each four of the coarse copy's rows, 4,224 bytes, from memory for the first vector and from the cache for each vector after it, and leaves each row's limits in a place of the row's own (`CTX_LOG0`, 0.5 MB a row). A row whose pick is wanted has the second stage left: the rows its first stage listed, by the kernel (`row_logits`, `par_head2b`). A row alone has both stages when its pick is wanted, as before, through the same two routines. The sums for a vector are the ones a pass for it alone has, in the same order, so every limit, every list and every logit is the float it was, and every token with them. A row whose guess was wrong has had the first stage for nothing, which a row's pick never cost before: on the computer, over the five parity prompts, 464 guesses are sent and 245 are the token that came.

*For this image only.* `OUTN` in the Makefile is set for `MODEL=lfm3-mtp` and assembles it in `engine/lfm3.s`, `engine/head2.s` and `smp.s`. The plain LFM3 image and Qwen3's, which share the last two files, are byte for byte main's. The image is 34,740 bytes from 34,372 (crc32 `1af2eb2b`, and `d5f2537d` with `RAM=8`): `engine/lfm3.s` 220 more, `engine/head2.s` 144, `smp.s` 12 less, and the rest is padding.

*On the boards.* The bench's builds (a status line, the file's name on its medium), no display, throttled word 0x0 at every reading, every reply llama.cpp's tokens; each image in turn, twice round, the second round's figures. The eleven lines are the five prompts and the six conversations, 586 prompt tokens and 3,854 decoded.

The 16 GB board from the stick through the loader, the tree's code and the same with the one read (36,756 bytes, crc32 `d27830a2`; `tests/logs/2026-12-25-pi5-16gb-lfm3-mtp-yf404-h6b.log` for the prompts and `-yf391-h6b.log` for the conversations, the first round `-yf400-h6b.log` and `-yf390-h6b.log`; the tree's are `yf325` and `yf351` of the entry of the eleven lines, before this one): decode 140,571.5 ms, 27.42 tok/s, from 151,401.4 ms, 25.46. The prompts' 586 tokens in 5,651.4 ms, from 5,652.4. The first round: 140,548.4 ms.

The 8 GB board with `RAM=8` from the card, three builds: the tree's code (34,564 bytes, `1d3b8e67`); the same with a small pass asking 3,072 ahead, which main has since its entry of 25 Dec (D24) and this branch has from it (`5c4944b4`); and that with the one read, its first pass on three cores (34,932 bytes, `fa9020bc`). `tests/logs/2026-12-25-pi5-8gb-lfm3-mtp-vk217-h9b.log`, `-vk218-h10a.log`, `-vk219-h10b.log`; the first round `-vk212-h9b.log`, `-vk213-h10a.log`, `-vk214-h10b.log`. By the bench's totals: decode 145.4 s, 26.51 tok/s, from 156.6 s, 24.61, with 3,072 alone, and 157.9 s, 24.41, as the tree was. The five prompts' 145 tokens in 1.340 s, from 1.338 with either of the other two. The first round: 145.5, 156.5 and 158.1 s; 1.340, 1.337 and 1.338.

Each line, decode tok/s; the 16 GB board's five prompts are the rate the image prints and its conversations their tokens over their turns' times, the 8 GB board's are the bench's. The last column is the one read against 3,072 alone.

| | 16 GB, the tree | 16 GB, one read | | 8 GB, the tree | 8 GB, 3,072 | 8 GB, one read | |
|---|---|---|---|---|---|---|---|
| phase1-cache-64 | 22.10 | 23.05 | +4.3% | 21.36 | 21.46 | 22.45 | +4.6% |
| en-concise-64 | 20.73 | 20.83 | +0.5% | 19.93 | 19.92 | 20.35 | +2.2% |
| ru-utf8-64 | 20.99 | 21.90 | +4.3% | 20.54 | 20.45 | 21.46 | +4.9% |
| logic-math-96 | 27.51 | 30.08 | +9.3% | 26.41 | 26.67 | 29.14 | +9.3% |
| think-mode-192 | 28.14 | 31.10 | +10.5% | 27.07 | 27.28 | 30.15 | +10.5% |
| edit | 25.97 | 27.75 | +6.9% | 24.35 | 24.53 | 26.79 | +9.2% |
| email | 24.75 | 26.51 | +7.1% | 23.65 | 23.75 | 25.50 | +7.4% |
| maths | 27.56 | 30.29 | +9.9% | 26.46 | 26.68 | 29.32 | +9.9% |
| maths-think | 25.22 | 27.17 | +7.7% | 24.31 | 24.55 | 26.34 | +7.3% |
| trip-full | 18.46 | 18.89 | +2.3% | 17.70 | 17.95 | 18.28 | +1.8% |
| hash-full | 24.56 | 25.91 | +5.5% | 23.33 | 23.55 | 24.94 | +5.9% |
| The eleven | 25.46 | 27.42 | +7.7% | 24.41 | 24.61 | 26.51 | +7.7% |

No line is lower on either board. Against the plain image's eleven lines (18.46 on the 16 GB board in the entry of the eleven lines; 18.00 on the 8 GB one with 3,072, main's entry) a reply is 48.5% and 47.3% faster.

*The 8 GB board: three cores for the first pass, and a prompt's 2 ms.* The `RAM=8` build had the output layer's first pass on two cores (`ONE4`, `board.inc`), timed on 17 and 18 Dec for one vector: 16.09 tok/s with two, 16.07 with three. The one read sums two to four vectors where that pass summed one. As first built, on two cores there, it did not pay: with version 2.2's weights and the setting before, the eleven lines read 24.24 and 24.31 tok/s, from 24.36 and 24.37 (`tests/logs/2026-12-24-pi5-8gb-lfm3-mtp-vk150-h5a.log`, `-vk156-h5a.log`, each after `vk149` and `vk155` of the entry of the prompt's 1%), where the 16 GB board had gained 7%. The five prompts twice round with it on two cores and on three (`tests/logs/2026-12-24-pi5-8gb-lfm3-mtp-vk165-h4a.log`, `-vk170-h5a.log`, `-vk171-h8e.log`, `-vk172-h4a.log`, `-vk177-h5a.log`, `-vk178-h8e.log`): 23.62 and 23.62 tok/s without it, 23.76 and 23.46 on two cores, 25.25 and 25.25 on three. So this image has three there, as the 16 GB board's has (`ONE4` under `OUTN`); the plain image keeps two.

With three cores a prompt reads 2 ms longer on that board: 1.340 s for the five prompts' 145 tokens against 1.338 in both rounds of the eleven lines above, 1.340 and 1.339 against 1.338 and 1.338 in the runs below, 0.15%. One form was built to have it back, a first pass for one vector on two cores over the copy laid for three (192 bytes more in the image); five prompts twice round, 3,072 alone, the one read on three cores, and that form (`tests/logs/2026-12-25-pi5-8gb-lfm3-mtp-vk265-h10a.log` to `-vk270-h10c.log`): prompt 1.338 s and decode 23.86 tok/s in both rounds; 1.340 and 25.55, 1.339 and 25.87; 1.345 and 24.50, 1.345 and 24.48. It is worse on both counts and is not in the tree. Nothing may lower a prompt's figure or a reply's, so the 2 ms were put to Tim Ellis with these figures, the other course being the one read in the 16 GB board's build alone: "Do you accept H2 on the 8 GB build with the prompt 2 ms (0.15%) lower there?" His answer, 25 Dec 2026: "ok", and of the same: "h2 2ms ok". It is recorded under D36 as an exception to that rule, his to give. Where the 2 ms come from is not known.

*Asking ahead adds nothing.* A second form, in which a vector after the first asks for the next four's bytes a four ahead (5 instructions in `head2_range`), beside the first, with version 2.2's weights and the setting before. The 16 GB board (`tests/logs/2026-12-24-pi5-16gb-lfm3-mtp-yf241-h5a.log`, `-yf242-h5b.log`, `-yf247-h5a.log`, `-yf248-h5b.log` for the prompts; `-yf263-h5a.log`, `-yf264-h5b.log`, `-yf268-h5a.log`, `-yf269-h5b.log` for the conversations): the eleven lines' second round in 140,679.2 ms without it and 140,604.6 with it, from 151,256.2 before the one read (the setting's entry), the five prompts 0.2% slower and the conversations 0.1% faster. The 8 GB board, on two cores (`tests/logs/2026-12-24-pi5-8gb-lfm3-mtp-vk151-h5b.log`, `-vk157-h5b.log`): 24.21 and 24.29 tok/s where the first form had 24.24 and 24.31. It is not in the tree. The first runs of the one read on a board were with version 2.1's weights on the 16 GB board (`tests/logs/2026-12-24-pi5-16gb-lfm3-mtp-yf220-h3t.log` to `-yf224-h2.log`): the five prompts' replies in 17,225.8 and 17,254.1 ms, from 18,158.5 and 18,247.2, and 17,219.4 with the asking ahead.

*The plain image does not take it.* Built with the one read for the plain image's rule, outside the tree, and with the asking ahead, on the 8 GB board (`tests/logs/2026-12-24-pi5-8gb-lfm3-vk137-h1p.log`, `-vk138-h2p.log`, `-vk139-h2pa.log`, `-vk140-h1p.log`): the eleven lines in 215.9 and 216.1 s by the bench's totals, where the plain image has 215.1 before and after. Its passes are mostly one row. It keeps a read a token and its bytes.

*A small pass's 3,072 in this image* is main's constant (its entry of 25 Dec 2026, D24), here since main was merged in: what that entry has as to come. In the head's image on the 8 GB board, five prompts twice round before the one read (`tests/logs/2026-12-24-pi5-8gb-lfm3-mtp-vk166-h8a.log` to `-vk169-h8d.log`, `-vk173-h8a.log` to `-vk176-h8d.log`): 23.62 and 23.62 tok/s with 4,096; 3,072: 23.83 and 23.84; 2,048: 23.72 and 23.64; 6,144: 23.03 and 23.03; and such a pass on two cores, not three: 22.94 and 22.94. Above the tree's code (`tests/logs/2026-12-25-pi5-8gb-lfm3-mtp-vk197-h9b.log`, `-vk198-h10a.log`, `-vk199-h10b.log`, `-vk202-h9b.log`, `-vk203-h10a.log`, `-vk204-h10b.log`): 23.64 and 23.65; with 3,072, 23.86 and 23.97; with the one read as well, 25.54 and 25.49.

*H4's other two constants: nothing changes.* Five prompts twice round above the one read, each beside the tree's value. How many of the listed tokens have the model's own row read, 64 in the tree (`HEAD_KEPT`). The 16 GB board, decode ms for 444 tokens (`tests/logs/2026-12-25-pi5-16gb-lfm3-mtp-yf400-h6b.log` to `-yf407-h13c.log`): 64: 16,741.3 and 16,736.4; 32: 16,998.9 and 16,994.8; 48: 16,788.3 and 16,739.7; 96: 16,678.5 and 16,709.3. The 8 GB board, tok/s (`tests/logs/2026-12-25-pi5-8gb-lfm3-mtp-vk225-h10b.log` to `-vk232-h13c.log`): 64: 25.53 and 25.56; 32: 25.45 and 25.15; 48: 25.46 and 25.42; 96: 25.57 and 25.58. With 96 the total is up to 0.4% ahead and one line, `en-concise-64`, is 2.9% slower on both boards (20.25 and 20.23 tok/s against 20.83 and 20.83; 19.77 and 19.76 against 20.39 and 20.34): 64 stays. How many of the listed tokens the narrow table scores, 32,768 in the tree, all the file lists (`HEAD_ROWS`). The 16 GB board (`tests/logs/2026-12-25-pi5-16gb-lfm3-mtp-yf410-h6b.log` to `-yf415-h13e.log`): 32,768: 16,739.0 and 16,736.6 ms; 16,384: 17,013.3 and 17,015.7; 24,576: 16,909.1 and 16,936.1. The 8 GB board (`tests/logs/2026-12-25-pi5-8gb-lfm3-mtp-vk255-h10b.log` to `-vk260-h13e.log`): 25.51 and 25.52 tok/s; 25.05 and 25.41; 25.20 and 25.19. 32,768 stays. With either constant changed the head's guesses are other guesses and every token is still llama.cpp's.

*Where the copies lie on the 8 GB board.* Three cores read the file and two copies of it, each copy 1.5625 GiB after the one before (`COPY_GAP`). The gaps at which all three lie whole in the board's ranges of RAM are 1.5 to 1.78 GiB. Five prompts twice round with the one read (`tests/logs/2026-12-25-pi5-8gb-lfm3-mtp-vk240-h10b.log` to `-vk249-h14d.log`), decode tok/s and the 145 prompt tokens' s, the second round: 1.5625, the tree's: 25.53 and 1.340; 1.5: 25.35 and 1.340; 1.625: 25.40 and 1.331; 1.6875: 25.26 and 1.364; 1.75: 25.13 and 1.364. The first round is the same to 0.02 tok/s. At 1.625 a prompt is 9 ms sooner and a reply 0.5% slower: the tree's stays. And the 8 GB build's places for the file and its copies were run on the 16 GB board, which has room for either (Tim Ellis, of that image: "yes send it"), five prompts twice round (`tests/logs/2026-12-25-pi5-16gb-lfm3-mtp-yf371-h12l.log`, `-yf375-h6b.log`, `-yf376-h12m.log`, `-yf378-h12l.log`, `-yf382-h6b.log`, `-yf383-h12m.log`; the tree's code in its own places is `yf370` and `yf377` of main's entry, 1,334.7 and 17,796.9 ms, 1,335.7 and 17,821.1): the tree's code there 1,369.3 and 19,828.1 ms, 1,369.0 and 19,796.0; with the one read 1,368.8 and 17,401.1, 1,368.6 and 17,400.6, where that board's own places have 1,335.5 and 16,744.2, 1,335.8 and 16,741.2. The places are worth 2.5% of a prompt and 4 to 11% of a reply's time on that board. The other board's places on the 8 GB board, if its RAM holds them, were not tried.

*The prompt's remainder, open.* On the 16 GB board the five prompts' 145 tokens take 1,336.0 ms in this image and 1,331.3 in the plain one, 0.4%; on the 8 GB board 1.340 s and 1.336, of which 2 ms are this entry's. Ruled out so far: the streams' copies (the entry of 24 Dec); the frame's size and what lies under it on the calling core's stack, of which 8 ms came back (the entry of the prompt's 1%); and the code's place, twice: the head's code where version 1's was (that entry's first controls), and the head's routines after a row's own, so that those stand where the plain image has them (`tests/logs/2026-12-24-pi5-16gb-lfm3-mtp-yf284-h6c.log`, `-yf289-h6c.log`, in a chain with the plain image `-lfm3-yf280-h1p.log`, `-yf285-h1p.log`, and `-lfm3-mtp-yf281-h5a.log` to `-yf283-h6b.log`, `-yf286-h5a.log` to `-yf288-h6b.log`): 1,335.7 and 1,336.0 ms with them moved, 1,335.7 and 1,336.0 without. No more builds are planned for it.

*What holds it.* On the computer (`tests/logs/2026-12-25-host-lfm3-out-rows.log`), with main merged in first: `make MODEL=lfm3-mtp test`, `test-qemu`, `test-serial` and `test-a76`, 295, 20, 11 and 19 checks, none failed, every token llama.cpp's and every one of the prompts' logits; the plain `MODEL=lfm3` `test` and `test-qemu`, 286 and 20. `tests/lfm3_kernel.py --rows 4` (in `make test`) has the two stages with the vector as each row of a pass of one to four rows, the other rows its negative: 65 cases, the largest where NumPy has it and the same float, natively and under an emulated Cortex-A76. The forms that were timed and are not in the tree each passed `test-qemu` in the source they were built from, and the changed constants the head's own test against NumPy. All 361 images of the list are byte for byte main's at `da98c93`.

*The README's two rows for this image.* The tree's own image with the file's name on its medium in place of its own and nothing else changed: for the 16 GB board the stick's build (36,564 bytes, crc32 `4abd7434`), from the stick through the loader; for the 8 GB board the `RAM=8` image (34,740 bytes, `0dc6a34b`), from the card through the loader, restarted at the console between runs. No display. This form has no status line, so the throttled word was not read in these runs. The five prompts three times on each, every reply llama.cpp's tokens; the first prompt is the README's and the row takes the third run. The 16 GB board (`tests/logs/2026-12-25-pi5-16gb-lfm3-mtp-yf416-t11.log`, `-yf417-t11.log`, `-yf418-t11.log`): prompt 111.57, 111.58 and 111.65 tok/s, decode 23.13, 23.11 and 23.13; the row: prompt 111.65 tok/s, decode 23.13, where the plain image's row has 111.98 and 16.58. The 8 GB board (`tests/logs/2026-12-25-pi5-8gb-lfm3-mtp-vk275-t11.log`, `-vk276-t11.log`, `-vk277-t11.log`): prompt 111.47, 111.38 and 111.37 tok/s, decode 22.46, 22.47 and 22.48; the row: prompt 111.37 tok/s, decode 22.48, where the plain image's row has 111.70 and 16.44. The image's size in both rows is the card's, 34,740 bytes.

*Not done.* The tree's own image over the eleven lines: those figures are the bench's builds'. A start from a card without the loader, and a display.

**Started from the card on the 8 GB board: LFM3 with our head, and Qwen3.5-0.8B (25 Dec 2026).** Two images the README had as run through the development loader only. Tim Ellis put the card in the computer for it: "so you can test something that has not been booted from the card from the list".

*How.* The tree's `RAM=8` card image as `kernel_2712.img` and its model's file as `model.asmbin` on the bench's card, copied by hand, the card's `config.txt` and `cmdline.txt` (`threads=4`) as the tree ships them; the files that were there kept under other names. The boot loader started the image; no development loader, no display. At the console: `/bench`, `/clear`, the README's first prompt, `/clear`, `/bench`. No tokens are printed in this form, so a reply is held to the text the same image wrote through the loader.

*LFM3 with our head* (`MODEL=lfm3-mtp`, 34,740 bytes, crc32 `d5f2537d`, the model's file with version 2.2 of the head; `tests/logs/2026-12-25-pi5-8gb-lfm3-mtp-c1-card.log`). The banner: 4 cores, 2900 MHz, arena 1119 MiB, model 1116 MiB. The first prompt: 33 tokens in 296.21 ms, 111.41 tok/s, where the loader's run of that morning has 111.37; its reply's first 222 characters are that run's whole reply of 64 tokens, and it runs on to 128 tokens at 23.30 tok/s. `/bench` twice, the same reply both times: 23 tokens at 105.47 and 105.51 tok/s, 101 tokens at 20.30 and 20.35.

*Qwen3.5-0.8B* (`MODEL=q35-0.8b`, 36,264 bytes, crc32 `d91f078a`; `tests/logs/2026-12-25-pi5-8gb-q35-0.8b-c2-card.log`). The banner: 4 cores, 2900 MHz, arena 3201 MiB, model 510 MiB. The first prompt: 34 tokens in 187.72 ms, 181.12 tok/s, where the README's row has 181.28; its reply's first 240 characters are the whole 64-token reply of a loader's run (`tests/logs/2026-12-22-pi5-8gb-q35-0.8b-ws1-s808.log`), and it runs on to 128 tokens at 20.97 tok/s. `/bench` twice, the same reply both times: 25 tokens at 166.06 and 165.52 tok/s, 82 tokens at 19.86 and 19.86.

*The stick's `model.asmbin`* on the 16 GB board was MiniCPM5-1B's file of version 8 and is now main's, version 13 (the old one kept as `cpm1v8.asmbin`). Main's `DISK=usb` image of that model (31,548 bytes, crc32 `970d0917`) through the loader, the five prompts, every token llama.cpp's (`tests/logs/2026-12-25-pi5-16gb-cpm5-1b-yf419-main.log`): the first prompt 197.68 and 28.94 tok/s, where the README's row has 197.85 and 28.95.

*With it.* The README's "Before you rely on it": the two images start from a card on the 8 GB board.

*Not done.* The throttled word was not read: this form has no status line. The same two on the 16 GB board from a card; Qwen3.5-2B and -4B, the images with Qwen3.5's head and the 8-bit ones from a card on either board; a display.

**LFM3's head: version 2.3 in version 2.2's place, timed beside it on both boards (25 Dec 2026; D36).** Tim Ellis, 25 Dec 2026: "2.3 of the MTP head is on the hub in a branch. test it out in our own branch for the promised gains." The branch is `lfm3-head-v2.3`, off main. Over the eleven lines a reply is 28.28 tok/s on the 16 GB board, from 27.47, and 27.43 on the 8 GB one, from 26.52; three lines are slower than with version 2.2 on both boards, which he accepted: below, "Three lines".

*What version 2.3 is.* The head trained again from the start on 73,148,632 positions, twice version 2.2's, in 71,434 steps (its release's notice). The same 36 tensors in the same layout, `tokens.txt` version 2.2's byte for byte, and the release keeps version 2.2's bounds, 0.30 and 0.10 with no rule after a repeat, which are the tree's. On the Hub it is the tag `v2.3` of `FyrbyAdditive/LFM3-1.7B-MTP-head`, commit `a46947531a8882152ca0398a3cbb75d7b29bb54a`, its files at the revision's root.

*What was promised* is the head's session's estimate (`docs/PLAN.md` on the branch `plan-lfm3-head-v2` at `2e48972`): by costs fitted to main's logs on the 8 GB board the eleven lines come to +52.0% over the plain image, where the same costs give version 2.2 +47.5%; two lines estimated lower than version 2.2's, the concise answer and the Russian one. The 8 GB board has +52.5%, from +47.4% in the same sitting, and those two lines lower, and a third, the trip plan.

*The change.* In the Makefile the release's address (`HEAD_URL`, with no folder after the commit), its folder under `models/` and the sums of `head.safetensors` and `vectors/MANIFEST.json`; the other four files' sums are version 2.2's, the same bytes. Each of the six was fetched and matches the release's own `SHA256SUMS`. The model file is `models/lfm3-1.7b-mtp-v2.3-q4_0.asmbin`, packed by `tools/lfm3_export.py` as it packed version 2.2's: 1,171,203,584 bytes, sha256 `4b0df0e7ae4f83fe0c1ea55efeb3f28e8a6f22fb355936cb7cc53d1268478fce`. Its header is version 2.2's file's, every byte: `.asmbin` 15 still, since the layout did not change, as when 2.2 took 2.1's place. Its first byte that differs from version 2.2's file is at 1,126,253,952: the head's weights and nothing before them. `NOTICE`, `docs/DESIGN.md` and the comments name version 2.3 where they speak of the files fetched. No line of the engine changed but comments.

*The image is the bytes it was.* `MODEL=lfm3-mtp`: 34,740 bytes, crc32 `1af2eb2b`, and `d5f2537d` with `RAM=8`. The plain LFM3 image's source has three changed comments and its images are the bytes they were too (32,104 bytes, `92f4a35f`, and `08e46c3e` with `RAM=8`), so its suites were not run again.

*On the computer* (`tests/logs/2026-12-25-host-lfm3-head-v2.3.log`): `make MODEL=lfm3-mtp test`, `test-qemu`, `test-serial` and `test-a76`, 295, 20, 11 and 19 checks, none failed, every token llama.cpp's. The head on its release's 180 positions: the guesses, the vector for the output layer, the tokens kept and their logits every bit NumPy's on the file's rows; every guess of the reference's 501 reads the engine's and every read's tokens kept the release's; 457 guesses sent of 472, the engine's NumPy's. Over the five parity prompts' 444 tokens 450 guesses are sent and 248 are the token that came, so 196 passes; with version 2.2's weights 464, 245 and 199. All 361 images of the list are byte for byte what they were.

*On the boards*, one sitting: the plain image, the image with version 2.2's file and the same image with version 2.3's, in turn, the eleven lines (the five prompts and the six conversations, 586 prompt tokens and 3,854 decoded), twice round. The bench's builds (a status line, the restart frame on the 8 GB board, the file's name on its medium): on each board the two images with the head differ in one byte, a letter of the file's name, 36,756 bytes for the 16 GB board (crc32 `d27830a2` for version 2.2's file and `63236e0d` for 2.3's) and 34,932 with `RAM=8` (`fa9020bc` and `c4024ccd`); version 2.2's two are byte for byte the builds the entry of the one read timed. No display; throttled word 0x0 at every reading; every reply llama.cpp's tokens. The figures are the second round's.

The 16 GB board from the stick through the loader (the prompts `tests/logs/2026-12-25-pi5-16gb-lfm3-yf426-h1p.log`, `-lfm3-mtp-yf427-h15m.log`, `-yf428-h15a.log`, the conversations `-lfm3-yf429-h1p.log`, `-lfm3-mtp-yf433-h15m.log`, `-yf434-h15a.log`; the first round `-lfm3-yf420-h1p.log`, `-lfm3-mtp-yf421-h15m.log`, `-yf422-h15a.log` and `-lfm3-yf423-h1p.log`, `-lfm3-mtp-yf424-h15m.log`, `-yf425-h15a.log`): decode 136,300.9 ms, 28.28 tok/s, from 140,292.9 ms, 27.47, with version 2.2, where the plain image has 208,018.3 ms, 18.53. The prompts' 586 tokens in 5,650.7 ms, 5,644.8 with version 2.2 and 5,636.6 in the plain image. The first round: decode 136,296.2, 140,487.1 and 208,001.4 ms, 28.28, 27.43 and 18.53 tok/s; the prompts 5,650.9, 5,651.2 and 5,636.7 ms.

The 8 GB board with `RAM=8` from the card (`tests/logs/2026-12-25-pi5-8gb-lfm3-vk281-h10p.log`, `-lfm3-mtp-vk282-h15m.log`, `-vk283-h15a.log`; the first round `-lfm3-vk278-h10p.log`, `-lfm3-mtp-vk279-h15m.log`, `-vk280-h15a.log`), by the bench's totals: decode 140.5 s, 27.43 tok/s, from 145.3 s, 26.52, with version 2.2, where the plain image has 214.2 s, 17.99. The five prompts' 145 tokens in 1.339 s, 1.340 with version 2.2 and 1.337 in the plain image. The first round: decode 27.40, 26.63 and 18.00 tok/s; the prompts 1.340, 1.339 and 1.336 s.

Each line, decode tok/s, the second round; the 16 GB board's five prompts are the rate the image prints and its conversations their tokens over their turns' times, the 8 GB board's are the bench's. The percentages are version 2.3 against 2.2.

| | 16 GB, plain | 16 GB, 2.2 | 16 GB, 2.3 | | 8 GB, plain | 8 GB, 2.2 | 8 GB, 2.3 | |
|---|---|---|---|---|---|---|---|---|
| phase1-cache-64 | 16.55 | 23.05 | 23.98 | +4.0% | 16.43 | 22.46 | 23.40 | +4.2% |
| en-concise-64 | 15.91 | 20.83 | 20.67 | -0.8% | 15.81 | 20.34 | 20.12 | -1.1% |
| ru-utf8-64 | 15.68 | 21.90 | 20.70 | -5.5% | 15.59 | 21.47 | 20.29 | -5.5% |
| logic-math-96 | 17.00 | 30.07 | 33.19 | +10.4% | 16.74 | 29.10 | 32.48 | +11.6% |
| think-mode-192 | 17.71 | 31.12 | 32.11 | +3.2% | 17.37 | 30.17 | 31.18 | +3.3% |
| edit | 20.16 | 28.07 | 28.86 | +2.8% | 19.29 | 26.80 | 27.51 | +2.6% |
| email | 19.35 | 26.60 | 27.72 | +4.2% | 18.82 | 25.51 | 26.65 | +4.5% |
| maths | 18.96 | 30.45 | 30.82 | +1.2% | 18.40 | 29.32 | 30.27 | +3.2% |
| maths-think | 18.80 | 27.16 | 28.42 | +4.6% | 18.22 | 26.35 | 27.55 | +4.6% |
| trip-full | 15.37 | 18.90 | 18.61 | -1.5% | 15.15 | 18.28 | 18.03 | -1.4% |
| hash-full | 16.35 | 25.92 | 26.24 | +1.2% | 16.07 | 24.98 | 25.36 | +1.5% |
| The eleven | 18.53 | 27.47 | 28.28 | +2.9% | 17.99 | 26.52 | 27.43 | +3.4% |

Against the plain image a reply is 52.6% faster on the 16 GB board and 52.5% on the 8 GB one, where version 2.2 has 48.2% and 47.4% in this sitting; no line is slower than the plain image's on either board, the least the trip plan at 21% and 19%.

*Three lines are slower than with version 2.2*, on both boards in both rounds: `ru-utf8-64` (the 16 GB board 20.72 and 20.70 tok/s from 22.08 and 21.90; the 8 GB board 20.22 and 20.29 from 21.51 and 21.47), `en-concise-64` (20.66 and 20.67 from 20.81 and 20.83; 20.12 and 20.12 from 20.29 and 20.34) and `trip-full` (18.62 and 18.61 from 18.89 and 18.90; 18.00 and 18.03 from 18.30 and 18.28). A fourth is lower in one round on one board: `hash-full` on the 8 GB board, 25.29 from 25.33 in the first round and 25.36 from 24.98 in the second. Nothing may lower a reply's figure, so the three were put to Tim Ellis: "Do you accept the three slower lines, so that 2.3 replaces 2.2 on the branch for a merge?" His answer, 25 Dec 2026: "we accept 2.3 for a merge". It is recorded under D36 as an exception to that rule, his to give. And of the Hub: "hub will promote 2.3 to current also"; `HEAD_URL` stays at the tag's commit.

*A prompt* is level with version 2.2's: the same image but for a letter, and the head does not run in a prompt. On the 16 GB board the second round reads 5,650.7 ms against 5,644.8, 0.1%, and the first 5,650.9 against 5,651.2; that second round's conversations with the head are from after two power cycles (below), the plain image's from before. On the 8 GB board 1.339 s against 1.340, and 1.340 against 1.339.

*Runs not counted.* `tests/logs/2026-12-25-pi5-16gb-lfm3-mtp-yf430-h15m.log`: the image with version 2.2's file, the second round's conversations, stopped the 16 GB board: after the edit conversation's first `PROMPT_TOKENS` line nothing more came. The same image had passed that conversation 16 minutes before (`yf424`) and passed it again after a power cycle (`yf433`). The cause was not found. The run after it was cut short when the board was turned off by accident, and its partial log is not kept. So that board's second round of conversations with the head, both versions, is from after two power cycles.

*The README's two rows for this image.* The tree's own image with the file's name on its medium in place of its own and nothing else changed: for the 16 GB board the stick's build (36,564 bytes, crc32 `fbe62a9b`), from the stick through the loader; for the 8 GB board the `RAM=8` image (34,740 bytes, `3354cf3a`), from the card through the loader, restarted at the console between runs. No display. This form has no status line, so the throttled word was not read in these runs. The five prompts three times on each, each reply the text it has in the sitting's runs; the first prompt is the README's and the row takes the third run. The 16 GB board (`tests/logs/2026-12-25-pi5-16gb-lfm3-mtp-yf435-t12.log`, `-yf436-t12.log`, `-yf437-t12.log`): prompt 111.56, 111.62 and 111.60 tok/s, decode 24.05, 24.04 and 24.03; the row: prompt 111.60 tok/s, from 111.65; decode 24.03, from 23.13. The 8 GB board (`tests/logs/2026-12-25-pi5-8gb-lfm3-mtp-vk284-t12.log`, `-vk285-t12.log`, `-vk286-t12.log`): prompt 111.37, 111.48 and 111.37 tok/s, decode 23.33, 23.34 and 23.33; the row: prompt 111.37 tok/s, from 111.37; decode 23.33, from 22.48.

*Not done.* A start from a card with version 2.3's file: the 8 GB board's start from a card (the entry before this one) was with version 2.2's, the same image. The 16 GB board from a card, and a display.

**Started by the boot loader: Qwen3-4B from the card on the 8 GB board, MiniCPM5-1B from the stick on the 16 GB board (25 Dec 2026).** Two more from the README's list, as the entry before: Tim Ellis, "more testing from the \"before you rely on it\" list, lets not do SSD stuff now". The tree's image as `kernel_2712.img` and the model's file as `model.asmbin`, copied by hand, the files that were there kept under other names; no development loader, no display; `/bench`, `/clear`, the README's first prompt, `/clear`, `/bench` at the console.

*Qwen3-4B on the 8 GB board, from the card* (`MODEL=4b RAM=8`, 29,244 bytes, crc32 `39c3be10`; the card's settings as the tree ships them; `tests/logs/2026-12-25-pi5-8gb-4b-c3-card.log`). The banner: 4 cores, 2900 MHz, arena 1706 MiB, model 2389 MiB, 36 layers. The first prompt: 34 tokens in 894.91 ms, 37.99 tok/s, where the README's row has 38.02; its reply's first 270 characters are the whole 64-token reply of a loader's run (`tests/logs/2026-12-23-pi5-8gb-4b-vg10-q48t.log`), and it runs on to 128 tokens at 5.84 tok/s. `/bench` twice, the same reply: 25 tokens at 37.49 and 37.34 tok/s, 78 tokens at 5.69 and 5.68. No tokens are printed in this form.

*MiniCPM5-1B on the 16 GB board, from the stick* (`MODEL=cpm5-1b DISK=usb`, 31,548 bytes, crc32 `970d0917`; the stick in a blue socket, the board's card left in; `tests/logs/2026-12-25-pi5-16gb-cpm5-1b-u1-stick.log`). The stick's `config.txt` is the tree's with `set_reboot_order=0xf64` added, and its `cmdline.txt` is the bench's, `threads=4 max_tokens=300 print_tokens=1`, so tokens are printed here. The banner: 4 cores, 2900 MHz, arena 5990 MiB, model 665 MiB, 24 layers. The first prompt: 34 tokens in 171.18 ms, 198.62 tok/s, where the README's row has 197.85; 300 tokens at 28.64 tok/s, the first 64 of them the tokens of a loader's run of the same prompt (`tests/logs/2026-12-21-pi5-16gb-cpm5-1b-a3-first.log`). `/bench` twice: 25 tokens at 191.79 and 190.93 tok/s, 83 tokens at 27.83 and 27.57.

*With it.* The README's "Before you rely on it" and `docs/CARD.md`, "Other ways", say so for the two.

*Not done.* The throttled word was not read in either. MiniCPM5-1B from a card on the 16 GB board, MiniCPM5-2B there by the boot loader at all, Qwen3-4B on the 16 GB board by the boot loader; a display.

**Started by the boot loader: Qwen3.5-4B from the card on the 8 GB board, LFM3 with our head from the stick on the 16 GB board (25 Dec 2026).** The third pair from the README's list, as the two entries before: the tree's image as `kernel_2712.img`, the model's file as `model.asmbin`, no development loader, no display.

*What the logs are.* The watchers at the consoles had given up before the boards were powered, so the first start is in no log. Each board was then found at its prompt and given `/bench`, `/clear`, the README's first prompt, `/clear`, `/bench` (the logs `c5` and `u3`: no banner in them). Then `/reboot` was typed at each console and the same lines sent again: these logs (`c6`, `u4`) have the firmware's lines, the image's banner and the prompt it comes to, and the first `/bench` was typed while the board restarted and is not in them.

*Qwen3.5-4B on the 8 GB board, from the card* (`MODEL=q35-4b RAM=8`, 36,248 bytes, crc32 `e3534f61`; the card's settings as the tree ships them; `tests/logs/2026-12-25-pi5-8gb-q35-4b-c5-card.log`, `-c6-card.log`). The banner: 4 cores, 2900 MHz, arena 1479 MiB, model 2616 MiB, 32 layers. The first prompt: 34 tokens at 34.80 and 34.76 tok/s, where the README's row has 34.86; its reply's first 290 characters are the whole 64-token reply of a loader's run (`tests/logs/2026-12-22-pi5-8gb-q35-4b-ws10-f1-4b.log`), and it runs on to 128 tokens at 4.57 tok/s both times. `/bench`: 25 tokens at 32.96, 32.83 and 32.83 tok/s, 88 tokens at 4.33, 4.29 and 4.29. No tokens are printed in this form.

*LFM3 with our head on the 16 GB board, from the stick* (`MODEL=lfm3-mtp DISK=usb`, 36,564 bytes, crc32 `0fb3cbff`, the model's file with version 2.3 of the head; the stick in a blue socket, the board's card left in; `tests/logs/2026-12-25-pi5-16gb-lfm3-mtp-u3-stick.log`, `-u4-stick.log`). The stick's settings are the bench's (`threads=4 max_tokens=300 print_tokens=1`), so tokens are printed. The banner: 4 cores, 2900 MHz, arena 5791 MiB, model 1116 MiB, 24 layers. The first prompt: 33 tokens at 112.03 and 112.08 tok/s, where the README's row has 111.60; 300 tokens at 20.93 and 21.06 tok/s, the first 64 of them the tokens of the loader's run of that prompt (`tests/logs/2026-12-25-pi5-16gb-lfm3-mtp-yf437-t12.log`). `/bench`: 23 tokens at 106.46, 106.00 and 106.00 tok/s, 101 tokens at 20.56, 20.32 and 20.49.

*With it.* The README's "Before you rely on it" says so for the two.

*Not done.* The throttled word was not read in either. Qwen3.5-2B, the images with Qwen3.5's head and the two 8-bit ones by the boot loader on either board; Qwen3.5 and Qwen3-4B by the boot loader on the 16 GB board; any of these from a card on the 16 GB board; a display.

**Started by the boot loader: Qwen3.5-0.8B with its head from the card on the 8 GB board, Qwen3.5-0.8B from the stick on the 16 GB board (25 Dec 2026).** The fourth pair from the README's list, as the three entries before: the tree's image as `kernel_2712.img`, the model's file as `model.asmbin`, no development loader, no display; `/bench`, `/clear`, the README's first prompt, `/clear`, `/bench` at the console, the start in each log.

*Qwen3.5-0.8B with its head on the 8 GB board, from the card* (`MODEL=q35-0.8b-mtp RAM=8`, 38,952 bytes, crc32 `dfad56f6`; the card's settings as the tree ships them; `tests/logs/2026-12-25-pi5-8gb-q35-0.8b-mtp-c7-card.log`). The banner: 4 cores, 2900 MHz, arena 3185 MiB, model 526 MiB, 24 layers. The first prompt: 34 tokens in 195.04 ms, 174.32 tok/s, where the README's row has 175.07; its reply's first 170 characters are the whole 64-token reply of a loader's run (`tests/logs/2026-12-22-pi5-8gb-q35-0.8b-mtp-ws3-s808m.log`), and it runs on to 128 tokens at 37.37 tok/s. `/bench` twice, the same reply: 25 tokens at 159.90 and 160.17 tok/s, 85 tokens at 25.40 and 25.39. No tokens are printed in this form.

*Qwen3.5-0.8B on the 16 GB board, from the stick* (`MODEL=q35-0.8b DISK=usb`, 38,024 bytes, crc32 `65ef083d`; the stick in a blue socket, the board's card left in; the stick's settings the bench's, so tokens are printed; `tests/logs/2026-12-25-pi5-16gb-q35-0.8b-u5-stick.log`). The banner: 4 cores, 2900 MHz, arena 6145 MiB, model 510 MiB, 24 layers. The first prompt: 34 tokens in 189.29 ms, 179.62 tok/s, where the README's row has 180.85; 300 tokens at 20.67 tok/s, the first 64 of them the tokens of a loader's run of that prompt (`tests/logs/2026-12-21-pi5-16gb-q35-0.8b-y1-all.log`). `/bench` twice: 25 tokens at 164.45 and 163.63 tok/s, 82 tokens at 19.64 both times.

*With it.* The README's "Before you rely on it" says so for the two.

*Not done.* The throttled word was not read in either. Qwen3.5-2B, the 2B's and the 4B's images with the head and the two 8-bit ones by the boot loader on either board; Qwen3.5-4B, Qwen3-4B and MiniCPM5-2B by the boot loader on the 16 GB board; a display.

**Started by the boot loader: the 8-bit Qwen3.5-0.8B with its head from the card on the 8 GB board, Qwen3-4B from the stick on the 16 GB board (25 Dec 2026).** The fifth pair from the README's list, as the four entries before: the tree's image as `kernel_2712.img`, the model's file as `model.asmbin`, no development loader, no display; `/bench`, `/clear`, the README's first prompt, `/clear`, `/bench` at the console, the start in each log.

*The 8-bit Qwen3.5-0.8B with its head on the 8 GB board, from the card* (`MODEL=q35-0.8b-mtp-q8 RAM=8`, 31,496 bytes, crc32 `32f71619`; the card's settings as the tree ships them; `tests/logs/2026-12-25-pi5-8gb-q35-0.8b-mtp-q8-c8-card.log`). The banner: 4 cores, 2900 MHz, arena 2962 MiB, model 797 MiB, 24 layers. The first prompt: 34 tokens in 196.72 ms, 172.83 tok/s, where the README's row has 171.51; its reply's first 299 characters are the whole 64-token reply of a loader's run (`tests/logs/2026-12-24-pi5-8gb-q35-0.8b-mtp-q8-vk10-j2s.log`), and it runs on to 128 tokens at 19.71 tok/s. `/bench` twice, the same reply: 25 tokens at 154.02 and 152.11 tok/s, 73 tokens at 17.72 and 17.49. No tokens are printed in this form.

*Qwen3-4B on the 16 GB board, from the stick* (`MODEL=4b DISK=usb`, 30,988 bytes, crc32 `b285a764`; the stick in a blue socket, the board's card left in; the stick's settings the bench's, so tokens are printed; `tests/logs/2026-12-25-pi5-16gb-4b-u6-stick.log`). The banner: 4 cores, 2900 MHz, arena 3754 MiB, model 2389 MiB, 36 layers. The first prompt: 34 tokens in 926.67 ms, 36.69 tok/s, where the README's row has 36.73; 300 tokens at 6.15 tok/s, the first 64 of them the tokens of a loader's run of that prompt (`tests/logs/2026-12-23-pi5-16gb-4b-xw1-q34s.log`). `/bench` twice: 25 tokens at 36.42 and 36.31 tok/s, 78 tokens at 6.12 and 6.11.

*With it.* The README's "Before you rely on it" and `docs/CARD.md` say so for the two.

*Not done.* The throttled word was not read in either. Qwen3.5-2B, the 2B's and the 4B's images with the head and the 8-bit image without the head by the boot loader on either board; Qwen3.5-4B, MiniCPM5-2B and the images with Qwen3.5's head by the boot loader on the 16 GB board; a display.

**The head's repository on the Hub is `FyrbyAdditive/LFM3-1.7B-MTP-head-edge` (25 Dec 2026).** Renamed there that afternoon from `LFM3-1.7B-MTP-head`, at Tim Ellis's word to the head's session: "alright -head-edge sounds nice when it is ready. we are probably stopping at 2.3 and calling it done." To this session: "check plan.md for lfm3 hub repo rename". The note is on the branch `plan-lfm3-head-v2`.

*What changed here.* The name, in `HEAD_URL` (the same commit of the tag `v2.3`, `a4694753`, so `HEAD_SUMS` and the model's file are what they were), in `NOTICE`, the README's two rows and its note, `docs/DESIGN.md` and a comment of `engine/lfm3.s`. Entries above this one keep the name the repository had when they were written; the old address answers with a redirect.

*Checked.* `SHA256SUMS` fetched from the new address at that commit names the sums `HEAD_SUMS` has for `head.safetensors` and `tokens.txt`. The LFM3 images built before and after are the same bytes: `MODEL=lfm3-mtp` 34,740 (crc32 `1af2eb2b`), `RAM=8` 34,740 (`d5f2537d`), `DISK=usb` 36,564 (`0fb3cbff`); `MODEL=lfm3` 32,104 (`92f4a35f`), `RAM=8` 32,104 (`08e46c3e`). No suite was run: no byte of an image and no file a test reads changed.

**Started by the boot loader: Qwen3.5-2B from the card on the 8 GB board, MiniCPM5-2B from the stick on the 16 GB board (25 Dec 2026).** The sixth pair from the README's list, as the entries before: the tree's image as `kernel_2712.img`, the model's file as `model.asmbin`, no development loader, no display; `/bench`, `/clear`, the README's first prompt, `/clear`, `/bench` at the console, the start in each log.

*Qwen3.5-2B on the 8 GB board, from the card* (`MODEL=q35-2b RAM=8`, 36,264 bytes, crc32 `dda3bc86`; the card's settings as the tree ships them; `tests/logs/2026-12-25-pi5-8gb-q35-2b-c9-card.log`). The banner: 4 cores, 2900 MHz, arena 1288 MiB, model 1223 MiB, 24 layers. The first prompt: 34 tokens in 395.65 ms, 85.94 tok/s, where the README's row has 86.48; its reply's first 307 characters are the whole 64-token reply of a loader's run (`tests/logs/2026-12-22-pi5-8gb-q35-2b-we3-s82c.log`), and it runs on to 128 tokens at 10.28 tok/s. `/bench` twice, the same reply: 25 tokens at 80.19 and 79.64 tok/s, 78 tokens at 10.29 and 10.27. No tokens are printed in this form.

*MiniCPM5-2B on the 16 GB board, from the stick* (`MODEL=cpm5-2b DISK=usb`, 31,324 bytes, crc32 `bb5add5a`; the stick in a blue socket, the board's card left in; the stick's settings the bench's, so tokens are printed; `tests/logs/2026-12-25-pi5-16gb-cpm5-2b-u7-stick.log`). The banner: 4 cores, 2900 MHz, arena 5541 MiB, model 1498 MiB, 42 layers. The first prompt: 34 tokens in 469.95 ms, 72.35 tok/s, where the README's row has 72.13; 300 tokens at 11.69 tok/s, the first 64 of them the tokens of a loader's run of that prompt (`tests/logs/2026-12-21-pi5-16gb-cpm5-2b-a1-gaps.log`). `/bench` twice: 25 tokens at 70.49 and 70.28 tok/s, 53 tokens at 11.28 and 11.24.

*With it.* The README's "Before you rely on it" and `docs/CARD.md` say so for the two.

*Not done.* The throttled word was not read in either. The 2B's and the 4B's images with Qwen3.5's head and the 8-bit image without the head by the boot loader on either board; Qwen3.5-2B and -4B and the 0.8B's images with the head by the boot loader on the 16 GB board; a display.

**Started by the boot loader: the 8-bit Qwen3.5-0.8B from the card on the 8 GB board, Qwen3.5-4B from the stick on the 16 GB board (25 Dec 2026).** The seventh pair from the README's list, as the entries before: the tree's image as `kernel_2712.img`, the model's file as `model.asmbin`, no development loader, no display; `/bench`, `/clear`, the README's first prompt, `/clear`, `/bench` at the console, the start in each log.

*The 8-bit Qwen3.5-0.8B on the 8 GB board, from the card* (`MODEL=q35-0.8b-q8 RAM=8`, 30,184 bytes, crc32 `c85ec3db`; the card's settings as the tree ships them; `tests/logs/2026-12-25-pi5-8gb-q35-0.8b-q8-c10-card.log`). The banner: 4 cores, 2900 MHz, arena 2983 MiB, model 776 MiB, 24 layers. The first prompt: 34 tokens in 194.39 ms, 174.90 tok/s, where the README's row has 174.81; its reply's first 299 characters are the whole 64-token reply of a loader's run (`tests/logs/2026-12-23-pi5-8gb-q35-0.8b-q8-vi1-q8s.log`), and it runs on to 128 tokens at 15.06 tok/s. `/bench` twice, the same reply: 25 tokens at 155.03 and 154.61 tok/s, 73 tokens at 14.22 and 14.23. No tokens are printed in this form.

*Qwen3.5-4B on the 16 GB board, from the stick* (`MODEL=q35-4b DISK=usb`, 38,008 bytes, crc32 `accfd447`; the stick in a blue socket, the board's card left in; the stick's settings the bench's, so tokens are printed; `tests/logs/2026-12-25-pi5-16gb-q35-4b-u8-stick.log`). The banner: 4 cores, 2900 MHz, arena 3527 MiB, model 2616 MiB, 32 layers. The first prompt: 34 tokens in 982.76 ms, 34.60 tok/s, where the README's row has 34.62; 300 tokens at 4.77 tok/s, the first 64 of them the tokens of a loader's run of that prompt (`tests/logs/2026-12-21-pi5-16gb-q35-4b-x3-first.log`). `/bench` twice: 25 tokens at 32.77 and 32.74 tok/s, 88 tokens at 4.52 both times.

*With it.* The README's "Before you rely on it" says so for the two.

*Not done.* The throttled word was not read in either. The 2B's and the 4B's images with Qwen3.5's head by the boot loader on either board; Qwen3.5-2B, the 0.8B's images with the head and the 8-bit image by the boot loader on the 16 GB board; a display.

**Started by the boot loader: Qwen3.5-2B with its head from the card on the 8 GB board, Qwen3.5-2B from the stick on the 16 GB board (25 Dec 2026).** The eighth pair from the README's list, as the entries before: the tree's image as `kernel_2712.img`, the model's file as `model.asmbin`, no development loader, no display; `/bench`, `/clear`, the README's first prompt, `/clear`, `/bench` at the console, the start in each log.

*Qwen3.5-2B with its head on the 8 GB board, from the card* (`MODEL=q35-2b-mtp RAM=8`, 38,952 bytes, crc32 `8e9df214`; the card's settings as the tree ships them; `tests/logs/2026-12-25-pi5-8gb-q35-2b-mtp-c11-card.log`). The banner: 4 cores, 2900 MHz, arena 1241 MiB, model 1270 MiB, 24 layers. The first prompt: 34 tokens in 410.58 ms, 82.81 tok/s, where the README's row has 82.68; its reply's first 284 characters are the whole 64-token reply of a loader's run (`tests/logs/2026-12-22-pi5-8gb-q35-2b-mtp-ws7-s82bm.log`), and it runs on to 128 tokens at 13.63 tok/s. `/bench` twice, the same reply: 25 tokens at 77.17 and 76.56 tok/s, 77 tokens at 12.33 and 12.22. No tokens are printed in this form.

*Qwen3.5-2B on the 16 GB board, from the stick* (`MODEL=q35-2b DISK=usb`, 38,024 bytes, crc32 `91669c42`; the stick in a blue socket, the board's card left in; the stick's settings the bench's, so tokens are printed; `tests/logs/2026-12-25-pi5-16gb-q35-2b-u9-stick.log`). The banner: 4 cores, 2900 MHz, arena 5816 MiB, model 1223 MiB, 24 layers. The first prompt: 34 tokens in 395.31 ms, 86.01 tok/s, where the README's row has 85.64; 300 tokens at 10.68 tok/s, the first 64 of them the tokens of a loader's run of that prompt (`tests/logs/2026-12-21-pi5-16gb-q35-2b-x3-first.log`). `/bench` twice: 25 tokens at 80.19 and 79.56 tok/s, 78 tokens at 10.33 and 10.24.

*The media.* Both were taken out of the computer early this visit: the stick during the read that follows the remount, the card while still mounted. The card's two files had been read back and matched before that. The stick was put back in and its files read again: the model's file, the image, both LFM3 files and the loader all matched; it was then unmounted cleanly. Both volumes now carry the mark of an unclean removal; nothing here clears it, since no repair tool is run on the devices.

*With it.* The README's "Before you rely on it" says so for the two: all three Qwen3.5 images now start from a stick on the 16 GB board, and the 2B's image with the head from a card on the 8 GB one.

*Not done.* The throttled word was not read in either. The 4B's image with Qwen3.5's head by the boot loader on the 8 GB board; all three images with the head and the two 8-bit images by the boot loader on the 16 GB board; a display.

**Started by the boot loader: Qwen3.5-4B with its head from the card on the 8 GB board, Qwen3.5-0.8B with its head from the stick on the 16 GB board (25 Dec 2026).** The ninth pair from the README's list, as the entries before: the tree's image as `kernel_2712.img`, the model's file as `model.asmbin`, no development loader, no display; `/bench`, `/clear`, the README's first prompt, `/clear`, `/bench` at the console, the start in each log.

*Qwen3.5-4B with its head on the 8 GB board, from the card* (`MODEL=q35-4b-mtp RAM=8`, 38,280 bytes, crc32 `f9ed0caf`; the card's settings as the tree ships them; `tests/logs/2026-12-25-pi5-8gb-q35-4b-mtp-c12-card.log`). The banner: 4 cores, 2900 MHz, arena 1390 MiB, model 2705 MiB, 32 layers. The first prompt: 34 tokens in 1016.43 ms, 33.45 tok/s, where the README's row has 33.60; its reply's first 290 characters are the whole 64-token reply of a loader's run (`tests/logs/2026-12-23-pi5-8gb-q35-4b-mtp-va15-f1h-4bm.log`), and it runs on to 128 tokens at 6.86 tok/s. `/bench` twice, the same reply: 25 tokens at 31.60 and 31.56 tok/s, 86 tokens at 6.03 both times. No tokens are printed in this form.

*Qwen3.5-0.8B with its head on the 16 GB board, from the stick* (`MODEL=q35-0.8b-mtp DISK=usb`, 40,712 bytes, crc32 `fe0749df`; the stick in a blue socket, the board's card left in; the stick's settings the bench's, so tokens are printed; `tests/logs/2026-12-25-pi5-16gb-q35-0.8b-mtp-u10-stick.log`). The banner: 4 cores, 2900 MHz, arena 6129 MiB, model 526 MiB, 24 layers. The first prompt: 34 tokens in 194.60 ms, 174.72 tok/s, where the README's row has 176.00; 300 tokens at 42.95 tok/s, the first 64 of them the tokens of a loader's run of that prompt (`tests/logs/2026-12-22-pi5-16gb-q35-0.8b-mtp-ra2-qf08.log`). `/bench` twice: 25 tokens at 161.23 and 160.89 tok/s, 85 tokens at 25.07 and 25.06.

*The media.* Both were left in until told this time; each was read back after a remount and matched, and unmounted cleanly.

*With it.* The README's "Before you rely on it" says so for the two: all three Qwen3.5 images with the head now start from a card on the 8 GB board.

*Not done.* The throttled word was not read in either. The 2B's and the 4B's images with the head and the two 8-bit images by the boot loader on the 16 GB board; a display.

**Started by the boot loader from the stick on the 16 GB board: Qwen3.5-2B and Qwen3.5-4B with their heads, the 8-bit Qwen3.5-0.8B without and with its head (25 Dec 2026).** From the README's list, as the entries before, the stick alone, one image after the other: the 8 GB board's card has no image left on the list outside the drives. The tree's image as `kernel_2712.img`, the model's file as `model.asmbin`, no development loader, no display; `/bench`, `/clear`, the README's first prompt, `/clear`, `/bench` at the console, the start in each log.

*Qwen3.5-2B with its head on the 16 GB board, from the stick* (`MODEL=q35-2b-mtp DISK=usb`, 40,712 bytes, crc32 `579e8a1a`; the stick in a blue socket, the board's card left in; the stick's settings the bench's, so tokens are printed; `tests/logs/2026-12-25-pi5-16gb-q35-2b-mtp-u11-stick.log`). The banner: 4 cores, 2900 MHz, arena 5769 MiB, model 1270 MiB, 24 layers. The first prompt: 34 tokens in 413.45 ms, 82.24 tok/s, where the README's row has 82.72; 300 tokens at 13.85 tok/s, the first 64 of them the tokens of a loader's run of that prompt (`tests/logs/2026-12-22-pi5-16gb-q35-2b-mtp-ma2-qc2.log`). `/bench` twice: 25 tokens at 76.95 and 76.86 tok/s, 77 tokens at 12.31 both times.

*Qwen3.5-4B with its head on the 16 GB board, from the stick* (`MODEL=q35-4b-mtp DISK=usb`, 40,040 bytes, crc32 `7abc8f10`; the same socket and settings; `tests/logs/2026-12-25-pi5-16gb-q35-4b-mtp-u12-stick.log`). The board was started a second time by hand before it reached the prompt; the log holds that one start. The banner: 4 cores, 2900 MHz, arena 3438 MiB, model 2705 MiB, 32 layers. The first prompt: 34 tokens in 1017.30 ms, 33.42 tok/s, where the README's row has 33.49; 300 tokens at 6.82 tok/s, the first 64 of them the tokens of a loader's run of that prompt (`tests/logs/2026-12-22-pi5-16gb-q35-4b-mtp-mb2-qc4.log`). `/bench` twice: 25 tokens at 31.61 and 31.58 tok/s, 86 tokens at 6.33 both times.

*The 8-bit Qwen3.5-0.8B on the 16 GB board, from the stick* (`MODEL=q35-0.8b-q8 DISK=usb`, 31,960 bytes, crc32 `584e5e25`; the same socket and settings; `tests/logs/2026-12-25-pi5-16gb-q35-0.8b-q8-u13-stick.log`). The banner: 4 cores, 2900 MHz, arena 5879 MiB, model 776 MiB, 24 layers. The first prompt: 34 tokens in 194.72 ms, 174.61 tok/s, where the README's row has 174.45; 300 tokens at 15.25 tok/s, the first 64 of them the tokens of a loader's run of that prompt (`tests/logs/2026-12-24-pi5-16gb-q35-0.8b-q8-yf1-q8s.log`). `/bench` twice: 25 tokens at 153.63 and 153.52 tok/s, 73 tokens at 14.15 both times.

*The 8-bit Qwen3.5-0.8B with its head on the 16 GB board, from the stick* (`MODEL=q35-0.8b-mtp-q8 DISK=usb`, 33,288 bytes, crc32 `85f988b9`; the same socket and settings; `tests/logs/2026-12-25-pi5-16gb-q35-0.8b-mtp-q8-u14-stick.log`). The banner: 4 cores, 2900 MHz, arena 5858 MiB, model 797 MiB, 24 layers. The first prompt: 34 tokens in 199.99 ms, 170.01 tok/s, where the README's row has 169.87; 300 tokens at 19.44 tok/s, the first 64 of them the tokens of a loader's run of that prompt (`tests/logs/2026-12-24-pi5-16gb-q35-0.8b-mtp-q8-yf25-m8s.log`), and all 300 the tokens of the start above without the head. `/bench` twice: 25 tokens at 150.29 and 149.89 tok/s, 73 tokens at 17.29 and 17.27.

*With it.* The README's "Before you rely on it" says so: all three images with the head, and both 8-bit images, start from a card on the 8 GB board and from a stick on the 16 GB one. Nothing on that list is left as run only through the development loader; what it still names are the starts from a drive and the 16 GB board's starts from a card.

*Not done.* The throttled word was not read in any. A display.

**An optional USB keyboard: the computer's half, on a branch (24 Dec 2026; D35; the branch `usb-kbd`).** Tim Ellis: "consider how optional usb keyboard support might work, e.g. compile in one locale to save space. optional so if its off there is no penalty for it existing." Shown the plan: "US, UK, swedish, spanish. your choice on other two points. we can get this done, so plan it and execute it after q8 with head is done"; and: "do it in a branch. my approval before merge. stats must prove no performance penalty with it off vs main and you must show me benchmarks then". D35 has the question and what the bytes buy; `docs/PLAN.md` has the steps. This entry is what was built and held on the computer. No board was used.

*The option.* `make BOARD=rpi5 KBD=us` (or `uk`, `se`, `es`): the card image with `kbd.s` linked last and that layout's tables. 27,928 bytes with `us` for 25,144 without; 28,012 with `uk`; 28,032 with `se` or `es`. The Makefile refuses `KBD` with any other board or disk. `con_line` asks the keyboard when neither serial port has a byte.

*With it off, nothing.* Every image the Makefile builds without `KBD` was built from nothing in a copy of main's tree (`4f0664c`, the tag `no-kbd`) and in a copy of the branch's (`d03bac6`): 352 images (14 models; `virt`, `virt-llm`, and for the Pi each disk, with and without the screen, `RAM=8`, `EXACT=1`), and nine other things (the probe for each disk and for `virt`, the kernel bench for both, the loader, its shim, the stage at EL3). The two lists of CRC, size and name are the same file, 361 lines (`tests/logs/2026-12-24-host-usb-kbd.log`). That is the first of the two things he asked for. The second, the boards' timings with it off against main's, is not taken: the images are the same bytes, so it will time one image twice, and it is his to see all the same.

*With it on, nothing moves.* All of `kbd.s` is in `.last` and its object is linked last; the routine `drivers.s` gains, `rx3`, is in a section of its own behind `.last` (`.last.kbd`, `link.ld`). So the first 25,144 bytes of a `KBD` image are the image without it but for 17: the size of the image's memory in the header and in two instructions each of `boot.s` and `kernel.s`, and `con_line`'s call. Two things had to be put right for that: `rx3` in `.last` itself moved what other files have there by 20 bytes, and a pair of addresses on a line of eight raised the whole section's alignment and moved its code by 4.

*`usb.s` and `xhci.inc`.* What `usb.s` had of the controller is in `xhci.inc`, which `usb.s` and `kbd.s` include in four parts, each where its text goes. `DISK=usb`'s images are in the 352: the same.

*What `kbd.s` does.* While there is no keyboard: ports 1 and 2 of both of RP1's controllers looked at twice a second. A port with something in it: the controller started from nothing, the port reset once it shows the device again, a slot and an address, the device's descriptor for endpoint 0's packet, the configuration walked for a boot keyboard's interface and its interrupt endpoint, the endpoint configured, SET_CONFIGURATION, SET_PROTOCOL, SET_IDLE, one transfer handed over. Then each report as it comes: a key number that the report before did not have is a key pressed, its bytes go to a queue of eight, and the last key pressed repeats after half a second, 32 times a second. A device that is no boot keyboard, or a step that gives up, and the port is passed over until it has been empty. A keyboard pulled out: the controller halted, the ports looked at again. One keyboard at a time, no hub.

*The layouts.* Each is two tables of 54 bytes, plain and with Shift, for key numbers 0x04 to 0x38 and ISO's extra key, and for `uk`, `se` and `es` a list of pairs for AltGr. A character outside ASCII goes out as UTF-8. Each follows what is printed on the keys, as Microsoft's layout of that name types it, and was compared on the computer with xkeyboard-config's `us`, `gb`, `se` and `es`: the same on every plain and shifted key but 0x64 on `us`, which no US board has. With AltGr only what the keys show: `uk` the euro sign on 4 and the broken bar beside 1; `se` @, the pound sign, $ and the euro sign on 2 to 5, { [ ] } on 7 to 0, the backslash, the tilde, the bar, the euro sign on E, the micro sign on M; `es` the backslash beside 1, | @ # ~ on 1 to 4, the euro sign on 5 and E, the not sign on 6, [ ] on the two keys after P and { } on the two after N with a tilde. A dead key types its own character and joins nothing: on `se` the acute and grave accents, the diaeresis, the circumflex and the tilde; on `es` the grave accent, the circumflex, the acute accent and the diaeresis. So `es` cannot type a vowel with an accent, which Spanish needs; that is the first thing to add if he asks.

*Held on the computer.* `tests/keys.py`, in `make test`, natively and under `qemu-aarch64 -cpu cortex-a76`: for each layout every key number from 0 to 255 alone with each of 15 sets of modifiers, against rows written in the test as the keys are printed, and seven cases of reports that follow one another; 12 checks a layout, 96 in all. A layout's pair changed, or the repeat's rate, and the case for it fails. `make test-kbd` (`tests/kbd_qemu.py`): the keyboard's probe built for QEMU's `virt` machine with two of QEMU's xHCI controllers, under KVM, and keyboards put in and out through the monitor; 26 checks, all ok: none there, said every five seconds; a full-speed keyboard on controller 0's port 1 and a high-speed one on controller 1's port 2; reports and bytes; a key held two seconds typed about 49 times, which is once, half a second, and then 32 a second; a keyboard pulled out; a network adapter, whose endpoint 0 has packets of 64 where 8 is guessed (the controller told, the configuration read, given up on as no keyboard); a mouse passed over and a keyboard beside it found; lines typed on the keyboard through `con_line`; a reset typed on it. `make test`: exit 0, 400 checks. `make test-qemu`: exit 0, 20. One suite at a time.

*What QEMU is not.* Its controller has contexts of 32 bytes where RP1's has 64, no scratchpad, and takes the event ring's address at its high half where RP1's takes it at the low: `xhci.inc` is assembled otherwise for it, in two places, and no image is assembled so. There is no bridge, so the bridge's window is not tried, and the probe is loaded above 64 GiB so that the bit the bridge takes off an address is in the address anyway. There is no cache between an emulated controller and memory. QEMU has no low-speed keyboard, and its keyboard answers every request. Found on the way: under QEMU's own emulation of the CPU its monitor waits for the CPU to leave its loop, which a program that polls with interrupts masked never does, so the test is KVM's; and in QEMU 8.2.2 `superspeed-ports-first=off` changes nothing, so the controllers are given two USB 2 ports and no USB 3 one, which puts them at ports 1 and 2 as RP1's are.

*The probe (K1).* `tests/kbprobe.s`: `make BOARD=rpi5 KBD=us kbprobe` gives `build/rpi5-kbd-us/kbprobe.img` (9,924 bytes), for the development loader. It is `kbd.s` as the image has it, with no model: it says every five seconds what the four ports' registers read while there is no keyboard; what was set up (controller, port, speed, the endpoint, every byte of the configuration); where setting up gave up and how far it had got; every report and every byte typed; and, after `c`, lines as `con_line` reads them. The watchdog is fed each time round, so a hang is a reset within 16 seconds.

*Not done.* Everything on a board: K1's probe with two keyboards in each socket, a line typed on the image, the timings. `DISK=usb` and `DISK=nvme` with `KBD`. Dead keys that join. A keyboard behind a hub. The README is not changed: a `KBD` image has no row there.

**The keyboard's probe on the 8 GB board: one keyboard, one socket (24 Dec 2026; D35; K1).** Tim Ellis: "i got one keyboard. this one. plugging it in there now." Log: `tests/logs/2026-12-24-pi5-8gb-kbprobe-ka1.log`. The probe (`build/rpi5-kbd-us/kbprobe.img`, 9,924 bytes, CRC `a7e0d8f0`) went through the loader on the board's card over the header's pins, with nothing in the board's four USB sockets.

*Nothing in.* 321 lines, one every five seconds for 27 minutes, each `no keyboard; ports 000002a0 000002a0 000002a0 000002a0 passed over 00`: the two USB 2 ports of both controllers powered and empty, as the firmware leaves them. The probe did not stop.

*Put in while it ran.* `keyboard: controller 00000001 port 00000001 register 00000603 speed 00000001 slot 00000001 packet 00000040`: found, on the second controller's first port, at full speed, and enabled. Endpoint 0's packet is 64 where 8 is guessed at full speed, so the controller was told and the rest read with 64. `endpoint index 00000003 packet 00000008 interval 00000001`: the interrupt endpoint, 8 bytes, asked every millisecond. The configuration is 0x5b bytes and three interfaces: the first the boot keyboard (class 3, subclass 1, protocol 1; endpoint 0x81), the other two HID's without the boot protocol. No step gave up, so SET_CONFIGURATION, SET_PROTOCOL and SET_IDLE were answered.

*What that settles.* A port's register shows a device while its controller is halted as the firmware leaves it, which is how a keyboard is looked for. A full-speed device is addressed and read through this code on RP1; the drive's code had met high speed and faster only. The second controller answers.

*Keys.* a, a with Shift, l, Enter and Backspace: the bytes 61, 41, 6c, 0d and 7f, each after its report. x held down: one report, 55 bytes, and the report of the key let go. By the session's clock it was down for 2.2 s, and one byte, half a second, and then 32 a second for 1.7 s is 55.

*Pulled out.* `gone; event 01000000 00000000 01000000 00008801`, a port's event for port 1, and then, 18 times, `no keyboard; ports 000002a0 000002a0 000202a0 000002a0 passed over 00`: that port empty, and its bit for a changed connection left set. Nothing reads that bit. A keyboard is looked for by the connected bit alone; and when one is set up, every change bit of its port is written back after the port's reset, so the next keyboard's leaving raises its event as this one's did. On QEMU's controllers every empty port reads that same 000202a0, and a device put into one is found, the port a keyboard has left too (`make test-kbd`: the mouse after the first keyboard). Nothing was changed for it. The keyboard was not put in a second time on the board: "pressed them and got bored and moved the keyboard back". `r` at the probe brought the board back to its loader.

*Not done.* The other three sockets, and with them the first controller; a second plug into the same socket; a start with the keyboard in; a second keyboard; a low-speed one; a mouse or a stick passed over; lines through `con_line` (the probe's `c`). The first three are for the time at the board with the image (K3).

**The keyboard's dead keys join the next letter, on the Swedish and the Spanish layouts (24 Dec 2026; D35).** As first built a dead key typed its own character and joined nothing, so `KBD=es` could not type á, é, í, ó or ú, and a Spanish layout that cannot is not one. Tim Ellis named the layouts ("US, UK, swedish, spanish") and was not asked about this: it is built as part of them, and whether it stays is his to say with the merge. No board was used.

*What a dead key does.* It types nothing and waits. The next key that types a character decides: a letter the accent goes on, and that one letter is typed, small or capital; Space, and the accent alone; Backspace, and nothing, the accent forgotten; any other key, the same dead key too, and the accent and then that key's character, as a PC types it. Shift, and a key that types nothing, leave it waiting. A joined letter that is held repeats; a held dead key does not.

*Which.* `se`: the acute accent and the grave (the key beside Backspace, plain and with Shift), the diaeresis, the circumflex and the tilde (the key beside Enter, plain, with Shift and with AltGr): all five, as Microsoft's layout and xkeyboard-config's `se` have them. `es`: the grave and the circumflex (the key after P), the acute and the diaeresis (the key after N with a tilde): four. Its tilde, AltGr with 4, is typed at once as xkeyboard-config's `es` has it, where Microsoft's has it dead; N with a tilde has a key. The letters are Latin-1's: A, E, I, O and U with each of the five accents Latin-1 has them with, Y with the acute, the small y with the diaeresis, N with the tilde. 49 pairs on `se`, 43 on `es`. The capital Y with a diaeresis is not in Latin-1 and is not joined: the two are typed one after the other.

*Bytes.* In the `se` and `es` images only: 28,268 where they were 28,032, 236 more. The code, in `kbd.s`'s `key`, 188; a table there of seven letters by five accents, 42; the layout's list of its dead keys, 5; 1 of padding. In memory one byte, which was spare. `us` and `uk` are the bytes they were (CRC `c84d20e2`, `64b1d75d`), and so is the probe. The first 25,144 bytes of each of the four are still the image without `KBD` but for 17.

*Held on the computer* (`tests/logs/2026-12-24-host-usb-kbd-2.log`). `tests/keys.py` has four more cases for a layout with dead keys, natively and under `qemu-aarch64 -cpu cortex-a76`: each dead key and then every key number from 0 to 255, plain, with Shift and with AltGr, and Space after each, against what the test works out from the pairs written in it as letters, which must come to 49 and 43 joined; a dead key and then Space, Backspace, itself, and another dead key; a dead key waiting through Shift and through a key that types nothing; a held dead key, and the letter after it held. A wrong letter in the table and the first of them fails; Backspace's number changed and two fail. `make test`: exit 0, 416 checks, 112 of them the keys'. `make test-kbd`: exit 0, 26. Every image without `KBD`, from nothing, in a copy of the branch's tree (`d40a7f2`): the same 361 lines as main's (`4f0664c`). One suite at a time.

*A limit this makes easy to meet.* `con_line`'s Backspace takes one byte off the line, and a letter outside ASCII is two bytes, the euro sign three. After å, ä, ö or ñ one Backspace leaves the letter's first byte in the line while the screen shows the letter gone; a second takes that byte and wipes one place more on the screen than is gone from the line. It is the same over the serial console in every image, where a terminal sends such a letter as UTF-8. Not changed: `con_line` is in every image. In a `KBD` image alone it would be one call changed in `con_line` and about 28 bytes behind the image's end; his to ask for.

*Not done.* A dead key on a board. Letters outside Latin-1, which no key of the four layouts shows.

**A USB keyboard on the 8 GB board: lines typed to the model, and what the option costs (25 Dec 2026; D35; the branch `usb-kbd`).** Tim Ellis: "lets retest the keyboard now", then "measure what keyboard support enabled costs in performance via the dev loader". The 8 GB board, 2,900 MHz, no display, the card in and no stick; the branch's card image of 24 Dec built with `KBD=se` (28,268 bytes) and the same build without `KBD`, each sent through the development loader over the port for programs with `llm_port=text single_turn=1`, the model Qwen3-0.6B read from the card. The keyboard is his own, a Keychron with the Swedish layout, moved from the computer to the Pi for each part. Each timing is the image's own line; the throttled word was not read.

*Lines typed (K3).* A first run in the morning ended with nothing answered: four rows of keys and half a sentence arrived on one line, each key the layout's (`§1234567890+`, `qwertyuiopå`, the diaeresis and then `a` as `ä`, `sdfghjklöä'`, `<zxcvbnm,.-`, `räksmörgås på Öland: `), and no Enter was pressed (`tests/logs/2026-12-25-pi5-8gb-kbd-se-kb1.log`). In the evening five lines, Enter after each (`-kb2.log`): `hello`; `räksmörgas`; `abcd`, Backspace twice, `xy`, read as `abxy`; the diaeresis and `u`, the acute accent and `e`, read as `üé`; `hello, how are youy?`. Each was answered, and each was then sent over serial: the prompt's tokens and the reply's are the same for all five.

*What it costs (K4).* The README's first prompt, 34 tokens in and 64 out, typed over serial four times to each image, a fresh turn each time; the second run of each is the row. The two images in turn, twice, with no keyboard in (`-none-ke1.log`, `-se-ke2.log`, `-none-ke3.log`, `-se-ke4.log`); then the `se` image with the keyboard in, a line typed on it first to show it live, and the build without `KBD` straight after (`-se-kf1.log`, `-none-kf2.log`).

| The image | A keyboard | Prompt, tok/s | Decode, tok/s |
| --- | --- | --- | --- |
| Without `KBD` (ke1) | | 166.40 | 27.81 |
| `KBD=se` (ke2) | none in | 166.20 | 27.82 |
| Without `KBD` (ke3) | | 166.43 | 27.81 |
| `KBD=se` (ke4) | none in | 166.32 | 27.82 |
| `KBD=se` (kf1) | in, not touched | 166.23 | 27.82 |
| Without `KBD` (kf2) | | 166.32 | 27.82 |

Every run of every image reads the prompt in 204.2 to 204.9 ms and writes the reply in 2,264 to 2,268 ms, and the reply's tokens are the same in all. No difference is seen: none with the 48 KiB more of the image's own memory, none with a controller running and the keyboard asked while a reply is written. The README's point says so.

*A key that went on repeating.* In the run with the keyboard in, three of the four timed prompts were done when `ok` was typed on the keyboard a second time, with no Enter, as the fourth prompt was being typed over serial, and the keyboard was then taken back to the computer. From there `k` repeated: among the fourth prompt's letters, before the `/reboot` the script typed (which became a prompt), and for a line of about 190 more; then it stopped. That fourth run is left out of the table. The image has no way to see a key let go but the keyboard's next report, and it forgets the held key when it finds the keyboard gone (`gone`): the seconds between are not explained, nor whether the key was down as the plug came out. The board was brought back by Backspace over serial and `/reboot`, typed slowly: sent at the port's full rate the image's UART lost most of the bytes.

*A fault of the script.* The first timing run (`-none-kd1.log`) is one prompt: the script waited for a prompt that had come in the same read as the timing line. The image was as it should be; the script was changed and the runs done again.

*Not done.* The rows with Shift and with AltGr, capitals under an accent, a held key, `/clear` typed on the keyboard. The seven prompts and the conversations with a keyboard in; a display; the 16 GB board, whose image reads its model from a stick (K5); a model other than the 0.6B; the `us`, `uk` and `es` images on a board.

