# How the card is built

For engineers. The steps alone are in [CARD.md](CARD.md).

The card holds two things this repository does not: the model and Raspberry Pi's device tree. Each is fetched from its owner at a pinned version and checked. No card image is published, so nothing of anyone else's is redistributed from here.

## Pipeline

| Command | Fetches | Produces | Check |
| --- | --- | --- | --- |
| `make BOARD=rpi5` | Nothing | `build/rpi5/image.img`, 25,144 bytes | Every file assembled with GNU `as` and with clang; the build stops if the bytes differ |
| `make model` | `Qwen/Qwen3-0.6B` at revision `c1899de` from Hugging Face (1.5 GB); `alesha-pro/llm.asm` at `31ec3af` into `build/upstream` | `models/qwen3-0.6b-q8_0.asmbin`, 643,469,504 bytes | SHA-256 `14dc92c1...2796` (`FILE_SHA` in the Makefile) |
| `make MODEL=1.7b model` | `Qwen/Qwen3-1.7B` at revision `70d244c` (4.1 GB); `jpr5/llm.asm` at `251f38d` into `build/oracle` | `models/qwen3-1.7b-q4_k.asmbin`, 1,133,805,760 bytes | SHA-256 `0a7b480e...3cf8` |
| `make MODEL=lfm3 model` | `LFM3-1.7B-QAD-Q4_0.gguf` from `LiquidAI/LFM3-1.7B-GGUF` at revision `cd0c74c` (1.0 GB, SHA-256 `43a7d09a...7452`); nothing else | `models/lfm3-1.7b-q4_0.asmbin`, 1,126,122,816 bytes | SHA-256 `d536699c...3771` |
| `make MODEL=cpm5-1b model` | `MiniCPM5-1B-Q4_K_M.gguf` from `openbmb/MiniCPM5-1B-GGUF` at revision `5385560` (0.7 GB, SHA-256 `81b64d05...eafa`); nothing else | `models/minicpm5-1b-q4_k_m.asmbin`, 697,997,632 bytes | SHA-256 `eb60ebf6...1707` |
| `make MODEL=cpm5-2b model` | `MiniCPM5-2B-Q4_K_M.gguf` from `openbmb/MiniCPM5-2B-GGUF` at revision `8ad02b7` (1.6 GB, SHA-256 `ec2d5801...02fd`); nothing else | `models/minicpm5-2b-q4_k_m.asmbin`, 1,571,241,408 bytes | SHA-256 `22ccfe66...27b1` |
| `make MODEL=4b model` | `Qwen3-4B-Q4_K_M.gguf` from `Qwen/Qwen3-4B-GGUF` at revision `bc64014` (2.5 GB, SHA-256 `7485fe6f...fdf5`); nothing else | `models/qwen3-4b-q4_k_m.asmbin`, 2,505,535,936 bytes | SHA-256 `120e615c...4e91` |
| `make parts` | `bcm2712-rpi-5-b.dtb` from `raspberrypi/firmware` at `c9b4ab9` (80 KB) | `build/parts/bcm2712-rpi-5-b.dtb` | SHA-256 `5dc2627a...6945` (`DTB_SHA`) |
| `make BOARD=rpi5 card CARD=DIR` | Nothing | Seven files in `DIR` | `DIR` must be a mounted volume; nothing else |

`make ... card` builds the image itself, so the first row is not a separate step. Downloads of the checkpoint resume.

**Model.** The 0.6B: upstream's `scripts/export_weights.py --scale-dtype fp16` turns the checkpoint into Q8_0 weights in upstream's `.asmbin` v2 form. The 1.7B: the same script as it stands in jpr5/llm.asm, with `--quant q4_k --imatrix scripts/imatrix/qwen3-1.7b.npz`, writes the layers as Q4_K rows in `.asmbin` v4 (design decision D17); its output layer stays Q8_0. Both exports are deterministic and need numpy. An image reads only its own model's file and says so of the other.

LFM3-1.7B (design decision D22; started from a card and from a stick on both boards, 20 Dec 2026, the rows of `docs/CARD.md`'s "Other ways"): `tools/lfm3_export.py`, this tree's own, reads the vendor's file and writes `.asmbin` v7, the layers' 4-bit weights as they are, in the order the kernel takes them, the embedding's Q6_K values as they are, and a table of rotations (D26). It needs numpy, and takes its character classes from Python's `unicodedata`, with the 622 ideographs llama.cpp's table has besides (U+2EBF0 to U+2EE5D, Unicode 15.1): 15.0.0 gave the sum in the table, and another version may give another file. That file is Liquid AI's model under its own licence, which goes with any copy of it (`NOTICE`): `make MODEL=lfm3 model` fetches the licence beside the vendor's file and checks its sum, and `make MODEL=lfm3 ... card` puts it on the card as `MODEL-LICENSE.txt`, with that model's own sheet, `sdcard/README-lfm3.txt`, as the card's `README.txt` (D25).

MiniCPM5-1B and MiniCPM5-2B (design decision D27; started from a card and from a stick on the 8 GB board, 21 Dec 2026): `tools/cpm5_export.py`, this tree's own, reads the vendor's file and writes `.asmbin` v8, the 4-bit and 6-bit weights as they are in the order the kernels take them, the embedding's blocks as they are, and a table of rotations. It needs numpy. `make MODEL=cpm5-1b card` was run into a scratch FAT32 volume (21 Dec 2026): seven files, the image and the model those starts used, and that model's sheet.

Qwen3-4B (design decision D30; not yet started from a card): `tools/qwen3_export.py`, this tree's own, reads the Qwen team's own Q4_K_M file and writes `.asmbin` v11, the 4-bit and 6-bit weights as they are in the order MiniCPM5's kernels take them, the embedding once, as the output layer, and a table of rotations. It needs numpy, and takes its character classes from Python's `unicodedata`, as LFM3's exporter does (15.0.0 gave the sum in the table). The file and its three copies are 9.3 GiB, the 16 GB board's image; `RAM=8` builds one for the 8 GB board with one copy, which has run there through the loader (`docs/RPI5.md`, 23 Dec 2026). Its card has the Qwen sheet, `sdcard/README.txt`.

**Card.** `tools/mksd.sh` copies files into the directory it is given and refuses one that is not a mount point. It never opens a device, formats or partitions: the card's file system is whatever it came with, which has to be FAT32. `fat.s` reads a partition table that is an MBR or a GPT, and takes the first partition.

**Host.** Developed on aarch64 Ubuntu 24.04 (binutils 2.42, clang 18.1.3). The Makefile uses the host's own `as`, `ld` and `objcopy`; it has no cross prefix, so the host is a 64-bit Arm machine.

## What is on the card

| File | What |
| --- | --- |
| `kernel_2712.img` | The image: `build/rpi5/image.img` under the name the Pi 5's firmware looks for |
| `config.txt` | The firmware's settings, `sdcard/config.txt`, below |
| `cmdline.txt` | The image's own settings, one line; `sdcard/cmdline.txt` is `threads=4` |
| `bcm2712-rpi-5-b.dtb` | Raspberry Pi's device tree for the Pi 5 |
| `model.asmbin` | The model |
| `README.txt` | The sheet for whoever is handed the card, `sdcard/README.txt` (D19); on a MiniCPM5 card `sdcard/README-minicpm5.txt` |
| `LICENSE.txt` | The tree's `LICENSE` |
| `MODEL-LICENSE.txt` | On an LFM3 card only: Liquid AI's LFM Open License v1.0, as fetched (D25). That card's `README.txt` is `sdcard/README-lfm3.txt` |

Nothing else: no firmware files, since the Pi 5 keeps its boot loader in the board, and no operating system. A stick or an SSD holds the same seven files, with the image built for it.

`config.txt`, line by line:

| Line | Why |
| --- | --- |
| `arm_64bit=1`, `kernel=kernel_2712.img` | The image is entered as a 64-bit kernel is |
| `enable_uart=1` | The console on the debug connector |
| `enable_rp1_uart=1` | The UART on header pins 8 and 10 set up, for the port for programs |
| `pciex4_reset=0` | The bridge to RP1, the chip behind the fan, the header and the USB sockets, is left as the boot loader set it, and the image finds RP1 there |
| `uart_2ndstage=0`, `os_check=0` | The firmware's own log and its check of the device tree left out: a shorter start |
| `arm_freq=2900`, `initial_turbo=0`, `over_voltage_delta=50000` | The cores' clock, below |

## Boot

1. The boot loader in the Pi finds the first FAT partition, reads `config.txt`, loads the image and the device tree, and enters the image at EL2 with the device tree in `x0` and `cmdline.txt` in it as `bootargs`.
2. The image starts the fan, drops to EL1, maps memory and starts the other three cores.
3. It reads `model.asmbin` itself, with a driver of its own, to where it is used: `sd.s` for a card, `usb.s` for a stick, `nvme.s` for an SSD, one of them in an image. `fat.s` reads the file allocation table once and the file in runs of clusters.
4. It copies the weights three times, so that each core reads its own (D11), prints the banner and waits at `asm-llm>`.

Nothing is printed between the boot loader's text and the banner: the model is read first.

| The model read from | Rate | Qwen3-0.6B read in | `/reboot` to the prompt, 0.6B | The same, 1.7B |
| --- | --- | --- | --- | --- |
| Card (`sd.s`): started again at 1.8 V, SDR104, 200 MHz | 94 MiB/s | 6.7 s | about 12 s | Not timed |
| Stick in a blue socket (`usb.s`) | 179 MiB/s | 3.4 s | 10.65 s | 13.35 s |
| The same stick in a black socket | 38 MiB/s | 16.1 s | Not timed | Not timed |
| NVMe SSD (`nvme.s`) | 354 MiB/s | 1.7 s | 8.4 s | 10.1 s |

The firmware could load the model itself, as an initramfs. It reads a card at 23 MiB/s, which was 31 of the 37 seconds from power; that is why the image has drivers (D14). From power to the prompt was 12.4 s from a card with the faster start below, about 18 s without (10 Dec 2026); from a stick or an SSD it has not been timed.

## Settings outside Raspberry Pi's figures

| Setting | Card | Raspberry Pi | Set by |
| --- | --- | --- | --- |
| The cores' clock, a fan turning | 2,900 MHz | 2,400 MHz | `arm_freq` in `config.txt` is the limit; the image asks the firmware for it (D15) |
| The cores' clock, no fan or a fan that has stopped | 2,400 MHz | 2,400 MHz | The image, at its look once a second |
| Core supply | 0.05 V over the firmware's for the rate | The firmware's | `over_voltage_delta` in `config.txt` |

Chosen by Tim Ellis: 3,000 MHz on 11 Dec 2026, 2,900 from 13 Dec. On the bench's board:

- At 3,000 MHz the same arithmetic done twice gave different numbers every minute or so, and once a wrong token. At 2,900 MHz: none in 32,000 passes.
- At 2,900 MHz it hung twice on 14 Dec 2026 and once on 15 Dec, in about 500 boots. The cause is not known.
- On 16 Dec: 100 restarts and 800 prompts with no stop.
- On two other power supplies, one of them a port rated 60 W, it stopped at every first question. On the Pi's own 27 W supply it does not.

On another board:

- A chip that does not hold 2,900 MHz: wrong replies, or a hang. `arm_freq=2800` in `config.txt`, or the three lines deleted, which is Raspberry Pi's 2,400 MHz.
- A hang is ended by the watchdog: a reset within 16 seconds, and the prompt again after the usual start, the conversation gone.
- The fan's speed follows the chip's temperature: its floor up to 49.8 °C, full from 72.8 °C.

Nothing is written to the Pi. Without the card it is as it was.

## A faster start

Optional. It takes about 5 seconds off every power-on and 0.8 seconds off every restart. It changes settings kept in the Pi itself, not on the card, so it is done once for each Pi. The bench's board has it.

**Do not unplug the Pi while it restarts after `sudo reboot`.**

1. Boot the Pi from a card with Raspberry Pi OS.
2. Run `sudo rpi-eeprom-config --edit`. Make these three lines read as here, adding any that is missing:

   ```text
   BOOT_UART=0
   NET_INSTALL_AT_POWER_ON=0
   NET_INSTALL_ENABLED=0
   ```

3. Save, leave the editor, then `sudo reboot`.
4. Run `rpi-eeprom-config`. It prints the three lines as you set them.

What you give up: holding Shift at power-on to install an operating system over the network, the boot menu that Space opens at power-on (on the bench's board it does not come up with these settings), and the Pi's own boot text on the serial line, so nothing is printed before the banner. To undo it, do the same with `BOOT_UART=1`, `NET_INSTALL_AT_POWER_ON=1` and without the `NET_INSTALL_ENABLED` line.

Tested on boot loader release 2026/12/02; 2025/03/10 behaves the same.

## Limits

- Built and tuned on one board, the 16 GB one. An 8 GB board starts the 0.6B card and passes the eleven checks with it (17 Dec 2026), and passes them with the 1.7B's `RAM=8` image sent through the development loader (18 Dec 2026); that image started from a card gives the reference's tokens too (20 Dec 2026). No SSD has been on that board.
- The 1.7B has an image for each board because of where the copies of its weights go. The 16 GB one puts the model at 2 GiB and a copy every 2 GiB after; on 8 GB the third copy does not fit, none is made, and decode is 9.14 tok/s. `RAM=8` puts the model at 1 GiB with a copy every 1.5 GiB and gives a decoded token two cores, not three: 14.93 (`docs/DESIGN.md`, D20).
- A card: the bench's two. A card that keeps to 3.3 V runs at 50 MHz, a quarter of the rate.
- A stick: one, straight in a socket. No hub, no second drive.
- An SSD: one, with 512-byte blocks, behind the switch of a Pimoroni NVMe Base Duo. A drive with no switch before it, a second drive and 4,096-byte blocks are untried.
- A monitor: HDMI0, at 1920 x 1080.
- Every driver reads only. Nothing in an image writes to a card, a stick or a drive.

## Licences

| On the card | Whose | Terms |
| --- | --- | --- |
| `kernel_2712.img`, `config.txt`, `cmdline.txt`, `README.txt` | This project and upstream | MIT, `LICENSE.txt` on the card |
| `model.asmbin` | Alibaba Cloud's Qwen team | Apache-2.0 |
| `model.asmbin` on a MiniCPM5 card | OpenBMB, changed by `tools/cpm5_export.py` as that card's sheet says | Apache-2.0 |
| `model.asmbin` on an LFM3 card | Liquid AI, changed by `tools/lfm3_export.py` as that card's sheet says | LFM Open License v1.0, `MODEL-LICENSE.txt` on the card: no commercial use by a company whose yearly revenue, with the companies that control it or that it controls, is ten million US dollars or more (this project's reading of section 5) |
| `bcm2712-rpi-5-b.dtb` | Raspberry Pi, built from its Linux kernel's device tree sources | That kernel's, GPL-2.0 |

Read those terms before you hand a card to anyone: GPL-2.0 asks that the source be offered with the binary.
