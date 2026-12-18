# llm.asm-pi

Qwen3 chat on a bare Raspberry Pi 5 with 8 GB or 16 GB of memory: a card, a USB stick or an SSD that boots the board straight into the model, with no operating system, in 25 KB of A64 assembly.

**For the Raspberry Pi 5 with 8 GB or 16 GB.** Qwen3-0.6B is one image for both. Qwen3-1.7B has an image for each, and so has LFM3-1.7B: the 8 GB board's is built with `RAM=8`. Boards with less memory are not catered for.

It is a port of [llm.asm](https://github.com/alesha-pro/llm.asm) by Alexey Fateev (alesha-pro), of its bare-metal system [02-baremetal-os](https://github.com/alesha-pro/llm.asm/tree/main/02-baremetal-os), to the Raspberry Pi 5 (BCM2712, four Cortex-A76 cores). The engine came by way of the A64 translation in [jpr5/llm.asm](https://github.com/jpr5/llm.asm) by Jordan Ritter. The design, the engine, the model format and the console are upstream's; what is new here is the board underneath, the drivers that read the model, the screen, the arithmetic laid out for the Cortex-A76, a second image for Qwen3-1.7B and the port for programs.

- **25,144 bytes** of code and constants for Qwen3-0.6B; 27,960 for Qwen3-1.7B.
- **164.89 tok/s** reading a prompt and **28.18 tok/s** writing the reply with Qwen3-0.6B; **55.22** and **15.65** with Qwen3-1.7B. On the 16 GB board; the 8 GB one is in the table below.
- **Every token is the reference engine's**, for both models, in QEMU and on the board.
- **8.4 seconds** from a restart to the `asm-llm>` prompt, with the model on an SSD.
- The same text on a monitor, and a second serial port with a framed protocol for programs, with a Python client, `tools/llmserial.py`.

## Benchmarks

Two Raspberry Pi 5 boards, each with four cores at 2.9 GHz, a fan and nothing on a display. The prompt is the first of upstream's five parity prompts, 34 tokens in and 64 out (33 in for LFM3).

| Board | Model | Image | Prompt, tok/s | Decode, tok/s |
| --- | --- | --- | --- | --- |
| 16 GB | Qwen3-0.6B, Q8_0 | 25,144 bytes | 164.89 | 28.18 |
| 16 GB | Qwen3-1.7B, Q4_K | 27,960 bytes | 55.22 | 15.65 |
| 16 GB | LFM3-1.7B, Q4_0 | 29,624 bytes | 96.64 | 16.10 |
| 8 GB | Qwen3-0.6B, Q8_0 | the same image | 166.74 | 27.83 |
| 8 GB | Qwen3-1.7B, Q4_K | 27,960 bytes, built with `RAM=8` | 55.54 | 14.93 |
| 8 GB | LFM3-1.7B, Q4_0 | 29,624 bytes, built with `RAM=8` | 99.66 | 16.22 |

LFM3's 16 GB row is not yet timed again since its model's file changed on 18 Dec; the 8 GB row is.

The 8 GB board reads a prompt as fast and writes the reply slower: by 1% with the 0.6B and 5% with the 1.7B; LFM3's reply is as fast on both. That is the board and not where its image puts the model: the 16 GB image's spacing, tried on the 8 GB board, is no faster there. Why the board is slower is not known. The 16 GB board's 1.7B image on the 8 GB board is 9.14 tok/s, so build the right one.

| The model read from | Rate | Qwen3-0.6B, 614 MiB | A restart to the prompt |
| --- | --- | --- | --- |
| A microSD card | 94 MiB/s | 6.7 s | about 12 s |
| A USB stick in a blue socket | 179 MiB/s | 3.4 s | 10.65 s |
| An NVMe SSD | 354 MiB/s | 1.7 s | 8.4 s |

No other engine has been timed on this board. The other prompts, the 1.7B's times and how the figures were reached are under [Speed](docs/RPI5.md#speed).

Before you rely on it:

- **Check the Pi's boot loader first.** It has to be Raspberry Pi's release of 4 Aug 2026 or later; both boards here run 2026/12/02. On an older one (2026/05/11, as the 8 GB board came) a reply now and then comes 5% slower, because each of the image's calls to the firmware can take a tenth of a second; updated, that board is steady. The check and the update are at the top of [docs/CARD.md](docs/CARD.md).
- It has run on two boards. Everything was built and tuned on a 16 GB one. An 8 GB one starts the 0.6B card, and gives the reference's tokens in all eleven checks with each model; its 1.7B image has run there through the development loader only, not started from a card, and no drive and no port for programs has run on it.
- With a fan the card runs the cores at 2.9 GHz with 0.05 V added, where Raspberry Pi's rate is 2.4 GHz. The bench's board hung three times in two days at that rate, and the cause is not known. Without a fan the image keeps to 2.4 GHz.
- It needs the Pi 5's own 27 W supply: on two others the board stopped at the first question.
- The port for programs has not been tried on the 40-pin header's pins.
- A third image, for Liquid AI's LFM3-1.7B (`make MODEL=lfm3`, 29,624 bytes), is in the tree since 18 Dec 2026. It passes its tests on the development machine and under QEMU, and on each board, with that board's image, its five prompts and six conversations give the recorded tokens (96.64 and 16.10 tok/s on the 16 GB one). Since then its model's file is in the order its kernel takes it (`.asmbin` v6: export the model again), which is timed on the 8 GB board, 99.66 and 16.22, and has not run on the 16 GB one. All of that was through the development loader only: it has not been started from a card on its own, its 4-bit kernel, its cores for a reply and its feed-forward's job are tuned for the model and nothing else is, and there is no card guide. That model has no reference engine, so its tests are of another kind; [docs/DESIGN.md](docs/DESIGN.md), D22 and section 7, say which.

## Start here

**To make a card and run it: [docs/CARD.md](docs/CARD.md).** Four steps, commands to paste.

**[docs/RPI5.md](docs/RPI5.md)** is the full guide: how it is built, running it in QEMU, the card's files, the console's commands and settings, the protocol, speed, size, and what has and has not been verified.

```bash
make BOARD=rpi5                             # the board's image
make model                                  # fetch Qwen3-0.6B and convert it
make parts                                  # fetch Raspberry Pi's device tree
make BOARD=rpi5 card CARD=/media/you/CARD   # copy it all to a mounted FAT32 card
make run                                    # or: the same program in QEMU, at a chat prompt
```

Neither the model nor Raspberry Pi's device tree is in this repository: `make model` and `make parts` fetch them from their owners and check them, and you fill the card yourself.

| | |
| --- | --- |
| [docs/CARD.md](docs/CARD.md) | Making the card, step by step |
| [docs/CARD-INTERNALS.md](docs/CARD-INTERNALS.md) | What those steps fetch, check and copy, for engineers |
| [docs/RPI5.md](docs/RPI5.md) | The guide, and below it the log of what was done and measured |
| [docs/DESIGN.md](docs/DESIGN.md) | The design, its decisions and the protocol's bytes |
| [docs/PLAN.md](docs/PLAN.md) | The plan and the eight design rules |
| [NOTICE](NOTICE) | Credits: where each file comes from, and the two projects it is built on |
| [LICENSE](LICENSE) | MIT |
| [sdcard/README.txt](sdcard/README.txt) | The sheet that goes on the card, for whoever is handed one |

## Licence and credit

MIT. Copyright (c) 2026 Timothy Ellis, Fyrby Additive Manufacturing & Engineering, and, for the work this is a port of, Copyright (c) 2026 Alexey Fateev (alesha-pro). Both notices are in [LICENSE](LICENSE); [NOTICE](NOTICE) says file by file what came from where.

The port to the Radxa ZERO 3W, [llm.asm-radxa3w](https://github.com/FyrbyAdditive/llm.asm-radxa3w), began from this repository at its fourth milestone; the two share their first ten commits.

The models, Qwen3-0.6B and Qwen3-1.7B, are Alibaba Cloud's Qwen team's, under Apache-2.0. LFM3-1.7B is Liquid AI's, under its LFM Open License v1.0, which is not a free-for-all: [NOTICE](NOTICE) has what it asks. No model's file is in this repository. The card also carries a device tree from Raspberry Pi's firmware, under its own licence; the guide lists it.
