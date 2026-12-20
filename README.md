# llm.asm-pi5

LLM chat on a bare Raspberry Pi 5 8/16 GB over-engineered for performance but not at a loss of quality. Supports booting read-only (runs from RAM) from either an SD card, USB stick or SSD that boots straight into the model with no operating system, in around 25 KB of A64 assembly.

This is a port of [llm.asm](https://github.com/alesha-pro/llm.asm) by Alexey Fateev (alesha-pro) to the Raspberry Pi 5 (BCM2712, four Cortex-A76 cores). The engine came via the A64 translation in [jpr5/llm.asm](https://github.com/jpr5/llm.asm) by Jordan Ritter. The design, the engine, the model format and the console are upstream's; what is new here is the board underneath, the drivers that read the model, the screen, the arithmetic laid out for the Cortex-A76, a second image for Qwen3-1.7B and the port for programs.

- **25,144 bytes** of code and constants for Qwen3-0.6B; 27,960 for Qwen3-1.7B.
- **164.89 tok/s** reading a prompt and **28.18 tok/s** writing the reply with Qwen3-0.6B; **55.22** and **15.65** with Qwen3-1.7B. On the 16 GB board; the 8 GB one is in the table below.
- **Every token is the reference engine's**, for both models, in QEMU and on the board.
- **8.4 seconds** from a restart to the `asm-llm>` prompt, with the model on an SSD.
- The same text on a monitor, and a second serial port with a framed protocol for programs, with a Python client, `tools/llmserial.py`.
## Benchmarks

Two Pi 5 boards running at 2.9 GHz with a matching heatsink and fan and no display connected. The prompt is the first of upstream's five parity prompts, 34 tokens in and 64 out (33 in for LFM3).

| Board | Model | Image | Prompt, tok/s | Decode, tok/s |
| --- | --- | --- | --- | --- |
| 16 GB | Qwen3-0.6B, Q8_0 | 25,144 bytes | 164.89 | 28.18 |
| 16 GB | Qwen3-1.7B, Q4_K | 27,960 bytes | 55.22 | 15.65 |
| 16 GB | LFM3-1.7B, Q4_0 | 32,200 bytes | 99.42 | 16.27 |
| 8 GB | Qwen3-0.6B, Q8_0 | the same image | 166.74 | 27.83 |
| 8 GB | Qwen3-1.7B, Q4_K | 27,960 bytes, built with `RAM=8` | 55.54 | 14.93 |
| 8 GB | LFM3-1.7B, Q4_0 | 32,200 bytes, built with `RAM=8` | 111.65 | 16.41 |

The 8 GB board reads prompts as fast and writes replies slower, by 1% with the 0.6B and 5% with the 1.7B; LFM3's reply is as fast on both. That is the board and not where its image puts the model, the 16 GB image's spacing on the 8 GB board is no faster there. The 16 GB board's 1.7B image on the 8 GB board is 9.14 tok/s, so build the right one.

| The model read from | Rate | Qwen3-0.6B, 614 MiB | A restart to the prompt |
| --- | --- | --- | --- |
| A microSD card | 94 MiB/s | 6.7 s | about 12 s |
| A USB stick in a blue socket | 179 MiB/s | 3.4 s | 10.65 s |
| An NVMe SSD | 354 MiB/s | 1.7 s | 8.4 s |

No other engine has been timed on this board. The other prompts, the 1.7B's times and how the figures were reached are under [Speed](docs/RPI5.md#speed).

Before you rely on it:

- **Check the Pi's boot loader first.** It has to be Raspberry Pi's release of 4 Aug 2026 or later. On an older board (version 2026/05/11) a certain sensors response often spiked up to 5% slower affecting performance. The check and the update are at the top of [docs/CARD.md](docs/CARD.md).
- Everything has been built and tuned on both 8 GB and 16 GB devices. An 8 GB one starts the 0.6B card and gives the reference's tokens in all eleven checks with each model. Its 1.7B image has run there through the development loader only, not started from a card, and no drive and no port for programs has run on it.
- With a fan the card runs the cores at 2.9 GHz with 0.05 V added, where Raspberry Pi's rate is 2.4 GHz. This may or may not be a warranty issue and is on you to work out. Without a fan the image keeps to 2.4 GHz.
- It needs a proper, Pi 5 compatible power supply.
- The port for programs has not been tried on the 40-pin header's pins.
- A third image, for Liquid AI's LFM3-1.7B (`make MODEL=lfm3`, 32,200 bytes), is in the tree since 18 Dec 2026. Since 20 Dec 2026 its arithmetic is llama.cpp's: on the development machine every logit of its five prompts and six conversations is llama.cpp's bit for bit, and on the 8 GB board its image gives llama.cpp's tokens in all eleven (111.65 and 16.41 tok/s). The 16 GB board has not run this image yet; its row above is the image before it. Its model's file is `.asmbin` v7 since then: one exported before has to be exported again. The image before it started by itself from a card on both boards, with a screen on both, and on the 16 GB one from a USB stick ([docs/CARD.md](docs/CARD.md), "Other ways"); this one has not been started that way yet, and none from an SSD. Its 4-bit kernel, its cores for a reply, its feed-forward's job and the places of its copies are tuned for the model and nothing else is. Its reference is one build of llama.cpp on the vendor's file; [docs/DESIGN.md](docs/DESIGN.md), D26 and section 7, say which and what that ties it to.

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
