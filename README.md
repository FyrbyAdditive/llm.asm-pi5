# llm.asm-pi5

LLM chat on a bare Raspberry Pi 5 8/16 GB over-engineered for performance but not at a loss of quality. Boots read-only (runs from RAM) from either an SD card, USB stick or SSD that boots straight into the model with no operating system, in around 25-38 KB of A64 assembly.

llm.asm-pi5 is probably the fastest way to run supported LLMs on the Raspberry Pi 5.

This is a port of [llm.asm](https://github.com/alesha-pro/llm.asm) by Alexey Fateev (alesha-pro) to the Raspberry Pi 5. The original engine came via the A64 translation in [jpr5/llm.asm](https://github.com/jpr5/llm.asm) by Jordan Ritter.

- **Tiny** 25,144 bytes for Qwen3-0.6B; 27,960 for Qwen3-1.7B and so on.
- **Crazy benchmarks** see the table below!
- **Every token is the reference engine's** for both Qwen 3 variants, LFM3, MiniCPM5 and Qwen3.5.
- **8.4 seconds** from restart to prompt with the model on SSD.
- **Optional HDMI display** costs about 1.5% of performance
- **Second serial port with a framed protocol for programs** with a Python client `tools/llmserial.py`.
## Benchmarks

These benchmarks used two Pi 5 boards running at 2.9 GHz with a matching heatsink and fan and no display connected. The prompt is the first of upstream's five parity prompts, 34 tokens in and 64 out (33 in for LFM3).

### 8 GB board

| Model | Image, bytes | Prompt, tok/s | Decode, tok/s |
| --- | --- | --- | --- |
| [LFM3-1.7B](https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF), Q4_0 | 32,104, built with `RAM=8` | 111.70 | 16.44 |
| [LFM3-1.7B with MTP](https://huggingface.co/FyrbyAdditive/LFM3-1.7B-MTP-head-edge), Q4_0 | 34,740, built with `RAM=8` | 111.37 | 23.33 |
| [MiniCPM5-1B](https://huggingface.co/openbmb/MiniCPM5-1B-GGUF), Q4_K_M | 29,724, built with `RAM=8` | 198.62 | 28.99 |
| [MiniCPM5-2B](https://huggingface.co/openbmb/MiniCPM5-2B-GGUF), Q4_K_M | 29,500, built with `RAM=8` | 72.45 | 11.41 |
| [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B), Q8_0 | 25,144, the same image on both boards | 166.74 | 27.83 |
| [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B), Q4_K | 27,960, built with `RAM=8` | 55.54 | 14.93 |
| [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B-GGUF), Q4_K_M ¹ | 29,244, built with `RAM=8` | 38.02 | 5.61 |
| [Qwen3.5-0.8B](https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF), Q4_K_M | 36,264, built with `RAM=8` | 181.28 | 21.88 |
| [Qwen3.5-0.8B](https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF), Q8_0 | 30,184, built with `RAM=8` | 174.81 | 15.10 |
| [Qwen3.5-0.8B with MTP](https://huggingface.co/unsloth/Qwen3.5-0.8B-MTP-GGUF), Q4_K_M | 38,952, built with `RAM=8` | 175.07 | 29.94 |
| [Qwen3.5-0.8B with MTP](https://huggingface.co/unsloth/Qwen3.5-0.8B-MTP-GGUF), Q8_0 | 31,496, built with `RAM=8` | 171.51 | 20.02 |
| [Qwen3.5-2B](https://huggingface.co/unsloth/Qwen3.5-2B-GGUF), Q4_K_M | 36,264, built with `RAM=8` | 86.48 | 10.38 |
| [Qwen3.5-2B with MTP](https://huggingface.co/unsloth/Qwen3.5-2B-MTP-GGUF), Q4_K_M | 38,952, built with `RAM=8` | 82.68 | 12.38 |
| [Qwen3.5-4B](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF), Q4_K_M | 36,248, built with `RAM=8` | 34.86 | 4.50 |
| [Qwen3.5-4B with MTP](https://huggingface.co/unsloth/Qwen3.5-4B-MTP-GGUF), Q4_K_M | 38,280, built with `RAM=8` | 33.60 | 6.27 |

### 16 GB board

| Model | Image, bytes | Prompt, tok/s | Decode, tok/s |
| --- | --- | --- | --- |
| [LFM3-1.7B](https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF), Q4_0 | 32,104 | 111.98 | 16.58 |
| [LFM3-1.7B with MTP](https://huggingface.co/FyrbyAdditive/LFM3-1.7B-MTP-head-edge), Q4_0 | 34,740 | 111.60 | 24.03 |
| [MiniCPM5-1B](https://huggingface.co/openbmb/MiniCPM5-1B-GGUF), Q4_K_M | 29,724 | 197.85 | 28.95 |
| [MiniCPM5-2B](https://huggingface.co/openbmb/MiniCPM5-2B-GGUF), Q4_K_M | 29,500 | 72.13 | 11.41 |
| [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B), Q8_0 | 25,144 | 164.89 | 28.18 |
| [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B), Q4_K | 27,960 | 55.22 | 15.65 |
| [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B-GGUF), Q4_K_M | 29,164 | 36.73 | 6.02 |
| [Qwen3.5-0.8B](https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF), Q4_K_M | 36,264 | 180.85 | 21.67 |
| [Qwen3.5-0.8B](https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF), Q8_0 | 30,184 | 174.45 | 15.04 |
| [Qwen3.5-0.8B with MTP](https://huggingface.co/unsloth/Qwen3.5-0.8B-MTP-GGUF), Q4_K_M | 38,952 | 176.00 | 29.75 |
| [Qwen3.5-0.8B with MTP](https://huggingface.co/unsloth/Qwen3.5-0.8B-MTP-GGUF), Q8_0 | 31,496 | 169.87 | 19.89 |
| [Qwen3.5-2B](https://huggingface.co/unsloth/Qwen3.5-2B-GGUF), Q4_K_M | 36,264 | 85.64 | 10.34 |
| [Qwen3.5-2B with MTP](https://huggingface.co/unsloth/Qwen3.5-2B-MTP-GGUF), Q4_K_M | 38,952 | 82.72 | 12.47 |
| [Qwen3.5-4B](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF), Q4_K_M | 36,248 | 34.62 | 4.74 |
| [Qwen3.5-4B with MTP](https://huggingface.co/unsloth/Qwen3.5-4B-MTP-GGUF), Q4_K_M | 38,280 | 33.49 | 6.57 |

¹ The 8 GB board's supply (a Pi5-5V5APD with its jumper attached, on a 60 W PSU of its own, as the 16 GB board has) sagged once under Qwen3-4B: the firmware reported an under-voltage after one of four runs of a 711-token prompt (36.66 tok/s that time, 36.78 with the flag clear). The row's own prompt showed none in the four runs where the flag was read.

Note that running a build built for a different board will lead to a performance loss at best, e.g. the 16 GB board's 1.7B image on the 8 GB board is 9.14 tok/s. At worst various 16 GB builds will just not run on the 8 GB model, so be sure to build the right one.

| The model read from | Rate | Qwen3-0.6B, 614 MiB | A restart to the prompt |
| --- | --- | --- | --- |
| A microSD card | 94 MiB/s | 6.7 s | about 12 s |
| A USB stick in a blue socket | 179 MiB/s | 3.4 s | 10.65 s |
| An NVMe SSD | 354 MiB/s | 1.7 s | 8.4 s |

Using faster storage is pointless outside of the initial boot as it is not used after that. The other prompts, the 1.7B's times and how the figures were reached are under [Speed](docs/RPI5.md#speed).

Before you rely on it:

- **Check the Pi's boot loader is updated first.** Due to a bug in older versions where slow temperature sensor readings can rob up to 5% of performance the 4 Aug 2026 or later update is needed. The check and the update are at the top of [docs/CARD.md](docs/CARD.md).
- **Everything built and tuned separately for 8 GB and 16 GB devices.**
- **With the official fan and heatsink added it will auto-magically overclock to 2.9 GHz.** This may or may not be a warranty issue and is on you to work out. Without a fan the image stays at 2.4 GHz.
- **It needs a proper Pi 5 compatible power supply.**
- **LFM3-1.7B, MiniCPM5 and the 8 GB build of Qwen3-1.7B** not started from an SSD but probably work.
- **MiniCPM5-1B and MiniCPM5-2B** on the 16 GB board have only been timed through the development loader, not yet started from a card.
- **Qwen3.5-0.8B** (`MODEL=q35-0.8b`) starts from a card on the 8 GB board; on the 16 GB board it has only been run through the development loader, with the model on a USB stick.
- **Qwen3.5-2B and Qwen3.5-4B** (`MODEL=q35-2b`, `q35-4b`) have only been run through the development loader, with the model on a USB stick (16 GB) or a card (8 GB): not yet started from a card.
- **LFM3 with MTP** (`MODEL=lfm3-mtp`) is LFM3-1.7B with a head of this project's own training that guesses the next tokens. The replies are the plain image's, token for token; only the speed differs. The image runs the head's version 2.3. Over the log's five prompts and six conversations a reply is written at 28.28 tok/s on the 16 GB board against the plain image's 18.53, and at 27.43 against 17.99 on the 8 GB one; a prompt is read 0.3% slower (the log, 25 Dec 2026). It starts from a card on the 8 GB board; on the 16 GB board it has only been run through the development loader, with the model on a USB stick. The head is published at [FyrbyAdditive/LFM3-1.7B-MTP-head-edge](https://huggingface.co/FyrbyAdditive/LFM3-1.7B-MTP-head-edge); `make MODEL=lfm3-mtp model` fetches its files from there.
- **Qwen3.5 with MTP** (`MODEL=q35-0.8b-mtp`, `q35-2b-mtp`, `q35-4b-mtp`) is a separate model file with a head that guesses the next tokens. Replies are written faster, most of all thinking and code (the 2B's thinking prompt at 18.15 tok/s against 10.93), and a prompt is read slower. It is not the plain file made faster: its replies differ. In some languages it is slower than the plain image, Polish on the 0.8B and the 2B for one. The figures by language are under [Speed](docs/RPI5.md#speed).
- **[Qwen3.5-0.8B](https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF), Q8_0** (`MODEL=q35-0.8b-q8`) is a separate model file of 8-bit weights, half as large again as the Q4_K_M one, and its replies differ. It has only been run through the development loader, with the model on a USB stick (16 GB) or a card (8 GB).
- **[Qwen3.5-0.8B with MTP](https://huggingface.co/unsloth/Qwen3.5-0.8B-MTP-GGUF), Q8_0** (`MODEL=q35-0.8b-mtp-q8`) is that 8-bit file with the head added, a separate model file again. Here the replies are the same as the Q8_0 image's, token for token: only the speed differs, a reply written faster and a prompt read slower. It has only been run through the development loader, with the model on a USB stick (16 GB) or a card (8 GB).
- **[Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B-GGUF), Q4_K_M** (`MODEL=4b`) has only been run through the development loader, with the model file on a USB stick (16 GB) or a card (8 GB), and nothing in it is tuned yet.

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

The models, Qwen3-0.6B, Qwen3-1.7B and Qwen3-4B, are Alibaba Cloud's Qwen team's, under Apache-2.0, and so are Qwen3.5-0.8B, Qwen3.5-2B and Qwen3.5-4B, whose 4-bit files are unsloth's, under the same licence. MiniCPM5-1B and MiniCPM5-2B are OpenBMB's, under Apache-2.0. LFM3-1.7B is Liquid AI's, under its LFM Open License v1.0, which is not a free-for-all: [NOTICE](NOTICE) has what it asks. The head for LFM3 is this project's, a derivative of that model under the same licence. No model's file is in this repository. The card also carries a device tree from Raspberry Pi's firmware, under its own licence; the guide lists it.
