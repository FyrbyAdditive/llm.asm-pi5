llm.asm-pi: Qwen3 chat on a Raspberry Pi 5, on bare metal
==========================================================

This card boots a Raspberry Pi 5 straight into a chat with a Qwen3 language
model: Qwen3-0.6B, or Qwen3-1.7B or Qwen3-4B if the card was made for it.
There is no operating system on it. The program that runs the model is 25 to
29 KB of AArch64 assembly on the Pi's four Cortex-A76 cores. The same files
work from a USB stick or an NVMe drive, with the program built for that.

What you need
-------------
- A Raspberry Pi 5 with 8 GB or 16 GB of memory, its own 27 W power supply
  and a heat sink. It was built and measured on a 16 GB board and checked
  on an 8 GB one; Qwen3-1.7B has a program for each (RAM=8 builds the
  8 GB board's). Qwen3-4B needs the 16 GB board. On two other supplies
  the 16 GB board stopped at the first question.
- The Pi's boot loader dated 4 Aug 2026 or later. With a monitor and no
  card in, the top of the screen gives its date. On an older one a reply
  now and then comes slower; Raspberry Pi Imager has a card that updates it.
- A Raspberry Pi Debug Probe, or another 3.3 V USB serial adapter, on the
  Pi's 3-pin debug connector between the two micro-HDMI sockets. Not on the
  40-pin header.
- Optional: a four-wire fan on the Pi's fan connector. With one the cores run
  at 2.9 GHz, without at 2.4 GHz.
- Optional: a monitor on HDMI0, the socket next to the power socket. It shows
  what the serial console shows; typing is on the serial line only.

Terminal settings: 115200 baud, 8 data bits, no parity, 1 stop bit, no flow
control. For example:  picocom -b 115200 /dev/ttyACM0

Use
---
Put the card in, connect the serial adapter, power the Pi. The model is read
first, with nothing printed. After some seconds:

  ==============================================================
    llm.asm-pi | Qwen3 on bare metal, pure A64 assembly
    cores : 4 online of 4
  ...
  asm-llm>

The line "model :" reads 613 MiB for Qwen3-0.6B, 1081 MiB for Qwen3-1.7B
and 2389 MiB for Qwen3-4B.
Type a message and press Enter. Commands:

  /clear     start a new conversation
  /think     let the model reason before it answers;  /nothink  turns it off
  /bench     a fixed prompt, with the speed printed
  /bigger    the screen's text a size larger;  /smaller  a size smaller
  /reboot    restart        /halt   stop; then it is safe to cut the power
  /help      this list

After each reply two lines show the speed. On the board it was measured on, at
2.9 GHz, Qwen3-0.6B reads a prompt at about 165 tokens a second and writes
the reply at about 28; Qwen3-1.7B at about 55 and 15. Qwen3-4B has not
been measured.

Settings
--------
The file cmdline.txt on this card is one line of words, for example:
  threads=4 max_tokens=256 temp=0.7 seed=7
Known words: prompt= max_tokens= ctx= threads= think= temp= topp= seed=
raw= single_turn= print_tokens= shutdown= scale= llm_port= llm_baud=. Keep
it one line of plain text. The Pi reads it when it starts.

A port for programs
-------------------
There is a second serial port, for programs instead of people: on the 40-pin
header, pin 8 is the Pi's transmit, pin 10 its receive and pin 6 ground, at
115200 baud and 3.3 V. It does not speak text but frames with a checksum;
tools/llmserial.py in the project's repository is a client for it
("llmserial.py /dev/ttyUSB0 chat"). It has not yet been tried on those pins.
Add llm_port=off to cmdline.txt to leave them alone.

What is on the card, and whose it is
------------------------------------
  kernel_2712.img        llm.asm-pi, the program, by Timothy Ellis, Fyrby
                         Additive Manufacturing & Engineering. It is a port
                         of llm.asm by Alexey Fateev (alesha-pro),
                         github.com/alesha-pro/llm.asm, by way of the A64
                         translation of it by Jordan Ritter,
                         github.com/jpr5/llm.asm. MIT licence.
  LICENSE.txt            that licence, with both copyright notices.
  model.asmbin           Qwen3-0.6B, Qwen3-1.7B or Qwen3-4B by Alibaba
                         Cloud's Qwen team, Apache-2.0 licence, weights
                         rounded to 8 or 4 bits and repacked (Qwen3-4B: the
                         Qwen team's own 4-bit file, repacked, a changed
                         copy of it).
  bcm2712-rpi-5-b.dtb    the board's description, from Raspberry Pi's
                         firmware, built from its Linux kernel's sources
                         (GPL-2.0).
  config.txt             settings for the Pi's own boot loader.
  cmdline.txt            the settings above.
  README.txt             this sheet.

The Pi's boot loader is in the board, not on this card.

One thing on this card is faster than Raspberry Pi ships: with a fan turning,
the cores run at 2.9 GHz with 0.05 V added, where the Pi's own rate is
2.4 GHz. That was tried on one board, which hung three times in two days at
that rate; a hang is ended by a restart within 16 seconds. On another board
it may not hold: replies that turn to nonsense, or stops, are the sign. In
config.txt make the line arm_freq=2800, or delete the lines arm_freq,
initial_turbo and over_voltage_delta for the Pi's own rate. Nothing here is
written to the Pi itself: take the card out and the Pi is as it was.
