llm.asm-pi: LFM3 chat on a Raspberry Pi 5, on bare metal
=========================================================

This card boots a Raspberry Pi 5 straight into a chat with Liquid AI's
LFM3-1.7B language model. There is no operating system on it. The program
that runs the model is 32 KB of AArch64 assembly on the Pi's four Cortex-A76
cores. The same files work from a USB stick, with the program built for that.

The model is not this project's and has its own licence: see the end of this
sheet before you copy the card or hand it on.

What you need
-------------
- A Raspberry Pi 5 with 8 GB or 16 GB of memory, its own 27 W power supply
  and a heat sink. Each has a program of its own (RAM=8 builds the 8 GB
  board's); it was built and measured on one board of each. On two other
  supplies the 16 GB board stopped at the first question.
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
    llm.asm-pi | LFM3 on bare metal, pure A64 assembly
    cores : 4 online of 4
  ...
  asm-llm>

The line "model :" reads 1073 MiB, 24 layers. Type a message and press
Enter. Commands:

  /clear     start a new conversation
  /think     let the model reason before it answers;  /nothink  turns it off
  /bench     a fixed prompt, with the speed printed
  /bigger    the screen's text a size larger;  /smaller  a size smaller
  /reboot    restart        /halt   stop; then it is safe to cut the power
  /help      this list

After each reply two lines show the speed. On the boards it was measured on,
at 2.9 GHz, it reads a prompt at about 110 tokens a second and writes the
reply at about 16.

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
  model.asmbin           LFM3-1.7B by Liquid AI, Inc., under the LFM Open
                         License v1.0. THIS FILE IS CHANGED: it is not the
                         one Liquid AI publishes. It was made from Liquid
                         AI's file of 4-bit weights
                         (LFM3-1.7B-QAD-Q4_0.gguf, at
                         huggingface.co/LiquidAI/LFM3-1.7B-GGUF) by this
                         project's tools/lfm3_export.py: the same weights,
                         every one, laid out for this program, with a table
                         added that the program would otherwise compute.
                         If the card was made for the program with the head
                         (MODEL=lfm3-mtp; "model :" then reads 1116 MiB),
                         the file also has, after the model, a head that
                         guesses the next tokens: made by this project by
                         training on LFM3-1.7B, begun in part from copies of
                         the model's last layer, its numbers rounded to 4
                         bits.
                         As this project reads the licence the head is a
                         Derivative Work of LFM3-1.7B, under the same
                         licence. It changes how fast a reply is written
                         and no word of it.
  MODEL-LICENSE.txt      the LFM Open License v1.0, as Liquid AI publishes
                         it. It covers model.asmbin and goes with every copy
                         of it.
  bcm2712-rpi-5-b.dtb    the board's description, from Raspberry Pi's
                         firmware, built from its Linux kernel's sources
                         (GPL-2.0).
  config.txt             settings for the Pi's own boot loader.
  cmdline.txt            the settings above.
  README.txt             this sheet.

The Pi's boot loader is in the board, not on this card.

If you copy this card or hand it on: MODEL-LICENSE.txt and this sheet go with
model.asmbin.

Commercial use of the model: the licence's section 5 gives none to a company
whose yearly revenue is ten million US dollars or more, counted together
with the companies that control it or that it controls. Below that sum, and
for use that is not commercial, the licence allows it. This is the project's
reading and not legal advice: the licence's own words decide, and Liquid AI
is the one to ask.

One thing on this card is faster than Raspberry Pi ships: with a fan turning,
the cores run at 2.9 GHz with 0.05 V added, where the Pi's own rate is
2.4 GHz. That was tried on two boards, one of which hung three times in two
days at that rate; a hang is ended by a restart within 16 seconds. On another
board it may not hold: replies that turn to nonsense, or stops, are the sign.
In config.txt make the line arm_freq=2800, or delete the lines arm_freq,
initial_turbo and over_voltage_delta for the Pi's own rate. Nothing here is
written to the Pi itself: take the card out and the Pi is as it was.
