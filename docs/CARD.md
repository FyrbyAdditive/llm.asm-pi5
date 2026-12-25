# Make the card

For a Raspberry Pi 5 with 8 GB or 16 GB. About ten minutes, most of it one download. What the commands do: [CARD-INTERNALS.md](CARD-INTERNALS.md).

## You need

- A Raspberry Pi 5 with **8 GB or 16 GB**, its **27 W** power supply and a heat sink.
- The Pi's boot loader dated **4 Aug 2026 or later**. Check it before anything else: see below.
- A microSD card, 1 GB or more, formatted FAT32 with one partition. Raspberry Pi Imager's "Erase" does that.
- A Raspberry Pi Debug Probe, or any 3.3 V USB serial adapter that fits the Pi's 3-pin debug connector.
- A 64-bit Arm computer with Ubuntu 24.04 or a recent Debian, and 3 GB free.
- Optional: a four-wire fan on the Pi's fan connector, such as Raspberry Pi's Active Cooler. With one the cores run at 2.9 GHz, without at 2.4 GHz.
- Optional: a monitor on HDMI0, the socket next to the USB-C power socket.

## First: check the Pi's boot loader

Power the Pi with a monitor and no card: the top of the screen gives the boot loader's date. Or, on the Pi under Raspberry Pi OS:

```bash
sudo rpi-eeprom-update
```

`CURRENT` has to be 4 Aug 2026 or later. If it is older, update it and restart:

```bash
sudo rpi-eeprom-update -a
sudo reboot
```

With no Raspberry Pi OS: in Raspberry Pi Imager choose Raspberry Pi 5, then Misc utility images, Bootloader, SD Card Boot; start the Pi once from that card, wait for a green screen, and format the card again for step 2.

## 1. Build

In a clone of this repository:

```bash
sudo apt install git make binutils clang python3 python3-numpy curl picocom
make BOARD=rpi5
make model
make parts
```

The first `make` ends with:

```text
25144 build/rpi5/image.img
```

and the last with:

```text
build/parts/bcm2712-rpi-5-b.dtb: OK
```

If a download stops, run the same command again. It carries on where it stopped.

## 2. Fill the card

Card in the reader. `lsblk -o NAME,FSTYPE,SIZE,MOUNTPOINTS` shows where it is mounted, for example `/media/you/CARD`. With that in place of `/media/you/CARD`:

```bash
make BOARD=rpi5 card CARD=/media/you/CARD
```

It lists the card's seven files: `kernel_2712.img`, `config.txt`, `cmdline.txt`, `bcm2712-rpi-5-b.dtb`, `model.asmbin`, `README.txt` and `LICENSE.txt`. Eject the card before you take it out.

## 3. Connect the adapter

The Debug Probe's cable goes on the Pi's 3-pin connector, between the two micro-HDMI sockets. **Not on the 40-pin header.**

```bash
picocom -b 115200 /dev/ttyACM0
```

## 4. Boot

Card in the Pi, power on. After Raspberry Pi's own boot text, about 18 seconds from power:

```text
==============================================================
  llm.asm-pi | Qwen3 on bare metal, pure A64 assembly
  cores : 4 online of 4
  clock : 2900 MHz
  arena : 9539 MiB
  model : 613 MiB, 28 layers, ctx=2048
==============================================================

asm-llm>
```

Type a question and press Enter. `/help` lists the commands. `/halt` before you unplug. Ctrl-A then Ctrl-X leaves picocom.

A monitor shows the same text. It has to be connected, switched on and set to that input before the Pi is powered. Typing is on the serial line only.

## Other ways

Each row replaces the `make BOARD=rpi5` of step 1 and the `make ... card` of step 2; the volume is one FAT32 partition, as the card is.

| For | Step 1 | Step 2 |
| --- | --- | --- |
| A USB stick in a blue socket, no card | `make BOARD=rpi5 DISK=usb` | `make BOARD=rpi5 DISK=usb card CARD=/media/you/STICK` |
| An NVMe SSD on the PCIe connector, no card | `make BOARD=rpi5 DISK=nvme` | `make BOARD=rpi5 DISK=nvme card CARD=/media/you/SSD` |
| No screen: serial only, a monitor stays dark | `make BOARD=rpi5 DISPLAY=0` | `make BOARD=rpi5 DISPLAY=0 card CARD=/media/you/CARD` |
| A USB keyboard to type on, Swedish layout (`us`, `uk` and `es` are the others); a card only | `make BOARD=rpi5 KBD=se` | `make BOARD=rpi5 KBD=se card CARD=/media/you/CARD` |
| Qwen3-1.7B, on a 16 GB Pi; a card of 2 GB or more and 6 GB free | `make BOARD=rpi5 MODEL=1.7b` and `make MODEL=1.7b model` | `make BOARD=rpi5 MODEL=1.7b card CARD=/media/you/CARD` |
| Qwen3-1.7B, on an 8 GB Pi; the same card and space | `make BOARD=rpi5 MODEL=1.7b RAM=8` and `make MODEL=1.7b model` | `make BOARD=rpi5 MODEL=1.7b RAM=8 card CARD=/media/you/CARD` |
| LFM3-1.7B, on a 16 GB Pi; a card of 2 GB or more and 3 GB free | `make BOARD=rpi5 MODEL=lfm3` and `make MODEL=lfm3 model` | `make BOARD=rpi5 MODEL=lfm3 card CARD=/media/you/CARD` |
| LFM3-1.7B, on an 8 GB Pi; the same card and space | `make BOARD=rpi5 MODEL=lfm3 RAM=8` and `make MODEL=lfm3 model` | `make BOARD=rpi5 MODEL=lfm3 RAM=8 card CARD=/media/you/CARD` |
| MiniCPM5-1B, on an 8 GB Pi; a card of 1 GB or more and 2 GB free | `make BOARD=rpi5 MODEL=cpm5-1b RAM=8` and `make MODEL=cpm5-1b model` | `make BOARD=rpi5 MODEL=cpm5-1b RAM=8 card CARD=/media/you/CARD` |
| MiniCPM5-2B, on an 8 GB Pi; a card of 2 GB or more and 4 GB free | `make BOARD=rpi5 MODEL=cpm5-2b RAM=8` and `make MODEL=cpm5-2b model` | `make BOARD=rpi5 MODEL=cpm5-2b RAM=8 card CARD=/media/you/CARD` |
| Qwen3-4B, on a 16 GB Pi; a card of 4 GB or more and 6 GB free | `make BOARD=rpi5 MODEL=4b` and `make MODEL=4b model` | `make BOARD=rpi5 MODEL=4b card CARD=/media/you/CARD` |

`DISK=`, `DISPLAY=0` and `MODEL=` go together in one command; `RAM=8` goes with `MODEL=1.7b`, `MODEL=lfm3`, `MODEL=cpm5-1b` or `MODEL=cpm5-2b`. The SSD is filled in a USB enclosure on the computer.

With LFM3 the banner reads `LFM3 on bare metal` and `model : 1073 MiB, 24 layers`, and the prompt comes about 19 seconds after a restart. It has been started from a card and from a stick on both Pis, not from an SSD. An LFM3 card has eight files: its `README.txt` is that model's own, and `MODEL-LICENSE.txt` is Liquid AI's LFM Open License v1.0, which goes with the card if you hand it on ([NOTICE](../NOTICE)).

With MiniCPM5 the banner reads `MiniCPM5 on bare metal` and `model : 665 MiB, 24 layers` (the 2B: `1498 MiB, 42 layers`), and the prompt comes about 14 seconds after a restart (the 2B: 23). Both have been started from a card and from a stick on the 8 GB Pi, not from an SSD. For a 16 GB Pi leave `RAM=8` out; both images have been started there from a stick (`DISK=usb`) and not yet from a card. A MiniCPM5 card's `README.txt` is that model's own.

With Qwen3-4B the banner reads `Qwen3 on bare metal` and `model : 2389 MiB, 36 layers`. The `RAM=8` build has been started from a card on an 8 GB Pi; this one, for a 16 GB Pi, has been started from a stick (`DISK=usb`) and not yet from a card.

## If it does not work

| You see | Do |
| --- | --- |
| Nothing at all | Probe on the 3-pin connector, not the 40-pin header? `ls /dev/ttyACM* /dev/ttyUSB*` shows its name. |
| Raspberry Pi's boot text, then nothing | `kernel_2712.img` and `bcm2712-rpi-5-b.dtb` on the card, in the first partition? Do step 2 again. |
| Text on the serial line, a black screen | The monitor was not there when the Pi was powered. A KVM switch pointing elsewhere counts as not there. Power the Pi again with the monitor on its input. |
| `fatal: no model (model.asmbin on the card)` | The file is missing, or the partition is not FAT32. Do step 2 again. |
| `fatal: not a complete .asmbin ... model` | The file is the other model's, or was cut short. Do step 2 again with the same `MODEL=` as step 1. |
| The Pi stops at the first question, every time; its light turns red | The power supply does not hold four cores at full load. Use the Pi 5's own 27 W supply. |
| With a fan: replies that turn to nonsense or stop part-way | See the note below. |
| The Pi stops answering, then starts again by itself | It hung, and its watchdog restarted it. With a fan: see the note below. |
| A reply now and then a twentieth slower than the last | The Pi's boot loader is older than 4 Aug 2026. Update it: the top of this page. |
| Qwen3-1.7B or LFM3 on an 8 GB Pi at about 9 or 11 tok/s, and `arena : 4096 MiB` in the banner | The card has the 16 GB Pi's image. Do steps 1 and 2 again with `RAM=8`. |
| `make` says a file is `FAILED` | Delete the file the message names and run the command again. |

**Note.** With a fan the card runs the cores faster than Raspberry Pi sets them, tested on one board. A board that cannot keep up fails as in those two rows. On the card, in `config.txt`, make it `arm_freq=2800`; if that does not help, delete the `arm_freq`, `initial_turbo` and `over_voltage_delta` lines. Nothing is written to the Pi: take the card out and it is as it was. [CARD-INTERNALS.md](CARD-INTERNALS.md) has the settings.

Options are one line in `cmdline.txt` on the card; `README.txt` beside it names them and [RPI5.md](RPI5.md#settings) explains them. Credits and licence: [README.md](../README.md).
