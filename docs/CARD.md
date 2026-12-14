# Make the card

What the steps do and what was measured: [RPI5.md](RPI5.md).

## You need

- A Raspberry Pi 5 with its 27 W supply and a heat sink (the bench board: 16 GB). Tested on boot loader release 2026/12/02; 2025/03/10 behaves the same.
- A microSD card of 1 GB or more, formatted FAT32 (one partition).
- A Raspberry Pi Debug Probe, or any 3.3 V serial adapter that fits the 3-pin debug connector.
- Optional: a four-wire fan on the Pi's fan connector, such as Raspberry Pi's Active Cooler. With one the cores run at 2.9 GHz, without at 2.4 GHz; the banner's `clock :` line says which.
- Optional: a monitor on HDMI0, the socket next to USB-C power (tested at 1920 x 1080).
- A 64-bit Arm computer with Linux, `make` and `binutils`.
- `model.asmbin`: Qwen3-0.6B Q8_0 written by llm.asm's `scripts/export_weights.py`, 643,469,504 bytes, SHA-256 `14dc92c18dfd4182be6627558f716b9e7c5ebf9bc657b0ff700304e5a6502796`.
- `bcm2712-rpi-5-b.dtb` from [Raspberry Pi's firmware](https://github.com/raspberrypi/firmware/tree/master/boot).

## 1. Build

```bash
make BOARD=rpi5
```

It ends with:

```text
25080 build/rpi5/image.img
```

Or, for an image with no screen (serial only; a monitor that is plugged in stays dark):

```bash
make BOARD=rpi5 DISPLAY=0
```

It ends with:

```text
23232 build/rpi5-noscreen/image.img
```

Or, for an image that reads the model from a USB stick in place of the card (the card still starts the board):

```bash
make BOARD=rpi5 DISK=usb
```

It ends with:

```text
26828 build/rpi5-usb/image.img
```

## 2. Copy the files

Card in the reader, mounted. With its mount point in place of `/media/you/CARD`:

```bash
tools/mksd.sh /media/you/CARD bcm2712-rpi-5-b.dtb model.asmbin
```

For the image with no screen:

```bash
IMAGE=build/rpi5-noscreen/image.img tools/mksd.sh /media/you/CARD bcm2712-rpi-5-b.dtb model.asmbin
```

For the image that reads a USB stick, the model goes on the stick (one FAT32 volume, mounted here at `/media/you/STICK`), not on the card:

```bash
IMAGE=build/rpi5-usb/image.img tools/mksd.sh /media/you/CARD bcm2712-rpi-5-b.dtb
cp model.asmbin /media/you/STICK/model.asmbin
sync
```

The stick goes straight into one of the Pi's USB sockets, no hub (tried: one blue socket, 3.4 s for the model, and one black, 16 s).

The card then holds `kernel_2712.img`, `config.txt`, `cmdline.txt`, `bcm2712-rpi-5-b.dtb` and `model.asmbin` (the stick's image: no `model.asmbin`). Unmount it before you take it out.

## 3. Boot

Debug Probe on the Pi's 3-pin connector (between the two micro-HDMI sockets), then:

```bash
picocom -b 115200 /dev/ttyACM0
```

Card in the Pi, power on. After Raspberry Pi's own boot text, about 18 seconds from power:

```text
==============================================================
  llm.asm-pi | Qwen3 on bare metal, pure A64 assembly
```

and then the prompt, `asm-llm>`. Type a question and press Enter. `/help` lists the commands. Ctrl-A then Ctrl-X leaves picocom.

A monitor shows the same text. It has to be connected, switched on and set to that input before the Pi is powered; typing is on the serial line only.

## 4. Faster start (optional)

Takes about 5 seconds off every power-on and 0.8 seconds off every restart. It changes settings kept in the Pi itself, not on the card, so it is done once for each Pi.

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

What you give up: holding Shift at power-on to install an operating system over the network, and the Pi's own boot text on the serial line: nothing is printed before the banner. To undo it, do the same with `BOOT_UART=1`, `NET_INSTALL_AT_POWER_ON=1` and without the `NET_INSTALL_ENABLED` line.

## 5. Options (optional)

They go in `cmdline.txt` on the card: one line, `key=value`, spaces between. The card ships with `threads=4`. For example:

```text
threads=4 max_tokens=256 temp=0.7
```

The Pi reads the file when it starts, so power it again after a change.

| Option | Default | What it does |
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
| `llm_port=frames`, `text` or `off` | `frames` | The second serial port, on the 40-pin header: `frames` for programs ([DESIGN.md](DESIGN.md)), `text` for a second console, `off` to leave it alone. Not yet tried on the Pi's header pins |
| `llm_baud=N` | 115200 | That port's speed |
| `scale=N` | by the display | The screen's text at N times the font's size, 1 to 8. From 3 up there are fewer columns and lines: as many as fit. `/bigger` and `/smaller` at the prompt change it while it runs, and clear the screen. Not in an image built with `DISPLAY=0` |

A key that is not in the table is ignored.

## If it does not work

| You see | Do |
| --- | --- |
| Nothing at all | Probe on the 3-pin connector, not the 40-pin header? `ls /dev/ttyACM* /dev/ttyUSB*` shows its name. |
| Raspberry Pi's boot text, then nothing; or nothing at all after step 4 | `kernel_2712.img` and `bcm2712-rpi-5-b.dtb` on the card, in the first partition? After step 4 the Pi prints nothing of its own: set `BOOT_UART=1` to see its text. |
| Text on the serial line, a black screen | The monitor was not there when the Pi was powered (a KVM switch pointing elsewhere counts as not there). Power the Pi again with the monitor on its input. |
| With a fan: replies that turn to nonsense or stop part-way | This Pi does not hold 2.9 GHz. On the card, in `config.txt`, make it `arm_freq=2800`. If that does not help, delete the `arm_freq`, `initial_turbo` and `over_voltage_delta` lines. |
| The Pi stops answering, then starts again by itself | It hung, and its watchdog restarted it. With a fan: as the row above. |
| `fatal: no model (model.asmbin on the card)` | The file is missing, misnamed, or the partition is not FAT32. Copy it again. |
