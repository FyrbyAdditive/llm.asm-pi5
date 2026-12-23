#!/bin/sh
# mksd.sh: copy the card's files into a mounted FAT volume. It copies files
# and nothing else: it never opens a device, formats or partitions.
# With them go the sheet for whoever is handed the card, sdcard/README.txt,
# and the licence as LICENSE.txt (docs/DESIGN.md, D19). A model with terms of
# its own has its own sheet and takes them with it (D25).
#
#   [IMAGE=file] [SHEET=file TERMS=file] tools/mksd.sh MOUNTPOINT DTB [MODEL]
#
# MOUNTPOINT  where the card's FAT partition is mounted
# DTB         Raspberry Pi's bcm2712-rpi-5-b.dtb (not in this repository)
# MODEL       the .asmbin, if the card does not hold it yet
# IMAGE       what to boot in place of build/rpi5/image.img: the M5 probe,
#             build/rpi5/probe.img
# SHEET       the card's README.txt in place of sdcard/README.txt: LFM3's,
#             sdcard/README-lfm3.txt, MiniCPM5's, sdcard/README-minicpm5.txt,
#             or Qwen3.5's, sdcard/README-qwen35.txt
# TERMS       the model's own licence, which goes on as MODEL-LICENSE.txt:
#             LFM3's, as `make MODEL=lfm3 model` fetched it
set -eu
[ $# -ge 2 ] || { echo "usage: $0 MOUNTPOINT DTB [MODEL]" >&2; exit 2; }
dir=$1 dtb=$2 model=${3:-}
here=$(dirname "$0")/..
image=${IMAGE:-$here/build/rpi5/image.img}
sheet=${SHEET:-$here/sdcard/README.txt}
terms=${TERMS:-}
mountpoint -q "$dir" || { echo "$dir is not a mounted volume" >&2; exit 1; }
[ -s "$image" ] || { echo "no $image: run make BOARD=rpi5 (or probe)" >&2; exit 1; }
[ -s "$dtb" ] || { echo "no device tree at $dtb" >&2; exit 1; }
[ -s "$sheet" ] || { echo "no sheet at $sheet" >&2; exit 1; }
[ -z "$terms" ] || [ -s "$terms" ] || { echo "no licence at $terms" >&2; exit 1; }
cp "$image" "$dir/kernel_2712.img"
cp "$here/sdcard/config.txt" "$here/sdcard/cmdline.txt" "$dir/"
cp "$sheet" "$dir/README.txt"
cp "$here/LICENSE" "$dir/LICENSE.txt"
[ -z "$terms" ] || cp "$terms" "$dir/MODEL-LICENSE.txt"
cp "$dtb" "$dir/bcm2712-rpi-5-b.dtb"
[ -z "$model" ] || cp "$model" "$dir/model.asmbin"
sync
ls -l "$dir"
