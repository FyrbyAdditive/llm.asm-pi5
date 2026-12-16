#!/bin/sh
# mksd.sh: copy the card's files into a mounted FAT volume. It copies files
# and nothing else: it never opens a device, formats or partitions.
# With them go the sheet for whoever is handed the card, sdcard/README.txt,
# and the licence as LICENSE.txt (docs/DESIGN.md, D19).
#
#   [IMAGE=file] tools/mksd.sh MOUNTPOINT DTB [MODEL]
#
# MOUNTPOINT  where the card's FAT partition is mounted
# DTB         Raspberry Pi's bcm2712-rpi-5-b.dtb (not in this repository)
# MODEL       the .asmbin, if the card does not hold it yet
# IMAGE       what to boot in place of build/rpi5/image.img: the M5 probe,
#             build/rpi5/probe.img
set -eu
[ $# -ge 2 ] || { echo "usage: $0 MOUNTPOINT DTB [MODEL]" >&2; exit 2; }
dir=$1 dtb=$2 model=${3:-}
here=$(dirname "$0")/..
image=${IMAGE:-$here/build/rpi5/image.img}
mountpoint -q "$dir" || { echo "$dir is not a mounted volume" >&2; exit 1; }
[ -s "$image" ] || { echo "no $image: run make BOARD=rpi5 (or probe)" >&2; exit 1; }
[ -s "$dtb" ] || { echo "no device tree at $dtb" >&2; exit 1; }
cp "$image" "$dir/kernel_2712.img"
cp "$here/sdcard/config.txt" "$here/sdcard/cmdline.txt" "$here/sdcard/README.txt" "$dir/"
cp "$here/LICENSE" "$dir/LICENSE.txt"
cp "$dtb" "$dir/bcm2712-rpi-5-b.dtb"
[ -z "$model" ] || cp "$model" "$dir/model.asmbin"
sync
ls -l "$dir"
