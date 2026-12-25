# llm.asm-pi -- see docs/PLAN.md and docs/DESIGN.md.
#
#   make            the image for BOARD=virt (default), virt-llm or rpi5; EXACT=1 for
#                   the verification kernel
#   MODEL=1.7b      with any target: the image, drivers and tests for Qwen3-1.7B
#                   with Q4_K layers (docs/DESIGN.md, D17), in directories of their
#                   own. The default, 0.6b, is Qwen3-0.6B Q8_0.
#   MODEL=lfm3      the same for LFM3-1.7B (docs/DESIGN.md, D22). Its oracle is
#                   llama.cpp on the vendor's file (D26): its tests compare with
#                   tests/expected/lfm3, llama.cpp's tokens and a hash of its
#                   logits (tests/lfm3_record.py).
#   MODEL=lfm3-mtp  LFM3-1.7B with our head for multi-token prediction (D31; the
#                   head's version 2.3, D36): the same tokens, checked against
#                   the same recording, from a file of its own with the head's
#                   tensors after the model's.
#   MODEL=cpm5-1b   the same for MiniCPM5-1B, and MODEL=cpm5-2b for MiniCPM5-2B
#                   (docs/DESIGN.md, D27): one engine, engine/cpm5.s, and each its
#                   recording, tests/expected/cpm5-1b and cpm5-2b.
#   MODEL=4b        the same for Qwen3-4B (docs/DESIGN.md, D30), on MiniCPM5's
#                   engine: llama.cpp on the Qwen team's Q4_K_M file is its
#                   oracle, tests/expected/4b its recording.
#   RAM=8           with BOARD=rpi5 and a MODEL but the 0.6b: the image for the Pi 5 with 8 GB
#                   (docs/DESIGN.md, D20). Without it, the one for 16 GB.
#   make run        chat with it in QEMU; ARGS='prompt="..." max_tokens=64' for bootargs
#   make test-qemu  boot it in QEMU and compare with the oracle
#   make test-serial  the LLM port's protocol, in QEMU (BOARD=virt-llm image)
#   KBD=us          with BOARD=rpi5: the card image with a USB keyboard and that layout's
#                   keys (uk, se and es are the others; docs/DESIGN.md, D35). Off by default
#   make test       kernel vectors (native and emulated Cortex-A76), source checks,
#                   whole-engine parity with the oracle on the real model, and a
#                   prompt in batches against the same a token at a time
#   make test-a76   the last two under an emulated Cortex-A76 (slow)
#   make size       bytes per file in the image
#   make probe      the first-light probe for BOARD (tests/probe.s)
#   make kbprobe    with KBD: the keyboard's probe for the Pi (tests/kbprobe.s)
#   make test-kbd   the keyboard on QEMU's controllers (tests/kbd_qemu.py)
#   make kbench     the kernel bench for BOARD (tests/kbench.s, tests/kbench.py)
#   make loader     the development loader for BOARD (tests/loader.s)
#   make model      fetch the model's checkpoint and export it (MODEL=1.7b for the larger,
#                   MODEL=lfm3 for LFM3's file, MODEL=cpm5-1b or cpm5-2b for MiniCPM5's,
#                   MODEL=4b for Qwen3-4B's)
#   make parts      fetch Raspberry Pi's device tree for the Pi 5
#   make card       with BOARD=rpi5 and CARD=/where/it/is/mounted: the image, the
#                   model and the parts onto a mounted FAT32 card, stick or drive

AS      := as
ASFLAGS := -march=armv8.2-a+dotprod -I.
CLANG   := clang --target=aarch64-linux-gnu -march=armv8.2-a+dotprod -I. -c
BUILD   := build
A76     := qemu-aarch64 -cpu cortex-a76

MODEL   ?= 0.6b
ifeq ($(filter 0.6b 1.7b lfm3 lfm3-mtp cpm5-1b cpm5-2b 4b q35-0.8b q35-2b q35-4b q35-0.8b-mtp q35-2b-mtp q35-4b-mtp q35-0.8b-q8 q35-0.8b-mtp-q8,$(MODEL)),)
$(error MODEL is 0.6b, 1.7b, lfm3, lfm3-mtp, cpm5-1b, cpm5-2b, 4b, q35-0.8b, q35-2b, q35-4b, q35-0.8b-mtp, q35-2b-mtp, q35-4b-mtp, q35-0.8b-q8 or q35-0.8b-mtp-q8)
endif
# Q35: Qwen3.5. MC: MiniCPM5. Q34: Qwen3-4B, on MiniCPM5's engine
# (engine/cpm5.s). CPM: the models on MiniCPM5's kernels (engine/cpm5mm.s),
# which are all three. LFM: the models whose arithmetic is llama.cpp's, those
# and LFM3, which share what is not their layers' own (engine/lfm3x.s, the
# tokenizer's pieces, the tests against a recording). Q35Q8: Qwen3.5-0.8B on
# the file of 8-bit rows (D32), with engine/q35q8.s where the others of CPM
# have engine/cpm5mm.s; q35-0.8b-mtp-q8 is that with the head, MTP as well.
Q35     := $(filter q35-0.8b q35-2b q35-4b q35-0.8b-mtp q35-2b-mtp q35-4b-mtp q35-0.8b-q8 q35-0.8b-mtp-q8,$(MODEL))
MTP     := $(filter q35-%-mtp q35-%-mtp-q8,$(MODEL))
# LMTP: LFM3 with our head (D31). HEADS: either head, which generate
# (kernel.s) and the test program guess with in the same way.
LMTP    := $(filter lfm3-mtp,$(MODEL))
# OUTN: the output layer's first stage once for all of a decoded token's
# pass's rows (engine/head2.s, OUT_ROWS), where a row had it when its pick
# was wanted.
OUTN    := $(filter lfm3-mtp,$(MODEL))
HEADS   := $(MTP)$(LMTP)
Q35Q8   := $(filter %-q8,$(MODEL))
MC      := $(filter cpm5-1b cpm5-2b,$(MODEL))
# NG: MiniCPM5-1B, whose image has a table of likely next tokens (engine/ngram.s; D33).
NG      := $(filter cpm5-1b,$(MODEL))
Q34     := $(filter 4b,$(MODEL))
CPM     := $(MC)$(Q34)$(Q35)
LFM     := $(if $(filter lfm3 lfm3-mtp,$(MODEL)),lfm3)$(CPM)
Q4K     := $(filter 1.7b,$(MODEL))$(LFM)
V       := $(if $(CPM),-$(CPM),$(if $(LMTP),-lfm3-mtp,$(if $(LFM),-lfm3,$(if $(Q4K),-1.7b))))
QSYM    := $(if $(Q4K),Q4K) $(if $(LFM),LFM3) $(if $(CPM),CPM5) $(if $(filter cpm5-2b,$(MODEL)),CPM5_2B) $(if $(NG),NGRAM) \
           $(if $(Q35),Q35) $(if $(filter q35-2b%,$(MODEL)),Q35_2B) $(if $(filter q35-4b%,$(MODEL)),Q35_4B) $(if $(MTP),Q35_MTP) $(if $(Q35Q8),Q35_Q8) $(if $(Q34),Q3_4B) \
           $(if $(LMTP),LFM3_MTP) $(if $(HEADS),MTP) $(if $(OUTN),OUTN)
K4      := $(if $(Q35Q8),q35q8,$(if $(CPM),cpm5mm,$(if $(LFM),lfm3mm,$(if $(Q4K),matmul4))))
ENGINE  := math $(if $(LFM),$(K4) lfm3x $(if $(CPM),,lfm3out),matmul $(K4)) $(if $(Q35),q35x) $(if $(CPM),,head2) tokenizer $(if $(Q35),q35,$(if $(CPM),cpm5,$(if $(LFM),lfm3,transformer))) $(if $(NG),ngram)
FILE    := models/$(if $(Q35Q8),qwen3.5-0.8b$(if $(MTP),-mtp)-q8_0,$(if $(Q35),$(Q35:q35-%=qwen3.5-%)-q4_k_m,$(if $(Q34),qwen3-4b-q4_k_m,$(if $(MC),mini$(MC)-q4_k_m,$(if $(LFM),lfm3-1.7b$(if $(LMTP),-mtp-v2.3)-q4_0,qwen3-$(if $(Q4K),1.7b-q4_k,0.6b-q8_0)))))).asmbin
export REFS := $(if $(CPM),$(CPM),$(if $(LFM),lfm3,$(if $(Q4K),1.7b)))
# What the tests compare with, and the check of the 4-bit kernel: the oracle's
# vectors for Q4_K rows, NumPy for LFM3's. Of the oracle's vectors LFM3's
# build has the routines of engine/math.s that it links.
ORACLE  := $(if $(LFM),llama.cpp's recording,the oracle)
, := ,
KQ4     := $(if $(LFM),--kernel fast_expf_avx2$(,)fast_expf_scalar$(,)softmax_avx2$(,)vec_add_avx2$(,)argmax_f32$(,)sample_top_p,$(if $(Q4K),--q4k))
# File-private routines the test driver calls directly.
PRIVATE := expf4 expf1 sincos64 log64 exp64 g_xq g_pool g_h2l ll_expf

E        := $(BUILD)/engine$(V)
ENGINE_O := $(ENGINE:%=$(E)/%.o) $(E)/smp.o
T        := $(BUILD)/test$(V)

all: image

$(E)/%.o: engine/%.s macros.inc engine/constants.inc
	@mkdir -p $(@D) $(BUILD)/clang$(V)
	$(AS) $(ASFLAGS) $(QSYM:%=--defsym %=1) $< -o $@
	@$(CLANG) $(QSYM:%=-Wa,-defsym,%=1) $< -o $(BUILD)/clang$(V)/$*.o
	@objcopy -O binary -j .text -j .late $@ $@.gas.bin && objcopy -O binary -j .text -j .late $(BUILD)/clang$(V)/$*.o $@.clang.bin \
	  && cmp $@.gas.bin $@.clang.bin || { echo "$<: GNU as and clang disagree"; rm -f $@; exit 1; }

$(E)/smp.o: smp.s macros.inc board.inc
	@mkdir -p $(@D) $(BUILD)/clang$(V)
	$(AS) $(ASFLAGS) $(QSYM:%=--defsym %=1) $< -o $@
	@$(CLANG) $(QSYM:%=-Wa,-defsym,%=1) $< -o $(BUILD)/clang$(V)/smp.o
	@objcopy -O binary -j .text -j .text.init $@ $@.gas.bin && objcopy -O binary -j .text -j .text.init $(BUILD)/clang$(V)/smp.o $@.clang.bin \
	  && cmp $@.gas.bin $@.clang.bin || { echo "$<: GNU as and clang disagree"; rm -f $@; exit 1; }

# The verification kernel: matmul.s with EXACT=1 (docs/DESIGN.md, section 7).
$(E)/matmul-exact.o: engine/matmul.s macros.inc
	@mkdir -p $(@D)
	$(AS) $(ASFLAGS) $(QSYM:%=--defsym %=1) --defsym EXACT=1 $< -o $@

# kt: the shipped engine. kt-exact: the same with the verification kernel.
$(T)/%.o: $(E)/%.o
	@mkdir -p $(T)
	objcopy $(PRIVATE:%=--globalize-symbol=%) $< $@

$(T)/kt.o: tests/kt.s macros.inc engine/constants.inc
	@mkdir -p $(T)
	$(AS) $(ASFLAGS) $(QSYM:%=--defsym %=1) $< -o $@

$(T)/run.o: tests/run.s macros.inc engine/constants.inc
	@mkdir -p $(T)
	$(AS) $(ASFLAGS) $(if $(HEADS),--defsym MTP=1) $(if $(LMTP),--defsym LFM3=1 --defsym LFM3_MTP=1) $(if $(OUTN),--defsym OUTN=1) $(if $(NG),--defsym NGRAM=1) $< -o $@

KERNELS := math $(if $(LFM),$(K4) lfm3x $(if $(CPM),,lfm3out),matmul $(K4)) $(if $(Q35),q35x) $(if $(CPM),,head2) $(if $(NG),ngram)
$(T)/kt: $(T)/kt.o $(KERNELS:%=$(T)/%.o)
	ld -static $^ -o $@

$(T)/kt-exact: $(T)/kt.o $(patsubst %,$(T)/%.o,$(KERNELS:matmul=matmul-exact))
	ld -static $^ -o $@

# run: the whole engine as a Linux program. run-exact: with the verification kernel.
# --gc-sections drops smp.s's bring-up code (.text.init), which needs the platform.
$(T)/run: $(T)/run.o $(ENGINE:%=$(T)/%.o) $(T)/smp.o
	ld -static --gc-sections $^ -o $@

$(T)/run-exact: $(T)/run.o $(patsubst %,$(T)/%.o,$(ENGINE:matmul=matmul-exact)) $(T)/smp.o
	ld -static --gc-sections $^ -o $@

# card: fat.s with a file for the card.
$(T)/card: tests/card.s fat.s macros.inc
	@mkdir -p $(T)
	$(AS) $(ASFLAGS) tests/card.s -o $(T)/card.o
	$(AS) $(ASFLAGS) fat.s -o $(T)/fat.o
	ld -static $(T)/card.o $(T)/fat.o -o $@

# fb: fbcon.s with RAM for the screen.
$(T)/fb: tests/fb.s fbcon.s font8x8.inc macros.inc
	@mkdir -p $(T)
	$(AS) $(ASFLAGS) tests/fb.s -o $(T)/fb.o
	$(AS) $(ASFLAGS) fbcon.s -o $(T)/fbcon.o
	ld -static $(T)/fb.o $(T)/fbcon.o -o $@

# rp1: fan.s with RAM for RP1's registers.
$(T)/rp1: tests/rp1.s fan.s macros.inc board.inc
	@mkdir -p $(T)
	$(AS) $(ASFLAGS) tests/rp1.s -o $(T)/rp1.o
	$(AS) $(ASFLAGS) --defsym BOARD_RPI5=1 fan.s -o $(T)/fan.o
	ld -static $(T)/rp1.o $(T)/fan.o -o $@

# ser: serial.s with a script for its UART.
$(T)/ser: tests/ser.s serial.s macros.inc
	@mkdir -p $(T)
	$(AS) $(ASFLAGS) tests/ser.s -o $(T)/ser.o
	$(AS) $(ASFLAGS) serial.s -o $(T)/serial.o
	ld -static $(T)/ser.o $(T)/serial.o -o $@

# kb-us, kb-uk, kb-se, kb-es: kbd.s's keys in each layout, with a script of
# reports. The routines the driver calls are the file's own.
KBDS := us uk se es
$(T)/kb-%: tests/kb.s kbd.s xhci.inc kbd/%.inc macros.inc board.inc
	@mkdir -p $(T)
	$(AS) $(ASFLAGS) tests/kb.s -o $(T)/kb-$*.o
	$(AS) $(ASFLAGS) --defsym BOARD_RPI5=1 --defsym KBD_$(shell echo $* | tr a-z A-Z)=1 kbd.s -o $(T)/kbd-$*.o
	objcopy --globalize-symbol=report --globalize-symbol=again --globalize-symbol=take --globalize-symbol=g_kbd $(T)/kbd-$*.o
	ld -static $(T)/kb-$*.o $(T)/kbd-$*.o -o $@

# The 4B's feed-forward's rows are the widest, and only its image opens two of
# them at a time (engine/cpm5mm.s, CHUNK6). The 0.8B's image with the head
# opens 8,192 weights of 6-bit rows at a time, too few for a batch on rows of
# the 2B's width (6144), which no matrix of its file has: --narrow leaves
# those cases out of that image's kernel test and no other's (78 of the 84
# cases on 6-bit rows are run). A check is not narrowed without a word: asked
# "Do you allow narrowing `tests/q35_kernel.py` for the 0.8B head image so the
# 8,192 chunk can go on the branch?", Tim Ellis answered "yep" (24 Dec 2026).
WIDE := $(if $(filter q35-4b%,$(MODEL)),--wide) $(if $(filter q35-0.8b-mtp,$(MODEL)),--narrow) $(if $(Q35Q8),--q8,$(if $(MTP),--floats))
test: $(T)/kt $(if $(LFM),,$(T)/kt-exact $(T)/run-exact) $(T)/run $(T)/card $(T)/fb $(T)/rp1 $(T)/ser $(KBDS:%=$(T)/kb-%)
	@echo "== kernel vectors, native"
	@python3 tests/kernels.py --driver $(T)/kt --sdot $(KQ4)
	@echo "== kernel vectors, $(A76)"
	@python3 tests/kernels.py --driver $(T)/kt --sdot $(KQ4) --run "$(A76)"
ifneq ($(Q35),)
	@echo "== Qwen3.5's routines against NumPy, native and $(A76)"
	@python3 tests/q35_kernel.py --driver $(T)/kt $(WIDE)
	@python3 tests/q35_kernel.py --driver $(T)/kt $(WIDE) --run "$(A76)"
	@python3 tests/lfm3_kernel.py --shared --head 256 --driver $(T)/kt
	@python3 tests/lfm3_kernel.py --shared --head 256 --driver $(T)/kt --run "$(A76)"
else ifneq ($(CPM),)
	@echo "== $(if $(Q34),Qwen3-4B,MiniCPM5)'s routines against NumPy, native and $(A76)"
	@python3 tests/cpm5_kernel.py --driver $(T)/kt
	@python3 tests/cpm5_kernel.py --driver $(T)/kt --run "$(A76)"
	@python3 tests/lfm3_kernel.py --shared --driver $(T)/kt
	@python3 tests/lfm3_kernel.py --shared --driver $(T)/kt --run "$(A76)"
ifneq ($(NG),)
	@echo "== MiniCPM5-1B's table of likely next tokens against Python, native and $(A76)"
	@python3 tests/ngram.py --driver $(T)/kt --table $(NG_TABLE) --model $(FILE)
	@python3 tests/ngram.py --driver $(T)/kt --table $(NG_TABLE) --run "$(A76)"
endif
else ifneq ($(LFM),)
	@echo "== LFM3's routines against NumPy, native and $(A76)"
	@python3 tests/lfm3_kernel.py --driver $(T)/kt $(if $(OUTN),--rows 4)
	@python3 tests/lfm3_kernel.py --driver $(T)/kt $(if $(OUTN),--rows 4) --run "$(A76)"
else
	@echo "== matmul kernels, verification build (EXACT=1), native and $(A76)"
	@python3 tests/kernels.py --driver $(T)/kt-exact --kernel matmul_q8_0_range,quantize_x_q8_0
	@python3 tests/kernels.py --driver $(T)/kt-exact --kernel matmul_q8_0_range --run "$(A76)"
	@echo "== the output layer in two stages against the kernel's logits, native and $(A76)"
	@python3 tests/head2.py --driver $(T)/kt
	@python3 tests/head2.py --driver $(T)/kt --run "$(A76)"
	@python3 tests/head2.py --driver $(T)/kt-exact
endif
	@echo "== the model's file from card images (fat.s), native and $(A76)"
	@python3 tests/fat.py --driver $(T)/card
	@python3 tests/fat.py --driver $(T)/card --run "$(A76)"
	@echo "== the screen's pixels (fbcon.s), native and $(A76)"
	@python3 tests/fbcon.py --driver $(T)/fb
	@python3 tests/fbcon.py --driver $(T)/fb --run "$(A76)"
	@echo "== the fan's speed (fan.s), native and $(A76)"
	@python3 tests/fan.py --driver $(T)/rp1
	@python3 tests/fan.py --driver $(T)/rp1 --run "$(A76)"
	@echo "== the LLM port's frames, with bytes lost (serial.s), native and $(A76)"
	@python3 tests/frames.py --driver $(T)/ser
	@python3 tests/frames.py --driver $(T)/ser --run "$(A76)"
	@echo "== a USB keyboard's keys in each layout (kbd.s, kbd/), native and $(A76)"
	@for k in $(KBDS); do python3 tests/keys.py --driver $(T)/kb-$$k --layout $$k || exit 1; \
	  python3 tests/keys.py --driver $(T)/kb-$$k --layout $$k --run "$(A76)" || exit 1; done
	@sh tests/checks.sh $(E)
ifneq ($(LFM),)
	@echo "== parity with $(ORACLE): the replies' bytes and tokens"
	@python3 tests/parity.py --run $(T)/run --model $(FILE) --threads 1,2,3,4,8 $(if $(LMTP),--head)
	@echo "== every logit $(ORACLE): the prompts, and the conversations to their last turn"
	@python3 tests/lfm3_record.py --verify --run $(T)/run --model $(FILE)
ifneq ($(LMTP),)
	@echo "== the head on its release's vectors: the reference's guesses and NumPy on the file's rows, native and $(A76)"
	@python3 tests/lfm3_head.py --run $(T)/run --model $(FILE) --vectors $(HEAD_DIR)/vectors
	@python3 tests/lfm3_head.py --run $(T)/run --model $(FILE) --vectors $(HEAD_DIR)/vectors --rows 24 --prefix "$(A76)"
endif
ifneq ($(NG),)
	@echo "== the guesses a reply's passes take: the table's and the repeats', as Python counts them"
	@python3 tests/ngram.py --table $(NG_TABLE) --guesses $(T)/run --model $(FILE)
endif
else
	@echo "== parity with $(ORACLE), verification build (EXACT=1)"
	@python3 tests/parity.py --run $(T)/run-exact --model $(FILE) --threads 1,4
	@echo "== parity with $(ORACLE), shipped sdot kernel"
	@python3 tests/parity.py --run $(T)/run --model $(FILE) --threads 1,2,3,4,8
	@echo "== a batch and a token at a time: the same logits and cache, both kernels"
	@python3 tests/same.py --run $(T)/run --model $(FILE) --threads 1,4
	@python3 tests/same.py --run $(T)/run-exact --model $(FILE) --threads 4
endif

# Whole-engine parity on the real model under an emulated Cortex-A76: about
# five minutes, so not part of `make test`.
ifneq ($(LFM),)
test-a76: $(T)/run
	python3 tests/parity.py --run $(T)/run --model $(FILE) --threads 4 --prefix "$(A76)" $(if $(LMTP),--head)
	python3 tests/lfm3_record.py --verify --prompts --threads 4 --run $(T)/run --model $(FILE) --prefix "$(A76)"
ifneq ($(LMTP),)
	python3 tests/lfm3_head.py --run $(T)/run --model $(FILE) --vectors $(HEAD_DIR)/vectors --prefix "$(A76)"
endif
else
test-a76: $(T)/run $(T)/run-exact
	python3 tests/parity.py --run $(T)/run --model $(FILE) --threads 4 --prefix "$(A76)"
	python3 tests/parity.py --run $(T)/run-exact --model $(FILE) --threads 4 --prefix "$(A76)"
	python3 tests/same.py --run $(T)/run --model $(FILE) --threads 4 --prefix "$(A76)"
endif

# --- the image -------------------------------------------------------------
# BOARD=virt (QEMU, the default) or BOARD=rpi5. EXACT=1 links the verification
# kernel. Every platform file is also assembled with clang and compared.
# DISPLAY=0: the Pi's image without its screen. fbcon.s and its font are not
# linked, the firmware is not asked for a frame buffer, the display channels
# it started are stopped, and the console is the serial ports alone. The
# default, 1, is the image with the screen.
# DISK=sd (the default), usb or nvme: what the Pi's image reads the model from.
# One driver is linked, $(DISK).s, with disk_init, disk_read and disk_stop
# for fat.s.
# KBD=us, uk, se or es: the Pi's card image with a USB keyboard as a third
# console port, kbd.s, and that one layout's keys, kbd/$(KBD).inc
# (docs/DESIGN.md, D35). Without it, which is the default, nothing of the
# keyboard is assembled or linked, and every image is the bytes it was.
BOARD    ?= virt
EXACT    ?= 0
DISPLAY  ?= 1
DISK     ?= sd
ifneq ($(KBD),)
ifeq ($(filter us uk se es,$(KBD)),)
$(error KBD is us, uk, se or es)
endif
ifneq ($(BOARD)/$(DISK),rpi5/sd)
$(error KBD goes with BOARD=rpi5 and DISK=sd, the card image, and no other yet)
endif
KBDSYM   := KBD KBD_$(shell echo $(KBD) | tr a-z A-Z)
endif
# RAM=8: the 1.7B's, LFM3's, MiniCPM5's, Qwen3-4B's or Qwen3.5's image for
# the Pi 5 with 8 GB, where the model and its copies lie closer (board.inc's
# RAM8) and LFM3's kernel asks for a reply's rows further ahead
# (engine/lfm3mm.s). Qwen3-4B's file and its three copies are 9.3 GiB: its
# image for that board has one copy, as Qwen3.5-4B's has, and a pass's
# buffers about a line of RAM's addresses (engine/cpm5.s; D30).
# Nothing else has a second layout.
ifneq ($(RAM),)
ifeq ($(filter 8/rpi5/1.7b 8/rpi5/lfm3 8/rpi5/lfm3-mtp $(CPM:%=8/rpi5/%),$(RAM)/$(BOARD)/$(MODEL)),)
$(error RAM=8 goes with BOARD=rpi5 and MODEL=1.7b, lfm3, lfm3-mtp, cpm5-1b, cpm5-2b, 4b, q35-0.8b, q35-2b, q35-4b, q35-0.8b-mtp, q35-2b-mtp, q35-4b-mtp, q35-0.8b-q8 or q35-0.8b-mtp-q8, and there is no other RAM=)
endif
endif
SCREEN   := $(if $(filter rpi5,$(BOARD)),$(if $(filter 0,$(DISPLAY)),,fbcon))
PLATFORM := boot fdt drivers runtime smp kernel serial $(if $(filter rpi5,$(BOARD)),$(DISK) fat $(SCREEN) fan)
I        := $(BUILD)/$(BOARD)$(V)$(RAM:%=-%gb)$(if $(filter-out sd,$(DISK)),-$(DISK))$(if $(filter rpi5,$(BOARD)),$(if $(SCREEN),,-noscreen))$(if $(filter 1,$(EXACT)),-exact)$(KBD:%=-kbd-%)
BOARDSYM := $(if $(filter rpi5,$(BOARD)),BOARD_RPI5,$(if $(filter virt-llm,$(BOARD)),BOARD_VIRT_LLM,BOARD_VIRT))
SYMS     := $(BOARDSYM) $(if $(SCREEN),DISPLAY) $(QSYM) $(RAM:%=RAM%) $(KBDSYM)
# kbd.o is linked last: its code is all in .last and its memory the last of
# .bss, so that everything else lies where it does in the image without it.
IMAGE_O  := $(PLATFORM:%=$(I)/%.o) $(ENGINE:%=$(I)/%.o) $(if $(KBD),$(I)/kbd.o)

$(I)/%.o: %.s macros.inc board.inc engine/constants.inc
	@mkdir -p $(I)/clang
	$(AS) $(ASFLAGS) $(SYMS:%=--defsym %=1) $< -o $@
	@$(CLANG) $(SYMS:%=-Wa,-defsym,%=1) $< -o $(I)/clang/$*.o
	@objcopy -O binary -j .text -j .text.boot -j .text.init $@ $@.gas.bin && objcopy -O binary -j .text -j .text.boot -j .text.init $(I)/clang/$*.o $@.clang.bin \
	  && cmp $@.gas.bin $@.clang.bin || { echo "$<: GNU as and clang disagree"; rm -f $@; exit 1; }

$(I)/fbcon.o: font8x8.inc
$(I)/usb.o: xhci.inc

# kbd.s is all in .last, which the rule above does not compare.
$(I)/kbd.o: kbd.s xhci.inc kbd/$(KBD).inc macros.inc board.inc
	@mkdir -p $(I)/clang
	$(AS) $(ASFLAGS) $(SYMS:%=--defsym %=1) $< -o $@
	@$(CLANG) $(SYMS:%=-Wa,-defsym,%=1) $< -o $(I)/clang/kbd.o
	@objcopy -O binary -j .last $@ $@.gas.bin && objcopy -O binary -j .last $(I)/clang/kbd.o $@.clang.bin \
	  && cmp $@.gas.bin $@.clang.bin || { echo "$<: GNU as and clang disagree"; rm -f $@; exit 1; }

$(I)/%.o: engine/%.s macros.inc engine/constants.inc
	@mkdir -p $(I)
	$(AS) $(ASFLAGS) $(QSYM:%=--defsym %=1) $(RAM:%=--defsym RAM%=1) --defsym EXACT=$(EXACT) $< -o $@

$(I)/image.elf: $(IMAGE_O) link.ld
	ld -T link.ld --no-warn-rwx-segments $(IMAGE_O) -o $@
	@! readelf -r $@ | grep -q R_AARCH64 || { echo "image has relocations"; exit 1; }

$(I)/image.img: $(I)/image.elf
	objcopy -O binary $< $@

image: $(I)/image.img
	@wc -c $<

# The first-light probe (M5): the image's own boot, device tree, driver and
# core-start code, with tests/probe.s in place of the program.
PROBE_O := $(I)/boot.o $(I)/fdt.o $(I)/drivers.o $(I)/runtime.o $(I)/smp.o $(I)/probe.o $(if $(filter rpi5,$(BOARD)),$(I)/$(DISK).o $(I)/fat.o $(SCREEN:%=$(I)/%.o))

$(I)/probe.o: tests/probe.s macros.inc board.inc
	@mkdir -p $(I)
	$(AS) $(ASFLAGS) $(SYMS:%=--defsym %=1) $< -o $@

$(I)/probe.img: $(PROBE_O) link.ld
	ld -T link.ld --no-warn-rwx-segments $(PROBE_O) -o $(I)/probe.elf
	objcopy -O binary $(I)/probe.elf $@

probe: $(I)/probe.img
	@wc -c $<

# The keyboard's probe (docs/PLAN.md, K1): kbd.s as the image has it, with
# tests/kbprobe.s in place of the program. g_kbd is kbd.s's own, and global
# only in the probe's copy of the object.
KBPROBE_O := $(I)/boot.o $(I)/fdt.o $(I)/drivers.o $(I)/runtime.o $(I)/kbprobe.o $(SCREEN:%=$(I)/%.o) $(I)/kbd-probe.o

$(I)/kbprobe.o: tests/kbprobe.s xhci.inc macros.inc board.inc
	@mkdir -p $(I)
	$(AS) $(ASFLAGS) $(SYMS:%=--defsym %=1) $< -o $@

$(I)/kbd-probe.o: $(I)/kbd.o
	objcopy --globalize-symbol=g_kbd $< $@

$(I)/kbprobe.img: $(KBPROBE_O) link.ld
	ld -T link.ld --no-warn-rwx-segments $(KBPROBE_O) -o $(I)/kbprobe.elf
	objcopy -O binary $(I)/kbprobe.elf $@

ifneq ($(KBD),)
kbprobe: $(I)/kbprobe.img
	@wc -c $<
else
kbprobe:
	@echo "kbprobe: with BOARD=rpi5 and KBD=us, uk, se or es"; exit 1
endif

# The same probe for QEMU's virt machine, which is all of kbd.s that an
# emulator can run: its controller is not RP1's (xhci.inc), and is found
# where RP1 here says, in virt's window for PCI devices. test-kbd boots it
# with keyboards put in and taken out (tests/kbd_qemu.py; a minute).
KBQ   := $(T)/kbq
KBQ_A := $(AS) $(ASFLAGS) --defsym BOARD_VIRT=1 --defsym KBD=1 --defsym KBD_US=1 --defsym RP1=0xfe00000
$(KBQ)/%.o: %.s xhci.inc kbd/us.inc macros.inc board.inc
	@mkdir -p $(KBQ)
	$(KBQ_A) $< -o $@

$(KBQ)/kbprobe.o: tests/kbprobe.s xhci.inc macros.inc board.inc
	@mkdir -p $(KBQ)
	$(KBQ_A) $< -o $@

$(KBQ)/kbd-probe.o: $(KBQ)/kbd.o
	objcopy --globalize-symbol=g_kbd $< $@

KBQ_O := $(KBQ)/boot.o $(KBQ)/fdt.o $(KBQ)/drivers.o $(KBQ)/runtime.o $(KBQ)/kbprobe.o $(KBQ)/kbd-probe.o
$(KBQ)/kbprobe.img: $(KBQ_O) link.ld
	ld -T link.ld --no-warn-rwx-segments $(KBQ_O) -o $(KBQ)/kbprobe.elf
	objcopy -O binary $(KBQ)/kbprobe.elf $@

test-kbd: $(KBQ)/kbprobe.img
	python3 tests/kbd_qemu.py --image $<

# The kernel bench (M8): engine/matmul.s alone behind the image's boot code.
KBENCH_O := $(I)/boot.o $(I)/fdt.o $(I)/drivers.o $(I)/runtime.o $(I)/smp.o $(if $(LFM),,$(I)/matmul.o) $(K4:%=$(I)/%.o) $(I)/kbench.o $(SCREEN:%=$(I)/%.o)

$(I)/kbench.o: tests/kbench.s macros.inc board.inc
	@mkdir -p $(I)
	$(AS) $(ASFLAGS) $(SYMS:%=--defsym %=1) $< -o $@

$(I)/kbench.img: $(KBENCH_O) link.ld
	ld -T link.ld --no-warn-rwx-segments $(KBENCH_O) -o $(I)/kbench.elf
	objcopy -O binary $(I)/kbench.elf $@

kbench: $(I)/kbench.img
	@wc -c $<

# The development loader (docs/DESIGN.md, D10): an image of its own for the
# card, which takes the image to run over the console UART.
$(I)/loader.img: tests/loader.s macros.inc board.inc
	@mkdir -p $(I)
	$(AS) $(ASFLAGS) $(SYMS:%=--defsym %=1) $< -o $(I)/loader.o
	ld -Ttext=0 -e _start $(I)/loader.o -o $(I)/loader.elf
	objcopy -O binary $(I)/loader.elf $@

# With it, the shim that gives a loaded image its bootargs (tests/hw.py).
$(I)/shim.img: tests/shim.s macros.inc board.inc
	@mkdir -p $(I)
	$(AS) $(ASFLAGS) $(SYMS:%=--defsym %=1) $< -o $(I)/shim.o
	ld -Ttext=0 -e _start $(I)/shim.o -o $(I)/shim.elf
	objcopy -O binary $(I)/shim.elf $@

loader: $(I)/loader.img $(I)/shim.img
	@wc -c $^

# A stage of our own at EL3 (tests/el3.s): on the card as the armstub.
$(I)/el3.img: tests/el3.s board.inc
	@mkdir -p $(I)
	$(AS) $(ASFLAGS) $(SYMS:%=--defsym %=1) $< -o $(I)/el3.o
	ld -Ttext=0 -e _start $(I)/el3.o -o $(I)/el3.elf
	objcopy -O binary $(I)/el3.elf $@

el3: $(I)/el3.img
	@wc -c $<

# Boot the image in QEMU and compare with the oracle: KVM at 1, 4 and 7 cores,
# with a scripted console session. test-qemu-a76 adds an emulated Cortex-A76
# entered at EL1 and at EL2 (about 20 minutes).
test-qemu: $(I)/image.img
	python3 tests/qemu.py --image $< --model $(FILE)

test-qemu-a76: $(I)/image.img
	python3 tests/qemu.py --image $< --model $(FILE) --config a76-el2-4,a76-el1-4,a76-el2-1,a76-el1-1

# The LLM port's protocol, on the image whose one UART is that port (about
# four minutes under KVM). test-serial-a76: a shorter pass on an emulated
# Cortex-A76.
test-serial:
	@$(MAKE) --no-print-directory BOARD=virt-llm image
	python3 tests/protocol.py --image $(BUILD)/virt-llm$(V)/image.img --model $(FILE)

test-serial-a76:
	@$(MAKE) --no-print-directory BOARD=virt-llm image
	python3 tests/protocol.py --image $(BUILD)/virt-llm$(V)/image.img --model $(FILE) --a76

# Bytes per file in the image (.text and .rodata), and the image itself.
size: $(I)/image.img
	@size $(IMAGE_O) | awk 'NR>1 {printf "%6d  %s\n", $$1, $$6}'
	@wc -c $< | awk '{printf "%6d  image\n", $$1}'

# Chat with the image in QEMU (KVM, 4 cores). Ctrl-A X leaves QEMU. The model
# is the initrd, or what tests/qemu.py gives a file QEMU reads no initrd from
# (Qwen3-4B's and Qwen3.5-4B's, past 2 GiB).
VIRT := -M virt -accel kvm -cpu host -smp 4 -m 4G
run: $(I)/image.img
	$$(python3 -c 'import sys; sys.path.insert(0, "tests"); import qemu; print(*qemu.with_model("qemu-system-aarch64 $(VIRT) -nographic -kernel $<".split(), "$(FILE)", "$(I)"))') -append '$(ARGS)'

clean:
	rm -rf $(BUILD)/engine* $(BUILD)/clang* $(BUILD)/test* $(BUILD)/virt* $(BUILD)/rpi5*

# What a card needs and this repository does not hold. Each target checks what
# it made or fetched against the sum of the file the bench's board ran.
#
# make model: the checkpoint from Hugging Face at a fixed revision (1.5 GB; the
# 1.7B's 4.1 GB), exported to .asmbin by the exporter of a clone at a fixed
# commit, kept in build/: upstream's for the 0.6B, the oracle's for the 1.7B's
# Q4_K rows (docs/DESIGN.md, D17). With MODEL=lfm3: the vendor's file of
# 4-bit weights (1.0 GB) and its licence beside it, which goes on a card with
# the model (D25), and this tree's own exporter (tools/lfm3_export.py, which
# takes its character classes from Python's unicodedata, and the ideographs
# of Unicode 15.1 as llama.cpp's table has them: 15.0.0 gave the sum below).
SRC      := https://github.com/$(if $(Q4K),jpr5,alesha-pro)/llm.asm
SRC_REV  := $(if $(Q4K),251f38dca6edf69a41511019fc9fd577b86b4144,31ec3af03ce17c3179488357e24adcf0b3db738e)
SRC_DIR  := $(BUILD)/$(if $(Q4K),oracle,upstream)
QWEN     := https://huggingface.co/Qwen/Qwen3-$(if $(Q4K),1.7B/resolve/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e,0.6B/resolve/c1899de289a04d12100db370d81485cdf75e47ca)
QWEN_DIR := models/qwen3-$(MODEL)-bf16
QWEN_SET := config.json tokenizer.json $(if $(Q4K),tokenizer_config.json model.safetensors.index.json \
            model-00001-of-00002.safetensors model-00002-of-00002.safetensors,model.safetensors)
EXPORT   := $(if $(Q4K),--quant q4_k --imatrix $(SRC_DIR)/scripts/imatrix/qwen3-1.7b.npz,--scale-dtype fp16)
FILE_SHA := $(if $(Q4K),0a7b480ed5d06cbdbb157b6825a875184e998a436e7a888b3a85668e96ad3cf8,14dc92c18dfd4182be6627558f716b9e7c5ebf9bc657b0ff700304e5a6502796)
LFM_URL  := https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF/resolve/cd0c74c575b5c416f3011b5b4c298077f26ca8c2
LFM_GGUF := models/lfm3-1.7b-gguf/LFM3-1.7B-QAD-Q4_0.gguf
LFM_SHA  := 43a7d09a0e9cba91b63eb7052488b9564569bddfd65754d2e426465e572a7452
LFM_TERMS := $(dir $(LFM_GGUF))LICENSE
LFM_TERMS_SHA := 4d28ca14dedc0b3d0fcc2b3339f0e79931faa33874f3d24f522183a8fc70068c
# With MODEL=lfm3-mtp the file has our head after the model (D31): version 2.3
# (D36) of its release on Hugging Face, the Hub's tag v2.3, fetched at that
# tag's commit.
# The weights (0.3 GB) and the list of tokens go into the file; the vectors
# are what tests/lfm3_head.py holds the engine's head to.
HEAD_URL := https://huggingface.co/FyrbyAdditive/LFM3-1.7B-MTP-head-edge/resolve/a46947531a8882152ca0398a3cbb75d7b29bb54a
HEAD_DIR := models/lfm3-mtp-head-v2.3
HEAD_SUMS := 3c9aeebab5765ba37fc91c771217776448439c74ccfed42d0bc5b87d714f0e49 head.safetensors \
             037158b8776b8cde14ce07a983876a09559694c4ca5ee18aa719e83019216cb2 tokens.txt \
             23bece91360a5e43a631fd9c0ba6dd1c23cdfb98fff0f42af837dd167812e02e vectors/MANIFEST.json \
             53c6a3101ad667908d3f72733571a9efadb1283e35350794ed9957d4293fb2d8 vectors/h.f32 \
             52e83b59474088af0bb36902c7e493a884d3d445c937f3221ee1a4b07bf5ba02 vectors/tap-18.f32 \
             f7ffe71dd8008158ef7413d2cb49fc8f998b55e8af0ff72c84c394af641e044c vectors/tap-22.f32
HEAD_SET := $(filter %.safetensors %.txt %.json %.f32,$(HEAD_SUMS))
# MiniCPM5: the vendor's file of 4-bit and 6-bit weights (0.7 GB; the 2B's
# 1.6 GB) and this tree's exporter, tools/cpm5_export.py.
CPM_2B   := $(filter cpm5-2b,$(MODEL))
CPM_NAME := MiniCPM5-$(if $(CPM_2B),2B,1B)
CPM_URL  := https://huggingface.co/openbmb/$(CPM_NAME)-GGUF/resolve/$(if $(CPM_2B),8ad02b786ab81e33d465e1c80562640c55ab2877,5385560dd3e232bcc3577fd9442c332cad2facbd)
CPM_GGUF := models/mini$(MC)-gguf/$(CPM_NAME)-Q4_K_M.gguf
# MiniCPM5-1B's file has a table of likely next tokens besides (D33), which is
# in the tree: tools/ngram/cpm5-1b.tsv, counted by tools/ngram_table.py from
# the replies in tools/ngram/cpm5-1b.jsonl.
NG_TABLE := $(if $(NG),tools/ngram/cpm5-1b.tsv)
CPM_SHA  := $(if $(CPM_2B),ec2d5801640099e97d8d7e8003ad4d81f336e757811f03a26173dddf386602fd,81b64d05a23b17b34c475f42b3e72fbde62d4b92cc34541f7a8031d0752deafa)
# Qwen3-4B: the Qwen team's file of 4-bit and 6-bit weights (2.5 GB) and this
# tree's exporter, tools/qwen3_export.py.
Q34_URL  := https://huggingface.co/Qwen/Qwen3-4B-GGUF/resolve/bc640142c66e1fdd12af0bd68f40445458f3869b
Q34_GGUF := models/qwen3-4b-gguf/Qwen3-4B-Q4_K_M.gguf
Q34_SHA  := 7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5
# Qwen3.5: unsloth's file of 4-bit, 5-bit, 6-bit and 8-bit weights (0.5 GB;
# the 2B's 1.3 GB, the 4B's 2.7 GB) and this tree's exporter,
# tools/q35_export.py (D28), whose character classes are Python's
# unicodedata's too.
Q35_SIZE := $(Q35:q35-%=%)
Q35_NAME := Qwen3.5-$(if $(filter 0.8b%,$(Q35_SIZE)),0.8B,$(if $(filter 2b%,$(Q35_SIZE)),2B,4B))
Q35_REV_0.8b := 6ab461498e2023f6e3c1baea90a8f0fe38ab64d0
Q35_REV_2b   := f6d5376be1edb4d416d56da11e5397a961aca8ae
Q35_REV_4b   := e87f176479d0855a907a41277aca2f8ee7a09523
Q35_SHA_0.8b := bd258782e35f7f458f8aced1adc053e6e92e89bc735ba3be89d38a06121dc517
Q35_SHA_2b   := aaf42c8b7c3cab2bf3d69c355048d4a0ee9973d48f16c731c0520ee914699223
Q35_SHA_4b   := 00fe7986ff5f6b463e62455821146049db6f9313603938a70800d1fb69ef11a4
Q35_FILE_0.8b := 9068b4bf6d7a9e608405b382059918c45de88a897be187f8255bd700dc05dff5
Q35_FILE_2b   := 4a9a7bb0dfc8f6b56bc1696c898074df0d56be541db4e4919d95d689dc9eadc9
Q35_FILE_4b   := c9f6f8e144f6382a9e3e62e58bf3775874bf6a3df942deb249d3040ea50b13c0
# The files with the head (D29) are other files: 0.6 GB, 1.3 GB and 2.8 GB.
Q35_REV_0.8b-mtp := cf8a611f6ed2c2060046219a19f12cd3d5ecd67c
Q35_SHA_0.8b-mtp := ac7c9d7a1b3e3695bb3bd50f8ceaa97f9c93e99ccc3d3d1a620301b6dd6d3d86
Q35_FILE_0.8b-mtp := 99e10c285beca7a7ebce6e82f1413aaedcce1c4920d9a56dac6f0bb0957e441b
Q35_REV_2b-mtp := e05864f8066d874d5f85aaff007ae57a2a7d1efe
Q35_REV_4b-mtp := 86835bf9949e4d14d6860f7910b1340ad4f271a9
Q35_SHA_2b-mtp := 18c92228fc1498a02506f64593f7cc8cc02f406f732a217c6ba99ad1254d4f0b
Q35_SHA_4b-mtp := 3874209241c9a397e2f62cd3f70f80fd2dfbf0dfccb6838416bdb48a714e8630
Q35_FILE_2b-mtp := a33cd268c06fd27709f1c2d65837bd7299518ab25dfbbe107510233c4e4b769b
Q35_FILE_4b-mtp := ebd7ebd8a64ddb98185fe293ae53d0023e27f82128ac7f49e2e10c7bb727c6b5
Q35_REV_0.8b-q8 := 6ab461498e2023f6e3c1baea90a8f0fe38ab64d0
Q35_SHA_0.8b-q8 := 0ad885ffd4bb022fc4f0d33a3308fa108ef8613159d3b3a67e23abca056b7a6c
Q35_FILE_0.8b-q8 := 685a519a75d6ea96d7917463a0d851019502b7d25572c92f46e4c861b878028c
Q35_REV_0.8b-mtp-q8 := cf8a611f6ed2c2060046219a19f12cd3d5ecd67c
Q35_SHA_0.8b-mtp-q8 := c54f8b67069c70085b98440de696b44da8250250ac69a961b41133def876e262
Q35_FILE_0.8b-mtp-q8 := 5015a2318ccab30d5142612efc0a0e81730a08cfdecc76920d80d8c503ae415c
Q35_URL  := https://huggingface.co/unsloth/$(Q35_NAME)$(if $(MTP),-MTP)-GGUF/resolve/$(Q35_REV_$(Q35_SIZE))
Q35_GGUF := models/qwen3.5-$(Q35_SIZE)-gguf/$(Q35_NAME)-$(if $(Q35Q8),Q8_0,Q4_K_M).gguf
ifneq ($(Q34),)
FILE_SHA := 120e615c053d6171fc9ccaf6496f3e378e472581cb4bd01df5fe736a7a204e91
model:
	@mkdir -p $(dir $(Q34_GGUF))
	@test -s $(Q34_GGUF) || { echo "fetching $(notdir $(Q34_GGUF))"; curl -L --fail -C - -o $(Q34_GGUF).part $(Q34_URL)/$(notdir $(Q34_GGUF)) \
	  && mv $(Q34_GGUF).part $(Q34_GGUF); }
	@echo "$(Q34_SHA)  $(Q34_GGUF)" | sha256sum -c -
	python3 tools/qwen3_export.py $(Q34_GGUF) $(FILE)
	@echo "$(FILE_SHA)  $(FILE)" | sha256sum -c -
else ifneq ($(Q35),)
FILE_SHA := $(Q35_FILE_$(Q35_SIZE))
model:
	@mkdir -p $(dir $(Q35_GGUF))
	@test -s $(Q35_GGUF) || { echo "fetching $(notdir $(Q35_GGUF))"; curl -L --fail -C - -o $(Q35_GGUF).part $(Q35_URL)/$(notdir $(Q35_GGUF)) \
	  && mv $(Q35_GGUF).part $(Q35_GGUF); }
	@echo "$(Q35_SHA_$(Q35_SIZE))  $(Q35_GGUF)" | sha256sum -c -
	python3 tools/q35_export.py $(Q35_GGUF) $(FILE)
	@echo "$(FILE_SHA)  $(FILE)" | sha256sum -c -
else ifneq ($(CPM),)
FILE_SHA := $(if $(CPM_2B),22ccfe66448237f7d13067ad37f590a304e6faefd61113b96e5baa986d8e27b1,b07548fd33a7245d1feaf43b3d093d047c7e69197dac5523c97667f142d0ec55)
model:
	@mkdir -p $(dir $(CPM_GGUF))
	@test -s $(CPM_GGUF) || { echo "fetching $(notdir $(CPM_GGUF))"; curl -L --fail -C - -o $(CPM_GGUF).part $(CPM_URL)/$(notdir $(CPM_GGUF)) \
	  && mv $(CPM_GGUF).part $(CPM_GGUF); }
	@echo "$(CPM_SHA)  $(CPM_GGUF)" | sha256sum -c -
	python3 tools/cpm5_export.py $(CPM_GGUF) $(FILE) $(NG_TABLE)
	@echo "$(FILE_SHA)  $(FILE)" | sha256sum -c -
else ifneq ($(LFM),)
FILE_SHA := $(if $(LMTP),4b0df0e7ae4f83fe0c1ea55efeb3f28e8a6f22fb355936cb7cc53d1268478fce,d536699c0803c136514478fd989f6d8b62806ba4d8c9bf21b246c752e6583771)
model:
	@mkdir -p $(dir $(LFM_GGUF))
	@test -s $(LFM_GGUF) || { echo "fetching $(notdir $(LFM_GGUF))"; curl -L --fail -C - -o $(LFM_GGUF).part $(LFM_URL)/$(notdir $(LFM_GGUF)) \
	  && mv $(LFM_GGUF).part $(LFM_GGUF); }
	@echo "$(LFM_SHA)  $(LFM_GGUF)" | sha256sum -c -
	@test -s $(LFM_TERMS) || { echo "fetching its licence"; curl -L --fail -o $(LFM_TERMS).part $(LFM_URL)/LICENSE \
	  && mv $(LFM_TERMS).part $(LFM_TERMS); }
	@echo "$(LFM_TERMS_SHA)  $(LFM_TERMS)" | sha256sum -c -
ifneq ($(LMTP),)
	@mkdir -p $(HEAD_DIR)/vectors
	@for f in $(HEAD_SET); do test -s $(HEAD_DIR)/$$f || { echo "fetching the head's $$f"; \
	  curl -L --fail -C - -o $(HEAD_DIR)/$$f.part $(HEAD_URL)/$$f && mv $(HEAD_DIR)/$$f.part $(HEAD_DIR)/$$f; } || exit 1; done
	@cd $(HEAD_DIR) && printf '%s  %s\n' $(HEAD_SUMS) | sha256sum -c -
endif
	python3 tools/lfm3_export.py $(LFM_GGUF) $(FILE) $(if $(LMTP),$(HEAD_DIR)/head.safetensors $(HEAD_DIR)/tokens.txt)
	@echo "$(FILE_SHA)  $(FILE)" | sha256sum -c -
else
model:
	@mkdir -p $(QWEN_DIR) $(BUILD)
	@test -d $(SRC_DIR) || git clone -q $(SRC) $(SRC_DIR)
	@git -C $(SRC_DIR) checkout -q $(SRC_REV)
	@for f in $(QWEN_SET); do \
	  test -s $(QWEN_DIR)/$$f || { echo "fetching $$f"; curl -L --fail -C - -o $(QWEN_DIR)/$$f.part $(QWEN)/$$f \
	    && mv $(QWEN_DIR)/$$f.part $(QWEN_DIR)/$$f; } || exit 1; done
	python3 $(SRC_DIR)/scripts/export_weights.py --model-dir $(QWEN_DIR) --out $(FILE) $(EXPORT)
	@echo "$(FILE_SHA)  $(FILE)" | sha256sum -c -
endif

# make parts: the Pi 5's device tree, from Raspberry Pi's firmware repository
# at the commit the bench's copy came from.
PARTS   := $(BUILD)/parts
DTB     := bcm2712-rpi-5-b.dtb
DTB_URL := https://raw.githubusercontent.com/raspberrypi/firmware/c9b4ab934a9057605176e4cd059ba64d20876c5f/boot/$(DTB)
DTB_SHA := 5dc2627ac581eb9f82366bc28011e1e70a7da41a63a10ecca908ab2719766945
parts:
	@mkdir -p $(PARTS)
	@test -s $(PARTS)/$(DTB) || { echo "fetching $(DTB)"; curl -L --fail -o $(PARTS)/$(DTB).part $(DTB_URL) \
	  && mv $(PARTS)/$(DTB).part $(PARTS)/$(DTB); }
	@echo "$(DTB_SHA)  $(PARTS)/$(DTB)" | sha256sum -c -

# make BOARD=rpi5 card CARD=/media/you/CARD: the image, the two text files, the
# device tree and the model onto a mounted FAT32 volume: a card, or with
# DISK=usb or DISK=nvme a stick or a drive. tools/mksd.sh copies files and
# nothing else; nothing here opens a device. An LFM3 card has that model's
# sheet and Liquid AI's licence (D25); a MiniCPM5 or a Qwen3.5 card its own
# sheet.
card: $(I)/image.img
	@test "$(BOARD)" = rpi5 || { echo "a card is for the Pi: make BOARD=rpi5 card CARD=/media/you/CARD"; exit 1; }
	@test -n "$(CARD)" || { echo "name the mounted volume: make BOARD=rpi5 card CARD=/media/you/CARD"; exit 1; }
	@test -s $(FILE) || { echo "no model at $(FILE): run 'make MODEL=$(MODEL) model' first"; exit 1; }
	@test -s $(PARTS)/$(DTB) || { echo "no device tree in $(PARTS): run 'make parts' first"; exit 1; }
	@test -z "$(LFM)" || test -n "$(CPM)" || test -s $(LFM_TERMS) || { echo "no licence at $(LFM_TERMS): run 'make MODEL=lfm3 model' first"; exit 1; }
	IMAGE=$(I)/image.img $(if $(Q35),SHEET=sdcard/README-qwen35.txt,$(if $(Q34),,$(if $(CPM),SHEET=sdcard/README-minicpm5.txt,$(if $(LFM),SHEET=sdcard/README-lfm3.txt TERMS=$(LFM_TERMS))))) tools/mksd.sh $(CARD) $(PARTS)/$(DTB) $(FILE)

.DELETE_ON_ERROR:
.PHONY: all probe kbprobe test-kbd kbench loader el3 test test-a76 test-qemu test-qemu-a76 test-serial test-serial-a76 size run clean image model parts card
