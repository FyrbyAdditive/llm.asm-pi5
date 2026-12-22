# llm.asm-pi design

Status: **reviewed 30 Nov 2026**. D1 to D8 were accepted as recommended, with one change from the review: SMP follows upstream properly (D9, section 6): cores are discovered from firmware tables, not assumed.

This document fixes how the image is built before any of it is written: the rules, the conventions every file follows, the memory map, which routines are ported and from where, the serial protocol's bytes, and a size estimate per file. [PLAN.md](PLAN.md) says what is built and in what order; this says how.

References were read from clones at `alesha-pro/llm.asm@31ec3af` ("upstream") and `jpr5/llm.asm@251f38d` ("jpr5").

## 1. Decisions that need a reviewer

These are the places where this design departs from the plan, or where the plan left a choice open. Each has a recommendation; everything else in the document assumes the recommendation is accepted.

| # | Question | Recommendation | Why |
| --- | --- | --- | --- |
| D1 | Which exception level does the image run at? The plan says "`boot.s` sets up EL2". | Enter at EL2 or EL1, and if at EL2, drop to EL1 at once. Everything after the first screen of `boot.s` runs at EL1. | M3 requires both entry levels to work. Running at EL2 needs a second set of system-register names for the same code (`TCR_EL2`, `SCTLR_EL2`, ...). Dropping costs about ten instructions and leaves one code path. Nothing we use needs EL2. |
| D2 | Frame check: the plan says CRC-16. | CRC-32 (IEEE, the zlib polynomial), 4 bytes. | The Cortex-A76 has a `crc32b` instruction, and Python has `zlib.crc32`. That is one instruction per byte on the Pi and no code on the host, against a hand-written bit loop or table on both sides for CRC-16. |
| D3 | Which arithmetic does the one shipped `sdot` kernel use? | Start with upstream's float order (jpr5 "variant 1"). Revisit only in M8, with measurements. | With weights in [-127, 127], which is all the exporter writes, this kernel is byte-identical to the exact kernel. The shipped image would then match the references too, not only the verification build. jpr5 measured the reordered variants at up to 20 % faster on an Apple core; whether that holds on an A76 is an M8 question. |
| D4 | The pre-tokenizer. jpr5 splits text with a hand-coded regex and Unicode tables before BPE (7.7 KB of code and tables). Upstream has none. | Do not port it. | Upstream is the specification and does not have it. All five parity prompts tokenize identically with and without it (checked against the oracle with `--no-pretok`). It would be the largest single item in the image. |
| D5 | Model header validation. Upstream's `model_check` has 18 separate error messages. | One check, one message: magic, version 2, flags, and declared size no larger than the bytes actually loaded. (The 1.7B image, D17, checks version 4, its own flags and that all seven layer matrices are Q4_K.) | One model format (rule 3). The check that matters on the Pi is "did the whole file arrive", which the size test covers. |
| D6 | Upstream commands missing from the plan's list: `/more` (continue a reply cut at `max_tokens`), `/quit`, and Ctrl-R reboot polled once per token. | Leave all three out. | The plan lists the REPL commands explicitly, and rule 3 says no option without a user. Say so if any of them is wanted. |
| D7 | How does the Linux test driver run 4 threads? | The spin-barrier pool in `smp.s` assembles into the test driver unchanged; `tests/` only supplies thread start through `clone`. | The pool that ships is then the pool that was tested for thread-count parity. The PSCI start routine is dead code in the test binary; there is no conditional assembly. |
| D9 | How many cores are there, and how are they started? (Added in review.) | Discover them, as upstream does from the ACPI MADT: read every `/cpus` node and the `/psci` method from the device tree. Up to 64 cores; no core count, `CPU_ON` target or PSCI conduit is assembled in. | Upstream's SMP works on whatever machine it boots on and reports detected and online cores separately. The same image then runs on the Pi's 4 cores and on QEMU at any `-smp`. |
| D8 | QEMU 8.2.2 (Ubuntu 24.04) gives `virt` one PL011, even with two `-serial` options. | Use the plan's fallback in M4: assemble with the console and the LLM port swapped onto the single UART. | Building a newer QEMU would be a host dependency for one test path. |
| D10 | Every image tried on the Pi meant moving the card between two machines. (Added 9 Dec 2026.) | A development loader, `tests/loader.s`: an image of its own, on the bench card as `kernel_2712.img`, which takes the image to run over the console UART (a marker, the length, the bytes, a CRC-32), puts it 2 MiB above itself and enters it as the firmware would have: device tree in `x0`, same exception level, MMU off. `tools/console.py` sends with `!load FILE`. | Decided by Tim Ellis ("yes build the serial loader"). The plan listed it as a stretch goal. It adds no byte to the shipped image, and the model still comes from the firmware on every boot. |
| D11 | On the Pi, read streams that share 2 GiB of addresses hold each other up: four cores reading one copy of the weights get 7.3 GiB/s between them, of the 13.6 the memory gives. (Added 10 Dec 2026, measured on the board.) | Each of cores 1 to 3 reads the weights from a copy of its own, made at boot 2 GiB after the last (`mem_copies`, `g_gap`). No copies where they would not fit in free RAM. | Prompt 14.9 to 27.0 tok/s and decode 10.9 to 19.3 with the same bytes out. Costs 1.84 GiB of RAM and 312 bytes. Rule 3's note of 9 Dec allows a boot-time copy that measures faster. |
| D12 | The output layer is the largest matmul of a decode step, 165 MB read for one number, and decode on the Pi is held by memory alone (one core reads as fast as four). May the image hold a second, coarse copy of that one matrix and a second inner loop to read it? (Added 10 Dec 2026.) | Yes, for a greedy pick only (`engine/head2.s`, from the Radxa fork, where it was decided on 8 Dec). Tim Ellis, 10 Dec 2026: "actually yes do 2 stage output layer". | Decode 19.4 to 20.2 tok/s becomes 21.5 to 22.2 and every reply keeps the oracle's tokens: the rows that could hold the largest logit are recomputed by the one kernel, so rule 8 is untouched. It is an exception to rule 3's "one matmul kernel": the first pass is a loop of its own. Each core's share of the copy lies in the 2 GiB its copy of the weights is in (D11), in room `mem_copies` keeps after each: 87 MiB used, four times that set aside. 3.7 KB of image. |
| D13 | Rule 3 says one matmul kernel in the shipped image. A prompt is held by that kernel (89% of its time), and two vectors can share each load of the weights. May `matmul.s` hold a second loop that takes a batch's vectors two at a time? (Added 10 Dec 2026.) | Yes, on Tim Ellis's word of 10 Dec 2026 for the list that named it: "do the in software stuff, ignoring the end-of-turn one, apply proved gains". He was not asked about rule 3 by name then; asked on 11 Dec 2026, he kept it ("ok keep D13"). The tag `one-row-loop` is the commit before it. | Prompts 113.7 to 117.3 tok/s become 122.0 to 128.8 for 696 bytes. The arithmetic stays one: `rows2` does for each of its two vectors exactly what `rows` does, same operations, same order, same bytes, and the verification build has the pair loop too. `rows` remains for a single vector (decode), an odd one out and a K not in whole 128s. |
| D14 | Gate G1 was decided for option A: the firmware loads the model as an initramfs. It does, at 23 MiB/s, and that is 31 of the 37 s from power to the image's first instruction (27 reading, 4 more before the firmware goes on). May the image read the file itself (option B)? (Added 10 Dec 2026.) | Yes, on Tim Ellis's word of 10 Dec 2026: "do the sd driver". The tag `firmware-load` is the commit before it. | `sd.s` takes the card to 1.8 V and SDR104 and reads at 92 MiB/s; `fat.s` finds `model.asmbin`. 6.7 s for the 614 MiB on the bench card, for 1,344 bytes of image. The card holds what it held (rule 1), less a line of `config.txt`. No rule is bent: the plan's gate said B would not be written if A worked, and this reverses that for the time it saves. `virt` keeps the initrd. |
| D15 | Rule 3 says no run-time feature selection. Tim Ellis, 11 Dec 2026: "cpu voltage and overclock. make sure the fan works. even nicer if there is fan control. if we can detect the fan overclocking should automatically be on, else off." May the image choose the cores' rate at start by whether a fan turns? (Added 11 Dec 2026.) | Yes, on Tim Ellis's word of 11 Dec 2026, asked about rule 3 by name: "ok to both". The tag `one-clock` is the commit before it. | A look a second, the first after the model's load: a fan that turns gets the ARM clock's limit, which `arm_freq` in `config.txt` sets; none gets the board's own 2.4 GHz. (Until 12 Dec 2026 one look, at the start, and a fan that stopped later went unseen. Tim Ellis, 12 Dec 2026, of that as the fourth of the list put to him: "fix 1 and 4". The tag `clock-at-start` is the commit before.) The limit was 3.0 GHz with `over_voltage_delta=50000`, his choice of three put to him ("2"); from 13 Dec 2026 it is 2.9 GHz at the same voltage, because at 3.0 this board miscomputes under load a few times a minute (`docs/RPI5.md`, 13 Dec 2026). Tim Ellis, 13 Dec 2026: "arm_freq=2900". Prompts at 123.2 to 128.2 tok/s become 142.0 to 150.6 and decode at 22.7 to 23.3 becomes 25.3 to 25.9 at 3.0 GHz, for 256 bytes (`fan.s` 220); 2.9 GHz takes 2% off the prompt figure and nothing off decode. The fan is the switch: the image has no option and no setting for it, and an overclock is not run without the cooling it was measured with. The rate is this board's: at the same voltage 3.1 GHz gives wrong tokens and 3.0 GHz a wrong token now and then (`docs/RPI5.md`). |
| D16 | Rule 3 says one of everything. The exponential is every SiLU value and every attention weight, and on the Cortex-A76 one vector's chain of multiply-adds is longer than the core can see past, so what makes it fast is several vectors a call. May `math.s` hold the exponential's body twice, for four vectors and for two? (Added 13 Dec 2026.) | Yes, on Tim Ellis's word of 13 Dec 2026 for the forms measured and put to him: "rewrite. do both 2 and 4 vector forms". The tag `one-exp-vector` is the commit before it. | SiLU and softmax take 38 to 49% of the cycles they took; the five prompts are 0.4 to 1.2% faster and their decode 0.4 to 0.7%, a conversation that reaches a context of 1,700 2.9% (19.77 to 20.34 tok/s), for 896 bytes (`docs/RPI5.md`, 13 Dec 2026). The arithmetic stays one: both bodies are one macro written out twice, each lane's operations and their order are upstream's, and each of the 2^32 floats gives the bits the one-vector routine gave, through every entry. `expf16` takes the body of a softmax or a SiLU; `expf8` takes what is left under sixteen values, and `expf4` and `expf1` enter there. With `expf16` alone and copies in the unused vectors the image is 192 bytes smaller and the same conversation 0.2% slower. |
| D17 | Rule 3 says one model format and one matmul kernel in the shipped image. Qwen3-1.7B is 3.2 times the layer weights of the 0.6B, and decode on this board is held by memory, so it wants 4-bit layer rows: 793 MB of layers a token against 1,497 as Q8_0 (counted, not measured). A Q4 file keeps its output layer as Q8_0, so an image for it reads two row formats and carries a kernel for each. May there be a second image for Qwen3-1.7B with Q4_K layers? (Added 14 Dec 2026.) | Yes, on Tim Ellis's word of 14 Dec 2026, asked with the rule named ("with the rule 3 exception recorded as D17"): "do as you describe, with 1.7B as a separate build target". The tag `one-model` is the commit before it. | A second image from the same tree, chosen when it is built (`MODEL=1.7b`), as `DISK=` and `DISPLAY=` are. Nothing is selected at run time, each image checks for its one file layout, and the 0.6B image does not change by a byte. Q4_K because the reference measured it close to Q8_0 on this model and Q4_0 far from it. The Q4_K kernel's arithmetic is upstream's exact one, and its tokens are checked against the oracle as the 0.6B's are (rule 8). What it costs and gives is in `docs/RPI5.md` as it is measured. |
| D18 | The plan says nothing of ours writes to a block device, and every driver reads only. The bench's NVMe drive can be reached from the Pi alone (no adapter to put it in a computer), it has no volume on it, and the serial line would take about 15 hours to carry a model. May a scratch tool on the Pi, sent through the loader, write a partition table and a FAT32 volume to this one drive and copy the files to it from the stick? (Added 15 Dec 2026.) | Yes, on Tim Ellis's word of 15 Dec 2026, asked with the rule named and three ways put to him (this tool; Raspberry Pi OS from a card; an adapter on the computer): "1 is fine for a one time fix". The tag `drives-read-only` is the commit before it. | One drive, once. The tool is not part of any image: `nvme.s` as shipped still has no write, nothing in the build makes the tool, and it is deleted when the drive is done. The volume's own blocks are made on the development machine by `sfdisk` and `mkfs.vfat` in a file, so the Pi only writes what those made and the files; everything written is read back and compared. `docs/RPI5.md` has the log. Done 15 Dec 2026, and the tool deleted once the board had started from the drive. A second write on 16 Dec 2026, the 1.7B in place of the 0.6B, at his word again: asked "Shall I write the 1.7B over the 0.6B on the SSD once the loader is up from the stick?", "ok stick is in computer". The tool was written again for it, outside the tree as before. Deleted again on 16 Dec 2026, once the board had started the 1.7B from the drive. The drive was not empty: it held a laptop's Windows, and was erased whole first at his word ("delete windows from it", "and everything", "do it"). |
| D19 | Rule 1 says the card holds only our image, the model, two text files and Raspberry Pi's device tree. A card handed to someone then carries no word of what it is or whose, and the MIT licence asks that its notice go with every copy. May the card carry a sheet and the licence, as the Radxa fork's does? (Added 16 Dec 2026.) | Yes, on Tim Ellis's word of 16 Dec 2026, asked with the rule named and what it costs put to him: "yes". The tag `five-files` is the commit before it. | Two more files, both text: `README.txt` (`sdcard/README.txt`: what the card is, what it needs, the commands and settings, whose each file is, the clock) and `LICENSE.txt` (the tree's `LICENSE`). `tools/mksd.sh` copies them with the rest. No byte of any image and nothing the image reads: `fat.s` looks for `model.asmbin` by name. |
| D20 | Rule 3 says one of everything and no option without a user. The 1.7B image puts the model at 2 GiB and a copy of it every 2 GiB after (D11), which is the 16 GB board's memory. On a Pi 5 with 8 GB the third copy would start at 8 GiB, so none is made, and decode is 9.14 tok/s; the same image with the model from 1 GiB and the copies 1.5 GiB apart gives 14.71 there, where streams hold each other up within 1 GiB and not 2 (measured 17 Dec 2026, `docs/RPI5.md`). No one place serves both boards: four files in four regions of 2 GiB need 8 GiB of addresses above the first, and choosing by the RAM found would be a selection at run time. May the 1.7B have a second image for the 8 GB board, chosen when it is built (`RAM=8`)? (Added 17 Dec 2026.) | Yes, on Tim Ellis's word of 17 Dec 2026. He had raised it before anything was measured: "if we need a separate code path to make this optimal for this RAM chip (probably first port of call for optimisation) then perhaps we should fix it so it builds alternate versions for each board." Asked "Shall I add the `RAM=8` build option for the 1.7B image as decision D20?": "yep". The tag `one-layout` is the commit before it. | One more choice at build time beside `MODEL=`, `DISK=` and `DISPLAY=`: `make BOARD=rpi5 MODEL=1.7b RAM=8`, in a directory of its own. It is three constants in `board.inc` (`MODEL_AT`, `COPY_GAP`, and `ONE4`: a decoded token on two cores there, not three, which that board timed at 14.93 for 14.71) and three bytes of the image; no instruction is added and nothing is selected at run time. Without `RAM=8` every image is byte for byte what it was, the Makefile refuses `RAM=` with anything but the Pi's 1.7B, and the 0.6B keeps one image for both boards (its file and three copies fit 2 GiB apart in 8 GB). Each image is for its board: the 16 GB one on 8 GB makes no copies and is slow, the 8 GB one on 16 GB is not tried. |
| D21 | The plan says nothing of ours writes to a block device; D18 was the one exception, for the bench's NVMe drive. The 8 GB board's card had one partition of 630 MB, and the 1.7B's file is 1,081 MiB. May this computer format that one card again, a partition table and one FAT32 volume over the whole of it? (Added 17 Dec 2026.) | Yes, on Tim Ellis's word of 17 Dec 2026: "reformat the card when this bench is done"; then, told that the step sets the plan's rule aside for this one card and that he could do the erase himself in Raspberry Pi Imager instead, "4 is authorised" (step 4 of the order put to him). No tag: no file of the tree changed for it. | One card, once. No tool in the tree and none written: done by hand through udisks, without `sudo`, the device checked first by its model, size and label, and its files copied aside. `tools/mksd.sh` is as it was and only copies files into a mounted volume. Any other write to a device needs his word again. `docs/RPI5.md` has the log (17 Dec 2026). |
| D22 | The plan is Qwen3 on upstream's engine: every routine ported and credited (rule 7), one model format and one kernel (rule 3), tokens the oracle's (rule 8), and section 7 leaves Q4_0 and GGUF behind. LFM3-1.7B (Liquid AI) is another model: 13 convolution layers among 11 of attention, a gate a head, a window on five of them, a tokenizer of its own. No upstream has it in assembly, so its engine is written fresh, there is no oracle whose arithmetic it could repeat, and its 4-bit weights come only as the vendor's GGUF file. May there be a third image, for LFM3-1.7B? (Added 18 Dec 2026.) | Yes, on Tim Ellis's word of 18 Dec 2026: "research a from-scratch, platform-optimal additional support for LFM3-1.7B. this case is allowed vs rules.", and that night "add the new model". The tag `qwen-only` is the commit before it. What the next column holds was chosen while he was away, and is his to change. | A third image from the same tree, `MODEL=lfm3`, as `MODEL=1.7b` is one: nothing is selected at run time and the Qwen images do not change by a byte. `engine/lfm3.s` stands where `engine/transformer.s` does, with the same exports, so the platform, the pool, the output layer and the console are the ones there are. The layers' weights are the vendor's own 4-bit ones, from its file trained for 4 bits (QAD); Q4_0 was left behind for Qwen3 because it measured far from Q8_0 there, which says nothing of a model distilled for it. `tools/lfm3_export.py` lays their codes and scales out as rows `engine/matmul4.s` reads with one macro different, and changes none. The output layer alone is quantised again, from the file's Q6_K (6.6 bits a weight) to Q8_0 rows (8.5), so that `engine/matmul.s` and `engine/head2.s` serve as they are. What that alone does was measured on 20 Dec 2026 in the NumPy model (`docs/RPI5.md`): as the output layer it moves a logit by 0.07 at the most and no pick of 438; as the embedding as well, by 0.84 at the most, and 5 picks of 438 have another first. Activations are quantised to 8 bits in blocks of 32, as upstream's engine does for Qwen3 and as llama.cpp does on a CPU for 4-bit weights (its Q8_0: the same blocks and range, the block's scale kept as a 16-bit float where the engine keeps 32 bits): that is what lets the kernels be integer ones. This said "and llama.cpp does not" until 20 Dec 2026, which was wrong. Against float activations in the NumPy model, which is what llama.cpp computes on a graphics card and not on a CPU, 4 picks of 438 have another first, each where the two best logits lay within 0.09 (20 Dec 2026, `docs/RPI5.md`). Rule 8 cannot hold as written, and section 7 ("LFM3") says what stands in its place: a NumPy model of the engine's arithmetic, checked against llama.cpp on the vendor's file; the engine's own tokens, recorded from its plain path, with every pick held to that model's logits; the image held to those recordings token for token; the 4-bit kernel held to NumPy bit for bit. The model's file is Liquid AI's, under the LFM Open License v1.0, and is not in the repository (`NOTICE`). It has not run on a board (`docs/RPI5.md`, 18 Dec 2026). |
| D23 | LFM3's layers went through `engine/matmul4.s`, the Qwen3-1.7B's kernel (D22), which repeats the oracle's Q4_K arithmetic operation for operation. Rule 8 binds that arithmetic for Qwen3, and a kernel that takes each sub-block of 32 weights as one integer sum was rejected for it on 14 Dec 2026: its tokens would no longer be the oracle's. LFM3 has no oracle (D22), its weight is a scale times (code - 8) with no minimum, and on the board a prompt waited for that kernel (7.3 weights a cycle a core). May LFM3's image have a 4-bit kernel of its own (rule 3), with each 32 weights one exact integer sum scaled once, and its recordings replaced by that kernel's? (Added 18 Dec 2026.) | Yes, on Tim Ellis's word of 18 Dec 2026. He asked to "properly optimise/tune the model for this board bearing in mind the CPU and neon unit, performance without quality loss as before". Asked whether LFM3's kernel may sum in integers, which is on the rejected list for Qwen3: "Prototype and time first". With the prototype's figures put to him (a prompt 53.74 to 92.06 tok/s, decode 15.43 to 15.71, the check against the reference 18 picks of 3,851 not its first where it was 26 of 3,863, two of the five replies llama.cpp's to the last token where it was three): "Yes, and keep tuning on top". The tag `lfm3-qwen-kernel` is the commit before it. | `engine/lfm3mm.s` in LFM3's image, where `engine/matmul4.s` is in the 1.7B's, with that file's export, so `smp.s` and `engine/lfm3.s` call it as they did; `engine/matmul4.s` is again what it was before D22. For each sub-block: the sum of (code - 8) times the value, an integer and exact; the row's scale times the vector's, one product; the sum times that, added by one fused operation to one of four running sums; a row is (s0 + s1) + (s2 + s3). A batch goes four vectors at a time over weights opened once in the order that makes a lane of a dot product a sub-block (section 7, "LFM3"). The recordings are that kernel's: two of the five prompts' replies and the six conversations are other tokens than they were, each pick held to the reference again. On the 16 GB board a prompt is read at 93.14 tok/s where it was 53.74 and a reply written at 15.69 where it was 15.43 (`docs/RPI5.md`, 18 Dec 2026), and the image is 192 bytes smaller. The allowance is for this model's kernel: block sums stay rejected for Qwen3, whose images are byte for byte what they were. |
| D24 | D20 gave the Qwen3-1.7B a second image, for the Pi 5 with 8 GB, and had the Makefile refuse `RAM=8` with anything else. LFM3's image (D22) takes the 1.7B's places for its file and copies, so on that board its third copy would lie past the RAM as well and none is made: 10.59 tok/s for a reply there. May LFM3 have an image for the 8 GB board too? (Added 18 Dec 2026.) | Yes, on Tim Ellis's word of 18 Dec 2026: "can we fix the 8G pi5 version of this, if it will work?" The tag `lfm3-16gb-only` is the commit before it. | `make BOARD=rpi5 MODEL=lfm3 RAM=8`, in a directory of its own: D20's three constants for this model, three bytes of the image, no instruction added and nothing selected at run time. The Makefile takes `RAM=8` with the Pi's 1.7B or LFM3 and refuses it with anything else. On the 8 GB board its prompts and conversations give the recorded tokens at 97.31 tok/s for a prompt and 16.09 for a reply, where the 16 GB image gives 94.40 and 10.59 there; two cores for the output layer's first pass timed best there of two, three and four (`docs/RPI5.md`, 18 Dec 2026). Every other image is byte for byte what it was. Since 19 Dec 2026 its copies lie 1.5625 GiB apart, not D20's 1.5: one byte, 99.82 for 99.73 on a prompt and the reply the same. |
| D25 | D19 put one sheet and one licence on a card: `sdcard/README.txt`, which describes Qwen3 and says its model is Apache-2.0, and the tree's MIT `LICENSE`. A card made with `MODEL=lfm3` (D22) then says the wrong thing about its model, and Liquid AI's licence asks that a copy of it go with every copy of the model and that a changed file say it was changed. May an LFM3 card have a sheet of its own and that licence? (Added 20 Dec 2026.) | Yes, on Tim Ellis's word of 20 Dec 2026, told that it costs one more file and a line in the card tool: "fix the second sheet". The tag `one-sheet` is the commit before it. | `sdcard/README-lfm3.txt` goes on an LFM3 card as its `README.txt`, and it says the model's file is a changed copy and how; Liquid AI's licence goes on as `MODEL-LICENSE.txt`, an eighth file. The licence is not in this repository: `make MODEL=lfm3 model` fetches it beside the vendor's file, at the same pinned revision, and checks its sum. `tools/mksd.sh` takes the two as `SHEET=` and `TERMS=`, which the Makefile's `card` gives it for LFM3 and for nothing else. No byte of any image; a Qwen card is the seven files it was. |
| D26 | D22 found no oracle for LFM3, and section 7 put in its place a NumPy model within half a logit of the engine and the engine's own tokens as the recordings. Against llama.cpp on the vendor's file three of the five replies parted from llama.cpp's, where two logits lay 0.09, 0.05 and 0.01 apart, and what parted them was the order of the float operations and none of the three differences looked at (`docs/RPI5.md`, 20 Dec 2026). llama.cpp's logits on a CPU are the same from two builds and from a prompt as one batch or a token at a time, so it can be an oracle if the engine repeats what it computes. May LFM3's engine be made to give llama.cpp's logits bit for bit, on a branch, for a choice between the two? (Added 20 Dec 2026.) | Tried, on Tim Ellis's word of 20 Dec 2026: "try to match the llama.cpp arithmatic operation in a fork. report to me at the end results and performance so i can choose to merge it or not." While it was written: "that doesnt mean it has to be an exact copy if there is performance in the bag - output matters", and that the image be tuned on the Pi afterwards with the output held. The branch was `lfm3-llama-oracle`; the tag `lfm3-own-arithmetic` is the commit it left. **Merged into `main` on his word of 20 Dec 2026**, given the results and the speeds on the 8 GB board: "merge it". | Rule 8 holds for LFM3 as it is written. The oracle is llama.cpp (ggml-org/llama.cpp at 3ea58b1) on the vendor's file, on a CPU alone, as GCC 13.3 builds it for the Cortex-A76's instructions (`-DGGML_NATIVE=OFF -DGGML_CPU_ARM_ARCH=armv8.2-a+dotprod+fp16`) with glibc 2.39, at 4 threads, a context and a batch of 2,048, a turn's prompt one call and every other token a call of its own. The engine gives its logits, every bit of all 128,000: section 7 ("LFM3") has what was compared. What it took: the embedding and output layer are the vendor's Q6_K values, so nothing is quantised a second time (`.asmbin` v7); a vector is rounded as llama.cpp rounds it, in blocks of 32 before a 4-bit row and of 256 before the output layer; a row is one running sum, a fused step a block; the norm, the gated product, the gate, a convolution's sum and the rotation are llama.cpp's operation for operation; the exponentials are glibc's `expf` and ggml's own; the rotations are a table in the file, from glibc's `sinf` and `cosf` written again in the exporter; keys and values are kept as 16-bit floats, as llama.cpp keeps them (rejected for Qwen3, where they would change the oracle's output; here they are the oracle's); attention is summed in llama.cpp's three ways, by how it would have been given the token. How a sum is reached is the engine's own wherever the bits are the same: a batch four vectors at a time, a decoded token on the rows as they lie, and for a greedy pick the output layer's first pass (`engine/head2.s`) with only the listed rows by the exact arithmetic. `engine/matmul.s` is not in this image; `engine/lfm3x.s` and `engine/lfm3out.s` are. **What the oracle is tied to:** that one build. Another compiler fuses other products (GCC 13.3 fused three of a convolution's seven, and the product before a rounding); other thread counts join a long conversation's attention in other parts (from position 256 llama.cpp sums a single token's cells in as many parts as it has threads; the engine sums four whatever its cores); another C library has another `expf`. The recordings need that build to be made again (`tests/lfm3_record.py`, `tests/lfm3_oracle.c`, a C program for the host and the first in `tests/`). A model file exported before D26 is refused. The Qwen images are byte for byte what they were. Size and speed are in `docs/RPI5.md` (20 Dec 2026). Tuned on the 8 GB board with the output held, its image gives llama.cpp's tokens in all eleven checks there, reads the first parity prompt at 111.65 tok/s where the image before it read it at 99.82, and writes the reply at 16.41 where that one wrote its own at 16.22; on the 16 GB board, all eleven as well, 111.95 and 16.59 where it was 99.42 and 16.27. |
| D27 | The plan's models are Qwen3's two and, since D22, LFM3-1.7B. MiniCPM5-1B and MiniCPM5-2B (OpenBMB, Apache-2.0) are two more: 24 and 42 layers of attention and a feed-forward block, of width 1,536 and 2,048, 16 heads on 2 key heads of 128, 130,560 tokens, an output layer that is not the embedding, a tokenizer of their own. The vendor's 4-bit files (Q4_K_M) mix Q4_K rows with Q6_K rows, and llama.cpp runs both on a CPU with integer kernels. May there be images for them, written fresh and tuned for this board? (Added 21 Dec 2026.) | Yes, on Tim Ellis's word of 20 Dec 2026: "lets do minicpm5-1b on a branch, from scratch, take care to optimise it to this specific CPUs features and NEON". Asked which weights, he chose the vendor's Q4_K_M file. Then: "if its more efficient to do MiniCPM5-2B at the same time than separately, do that", and on 21 Dec 2026: "remember our mottor is "performance but not at a loss of quality" - remember to add performance, make it optimal for the CPU, NEON, platform, RAM etc." The branch is `minicpm5-1b`; the tag `no-minicpm5` is the commit before it. Merged into `main` at his word, 21 Dec 2026: "merge into main". | Two more images from the same tree, `MODEL=cpm5-1b` and `MODEL=cpm5-2b`, as `MODEL=lfm3` is one, and one engine for the two: nothing is selected at run time, and the Qwen and LFM3 images do not change by a byte. `engine/cpm5.s` stands where `engine/lfm3.s` does and `engine/cpm5mm.s` where `engine/lfm3mm.s` does; `engine/lfm3x.s` serves both models (the norm, the exponentials, the activation, attention over 16-bit keys and values); `engine/head2.s`, `engine/lfm3out.s` and `engine/matmul.s` are not in these images. The 2B's image differs from the 1B's in three constants, each its own because the board timed it so or the vendor's file needs it: where its tokenizer cuts before a number, the weights a batch opens at a time, and on the 8 GB board how far apart the copies lie. Rule 8 holds as it is written, as for LFM3 since D26: the oracle is llama.cpp at 3ea58b1 on the vendor's file, in D26's build, and the engine gives its logits bit for bit, all 130,560 (section 7, "MiniCPM5"). So the weights are the vendor's, every one: `tools/cpm5_export.py` lays the Q4_K codes and the Q6_K values out in the kernels' order, six bits a value as the vendor has them, and computes none again (`.asmbin` v8); the vector is rounded as llama.cpp's Q8_K, per 256; a row's sum is llama.cpp's. Sums in integers and keys and values as 16-bit floats are rejected for Qwen3, where they would change the oracle's output; here they are the oracle's. The output layer is 6-bit rows as any other matrix's, and every row is taken for every token: with the other images' two stages, 25,000 to 90,000 of the 130,560 rows were taken a second time and a reply was written at 21.41 tok/s where it was 24.89 without (`docs/RPI5.md`, 21 Dec 2026). Each model has an image for each board, as D20 and D24 have (`RAM=8`). On the 8 GB board, through the loader, every token is llama.cpp's in six prompts and six conversations of each model; the 1B reads the first parity prompt at 187.24 tok/s and writes the reply at 28.94, the 2B at 69.76 and 11.40. The images are 29,868 and 29,884 bytes, 2,332 and 2,316 less than LFM3's. The models' files are OpenBMB's, under Apache-2.0, and are not in the repository (`NOTICE`). Both start by themselves there from a card and from a stick. On the 16 GB board each has run the first parity prompt through the loader and no more (`docs/RPI5.md`, 21 Dec 2026). |
| D28 | The plan's models are Qwen3's two and, since D22 and D27, LFM3-1.7B and MiniCPM5's two. Qwen3.5-0.8B, -2B and -4B (Alibaba Cloud's Qwen team, Apache-2.0) are three more, and not Qwen3 made larger: three layers of four are recurrent (a Gated DeltaNet: a convolution over four positions and a state of 128 by 128 floats a head that each token changes) and the fourth is attention with a gate, heads of 256; 24 layers of width 1,024 and of 2,048, and 32 of 2,560; 248,320 tokens, a tokenizer of its own. Section 7 left upstream's Qwen3.5 behind. The Qwen team publishes no 4-bit files; third parties' mix Q4_K, Q5_K, Q6_K and Q8_0 rows. May there be images for them? (Added 21 Dec 2026.) | Yes, on Tim Ellis's word of 21 Dec 2026: "lets add qwen 3.5 support for 0.8B, 2B and 4B (4B might not fit on 8GB) before we do all the boot-loader starts. lets do it in a branch. again while doing this if existing qwen support is reused review this for cpu/neon/platform specific optimisations, add the new support. performance but not at a loss of quality." Asked which weights, he chose unsloth's Q4_K_M files; asked whether the 0.8B should be 8-bit as the Qwen3-0.6B is, he chose Q4_K_M for it too. The branch is `qwen35`; the tag `no-qwen35` is the commit before it. | Three more images from the same tree, `MODEL=q35-0.8b`, `q35-2b` and `q35-4b`, and one engine for the three: nothing is selected at run time, and the other images do not change by a byte. `engine/q35.s` stands where `engine/cpm5.s` does; `engine/q35x.s` has what no other model has (the state, the convolution, the gates, the 8-bit rows, the rotation); `engine/cpm5mm.s` serves these models too, with 5-bit rows added, and so does `engine/lfm3x.s`, with heads of 256. Nothing is from upstream's Qwen3.5 path, which has the 2B alone at 8 bits with arithmetic of its own. Rule 8 holds as it is written, as for LFM3 since D26: the oracle is llama.cpp at 3ea58b1 on unsloth's files, in D26's build, and the engine gives its logits bit for bit, all 248,320 (section 7, "Qwen3.5"). So the weights are the file's, every one (`tools/q35_export.py`, `.asmbin` v9), and what is rejected for Qwen3 as not the oracle's is the oracle's here, as in D27. A state cannot be cut back as a cache can, so four of each are kept: a decoded token's guesses and a prompt that is stopped go on from the right one, and none is copied. Each model has an image for each board (`RAM=8`); the 4B's file is 2.56 GiB, and on the 8 GB board there is room for one copy of it where the others have three. The Pi's images are 35,880 bytes each, 6,380 more than MiniCPM5's: 3,568 the forward pass against 1,984, 1,580 the new routines, 1,680 the 5-bit rows, 1,700 attention with heads of 256 written out. **No image has run on a board yet (21 Dec 2026): where the file and its copies lie, the chunks and the cores a decoded token takes are MiniCPM5's or first guesses, and there are no speeds.** The models' files are the Qwen team's and unsloth's, under Apache-2.0, and are not in the repository (`NOTICE`). |

## 2. Rules

The eight design rules, restated from the plan. They outrank convenience; when one conflicts with a shortcut, work stops and a person decides.

1. **Pure assembly.** A64 only. Nothing third-party is linked in. The card holds our image, the model, two text files and Raspberry Pi's device tree, and since 16 Dec 2026 a sheet and the licence (D19); an LFM3 card has that model's sheet and Liquid AI's licence as well (D25).
2. **Size is a tracked number.** As small as it can be while giving the best performance without losing quality; no fixed limit (Tim Ellis, 9 Dec 2026, in place of a budget of 40 KB). Every milestone reports it per file, and a change that adds bytes says what they buy.
3. **One of everything.** One board (plus QEMU `virt` as a test double chosen at assemble time), one model format, one matmul kernel in the shipped image, no run-time feature selection. Since 9 Dec 2026 the shipped image's arithmetic may be this board's own, tuned for the Cortex-A76 (Tim Ellis: "we are doing per-device optimisations, so our own kernel for this build is fine"); each such piece is decided in M8. One exception, decided by a person (D12): the output layer's coarse first pass for a greedy pick. Every logit that can matter still comes from the one kernel. That kernel has a second loop for two vectors at a time, the same arithmetic (D13). A second image, for Qwen3-1.7B, reads Q4_K layer rows with a kernel of their own beside the Q8_0 one, chosen when it is built (D17). A third, for LFM3-1.7B, has that model's layers in the place of Qwen3's (D22) and reads the vendor's 4-bit rows with a kernel of its own in the place of the 1.7B's (D23).
4. **Direct calls.** No syscall emulation, no interface structs, no adapter layers.
5. **Upstream's machine model.** Identity map with large blocks, interrupts masked, everything polled, a bump arena, a spin-barrier thread pool.
6. **One file per concern**, mirroring upstream.
7. **Ported means rewritten**, credited in the file header and `NOTICE`. `engine/lfm3.s` is not a port: no upstream has that model, and it is written from the vendor's description of it (D22). Its arithmetic since D26 is llama.cpp's, rewritten in `engine/lfm3x.s`, `engine/lfm3out.s` and `engine/lfm3mm.s` and credited there. `engine/cpm5.s` (D27) is not a port either: MiniCPM5's forward pass is written from llama.cpp's reading of the vendor's file, and its arithmetic is llama.cpp's, rewritten in `engine/cpm5mm.s` and `engine/lfm3x.s` and credited there. `engine/q35.s` (D28) is the same for Qwen3.5: from llama.cpp's reading of the model, its arithmetic llama.cpp's, rewritten in `engine/q35x.s` and those two files; upstream's own Qwen3.5 routines were looked at and are not ported.
8. **Hard numerical verification.** Verification code lives in `tests/`, never in the image. LFM3 has no oracle; section 7, "LFM3", says what holds it instead (D22).

## 3. Conventions

### Toolchain

- GAS syntax, plain `.s` files, no C preprocessor. Every file assembles with GNU `as` and with clang's integrated assembler, and both must produce the same bytes (checked by `make test`).
- Every file starts with `.arch armv8.2-a+dotprod`. The Makefile passes `-march=armv8.2-a+dotprod` as well.
- Allowed beyond base ARMv8.0: NEON `sdot` (dotprod), the `crc32b` instruction, and LSE atomics. All three are present on the Cortex-A76. Not allowed: SVE, i8mm, half-precision arithmetic (`fcvtl` half-to-single is base NEON and is allowed).

### Registers

Calls between files follow AAPCS64 exactly:

| Registers | Use |
| --- | --- |
| x0-x7, v0-v7 | Arguments and results |
| x8-x17, v16-v31 | Scratch; a callee may destroy them |
| x18 | **Never used**, read or written |
| x19-x28, the low halves of v8-v15 | Callee-saved |
| x29, x30 | Frame pointer and link register; saved as a pair by any routine that calls another |
| sp | 16-byte aligned at all times; registers are pushed in pairs |

A routine that is called only from inside its own file may use a private contract (for example "preserves everything except x0 and v0-v3"). Such a routine is not `.global`, and its header comment states the contract. The kernel test driver reaches these routines by making their symbols global in a copy of the object (`objcopy --globalize-symbol`); the source stays private.

There is no per-core register. A core learns its number from the argument PSCI passes it and keeps it on its own stack.

### Addressing

The image is linked at address 0 and runs wherever it is loaded, so absolute addresses are forbidden:

- Symbols are reached with `adr`, or `adrp` + `add` through the `adrl` macro.
- No `ldr xN, =symbol` and no `.quad symbol`. Constant pools may hold numbers, never addresses.
- Jump and string tables store offsets relative to the table.

`make test` fails if the linked image contains any relocation.

### Naming

- Routines are `lower_snake_case`, prefixed by their file's concern: `uart_putc`, `fdt_find`, `smp_init`, `tok_encode`, `fb_putc`.
- Names inherited from upstream lose their x86 suffixes: `rmsnorm_avx2` becomes `rmsnorm`, `fast_expf_avx2` becomes `expf8` (it handles eight lanes at a time).
- Globals are `g_name`. Assemble-time constants are `UPPER_CASE`; struct offsets carry their struct's prefix (`HDR_DIM`, `CTX_BUF_X`), as upstream.
- Local labels are numeric (`1:`, `2b`) for short jumps and `.Lname` for anything further than a screen.

### File headers

Every `.s` file opens with a comment block naming: what the file does, the routines it exports with C-style prototypes and register contracts, and where each ported routine came from (project, file, commit). `NOTICE` at the repository root repeats the credits with both MIT licence texts.

### Macros

Macros are kept few. Those shared between files live in `macros.inc`:

| Macro | Expands to |
| --- | --- |
| `fn name` | `.global` and the label of an exported routine |
| `adrl reg, sym` | `adrp` + `add :lo12:`, for symbols in `.bss`; `.text` and `.rodata` are within reach of a plain `adr` or a literal `ldr` |
| `push2 a, b` / `pop2 a, b` | `stp a, b, [sp, #-16]!` / `ldp a, b, [sp], #16` |

A file may define a macro of its own for a kernel body that is repeated with different registers (the 32-byte block of `matmul.s` is one). Its comment names every register it touches that is not an argument. Not allowed anywhere: a macro that hides a branch or a call. Plain repetition uses `.rept` or `.irp`.

### Sections

`.text.boot` (the Image header and entry, first in the image), `.text`, `.text.init` (core bring-up in `smp.s`: the Linux test driver links with `--gc-sections`, which drops it and with it the pool's only references to the platform), `.rodata`, `.late`, `.bss`. `.late` (13 Dec 2026) is code linked after everything else: where the matmul kernels lie decides a prompt's rate by tenths of a percent, so code added later goes there, where it moves nothing. `.last` (14 Dec 2026) is the same for the platform, linked behind `.late` in the same output section. The platform's routines that run during a prompt (the pool in `smp.s`, `runtime.s`, the kernel's turn) are as sensitive to where they lie as the kernels are: 8 bytes added before them cost a prompt 0.14% (`docs/RPI5.md`, 14 Dec 2026). So a platform routine before the engine stays as long as it is, and what is added to the platform goes in `.last`: the drivers' `disk_stop`, and what the screen's sizes added (the way out of `fb_init`, `fb_size`, `down`, `clean`, the two commands and `/reboot`, one message). There is no `.data`: nothing in the image is initialised and writable, so the flat binary ends where `.late` ends and `.bss` costs no bytes on the card.

## 4. File map

| File | Contents | Reference |
| --- | --- | --- |
| `boot.s` | Image header, entry at EL2 or EL1, drop to EL1, BSS clear, CPU feature check, page table, MMU and caches, exception vectors, call into `kernel_main` | Upstream `boot.asm`, written fresh |
| `fdt.s` | Device-tree reader: `/memory`, `/reserved-memory` and the memory reservation block, `/chosen` bootargs and initrd range, `/cpus` core list, `/psci` method | None upstream (Multiboot); written fresh |
| `drivers.s` | PL011 for two ports (the LLM port's receiver says when the UART has lost bytes), generic timer, mailbox property call, the firmware's frame buffer (`fb_init`) or, in a Pi image built without the screen, the firmware's display channels stopped (`fb_off`), PSCI reset and power-off, the Pi's watchdog (`wdog`, and `sys_stop`, which ends it), `con_*` console output and line input | Upstream `drivers.asm`, written fresh |
| `fbcon.s`, `font8x8.inc` | 80x25 text console on the firmware's frame buffer, 16-bit pixels (M7) | Upstream `fbcon.asm` |
| `runtime.s` | Arena, model binding, bootargs parsing, number parsing and printing | Upstream `runtime.asm` |
| `smp.s` | Core discovery and PSCI start, spin-barrier pool, `par_matmul`, `par_attn`, `par_silu`, `par_head2`, `smp_stop` | Upstream `smp.asm` |
| `kernel.s` | Banner, REPL, slash commands, chat loop, generation loop shared by both ports | Upstream `kernel.asm` |
| `serial.s` | LLM port: COBS, CRC, frame receive and send, request handling | Ours; no reference |
| `sd.s` | The Pi's card slot, polled: the card to 1.8 V and SDR104, blocks read through the host's buffer; its clock is stopped once the model is in RAM (`disk_stop`, which `fat.s` calls on its way out). Never writes (D14) | Ours; facts from the SD host and physical layer specifications; the BCM2712's two settings from Linux's `sdhci-brcmstb.c`, read as a reference |
| `fat.s` | `model.asmbin` from the root directory of the card's first partition: MBR or GPT, FAT32, the long-name entry, cluster chains read a run at a time; all of it once more if the first try gives nothing (the card is then at 50 MHz) | Ours; facts from Microsoft's FAT specification |
| `fan.s` | The Pi's fan connector: the fan started through RP1's second PWM block and its speed set once a second from the chip's temperature; the watchdog fed at the same look; the cores' rate, set at the first look and whenever the fan has stopped or started since the last (D15) | Ours; facts from Raspberry Pi's device tree and Linux's `pwm-rp1.c`, `clk-rp1.c`, `pinctrl-rp1.c` and `pwm-fan.c`, read as a reference |
| `board.inc` | Assemble-time constants for `BOARD=rpi5` or `BOARD=virt` | Ours |
| `macros.inc` | The macros above | Ours |
| `engine/constants.inc` | `.asmbin` header, tokenizer and context struct offsets | Upstream `shared/constants.inc` |
| `engine/math.s`, `matmul.s`, `tokenizer.s`, `transformer.s` | The inference engine | Upstream `shared/*.asm` as specification; jpr5 `aarch64/*.s` as the A64 form |
| `engine/matmul4.s` | The Q4_K rows of the 1.7B image's layers (D17); not in the 0.6B image | jpr5 `aarch64/q4.inc`, its exact Q4_K kernel; no upstream file |
| `engine/lfm3mm.s` | The 4-bit rows of LFM3's layers (D23), in that image in the place of `engine/matmul4.s`: each 32 weights an integer sum, scaled once, a row one running sum (D26); a batch four vectors at a time and two rows a pass, two to four vectors on the rows as they lie | The sums are llama.cpp's (MIT; its Q8_0 rounding and its Q4_0 by Q8_0 product), reached our way; the frame (chunks opened once on the stack, the next asked for meanwhile) is `engine/matmul4.s`'s |
| `engine/head2.s` | The output layer in two stages for a greedy pick: the coarse copy, its first pass, the list of rows to redo (D12) | Ours, from the Radxa fork; no reference |
| `engine/lfm3.s` | LFM3-1.7B's forward pass (D22), in that image in the place of `engine/transformer.s`: the convolution and attention layers, the gates, the window, the two rotations | Ours. The model from Liquid AI's description of it (its model card, configuration and reference code) and llama.cpp's reading of its file, all read as references; no code of theirs |
| `engine/lfm3x.s` | LFM3's float routines as llama.cpp computes them (D26): the norm, the gated product, the gate, the rotation, the two exponentials, attention's three ways | Rewritten from llama.cpp (MIT) `ggml/src/ggml-cpu`; `expf` from ARM Optimized Routines (MIT or Apache-2.0 with the LLVM exception), as glibc 2.39 has it |
| `engine/lfm3out.s` | LFM3's embedding and output layer on the vendor's Q6_K values (D26): a row as floats, the vector rounded in blocks of 256, a row's logit; and what `engine/head2.s` needs of these rows | Rewritten from llama.cpp (MIT) `ggml/src/ggml-quants.c` and `ggml-cpu/arch/arm/quants.c` |
| `tools/lfm3_export.py` | The vendor's GGUF file to `.asmbin` v7 (D22, D26): the tokenizer's tables, the embedding's Q6_K values, each layer's norms and 4-bit rows, the table of rotations | Ours; the GGUF container and its Q4_0 and Q6_K blocks from llama.cpp's description of them; `sinf` and `cosf` rewritten from ARM Optimized Routines, as glibc 2.39 has them |
| `engine/cpm5.s` | MiniCPM5's forward pass (D27), in those two images in the place of `engine/lfm3.s`: attention with 16 heads on 2 key heads and a feed-forward block, layers of unequal size, the output layer as a matmul | Ours. The model from OpenBMB's configuration and llama.cpp's reading of its file; the frame is `engine/lfm3.s`'s |
| `engine/cpm5mm.s` | MiniCPM5's rows (D27), in those images in the place of `engine/lfm3mm.s`: the vendor's Q4_K rows and its Q6_K rows, six bits a value, times a vector rounded per 256; the output layer's rows among the 6-bit ones; an embedding row; the rotation of adjacent pairs | The sums are llama.cpp's (MIT; `ggml-cpu/arch/arm/repack.cpp`, `ggml-cpu/repack.cpp`, `ggml-quants.c`, `ggml-cpu/ops.cpp`), taken this tree's way; the frame is `engine/lfm3mm.s`'s |
| `tools/cpm5_export.py` | The vendor's GGUF file to `.asmbin` v8 (D27): the tokenizer's tables, the output layer and each layer's 4-bit and 6-bit rows in the kernels' order, the embedding's Q4_K blocks as they are, the table of rotations | Ours, on `tools/lfm3_export.py`; the Q4_K and Q6_K blocks from llama.cpp's description of them |
| `engine/q35.s` | Qwen3.5's forward pass (D28), in those three images in the place of `engine/cpm5.s`: three recurrent layers and one of gated attention in every four, each with a feed-forward block; the four states a recurrent layer keeps; the output layer as a matmul over the embedding's rows | Ours. The model from llama.cpp's reading of it (`src/models/qwen35.cpp`, `delta-net-base.cpp`); the frame is `engine/cpm5.s`'s |
| `engine/q35x.s` | What only Qwen3.5 has (D28): a head's state through a token, the convolution over four positions, the activation and the unit length of its inputs, the 8-bit rows, the decay and the gates, the rotation of pairs 32 apart | Rewritten from llama.cpp (MIT; `ggml-cpu/ops.cpp`, `vec.h`, `unary-ops.cpp`, `arch/arm/repack.cpp`, `ggml-quants.c`, `src/models/models.h`); its `log1pf` from glibc 2.39's, which is Sun's fdlibm |
| `tools/q35_export.py` | unsloth's GGUF file to `.asmbin` v9 (D28): the tokenizer's tables, the output layer, which is the embedding, and each layer's 4-bit, 5-bit, 6-bit and 8-bit rows in the kernels' order, the table of rotations | Ours, on `tools/lfm3_export.py` and `tools/cpm5_export.py`; the Q5_K and Q8_0 blocks from llama.cpp's description of them |
| `tests/` | Linux test driver, kernel vector runner, QEMU and hardware tests | Ours |

### What the engine needs from outside

Rule 4 forbids a syscall-shaped shim. Upstream's bare-metal build keeps one (`sys_mmap_anon`, `sys_write_all`, `sys_clock_ns` in `runtime.asm`); we do not. The engine has six imports, all plain functions:

| Import | Provided by | Purpose |
| --- | --- | --- |
| `arena_alloc(size) -> ptr` | `runtime.s` | 64-byte-aligned memory, never freed and not cleared: the engine writes every buffer before it reads it |
| `par_matmul(W, x, out, M, K)` | `smp.s` | Quantise `x` once, then run `matmul_range` over all rows on all cores |
| `par_attn(kv_base, pos, n_kv_heads, n)` | `smp.s` | Run `attn_range` over all kv heads for the `n` tokens at `pos` onwards, as one job: on all cores for a batch, on the calling core for one token (on the Pi 5 a single token's attention is memory reads that four cores only slow). `attn_range` walks the cache in blocks of 32 positions and does every token's work on a block before the next, so a batch reads a layer's keys and values from memory once |
| `par_silu(gate, up, n)` | `smp.s` | `silu_mul` over all values on all cores |
| `par_head2(x, out)` | `smp.s` | The output layer for a greedy pick: quantise `x` as `par_matmul` does, `head2_range` over all rows on all cores, then `matmul_list` over the rows `head2_scan` listed |
| `par_head2_rows()` | `smp.s` | Once, at `model_init`: `head2_rows` builds the coarse copy on all cores |

The engine never prints and never reads the clock. `tok_bytes(id)` returns a pointer and a length, and the caller writes them to whichever port asked. Timing is taken in `kernel.s`.

The Linux test driver in `tests/` links `engine/*.o` and `smp.o`, and supplies `arena_alloc` (an `mmap` filled with `0xff`, so that reading an unwritten buffer cannot pass by luck), `cpu_off`, file mapping and output. In place of `smp_init` it starts threads with `clone`, each entering the same worker loop. No syscall appears in `engine/` or `smp.s`.

## 5. Boot and memory

### Entry

The image begins with the 64-byte arm64 Linux Image header, flags `0xa` (little-endian, 4 KiB pages, load anywhere). The Pi firmware and QEMU `-kernel` both recognise it and enter with the device-tree pointer in x0. `tests/hello.s` already proves this path on QEMU.

`boot.s`, in order:

1. Mask interrupts. Save x0. Read `CurrentEL`.
2. If at EL2: set `HCR_EL2.RW`, enable FP/SIMD for lower levels, give EL1 the physical counter, and `eret` to EL1.
3. Set the stack, clear BSS, enable FP/SIMD (`CPACR_EL1`).
4. Check `ID_AA64ISAR0_EL1` for dotprod and CRC32. If either is missing, print one line on the console UART and halt.
5. Fill the page table, set `MAIR`, `TCR`, `TTBR0`, then enable the MMU and both caches.
6. Point `VBAR_EL1` at the image's own first byte. Every exception prints its syndrome, return address and fault address, then halts. Interrupts stay masked for the life of the image.
7. Call `kernel_main` with the device-tree pointer.

**The vector table costs no bytes.** A vector table is 2 KiB, almost all of it padding, and must sit on a 2 KiB boundary. Both loaders place the image on a 2 MiB boundary, so the image's first 2 KiB serve as the table. With interrupts masked and nothing running below EL1, the only vectors that can be taken are the four "current level, own stack" slots at offsets `0x200` to `0x380`; `boot.s` places a branch at each with `.org` and fills the space between them with its own code and strings. Slot 0 is the Image header's branch to `_start`, which is never taken as a vector.

Secondary cores enter at a second label in `boot.s` and run steps 2, 3 (stack and FP only), and 5 (register loads only; the table is shared), then jump into the pool's worker loop. Every core therefore has the same FP, cache and translation state as the boot core, as upstream ensures for its APs.

### Address space

One translation table does the whole job. With 4 KiB pages and a 39-bit address space (`T0SZ` = 25), translation starts at level 1, where each of the 512 entries maps a 1 GiB block. The table is a single 4 KiB page in BSS. 39 bits reach 512 GiB, which covers the Pi's RP1 at `0x1F_0000_0000`.

| `BOARD` | Normal memory (cached, write-back) | Device memory | Unmapped |
| --- | --- | --- | --- |
| `rpi5` | Entries 0-63: everything below `0x10_0000_0000` | Entries 64-127: `0x10_0000_0000` to `0x1F_FFFF_FFFF` | The rest |
| `virt` | Entries 1-511: RAM starts at `0x4000_0000` | Entry 0: UART at `0x0900_0000` and the other devices | None |

The split is a pair of constants in `board.inc`; the fill loop has no run-time decisions. Device memory is mapped execute-never.

Unverified, to confirm in M5: that every byte of Pi 5 RAM, on every memory size, lies below `0x10_0000_0000`. If the device tree says otherwise, the split moves.

### RAM and the arena

`fdt.s` produces a list of usable RAM ranges: `/memory` minus the memory reservation block, minus `/reserved-memory` regions, minus the device tree itself, minus the image (through the end of BSS), minus the initrd. `runtime.s` then takes the **largest** remaining range as the arena, as upstream does.

Allocation is a bump pointer. Nothing is ever freed. In order:

1. **Model**: on the Pi, 614 MiB read from the card (D14) to the longest free stretch of the first RAM range, before the arena is chosen: low, so that its copies (D11) fit in the ranges after it on a board with less RAM. The file allocation table is read to the end of that stretch and is not kept. On QEMU the model is the initrd, used where the loader put it. Either way it takes no arena space.
2. **Engine buffers**: scratch vectors, RoPE tables, logits, and the KV cache. Upstream reports 449 MiB at the default context of 2,048.

Two addresses are fixed because decode on the Pi is up to 2.8% slower elsewhere (measured, `docs/RPI5.md`, 12 Dec 2026): `g_xq`, the quantised vector in `engine/matmul.s`'s BSS, lies 0x740 after a multiple of 128 KiB, and the arena starts 0xd00 into a 4 KiB page. They were found at 3.0 GHz; at 2.4 GHz none of 57 other places is faster. Neither depends on what else the image holds. In the image for Qwen3-1.7B `g_xq` lies 0x840 after the multiple, where its decode is 0.8% faster than at 0x740 (`docs/RPI5.md`, 15 Dec 2026); the arena starts where the 0.6B's does.

Total for the Pi: about 1.07 GiB without the copies, as the plan estimates. A 2 GB board has two usable ranges in practice (firmware reserves memory near the top of the first gigabyte); if neither is large enough alone, the model and the buffers go in different ranges. That is the one case where the arena needs a second range, and it is decided in M5 from the real device tree.

### Stacks and BSS

| Item | Size |
| --- | --- |
| Translation table | 4 KiB |
| Stacks | 64 x 16 KiB (the 1.7B image, D17: 64 x 64 KiB; `engine/matmul4.s` opens a chunk of rows on the stack) |
| Per-core done flags | 64 x 64 bytes |
| Quantised activation buffer (`q8_xq`, `q8_xs`) | 16 KiB + 2 KiB |
| Context struct, option values, line buffer, frame buffers | about 12 KiB |
| The screen's characters (M7) | 2 KiB |

About 1.1 MiB of BSS, none of it stored in the image file. (Upstream's is 2.1 MiB, for the same reason: stacks for 64 cores.)

## 6. Parallelism

`smp.s` is upstream's `smp.asm` on ARM firmware interfaces: the same discovery-then-wake sequence, the same pool, the same partition. What changes is only where the facts come from (device tree instead of ACPI) and how a core is woken (PSCI instead of INIT-SIPI-SIPI).

| Step | Upstream `smp.asm` | Ours |
| --- | --- | --- |
| Discover cores | ACPI MADT: one Local APIC entry per core | Device tree: one `/cpus/cpu@N` node per core; its `reg` is the core's MPIDR affinity |
| Identify the boot core | Local APIC ID register | `MPIDR_EL1` |
| Wake a core | INIT, SIPI, SIPI through the Local APIC, into a real-mode trampoline | PSCI `CPU_ON(reg, entry, tid)` through the conduit named by `/psci` `method` (`smc` or `hvc`); the core arrives in 64-bit mode at our entry point |
| Per-core setup | Trampoline to long mode, then the boot core's FPU and paging state | `boot.s` secondary entry: EL1, FP, the shared translation table, caches |
| Wait for cores | Until all report in, or 150 ms | The same |
| Limits | 64 cores, `threads=N` | The same |

### Bring-up

`smp_init(max_threads)`, called once from `kernel_main`:

1. Walk `/cpus`. Record up to 64 affinity values; the one equal to this core's `MPIDR_EL1` is thread 0. The number found is `g_smp_total`.
2. If `threads=1` was given, wake nothing. Otherwise wake `min(total, threads) - 1` cores with `CPU_ON`, passing each its thread number, and giving each its own 16 KiB stack.
3. Each woken core runs the secondary entry in `boot.s`, increments `g_smp_online` atomically, and enters the worker loop.
4. Wait until `g_smp_online` reaches the target or 150 ms pass. The pool then uses the cores that are online; a core that failed to start is reported, not fatal.

The banner prints online and detected cores, as upstream's does. Nothing about core count or numbering is assembled into the image: the Pi's `reg` values (`0x000`, `0x100`, `0x200`, `0x300`) and QEMU's (`0`, `1`, `2`, ...) are both just what the device tree says.

### Pool

The pool is upstream's: lock-free, the boot core working alongside the others. One difference (10 Dec 2026, from the Radxa fork): a worker with no job sleeps in `wfe` where upstream spins, and `run` and `smp_stop` send `sev` after the generation changes. An event sent between a worker's look at the generation and its `wfe` is kept by the core, so none is lost.

- **Job block.** One shared record: weights, input, output, row count `M`, width `K`, on its own 64-byte line with the generation counter. `K = 0` marks an attention job, where `M` is the kv head count and the vector count is the batch's tokens; `K = 1` a SiLU job, `M` in fours of values; `K = 2` the quantising of one input vector, `M` in 32-value blocks (both from the Radxa fork, 10 Dec 2026: upstream does them on the calling core). `K = 3`, `4` and `5` are the output layer's jobs (D12): its first pass, `M` in fours of rows; the listed rows, `M` their count; and the building of its coarse copy, once.
- **Publish.** The caller fills the job block and increments the generation with `ldaddal` (upstream: `lock xadd`).
- **Worker.** Waits, in `wfe` between looks, reading the generation with `ldar` (upstream: plain load, sufficient under x86 ordering). On a change it checks the stop flag, runs its slice if its thread number is below the active count, and writes the generation it served to its own done flag with `stlr`. Each done flag has a 64-byte line to itself.
- **Boot core.** Runs slice 0, then spins on each worker's done flag in turn until it equals the new generation.
- **Partition.** Upstream's balanced split, unchanged: thread `t` of `n` takes rows `[ceil(t*M/n), ceil((t+1)*M/n))`, and the last thread ends at `M`.
- **One thread.** With one active thread, `par_matmul` and `par_attn` tail-call the range routine directly and the pool is not touched. `par_matmul` does the same for a single vector at any thread count: on the Pi 5 one core reads weights from memory as fast as four. `par_attn` does it for a pass of up to three tokens, a decoded token and its guesses (section 8): the keys and values come from memory too, and four cores reading the one cache get half of what one does (D11). In the 1.7B image (D17) a single vector's rows go to three cores, since one core's arithmetic on Q4_K rows is slower than memory; a fourth lowers decode. The output layer's first pass, and the making of its coarse copy, go to three cores in both images, for a fourth lowers decode there too (`ONE4` in `board.inc`; `docs/RPI5.md`, 14 and 15 Dec 2026).
- **Stop.** `smp_stop` sets the stop flag and bumps the generation; each worker then calls PSCI `CPU_OFF`. It is called before power-off and reboot.

`par_matmul` quantises each input vector before the rows, as a job of its own.

**The output layer in two stages (10 Dec 2026; not upstream's; D12).** For a greedy pick (`temp` 0, the default) `forward` is asked for want_logits 2 and calls `par_head2` in place of `par_matmul`. `engine/head2.s` keeps the output matrix a second time at half the size: each row at one scale, 64 of its columns as int8 (those with the largest final-norm gains) and the rest as 4-bit codes for sixteen levels. The first pass reads that copy against a 15-bit copy of the activations and gives every row an upper and a lower limit of its logit; the limits are derived in the file's header. Rows whose upper limit reaches the largest lower limit are listed and `matmul_list` gives each its logit by the kernel's own arithmetic, so `argmax` returns the token the whole matmul would. A sampled token (`temp` above 0) takes the whole matmul as before. On the Pi thread t's fours of rows are written and read `t g_gap` bytes after their place in the copy, in the room `mem_copies` keeps after each copy of the weights, so that the first pass, like the matmuls, has no two cores reading the same 2 GiB.

Every row's result depends only on that row and the shared input, so output is identical at every thread count. That property is tested, not assumed: M2 checks 1 and 4 threads against the references, and M3 repeats it on QEMU at several `-smp` values.

## 7. Engine port

### Order

Routines are ported in dependency order, and each must pass its kernel vectors before the next is started: `math.s` leaf routines, then `matmul.s`, then `tokenizer.s`, then `transformer.s`. The vectors are in `tests/expected/kernels/` (27 kernels, recorded from jpr5's exact build), keyed by upstream's routine names; the runner maps them to ours.

### Inventory

Every routine exported by upstream `shared/`, with its fate. "A64 form" names the jpr5 file whose translation is the starting point for the rewrite.

**`math.asm`**

| Upstream routine | Fate | Our name | A64 form |
| --- | --- | --- | --- |
| `fast_expf_avx2` | Keep | `expf8`, and `expf16` for four vectors (D16), which leaves out the upper clamp: its callers' values are never above zero | `math.s` |
| `fast_expf_scalar` | Keep | `expf1` | `math.s` |
| `fast_sincos_f64` | Keep (RoPE tables) | `sincos64` | `math.s` |
| `fast_sincosf` | **Drop**: no caller anywhere in upstream | | |
| `log_f64`, `exp_f64` | Keep (RoPE frequencies) | `log64`, `exp64` | `math.s` |
| `init_rope_freqs` | Keep | `rope_init` | `math.s` |
| `compute_rope_cs` | Keep; called for every position once, at `model_init` (13 Dec 2026) | `rope_cs` | `math.s` |
| `rope_apply_avx2` | Keep | `rope_apply` | `math.s` |
| `rmsnorm_avx2` | Keep | `rmsnorm` | `math.s` |
| `softmax_avx2` | Keep | `softmax` | `math.s` |
| `silu_mul_avx2` | Keep | `silu_mul` | `math.s` |
| `vec_add_avx2` | Keep | `vec_add` | `math.s` |
| `argmax_f32` | Keep | `argmax` | `math.s` |
| `sample_top_p` | Keep (`temp=`, `topp=`, `seed=`, GENERATE fields) | `sample_top_p` | `math.s`. The two sums are upstream's, in its order, but pass every sixteen probabilities none of which is kept (13 Dec 2026) |

**`matmul.asm`**

| Upstream routine | Fate | Our name | A64 form |
| --- | --- | --- | --- |
| `matmul_set_fp16` | **Drop**: one format, FP16 scales always | | |
| `quantize_x_q8_0` | Keep | `quant_x` | `matmul.s` |
| `dequant_row_q8_0` | Keep, FP16 scales only | `dequant_row` | `matmul.s` |
| `matmul_q8_0_range`, `FAST_Q8=1`, v2 scales | Keep, in two bodies: exact (verification build) and `sdot` (shipped) | `matmul_range` | `matmul.s`: the `A64_EXACT=1` body and the variant-1 body; each also as `rows2`, for two of a batch's vectors at a time (D13). A batch of four vectors or more has a loop of its own around the same two kernels, in which each pair asks for its share of the next chunk of weights at each row (14 Dec 2026; the tiles of that morning are out) |
| `matmul_q8_0_range`, v1 FP32 scales | **Drop** | | |
| `matmul_q8_0_range`, `FAST_Q8=0` | **Drop**; jpr5 never ported it either | | |
| `dot_f32_avx2` | Keep, for two query heads against the rows of one kv head | `dot2_f32` | `matmul.s` |
| `saxpy_f32_avx2` | Keep, for the same two heads, 32 floats of each output held over a block of rows | `saxpy2_f32` | `matmul.s` |
| `matmul_sse2.asm`, `sse2_compat.inc`, `isa.inc` | **Drop**: x86 instruction-set fallbacks | | |

The exact body is selected by one assemble-time symbol, `EXACT=1`, and is the only conditional in `engine/`. It exists because acceptance for M2, M3 and M6 is defined against it. If D3 holds up on real weights (the two bodies give the same bytes on the full model at every thread count), the exact body is deleted and with it the conditional.

**`tokenizer.asm`**

| Upstream routine | Fate | Our name | A64 form |
| --- | --- | --- | --- |
| `tok_encode_bpe` | Keep | `tok_encode` | `tokenizer.s`, without the `g_tok_pretok` branch. Each pair's rank is kept from one merge to the next, where upstream looks every pair up again (13 Dec 2026): the same tokens |
| `tok_build_chat_prompt` | Keep | `tok_chat` | `tokenizer.s` |
| `tok_write_stdout` | Replace: returns bytes instead of writing them | `tok_bytes` | `tokenizer.s` |

**`transformer.asm`**

| Upstream routine | Fate | Our name | A64 form |
| --- | --- | --- | --- |
| `model_init`, bare-metal signature `(base, size, max_seq)` | Keep | `model_init` | `transformer.s` |
| `model_init`, Linux path (open, fstat, mmap) | **Drop** | | |
| `model_check` | Reduce to one check (D5) | inside `model_init` | |
| `model_free` | **Drop**: no caller on bare metal | | |
| `transformer_forward` | Keep | `forward` | `transformer.s` |
| `gqa_attn_range` | Keep | `attn_range` | `transformer.s` |

**`threads.asm`, `syscalls.asm`**

| Upstream routine | Fate |
| --- | --- |
| `tp_init`, `tp_shutdown`, `tp_matmul_q8_0`, `tp_gqa_attn` (futex pool) | **Drop**. Upstream's bare-metal build replaces them with `smp.asm`; ours with `smp.s`. |
| `sys_*` | **Drop** (rule 4). |
| `str_len`, `str_eq`, `parse_u64`, `parse_f32`, `write_cstr`, `write_u64`, `write_f64_2dp` | Keep, in `runtime.s`, writing to the console instead of a file descriptor. |

**Left behind from jpr5**, as the plan lists, plus what this inventory found: run-time kernel selection (`q8sel.inc`), interleaved layouts (`q8il.inc`), the i8mm kernel, NUMA copies, Q4_0, the interleaved Q4 layout (`q4il.inc`) and the Q4 kernels that change last bits (of `q4.inc` the exact Q4_K kernel alone is ported, for the 1.7B image: D17, `engine/matmul4.s`), Qwen3.5 and `.asmbin` v3 (`sigmoid_mul`, `scale_f32`, `conv4_step`, `deltanet_head`, `deltanet_heads_range`; since D28 there are Qwen3.5 images, written from llama.cpp's arithmetic and not from these), the streaming loader and GGUF reader (`loader.s`, `gguf.s`), the pre-tokenizer (`pretok.s`, `unicode.inc`), the futex pool and its tuning knobs (`threads.s`), worker mode, the CLI (`main.s`), and the bare-metal UEFI platform.

### Exactness

The exact body must reproduce upstream's floating-point order instruction for instruction. The rules that matter, taken as facts from jpr5's design notes:

- Each x86 256-bit register maps to a fixed pair of 128-bit registers; lane positions are preserved.
- Fused stays fused (`vfmadd231ps` to `fmla`), separate stays separate (`vmulps` + `vaddps` to `fmul` + `fadd`).
- Reductions add in upstream's order: accumulators pairwise, then within each half, then low half plus high half.
- x86 `min`/`max` return the second operand on NaN or equal zeros; where that can matter, compare and select instead of `fmax`/`fmin`.
- `FPCR` stays at its reset value: round to nearest, no flush-to-zero.

### LFM3 (D22, D26)

LFM3-1.7B is 24 layers of width 2,048: 13 convolutions, 6 of attention over the whole conversation and 5 over its last 256 positions (layers 4, 8, 12, 16 and 20), each followed by a feed-forward block of 7,680; 16 heads on 4 key heads of 128; 128,000 tokens. `engine/lfm3.s`'s header has a layer's arithmetic. The file is in the image where `engine/transformer.s` is in the others, with the same exports and the same frame: `forward_n`'s batches of 48, a decoded token's guesses, `attn_range`'s walk, the buffers. `engine/head2.s`, `smp.s` and the platform are the ones the 1.7B image has, and of `engine/math.s` the softmax and the sampling; `engine/matmul.s` is not in this image since D26. What is its own:

- **Layers of two kinds, and not of one size.** A cursor walks a layer's matrices in the file in the order they are used and ends at the next layer.
- **A convolution** keeps its `u`, 2,048 floats, at 22 places of its layer; seven are read, the position's own and the six before it. A row's sum is taken before the next row's `u` is kept, since a pass has more rows than 16. A guess that was wrong leaves its `u` where the next pass writes before it reads, as it leaves its keys. A prompt is longer than 16, and one that is stopped leaves the turn as if never begun: so a turn's positions go round 16 of the places, and the six positions before the turn keep the other six. A table of 22 bytes says which place is whose. A turn's first pass brings the places of the six before it to the table's head, by six swaps; one that comes at the position the last one came at leaves the table, which is how a turn begins again. Nothing is copied (21 Dec 2026; the first form of that day copied the six and was slower on a prompt, the log's entry). Until then a prompt stopped after 11 tokens or more left the next turn's first six tokens other inputs than llama.cpp gives them.
- **Attention** gets q, k, v and the 16 gates from one matmul of 3,088 rows. The five windowed layers have a rotation table of their own (base 10,000, every pair of a head) beside the others' (the file's base, 1,000,000, and only a head's first 32 pairs turned); both are in the file, a position's cosines and sines (D26). Keys and values are kept as 16-bit floats. `attn_range` (`engine/lfm3x.s`) takes a first position, so a token's sums run over its window alone, and it sums them one of three ways, as llama.cpp would have for that token: a token given alone before position 256 in one pass over its cells, each cell's weight the C library's `expf`; alone from position 256 in four parts of a quarter of the cells each, joined in order; one of 64 or more given together 64 cells at a time, the weights by ggml's exponential of four floats. `forward_n` is told how far into a turn's prompt its tokens are, which decides it. A gate is 1 / (1 + exp(-g)) by the same `expf`.
- **Four norms a layer**: the operator's and the feed-forward's, each before and after. What is added to the stream is a norm's output.
- **The feed-forward's first matmul and its activation are one job for a batch** (`par_gu` in `smp.s`, assembled for this model only): a core takes 16 rows of the gate, the same 16 of the up, and then `silu(gate) * up` for them in every vector, while they are in its cache. Each value's arithmetic is what it was. A decoded token alone keeps the matmul and then `par_silu`: it waits for memory, and through the job it was slower (`docs/RPI5.md`, 18 Dec 2026).
- **A batch's steps between the matmuls are jobs too** (`par_rows` in `smp.s`, `each_range` in `engine/lfm3.s`; 18 Dec 2026): each core takes its share of the rows through a step, with a copy of the context on its own stack. The convolution's step is the calling core's, row after row, because a row's sum takes the rows before it; so is every step of a decoded token. It is 0.1 to 0.5% of a prompt: the steps wait for the rows' bytes from the other cores' caches (`docs/RPI5.md`).
- **The tokenizer** splits the text into pieces before it merges, by the vendor's rule over letters, digits, white space and line ends. The model was trained on that split, so it is part of the result and not a way to go faster (D4 left jpr5's out because upstream's Qwen3 tokens do not need it). `tok_encode` walks the text with a class for each code point (a two-level table in the file), looks a whole piece up in the vocabulary first (a hash table in the file; the vendor's `ignore_merges`), and merges the rest with the loop the other images have. The classes are llama.cpp's table's (Unicode 15.1; the exporter adds the 622 ideographs Python's 15.0 lacks). The vendor's file has 293,320 merges, more than the 2^18 ranks the loop's keys hold, so in this image alone a rank is 19 bits of a key and the empty rank is all of them set (21 Dec 2026, the log's entry).
- **The first token.** A conversation starts with `<|startoftext|>`. `tok_chat` gives it, and `generate` in `kernel.s` drops it from a later turn's prompt and puts it before raw text.

Where the image differs from the vendor's own use of the model:

- Twelve tags (`<think>`, `</think>`, `<tool_call>` and nine more) are tokens the vendor's tokenizer finds even in what a user types. Here typed text is only ever text: a typed tag gives its characters' tokens. The tags `tok_chat` writes are the tokens.
- There is no system prompt and there are no tools.
- A reply's thinking stays in the conversation; the vendor's template drops it from the turns before the newest question. The Qwen images keep theirs too.
- The vendor samples at temperature 0.1 with top-k 50 and a repetition penalty of 1.1. The image's default is the greedy pick, and it has `temp=` and `topp=` and no more.
- The context is 2,048 positions unless `ctx=` says otherwise; the model's limit is 262,144. The key and value cache has room for every layer though 13 have no keys: 55 MB of its 101 at 2,048 positions are never touched.

**The file** is `.asmbin` v7 (flags 79), 1,126,122,816 bytes, written by `tools/lfm3_export.py` from the vendor's `LFM3-1.7B-QAD-Q4_0.gguf`: the header the other versions have; six tables for the tokenizer (10.8 MB); the embedding, which is also the output layer, as 128,000 rows of the vendor's Q6_K values (280.6 MB; D26); the layers (826 MB, every byte read for every token; Qwen3-1.7B's are 793); and each position's rotations for 8,192 positions (8.4 MB). No weight is computed again. An embedding row is a byte a weight, the 6-bit value less 32, then a scale for each sixteen and a half-precision one for each 256: 2,192 bytes. A layer matrix's row is K/2 bytes of codes and then a fp16 scale for each 32 weights: Q4_K's row length. A weight is its scale times (code - 8). Both kinds of row lie in their kernel's order, so that a lane of a dot product is one block: 64 bytes for each four sub-blocks of a 4-bit row, byte 16i + 4l + t holding weight 8i + t of sub-block l in its low half and weight 8i + 4 + t in its high half, the high half's code with its top bit the other way, which is code - 8 as a signed number of four bits; and 64 bytes for each four sixteens of an embedding row, byte 16i + 4l + t weight 4i + t of sixteen l. The rotations are the cosine and sine llama.cpp takes from glibc for each of a head's 64 angles; the exporter has glibc's `sinf` and `cosf` written again in NumPy, and checks the table's sum against the one a run of glibc 2.39 gave. An image refuses a file of another version. `make MODEL=lfm3 model` fetches the vendor's file at a fixed revision and exports it, each checked by its sum. The exporter's character classes are Python's `unicodedata` (15.0.0 gave the file the tests ran on).

**The 4-bit kernel** is `engine/lfm3mm.s` (D23), the model's own; until then the rows went through `engine/matmul4.s`, which is not in this image now. The vector is rounded as llama.cpp's Q8_0 rounds it (D26): per 32 values the scale is the largest over 127, a value is the float times one over that scale, rounded to even, and the scale the row takes is the scale as a 16-bit float. For each sub-block of 32 weights the kernel takes the sum of (code - 8) times the activation's 8-bit value as an integer, which is exact (32 x 8 x 127 at the most), multiplies the row's scale for the sub-block by the vector's, and adds the sum times that product to the row's one running sum by a fused multiply-add, the sub-blocks in order: llama.cpp's sum. Until D26 it was four running sums, sub-block j's in sum j mod 4. Every path gives the same bits:

- One vector, which is a decoded token, takes the rows as they lie in the file and opens no code: the low halves are multiplied as they are, their sum starting at -8 times the sum of the values they meet, and a byte with its low half masked off is 16 (code - 8), so the high halves' sum is put right by one shift. `quant_x` writes that vector in the file's order (`g_xt`: 144 bytes for four sub-blocks, the values and then the four scales), in which the four lanes of a dot product are the four sub-blocks. That pass waits for memory and not for the core; a row's bytes are asked for 4,096 ahead, into the L2 cache, and the vector lies 0x840 after a multiple of 128 KiB, each timed (`docs/RPI5.md`, 18 Dec 2026).
- Two to four vectors, a decoded token with its guesses, take the rows as they lie as well, two rows a pass, so that each load of the vectors' values serves both. `quant_x` writes such vectors four together: a sixteen holds four values of each of the four, so a dot product of it with one element of a sixteen of weights, which is four weights of one sub-block, adds to that sub-block's sum for all four vectors at once, a lane a vector. The running sum is then one fused step a sub-block on four lanes, and nothing is turned round. The scales are read from a second copy that lies a sub-block after another (`g_xs`).
- A batch of more takes the rows a chunk at a time, 16,384 weights, written once to the stack as a signed byte a weight: a mask and a subtraction for the low halves, a shift for the high. The vectors go through the chunk four at a time in that same form, two rows a pass, and one left over goes alone, a lane a sub-block. Two or three left over go as four. While a chunk is used the next is prefetched, as in `engine/matmul4.s`. For six vectors or fewer a chunk is two rows.

A sub-block's integer sum is made a float without a conversion: the sum starts at the bits of 2^23 + 2^15 (less eight times the values the low halves meet), which with any sum a sub-block can have added are the bits of that float plus the sum, exactly, and one subtraction of 2^23 + 2^15 leaves it. On the board a conversion of four lanes comes one every two cycles, where the core does two subtractions a cycle.

What the 8 GB board timed, with the same bits from each (`docs/RPI5.md`, 20 Dec 2026): a lane a vector with two rows a pass is the fastest of the forms tried for two vectors or more; two rows a pass for one vector is slower than one, and is not built; single loads are faster than pairs; a second accumulator and a larger chunk give nothing. Two to four vectors go to three cores and one vector to two (`ONE4D`, `ONE4L`).

**The output layer** (`engine/lfm3out.s`; D26) rounds the vector as llama.cpp's Q8_K does, per 256 values to the largest in size as -127 (the product rounded once, to the whole number: GCC fuses it into the add that rounds it), and a row's logit is, per 256, the integer sum of each sixteen's scale times its sum of value times value, made a float, times the product of the two scales of the 256, added to the row's sum in one fused step. A greedy pick does not take all 128,000 rows that way: `engine/head2.s`, which the other images have, keeps its coarse copy of these rows as well (a column there is a byte's place in a row; 4-bit codes, 64 columns whole), its first pass gives each row a limit above and below that exact logit, and only the rows whose upper limit reaches the largest lower limit are taken by the exact arithmetic. The largest logit, and the first of equals, is then the one the whole pass would give, the same float. Sampling takes every row.

**What holds it: llama.cpp, as the oracle (D26).** Each in `tests/`:

1. `tests/lfm3_oracle.c` is llama.cpp's greedy reply to token ids, with `tests/run.s`'s command line: a turn's prompt one call, every other token a call of its own, 4 threads, a context and batch of 2,048. `tests/lfm3_record.py` builds it against a checkout of llama.cpp at 3ea58b1, built for the Cortex-A76's instructions, and records the five prompts and the six conversations the other models have: the tokens, the replies' bytes, and a hash of a number for every set of logits llama.cpp gave, after each prompt, after each token that went alone and at each pick. The prompts' ids are llama.cpp's tokenizer's. It records four texts' ids besides, for the tokenizer alone (`tests/parity.py`): what no prompt reaches, the ideographs of Unicode 15.1, merges of a rank of 2^18 or more, marks, numbers and what follows an apostrophe (21 Dec 2026; every model whose oracle is llama.cpp has them).
2. `make MODEL=lfm3 test` holds the engine to them: the five prompts' bytes and tokens at 1, 2, 3, 4 and 8 threads; and with every logit asked for, the same hash for the five prompts at 1, 3 and 4 threads and for each conversation to its last turn. That is 445 sets of 128,000 logits for the prompts, at each of the three thread counts, and 3,819 for the conversations, the longest to position 1,700: the window of 256, both rotations, a prompt of 64 tokens, which llama.cpp sums its third way, and single tokens past position 256, its second.
3. `make MODEL=lfm3 test-qemu` holds the image to the tokens: the prompts as boots, the console session, the six conversations typed turn by turn with guesses taken, 3,410 reply tokens.
4. `tests/lfm3_kernel.py` holds each routine to NumPy bit for bit, natively and on an emulated Cortex-A76: 144 cases of the 4-bit rows and their vector, both exponentials at their ranges' ends, the norm, the gated product, the gate, the rotation, an embedding row, the output layer, attention's three ways, and the output layer in two stages, which has to leave the largest logit where the whole pass has it.

What is no longer there: `tests/lfm3_ref.py`, the NumPy model of the whole engine, and the check of a batch against a token at a time (`tests/same.py`), which cannot hold for this model: llama.cpp itself gives a token other bits by how many it is given with. Before D26 the engine's tokens were its own, each pick held to that NumPy model within half a logit, and against llama.cpp two of the five replies were the same to the last token.

### MiniCPM5 (D27)

MiniCPM5-1B is 24 layers of width 1,536 with a feed-forward block of 4,608; MiniCPM5-2B is 42 layers of 2,048 and 6,144. Both have 16 heads on 2 key heads of 128, and 130,560 tokens. `engine/cpm5.s`'s header has a layer's arithmetic. It is in these two images where `engine/lfm3.s` is in LFM3's, with the same exports and the same frame: `forward_n`'s batches of 48, a decoded token's guesses, the buffers, a batch's steps as jobs (`par_rows`, `par_gu`). The platform, `smp.s`, the tokenizer and of `engine/math.s` the softmax and the sampling are the ones LFM3's image has, and so is `engine/lfm3x.s`: the norm, the exponentials, the activation and attention over keys and values kept as 16-bit floats, summed in llama.cpp's three ways. What is its own:

- **One kind of layer, not of one size.** A layer's v and down matrices are 6-bit rows in some layers and 4-bit in the others, as the vendor chose; a word at the head of each layer says which, and a cursor walks its matrices in the order they are used.
- **Attention** gets q and k from one matmul and v from another, since v's rows may be of the other kind. A key head has eight query heads, which `attn_range` takes four at a time. The rotation turns adjacent pairs, every pair of a head, by a table in the file: a position's cosines and sines for 8,192 positions, as LFM3's.
- **Two norms a layer**, one before attention and one before the feed-forward block; what is added to the stream is the matmul's output.
- **The output layer is not the embedding.** The embedding is the vendor's Q4_K blocks as they are, and a token's row is made floats (`emb_row4`). The output layer is 130,560 6-bit rows, a matmul like any other through `par_matmul4`, every row for every token: `engine/head2.s` is not in these images. Its coarse copy's limits were as wide as this model's logits are spread, so 25,000 to 90,000 rows were taken again each token, and the reply was slower with it (D27).
- **The tokenizer** is LFM3's code with this model's tables. The two vendors' files cut text differently before a number: the 2B's takes the number out first and leaves white space before it whole, the 1B's does not, and each image follows llama.cpp on its own file (two instructions, in the 2B's image only). The two differ only where two or more spaces come before a digit.
- **The template.** A conversation starts with the first token, then `<|im_start|>user`, the text, `<|im_end|>`, `<|im_start|>assistant`, and `<think>` with a new line for a reply that thinks or an empty `<think>` block for one that does not. Typed text is only ever text: a typed tag gives its characters' tokens.

**The file** is `.asmbin` v8 (flags 207), written by `tools/cpm5_export.py` from the vendor's `MiniCPM5-1B-Q4_K_M.gguf` or `MiniCPM5-2B-Q4_K_M.gguf`: 697,997,632 bytes for the 1B and 1,571,241,408 for the 2B. The header and the tokenizer's tables as v7's (10.9 MB); the output layer (164.5 MB; the 2B's 219.3); the layers (405.6 MB; 1,186.4); the rotations (4.2 MB); the embedding (112.8 MB; 150.4). A decoded token reads the output layer and the layers, 570 MB and 1,406 MB, and that is what bounds a reply: the board's memory gives about 16.5 GB a second (`docs/RPI5.md`). No weight is computed again. A 4-bit row is K/2 bytes of codes in `engine/lfm3mm.s`'s order and then, for each 256 weights, the vendor's twelve bytes of 6-bit scales and minima and its two 16-bit floats: a weight is d x sc x code - dmin x m. A 6-bit row is six bits a value, as the vendor's file has them, laid so that a sixteen of values comes out of three sixteens of bytes in six instructions; then a scale a sixteen and a 16-bit float for each 256: 3K/4 + K/16 + K/128 bytes. Until 21 Dec 2026 a value was a byte, a token read about 645 MB, and the 1B's reply was written at 25.33 tok/s where it is 28.9. An image refuses a file of another version. `make MODEL=cpm5-1b model` fetches the vendor's file at a fixed revision and exports it, each checked by its sum.

**The kernel** is `engine/cpm5mm.s`, in the frame of `engine/lfm3mm.s`. The vector is rounded as llama.cpp's Q8_K rounds it: per 256 values, to the largest in size as 127, each product rounded once. For each 256 of a 4-bit row the sum is, for each two sub-blocks of 32, the integer sum of scale times (code times value), made a float, times the product of the row's scale and the vector's, added by a fused step; then the minima's term taken off. A 6-bit row's is the integer sum over its sixteens. llama.cpp takes the vectors of a call four at a time and rounds the 6-bit product before it adds it for those, and fuses it for the two or three left over, so a vector here is one or the other by where it was in llama.cpp's call (`CTX_TURN_I`, `CTX_TURN_N`), and a pass that is not a turn's last has a multiple of four tokens. Every path gives the same bits:

- One vector, which is a decoded token, takes the rows as they lie in the file and writes nothing out: a 4-bit row's halves by a mask and a shift, a 6-bit row's sixteens as four times their values, which the conversion to a float takes off (`scvtf` with two fraction bits). `quant_x` writes that vector in the rows' order, a lane of a dot product a sub-block. A row's bytes are asked for 3,072 ahead.
- A batch takes the rows a chunk at a time, written once to the stack as a byte a weight, an even number of rows, the vectors through it four at a time, a lane a vector, and the next chunk asked for while this one is used. A 6-bit chunk's rows go two at a time, each sixteen of values read once for both; a lane's whole-number sum runs on through the four sixteens that come to it in a 256 and goes after each by that sixteen's scale less the next one's into the 256's sum, which is the same whole number as each sixteen by its own scale. Six vectors or fewer take two rows a chunk. A 4-bit chunk is 24,576 weights for the 1B and 16,384 for the 2B, a 6-bit one 16,384: each timed on the 8 GB board with the whole model.

A decoded token's matmuls, the output layer among them, go to two cores (`ONE4L`): a third lowers the reply's rate on both models, as it does for LFM3.

Where the image differs from the vendor's own use of the model: there is no system prompt and there are no tools; a reply's thinking stays in the conversation; the default is the greedy pick, with `temp=` and `topp=` and no more; the context is 2,048 positions unless `ctx=` says otherwise.

**What holds it: llama.cpp, as the oracle**, D26's build and D26's tools with `REFS=cpm5-1b` or `REFS=cpm5-2b`:

1. `tests/lfm3_record.py` records, through `tests/lfm3_oracle.c`, seven prompts and the six conversations for each model: the other models' five prompts, one with numbers after runs of spaces, which the two files' tokenizers cut differently, and one of 712 tokens, more than the 512 llama.cpp takes in one piece.
2. `make MODEL=cpm5-1b test` holds the engine to them: the prompts' bytes and tokens at 1, 2, 3, 4 and 8 threads; and with every logit asked for, the same hash for the seven prompts at 1, 3 and 4 threads (560 sets of 130,560 logits for the 1B, 520 for the 2B) and for each conversation to its last turn (4,038 and 3,970 sets, the longest to position 1,704).
3. `make MODEL=cpm5-1b test-qemu` holds the image to the tokens: the prompts as boots, the console session, the six conversations typed turn by turn, and the two refusals (no model; too little RAM for the context asked).
4. `tests/cpm5_kernel.py` holds each routine of its own to NumPy bit for bit, natively and on an emulated Cortex-A76: the vector (35 cases), the 4-bit rows and the 6-bit rows (58 each: one vector, and batches of 2 to 48 with the product fused or rounded), the embedding's rows and the rotation (12), attention with sixteen heads on two (4). `tests/lfm3_kernel.py --shared` holds the routines it has from LFM3.

On the 8 GB board, through the loader, six prompts and the six conversations of each model give llama.cpp's tokens (`docs/RPI5.md`, 21 Dec 2026); the prompt of 712 tokens is longer than the loader's shim can pass and was not sent there. The 1B reads the first parity prompt at 187.24 tok/s and writes the reply at 28.94; the 2B at 69.76 and 11.40.

### Qwen3.5 (D28)

Qwen3.5-0.8B is 24 layers of width 1,024 with a feed-forward block of 3,584; Qwen3.5-2B is 24 of 2,048 and 6,144; Qwen3.5-4B is 32 of 2,560 and 9,216. In every four layers three are recurrent (a Gated DeltaNet) and the fourth is attention: 8 heads on 2 key heads of 256, the 4B's 16 on 4. All have 248,320 tokens. `engine/q35.s`'s header has a layer's arithmetic. It is in these three images where `engine/cpm5.s` is in MiniCPM5's, with the same exports and the same frame: `forward_n`'s batches of 48, a decoded token's guesses, the buffers, a batch's steps as jobs. The platform, `smp.s`, the tokenizer's code and `engine/math.s`'s softmax and sampling are the ones MiniCPM5's images have, and so are `engine/cpm5mm.s` (the vector, the 4-bit and 6-bit rows) and `engine/lfm3x.s` (the norm, the exponentials, the activation, attention over 16-bit keys and values). What is its own:

- **A recurrent layer** has no cache. Three matmuls on the normed stream give q, k and v together, a gate z, and for each value head a beta and an alpha. q, k and v go a channel at a time through a convolution over this position and the three before it and through silu, and each head's q and k are set to unit length. A value head has a state of 128 rows of 128 floats, and a token takes every row r of it through three steps (`gdn`): r times exp(softplus(alpha + dt) a); r += k d, where d = (v - r . k) beta; out = (r . q) / sqrt(128). The 0.8B and 2B have 16 value heads on 16 heads of q and k, the 4B 32 on 16: value head h reads q and k of head h mod 16. The layer adds to the stream the out matrix times (silu(z) times out, rms-normed a head). The value heads of a pass are a job (`par_gdn`): a core takes its heads through all of the pass's tokens, a head's 64 KiB staying in its cache.
- **Four states.** A cache is cut back by reading no further; a state is not. `generate` takes a decoded token with two guesses after it and goes on from whichever row the picks agree to, and a prompt that is stopped (the LLM port's cancel) must leave the turn as if never begun. So a recurrent layer has four buffers: the states after the last pass's last three rows, and the state where the turn began. A pass begins from the state after the row before its position if the last pass has it, and from the turn's start otherwise; a row reads one buffer and writes another or the same, and no state is copied. That is 72 MiB for the 0.8B and the 2B and 192 MiB for the 4B. The convolution's inputs are kept for eight positions, and the three before a turn for its beginning again.
- **Attention with a gate.** One matmul gives every head's q, its gate and k, another v. q and k are rms-normed a head, and of a head's 256 values the first 64 are turned by position, value i with value i + 32, by a table in the file. What attention gives is multiplied by sigmoid(gate) before the output matrix. A key head has four query heads; a job's unit is a token's key head, so a decoded token's attention is two units (the 4B's four).
- **Rows of four kinds**, as unsloth's file has them. 4-bit: the gates, attention's q, k and output, the feed-forward block's gate and up, and v and down in some layers. 6-bit: v and down in the others (a word at the head of a layer says which), and the output layer. 5-bit: a recurrent layer's q, k and v and its out. 8-bit: its beta and alpha, 16 or 32 rows. The 4-bit and 6-bit kernels are MiniCPM5's. A 5-bit row (`matmul5_range`, `engine/cpm5mm.s`) is a 4-bit row's bytes for the codes' low four bits and a bit more a weight, laid by the low bits it goes with; a sixteen comes out as code - 16 in a signed byte, the sum is corrected by 16 times the sub-block's sum of values, which the vector has, and the rest is the 4-bit kernel's. Its sums are whole numbers a float holds exactly, so the bits are llama.cpp's however they are reached. The 8-bit rows (`q8_rows`, `engine/q35x.s`) have a vector of their own, rounded per 32 as llama.cpp's Q8_0.
- **The embedding is the output layer**, and in the file once: 248,320 6-bit rows, a matmul like any other through `par_matmul4`, every row for every token, and a token's embedding is its row made floats (`emb_row6`). `engine/head2.s` is not in these images: its coarse copy would have about 110,000 of the rows done again a token, and one fine enough to have few is 85% of the rows' own bytes (`docs/RPI5.md`, 21 Dec 2026).
- **The tokenizer** is LFM3's code with this model's tables and four differences, each as llama.cpp has it for this model: each character of a number is a piece of its own, a mark (Unicode's M) is a letter, the long s is no s after an apostrophe, and no piece is looked up whole. The table of classes is llama.cpp's for every code point (Unicode 15.1; `tools/lfm3_export.py` has the 622 ideographs Python's 15.0 does not).
- **The template** is Qwen3's with these models' tokens and no token before the conversation: `<|im_start|>user`, the text, `<|im_end|>`, `<|im_start|>assistant`, and `<think>` with a new line for a reply that thinks or an empty `<think>` block for one that does not. Typed text is only ever text.

**The file** is `.asmbin` v9 (flags 463), written by `tools/q35_export.py` from unsloth's `Qwen3.5-0.8B-Q4_K_M.gguf`, `Qwen3.5-2B-Q4_K_M.gguf` or `Qwen3.5-4B-Q4_K_M.gguf`: 534,925,760 bytes, 1,283,244,480 and 2,743,340,736. The header and the tokenizer's tables as v7's (11.3 MB); the output layer (208.6 MB; 417.2; 521.5); the layers (313.0 MB; 852.7; 2,208.5); the rotations (2.1 MB). A decoded token reads the output layer and the layers: 522 MB, 1,270 MB and 2,730 MB. No weight is computed again. The 4-bit and 6-bit rows are v8's. A 5-bit row is 176 bytes for each 256 weights: 128 of low bits, 32 of top bits, and the 4-bit row's 16 of scales and minima. An 8-bit row is its values and then a 16-bit float for each 32. An image refuses a file of another version. `make MODEL=q35-0.8b model` fetches unsloth's file at a fixed revision and exports it, each checked by its sum.

**llama.cpp's calls.** As for MiniCPM5, llama.cpp takes the vectors of a call four at a time and sums a 6-bit row, and here an 8-bit row and a token's attention, one way for those and another for the two or three left over; `CTX_TURN_I` and `CTX_TURN_N` say where a token was in llama.cpp's call, and a pass that is not a turn's last has a multiple of four tokens.

**Not timed.** Each image has run on the 16 GB board through the loader, the model read from a stick, and given llama.cpp's tokens for its seven prompts and six conversations (22 Dec 2026; `docs/RPI5.md` has the speeds), and nothing is tuned. The constants a board decides are MiniCPM5's or first guesses, named as such where they stand: where the file and its copies lie (`board.inc`: the 0.8B's as MiniCPM5-1B's, the 2B's as MiniCPM5-2B's; the 4B's file at 1 GiB with copies 3 GiB apart from 4 GiB, three on the 16 GB board and one on the 8 GB board), the weights a batch opens at a time (`CHUNK4`, `CHUNK6`; the 4B's 6-bit chunk is 20,480 because two of its rows of 9,216 must fit), the cores a decoded token's matmuls take (`ONE4L`), and attention's `RUN`. `engine/lfm3x.s` is 1,700 bytes larger in these images, its sums written out for heads of 256, and that is to be looked at when the board times it.

Where the image differs from the vendor's own use of the model: text only, no images; there is no system prompt and there are no tools; a reply's thinking stays in the conversation; the default is the greedy pick, with `temp=` and `topp=` and no more; the context is 2,048 positions unless `ctx=` says otherwise.

**What holds it: llama.cpp, as the oracle**, D26's build and D26's tools with `REFS=q35-0.8b`, `q35-2b` or `q35-4b`:

1. `tests/lfm3_record.py` records, through `tests/lfm3_oracle.c`, MiniCPM5's seven prompts and the six conversations for each model.
2. `make MODEL=q35-0.8b test` holds the engine to them: the prompts' bytes and tokens at 1, 2, 3, 4 and 8 threads; and with every logit asked for, the same hash for the seven prompts at 1, 3 and 4 threads (560 sets of 248,320 logits for the 0.8B, 554 for the 2B, 560 for the 4B) and for each conversation to its last turn (4,115, 4,402 and 4,393 sets). Two conversations are run again with two prompts begun and taken back, one before the first turn and one of 130 tokens before the last, and must give the same hash: that is what holds the four states.
3. `make MODEL=q35-0.8b test-qemu` holds the image to the tokens: the prompts as boots, the console session, the six conversations typed turn by turn, and the two refusals. The 4B's file is more than QEMU 8.2 reads as an initrd (2 GiB), so `tests/qemu.py` gives it in parts of 1 GiB by QEMU's loader device, with QEMU's own device tree changed to say where it lies.
4. `tests/q35_kernel.py` holds each routine of its own to NumPy bit for bit, natively and on an emulated Cortex-A76: the vector (56 cases), the 4-bit, 5-bit and 6-bit rows (88, 88 and 84; the 4B's build adds batches 9,216 wide), the 8-bit rows (56), the embedding's rows and the rotation (16), attention with heads of 256 (7), the state (8), the convolution, the activation and the unit length (10), the gates and the decay (3). `tests/lfm3_kernel.py --shared --head 256` holds the routines it has from LFM3.

## 8. Console and REPL

The console is the debug UART for input and output, mirrored to the framebuffer from M7. `con_putc` writes to both; nothing above `drivers.s` knows how many sinks there are.

The screen (M7, `fbcon.s`) is 80 x 25 characters of 8 x 16 pixels, each row of the 8 x 8 glyph drawn twice, all of it twice the size from 1280 x 800 up, in the middle of the display, grey on black. The Pi 5's firmware picks the display's size and gives 16-bit pixels, so that is the one format drawn. A newline starts the next line, a full line does when another character comes, backspace steps back; at the bottom the text moves up a line and all of it is painted again, a pixel row at a time from left to right: stores in memory order cost less than half of what painting the changed cells one by one did (measured on the Pi, `docs/RPI5.md`, 11 Dec 2026). The first byte of a UTF-8 character shows as `?`. What is written is cleaned out of the cache, a character's cell as it is drawn and all of the text once when it has moved up, because the map has the frame buffer as cached RAM and the display is read from memory. With no display when the board starts there is no screen and `fb_putc` returns at once. Left behind from upstream's console: its second buffer of what is on the screen and the repaint of changed cells only, colours, word wrap, the Cyrillic transliteration, 24- and 32-bit pixels. There is no cursor.

REPL commands, as the plan lists them: `/clear`, `/new`, `/reset` (all three reset the conversation), `/think`, `/nothink`, `/bench`, `/help`, `/reboot`, `/halt`. In a Pi image with the screen there are two more, `/bigger` and `/smaller` (14 Dec 2026): the screen's text a size up or down, 1 to 8 times the font's, the screen cleared; `scale=N` on the command line is the size it starts at. From 3 times there are as many columns and lines as fit, 80 and 25 at most. Asked for by Tim Ellis ("so those of us with terrible eyes can make it larger", "so i can change it while its running. launching it at a non-default setting via the command line can be a thing though"), who is the user rule 3 asks an option to have. `make DISPLAY=0` builds the Pi's image without the screen, and then neither the commands nor the option are there.

Bootargs, as the plan lists them: `prompt=`, `max_tokens=`, `ctx=`, `threads=`, `think=`, `raw=`, `single_turn=`, `temp=`, `topp=`, `seed=`, `print_tokens=`, `shutdown=`, plus ours: `llm_port=frames|text|off` and `llm_baud=N`.

Behaviour follows upstream: multi-turn chat on a persistent KV cache; each assistant turn closed with `<|im_end|>\n` (a reply cut at `max_tokens` has its last token fed first, then is closed the same way, since there is no `/more` to continue it); a stats line after each reply with prefill and decode rates and `ctx=X/N`; an automatic reset when `pos + n_prompt + 64 >= ctx`, announced on the console.

One generation loop, `generate` in `kernel.s`, serves both ports. It takes the text, the sampling settings, an output routine (console write or TOKEN frame) and a poll routine, which it calls before every batch of the prompt and after every token, and which stops the turn by returning non-zero. It fills in a 24-byte record of what happened; the console prints its statistics from the record, and the LLM port sends the same bytes as DONE's body. `raw=` and `single_turn=` are properties of the engine as booted and apply to both ports.

**Guessed tokens (12 Dec 2026; not upstream's).** A greedy reply often repeats the conversation: a list written out again, a paragraph corrected, code with a line changed. The engine keeps the token fed at each position (`CTX_HIST`, written where `forward_n` embeds a token). Before the pass for a new token, `generate` looks back for the last place where that token came after the same token as it does now. If there is one, the pass takes three rows: the token, and the two that followed it there, as guesses for the next two positions. `forward_n` with want_logits 4 takes every row through every layer and computes no logits; `row_logits` then computes them for one row. Row 0's pick is the next token, as it always was. If the pick is the first guess, row 1 was computed from the right tokens and its logits give the token after that without a pass, and so for row 2. At the first pick that is not the guess the rows left are dropped: their keys and values lie in the cache above the position in hand, where attention does not read, and the next pass writes there first.

Every token is so picked from logits computed by the same operations on the same numbers as with a pass a token: `tests/same.py` holds a batch to a token at a time bit for bit, and the chat check holds the image's conversations to the oracle's. There is no setting. A sampled reply (`temp` above 0) is not guessed for, since a guess is right only when the pick is certain; it takes a pass a token through the same code. The guesses are two because that is what the board's measured costs favour (docs/RPI5.md, the log's entry): at a short context a pass of three rows costs 9 ms more than a pass of one, and a row that is right saves 31.

## 9. Serial protocol

This section fixes the bytes. `tools/llmserial.py` and `serial.s` are both written from it.

### Link

UART, 115200 8N1 by default, on three wires (TX, RX, ground). There is no flow control: the receive rule below stands in for it, and a host that breaks the rule is told (M8, 12 Dec 2026). All multi-byte integers are little-endian. Floats are IEEE-754 single precision.

### Frame

```
wire  = COBS( type | body | crc ) 0x00
type  : 1 byte
body  : 0 to 2,043 bytes
crc   : 4 bytes, CRC-32 (IEEE 802.3, as zlib.crc32) over type and body
```

- COBS is the standard encoding: the encoded bytes contain no zero, and a zero byte ends every frame. Runs of 254 non-zero bytes use code `0xFF`.
- The largest decoded frame is 2,048 bytes; its encoding is at most 2,058 bytes.
- **Resynchronisation.** A receiver that sees a zero byte treats what it has collected as one frame. If the frame fails COBS decoding, is shorter than 5 bytes, is too long, or fails the CRC, the receiver drops it and starts again after the zero. An empty frame (two zeros in a row) is ignored silently, so a host may send a zero to flush the line.

### Messages

Host to Pi:

| Type | Name | Body |
| --- | --- | --- |
| `0x01` | GENERATE | 16-byte header, then the user text in UTF-8 (1 to 2,027 bytes) |
| `0x02` | CANCEL | Empty |
| `0x03` | PING | Empty |

GENERATE header:

| Offset | Size | Field | Meaning |
| --- | --- | --- | --- |
| 0 | 1 | flags | Bit 0: reset the conversation first. Bit 1: think mode. Other bits must be zero. |
| 1 | 1 | reserved | Must be zero |
| 2 | 2 | max_tokens | 0 means the boot default |
| 4 | 4 | temperature | float; 0.0 means greedy |
| 8 | 4 | top_p | float; ignored when temperature is 0.0 |
| 12 | 4 | seed | Sampler seed; ignored when temperature is 0.0 |

The Pi applies the Qwen3 chat template. The host sends plain text.

Pi to host:

| Type | Name | Body |
| --- | --- | --- |
| `0x81` | READY | 4 bytes: protocol version (1), threads, context length (2 bytes) |
| `0x82` | TOKEN | The raw bytes of one token, 1 or more. A token may end in the middle of a UTF-8 character; the host joins bytes before decoding. |
| `0x83` | DONE | 24 bytes, below |
| `0x84` | ERROR | 1 byte: error code |

DONE body:

| Offset | Size | Field |
| --- | --- | --- |
| 0 | 1 | Stop reason: 0 end of turn, 1 `max_tokens` reached, 2 cancelled, 3 context full |
| 1 | 1 | Reserved, zero |
| 2 | 2 | Prompt tokens prefilled for this request |
| 4 | 2 | Tokens generated |
| 6 | 2 | Context position after this request |
| 8 | 8 | Prefill time, nanoseconds |
| 16 | 8 | Decode time, nanoseconds |

Error codes:

| Code | Name | When |
| --- | --- | --- |
| 1 | BAD_FRAME | COBS, length or CRC failure |
| 2 | BAD_TYPE | Unknown message type |
| 3 | BAD_BODY | Wrong body length, reserved bits set, or empty text |
| 4 | BUSY | A frame other than CANCEL arrived during a generation, or the console is generating |
| 5 | CONTEXT_FULL | The prompt does not fit in what is left of the context and the reset flag is not set |

### Sequence

```
power-on            Pi: READY
PING                Pi: READY
GENERATE            Pi: TOKEN* DONE              or  Pi: ERROR
GENERATE, CANCEL    Pi: TOKEN* DONE(cancelled)
CANCEL while idle   ignored
```

- Every GENERATE is answered by exactly one DONE or one ERROR. A host that has seen neither is still owed one.
- **Context.** The console auto-resets when the context fills. The LLM port does not, because a program should not lose its conversation silently: it gets CONTEXT_FULL and resends with the reset flag.
- **Ownership.** The engine holds one KV cache. When a request comes from the other port than the last one, the cache is reset first and the console prints one line saying so. DONE's context position lets a host notice.
- **Receive rule.** The UART holds 32 bytes. When idle, the loop looks at it continuously and frames of any length arrive whole (on the Pi up to 921,600 baud, measured). While a generation runs it is looked at once per forward pass, about 38 ms on the Pi, and a look takes every frame that waits: up to 16, which is all 32 bytes can hold, or up to a CANCEL, so that a request sent behind a CANCEL is served after the cancelled reply's DONE. The host therefore sends nothing but CANCEL (7 bytes on the wire) until it has DONE.
- **Lost bytes.** When more comes between two looks than the UART holds, the UART says so, and each time the Pi finds that it answers ERROR (BAD_FRAME) at once, without waiting for a zero. What it was collecting is refused, with everything up to the next zero, and that zero is answered with BAD_FRAME once more. The lost bytes may have held a frame's zero, so a host starts the first frame it sends after an ERROR with a zero of its own; that frame then arrives as sent. Because a look empties the UART, only what is sent within one forward pass can be lost: a CANCEL sent after an ERROR gets through whatever came before it.
- **Errors during a generation.** A frame that arrives while a generation runs and is not a valid CANCEL is answered at once with ERROR (BUSY, or BAD_FRAME if it was damaged), in the middle of the TOKEN stream, and the generation goes on to its DONE. A host that keeps the receive rule can only meet this when its CANCEL was damaged on the wire; it sends CANCEL again, a zero first. How a host tells such an ERROR from its GENERATE's own answer: only BUSY and BAD_FRAME are sent while a generation runs; after a TOKEN of the reply they never answer the GENERATE; before any TOKEN they do, unless the host has sent a CANCEL, when a BAD_FRAME may be for either frame and a PING tells (READY: idle, the GENERATE was the damaged one; BUSY: the reply runs). `tools/llmserial.py` does this.
- **Cancel.** A reply cancelled during decode is closed in the cache like one cut at `max_tokens`, so the conversation can go on. A request cancelled during prefill leaves the conversation as it was before the request: DONE reports zero tokens generated, the number of prompt tokens that had gone in, and the old context position. What is done before the prompt goes in stays done: with the reset flag, or after the other port's turn, the conversation is already ended and the position reported is 0.

### Text mode

`llm_port=text` makes the header UART a second console, with no framing: everything the console prints goes to both UARTs, and a line may be typed on either. `llm_port=off` leaves the port untouched.

## 10. Board differences

Everything that differs between the two targets and is not in the device tree is a constant in `board.inc`, selected by `--defsym BOARD_RPI5=1` or `BOARD_VIRT=1`:

| Constant | `rpi5` | `virt` |
| --- | --- | --- |
| Console UART base | `0x10_7D00_1000` | `0x0900_0000` |
| LLM UART base and clock | `0x1C_0003_0000`, 50 MHz: RP1 where the firmware maps it and as it clocks it (read on the board, 10 Dec 2026; Linux moves RP1 to `0x1F_...`) | none in QEMU 8.2.2 (D8) |
| First device entry, first RAM entry of the translation table | 64, 0 | 0, 1 |
| Mailbox base | `0x10_7C01_3880` (confirmed on the board) | none |
| RP1 | `0x1C_0000_0000`. The fan's registers in it: PWM1's clock at `0x18084`, the PWM block at `0x9C000` (channel 3; the fan's turns a minute at `+0x3c`), GPIO 45's function at `0xD805C` (Linux's sources; each used on the board, 11 Dec 2026) | none |
| Watchdog | The power management block at `0x10_7D20_0000` (device tree): the count at `+0x24`, what it does at 0 at `+0x1c`, `0x5a` in the top byte of both (Linux's `bcm2835_wdt.c`, read as a reference; used on the board, 12 Dec 2026) | none |
| SD controller base | `0x10_00FF_F000`, its SoC block at `+0x400`; the pads' supply is bit 3 of the GPIO word at `0x10_7D51_7C04` (device tree; all three used on the board) | none |
| Model source | `model.asmbin` on the card, read by `sd.s` and `fat.s` (gate G1, option B since D14) | initrd |

The Pi addresses are the plan's claims, not yet confirmed on hardware. M5 confirms or corrects each from the device tree and records the result in `docs/RPI5.md`.

A UART whose base is 0 is absent: `drivers.s` drops writes to it and reads nothing from it, with one test at run time and no conditional assembly. This is also how D8 is met. `BOARD=virt-llm` is the `virt` image with the two bases swapped, so that QEMU's one UART is the LLM port and there is no console; the protocol tests run on that image.

**The watchdog** (Pi only, 12 Dec 2026). An image that hangs is reset: `fan_poll`, at its look once a second, calls `wdog`, which gives the board sixteen seconds, the most the counter holds, until a full reset. Whatever stops core 0 from reaching `fan_poll` (it is called while the prompt waits and before every forward pass) ends that way, and so does a trap, whose handler prints and halts. The first look is after the model's load, so a hang before it is not covered: the card's second try alone is silent for longer than sixteen seconds. An image that stops on purpose is not reset: `fatal` ends in `sys_stop`, which turns the watchdog off before it halts, so the message stays; `/halt` and `/reboot` are the firmware's (PSCI). There is no option for it.

Code that exists only for the Pi (mailbox, framebuffer, watchdog, `sd.s`, `fat.s`, `fan.s`) is assembled out of the `virt` image with `.if BOARD_RPI5` at the call site and the file level; the two card files and `fan.s` are whole files, which the Makefile links for `rpi5` alone. These are the only uses of conditional assembly outside `EXACT`.

## 11. Size

Stripped bytes of `.text` plus `.rodata`. The estimates were made before the code was written, from the sizes of the equivalent upstream and jpr5 objects, less what is dropped. They are estimates and not limits (rule 2 as reworded on 9 Dec 2026); the measured sizes are in `docs/RPI5.md`, "Size".

| File | Estimate | Basis |
| --- | --- | --- |
| `boot.s` | 1,500 | |
| `fdt.s` | 900 | |
| `drivers.s` | 1,600 | |
| `fbcon.s` + font | 2,100 | Font is 96 glyphs x 8 bytes. Written 10 Dec 2026: measured, 1,500 with 95 glyphs (11 Dec 2026), and 120 for `fb_init` in `drivers.s` |
| `runtime.s` | 1,800 | jpr5's string and number helpers are 880 |
| `smp.s` | 1,100 | |
| `kernel.s` | 6,000 | Upstream's largest file; mostly strings and option parsing |
| `serial.s` | 1,400 | |
| `sd.s` | 2,800 | With the FAT32 reader. Written 10 Dec 2026 (D14); measured, 828 and `fat.s` 492 |
| `fan.s` | 220 | Added 11 Dec 2026 (D15); measured. 308 since 12 Dec 2026, with the cores' rate, 52 bytes of which were `kernel.s`'s; 312 with the watchdog's call (its 68 bytes are in `drivers.s`) |
| `engine/math.s` | 3,400 | jpr5: 4,360 including the Qwen3.5 routines |
| `engine/matmul.s` | 1,400 | jpr5 exact build: 4,116 including Q4 |
| `engine/tokenizer.s` | 800 | jpr5: 764 |
| `engine/transformer.s` | 4,500 | jpr5: 7,076 including v3 and Qwen3.5 |
| `engine/head2.s` | 3,000 | Added 10 Dec 2026 (D12); measured, 2,952 |
| `engine/matmul4.s` | none made | Added 14 Dec 2026 (D17), in the 1.7B image only; measured, 2,668; 2,716 since 15 Dec 2026. LFM3 assembled it to 2,452 (D22) until it had its own (D23) |
| `engine/lfm3mm.s` | none made | Added 18 Dec 2026 (D23), in the LFM3 image only, where `engine/matmul4.s` is not; measured, 2,020. With D26, 3,312: llama.cpp's 8-bit form of the vector and a row's sum in its order (2,456), and a batch and a token with its guesses in the forms the board timed fastest (856 more) |
| `engine/lfm3.s` | none made | Added 18 Dec 2026 (D22), in the LFM3 image only, where `engine/transformer.s` is not; measured, 3,284; with D26, 2,660, its norm, activation, rotation and attention being in `engine/lfm3x.s`; 2,804 with the table of the convolutions' places, for a turn that begins again (21 Dec 2026). That image's `engine/tokenizer.s` is 1,524, with the split into pieces; 1,528 with a rank of 19 bits (21 Dec 2026) |
| `engine/lfm3x.s` | none made | Added 20 Dec 2026 with D26, in the LFM3 image only: llama.cpp's exponentials, norm, activation, rotation and attention in its three forms; measured, 4,704 (4,940 until 21 Dec 2026's `madn`). `engine/matmul.s` (2,936) is not in that image then, and `engine/math.s` is 2,256 |
| `engine/lfm3out.s` | none made | Added 20 Dec 2026 with D26, in the LFM3 image only: the embedding's rows and llama.cpp's output layer; measured, 1,092 |
| `engine/cpm5mm.s` | none made | Added 21 Dec 2026 (D27), in the MiniCPM5 images only, where `engine/lfm3mm.s` is not; measured, 5,792: two kinds of row, each for one vector, for a token with its guesses and for a batch, and the embedding's rows and the rotation that LFM3 has elsewhere |
| `engine/cpm5.s` | none made | Added 21 Dec 2026 (D27), in the MiniCPM5 images only, where `engine/lfm3.s` is not; measured, 1,984. Those images' `engine/lfm3x.s` is 4,592 and `engine/tokenizer.s` 1,564 (the 2B's 1,572); they have no `engine/head2.s` and no `engine/lfm3out.s`, and are 29,500 bytes each |
| `engine/q35x.s` | none made | Added 21 Dec 2026 (D28), in the Qwen3.5 images only: a head's state through a token, the convolution, the 8-bit rows, the gates and the decay with llama.cpp's `log1pf`, the rotation; measured, 1,580 |
| `engine/q35.s` | none made | Added 21 Dec 2026 (D28), in the Qwen3.5 images only, where `engine/cpm5.s` is not; measured, 3,568: two kinds of layer and the four states. Those images' `engine/cpm5mm.s` is 7,472 with the 5-bit rows, `engine/lfm3x.s` 6,292 with heads of 256 and `engine/tokenizer.s` 1,400; they have no `engine/head2.s` and no `engine/lfm3out.s`, and are 35,880 bytes each for the Pi |
| **Total** | **32,520** | |

For scale: upstream's x86 image is 27,164 bytes, and jpr5's Linux engine alone is 53,680. Until 9 Dec 2026 the total had a budget of 40,000 and each file's estimate was a line to stay under. Tim Ellis replaced that with the rule as it now stands: "as minimal as possible to enable optimum performance without losing quality". What is asked of a change is that it says what its bytes buy.

## 12. Tests

All test code is in `tests/` and none of it is linked into the image.

| Test | What it proves | From |
| --- | --- | --- |
| Kernel vectors | Each engine routine matches the oracle byte for byte | M2 |
| Engine parity | The five prompts match `tests/expected/parity/` at 1 and 4 threads, natively and under `qemu-aarch64 -cpu cortex-a76` | M2 |
| A batch and a token at a time (`tests/same.py`, in `make test` and `make test-a76`) | `tests/run.s` with no tokens asked for takes the prompt through `forward_n` in batches and again through `forward` a token at a time: the logits after the last token and every byte of the key and value cache are the same, `forward_n` takes what it says and leaves the buffers where they were. The five parity prompts and one of 137 tokens (three batches), 1 and 4 threads, both kernels. Engine parity compares tokens, and a token can survive a wrong number; this compares the numbers | M8 |
| Image checks | No relocations; GNU `as` and clang produce the same image; nothing from the dropped list; no syscall in `engine/` or `smp.s` | M2 |
| QEMU boot (`make test-qemu`, `make test-qemu-a76`) | Under KVM at 1, 4 and 7 cores: the five prompts as batch boots, and a console session typed at the prompt (two reference prompts, `/clear`, `/think`, `/nothink`, a follow-up turn, `/halt`); six conversations typed turn by turn (`tests/expected/chat/`, recorded from the oracle's `--chat` by `tests/record_refs.py`: replies that repeat what was said, 2,665 reply tokens, two of them ending at the end of a small context with guesses in hand), every turn's tokens the oracle's; boots that must stop with a message. Under an emulated Cortex-A76 entered at EL1 and at EL2, 1 and 4 cores: batch boots | M3 |
| Protocol (`make test-serial`, `make test-serial-a76`) | On the `virt-llm` image through `tools/llmserial.py`: every message, every error code, cancel in prefill and decode, the host library when an ERROR comes in the middle of a reply (a damaged CANCEL, a damaged GENERATE), corrupted frames and resynchronisation, every single-bit flip of a frame, fuzz, a 1,000-request soak on the real model, `llm_port=text` and `off` | M4 |
| Two-stage output layer (`tests/head2.py`, in `make test`) | On 126 random cases (matrix shapes, outliers, a zero vector, one clear winner, shares of 1, 3 and 4): what `engine/head2.s` leaves in the logits has the kernel's largest logit in the same place; every row is the kernel's float bit for bit or an upper limit of it below the largest. With the shipped and the verification kernel, natively and on an emulated Cortex-A76. The parity runs above take this path too | M8 |
| The model's file (`tests/fat.py`, in `make test`) | `fat.s` as a Linux program (`tests/card.s`), a file for the card. Images partitioned by `sfdisk` and `sgdisk` and formatted by `mkfs.vfat`, the files put in cluster by cluster and the result passed by `fsck.vfat`: MBR and GPT, an MBR card as sold (the partition at 4 MiB, 32 KiB clusters), a file in one piece and in three out of order, a directory in pieces with the file's two entries either side of a join, a deleted file of the name first; no such file, no room, a FAT16 volume and no partition table give nothing, after two tries. With the driver failing calls: one failure anywhere still gives the model, the card started again; failures in both tries give nothing, with no third try. Natively and on an emulated Cortex-A76. `sd.s` has no double in QEMU: it is proved on the board, by the CRC-32 of what it read | M8 |
| The LLM port's frames (`tests/frames.py`, in `make test`) | `serial.s` as a Linux program (`tests/ser.s`) with a script for its UART, against the rules of section 9 in Python: READY; every frame's answer, idle and during a generation; frames that fail; one look with many frames (16 and more, a CANCEL among them, a generation's own look); bytes lost in a frame, before a zero, with the zero, between two frames, with nothing collected, at every byte; six streams of frames, damaged frames and garbage handed over as a UART of 32 bytes does, read too late; 60,000 words at random, three times. 29 cases, natively and under `qemu-aarch64 -cpu cortex-a76`. QEMU's UART never loses a byte, so this is where that code runs | M8 |
| The fan (`tests/fan.py`, in `make test`) | `fan.s` as a Linux program (`tests/rp1.s`), RAM where RP1's registers are, with stand-ins for the timer and the firmware. The registers after `fan_init`; the duty for each temperature, at both ends of the ramp and at 2,000 looks at random; the firmware asked, and the watchdog fed, once a second and no more; the cores' rate set at the first look and at each where the fan has stopped or started, to 2.4 GHz or to the limit the firmware then gives, and at no other; what `fan_poll` returns; every register the two routines have to keep. 14 cases, natively and under `qemu-aarch64 -cpu cortex-a76` | M8 |
| LFM3 (`make MODEL=lfm3 test`, `test-qemu`; D22, D26) | The same targets with LFM3's recordings (`tests/expected/lfm3/`, llama.cpp's tokens and a hash of its logits, by `tests/lfm3_record.py` through `tests/lfm3_oracle.c`): engine parity at 1, 2, 3, 4 and 8 threads, every logit of the prompts and conversations, the QEMU boots, session and conversations. In place of the oracle's kernel vectors for all but six routines of `engine/math.s`, `tests/lfm3_kernel.py`: the model's routines against NumPy, bit for bit. Section 7, "LFM3", says why the recordings are the engine's own | D22, D23 |
| MiniCPM5 (`make MODEL=cpm5-1b test`, `test-qemu`, and `MODEL=cpm5-2b`; D27) | LFM3's targets with each model's recordings (`tests/expected/cpm5-1b/`, `cpm5-2b/`, by `tests/lfm3_record.py` with `REFS=` through the same `tests/lfm3_oracle.c`): seven prompts, the other models' five and two of its own, and the six conversations; engine parity at 1, 2, 3, 4 and 8 threads, every logit, the QEMU boots, session and conversations. `tests/cpm5_kernel.py` holds the model's routines to NumPy and `tests/lfm3_kernel.py --shared` the ones it has from LFM3 (section 7, "MiniCPM5") |
| Qwen3.5 (`make MODEL=q35-0.8b test`, `test-qemu`, and `MODEL=q35-2b`, `q35-4b`; D28) | MiniCPM5's targets with each model's recordings (`tests/expected/q35-0.8b/`, `q35-2b/`, `q35-4b/`, by `tests/lfm3_record.py` with `REFS=`): the seven prompts and the six conversations; engine parity at 1, 2, 3, 4 and 8 threads, every logit, two conversations again with prompts taken back, the QEMU boots, session and conversations. `tests/q35_kernel.py` holds the model's routines to NumPy and `tests/lfm3_kernel.py --shared --head 256` the ones it has from LFM3 (section 7, "Qwen3.5") |
| Hardware | The same scripts over real serial ports, with logs saved under `tests/logs/`. `tests/hw.py` sends the image through the development loader: the five prompts from bootargs, then the six conversations typed at the console. `tests/passes.py`, a bench tool, asks whether the board computes the same thing twice: a build with a probe that repeats one forward pass and its logits and compares every number with the first time's, at a clock rate it is told (docs/RPI5.md, 13 Dec 2026). `tests/protocol.py --port` adds a check only a real UART can run, `lost`: 40 to 2,059 bytes sent into a running reply, with and without a CANCEL after them | M5 onward |

The full 614 MiB model runs natively in `make test`. Under `qemu-aarch64 -cpu cortex-a76` the five prompts take about five minutes at 4 threads, so that run is its own target, `make test-a76`, and no synthetic model is needed.

## 13. Not yet known

- LFM3-1.7B on a board (D22). On the 16 GB board through the loader its prompts and conversations give the recorded tokens, at 99.42 tok/s for a prompt and 16.27 for a reply (19 Dec 2026): 96.64 and 16.10 with its own 4-bit kernel (D23; 53.74 and 15.43 before it), a decoded token's matmuls on two cores and a batch's activation in the feed-forward's matmul job, and the rest from the model's file in the kernel's order, a batch's steps on every core, a reply's rows asked for 3,072 bytes ahead and the copies 2.375 GiB apart. The 8 GB board has its image (D24) at 99.82 and 16.22, with 4,096 bytes and 1.5625 GiB: each board's two figures were timed on it. Started by the boot loader it gives the same tokens at the same rates: from a card on both boards, with a screen on both, and on the 16 GB one from a stick (20 Dec 2026). A start from an SSD, and whether 8-bit activations or the output layer's second quantisation cost a reply anything a reader would see: not measured; the part of each in the logits is (20 Dec 2026).
- Whether the firmware will load a 614 MiB initramfs (gate G1; expected not). It does: decided for option A on the board, 9 Dec 2026. Reversed for the time it takes, 10 Dec 2026 (D14): the image reads the file itself.
- The real RAM layout on 2 GB, 4 GB and 8 GB boards, and whether the arena needs two ranges.
- The mailbox and SD controller addresses, and both UART clock rates.
- Whether the framebuffer needs a cache flush or a different memory type to show writes promptly (M7). Written with the flush (`dc cvac` on what was drawn), and it shows at once; without it was not tried (10 Dec 2026).
- Decode speed. No figure is assumed anywhere in this design.
