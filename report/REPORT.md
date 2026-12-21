# TinyLlama on the Alveo U55C: Optimizing and Verifying an RTL LLM Accelerator

**IE 421/497 - Group 20**
**Fall 2026**

Yiqing Wang (yiqing10)
Kamalini Nagarajan (kn33)
Haoqiu Ye (haoqiuy2)
Martina Li (ml164)

---

## Introduction

Autoregressive large language model inference generates one token at a time, and each token needs all the weights in any given module. For the TinyLlama-1.1B architecture with 8-bit integer(int8) weights, every generated token streams 1.03 GB from memory, while only doing two operations per weight byte. For a batch size of 1, throughput is therefore set by memory bandwidth, not compute, and general purpose processors spend most of their cycles waiting on DRAM. Prefill, which processes the prompt before generation starts, also has the same problem: after each token is run, the prompt token streams the full weight set again, even though only the last prompt's token output is used. To study how much a custom datapath can push this bandwidth-bound workload, this project implements a TinyLlama-1.1B inference accelerator in SystemVerilog on the AMD Alveo U55C. The card has 16 GB of HBM2 split across 32 channels.

The design is a Vitis RTL Kernel connected to three interfaces: An AXI-Lite control port, 32 AXI master ports(one per HBM channel) and a kernel clock domain that runs at 100 MHz alongside the board's 450 MHz HBM clock. First, the host loads the quantized Llama 1.1B weights and the program into the HBM, then each token writes token_pos and token_in, starts the kernel, and reads result_token(register 0x20) and a cycle counter(register 0x40). After this, the control unit llm_ctrl fetches the program and issues commands accordingly to the four subsystems: the matrix engine (T1) that runs GEMM, GEMV, and per-channel requantization; an attention unit (T2) with RoPE, softmax, group-query attention; a vector unit(T3) with MLP, RMSNorm SwiGLU, residual add and argmax; and a memory subsystem(T4) that would stream weight tiles from HBM as well as manage the KV cache. This model specifically has 22 decode layers, a hidden size of 2048, MLP size of 5632, 32 query heads sharing 4 KV heads, and a 32k token vocabulary.

![Figure 1](figures/fig1_architecture.png)

*Figure 1: Llama Transformer architecture is shown on the left. RTL design is shown on the right. Colors correspond to the function performed by the appropriate module.*

The purpose of this project is to design a functional accelerator where the output matches the golden reference model token for token. The second goal was to reduce cycles per token, both in decode and prefill. In order to verify the accelerator after RTL development, a pyUVM environment was developed, where each RTL module (llm_ctrl, T1, T2, T3, and T4) would operate as a DUT and be tested under the various conditions(burst, reset, idle, overflow, etc.). Alongside this, a numerical accuracy analysis was conducted against CUDA GPU floating-point baselines to evaluate the tradeoff of pure integer arithmetic across internal layers and generated text. After the initial RTL development, verification, and build, RTL optimizations on both the module level(T1-T4) as well as on the PCIe level were applied. After building the second design, a **2.9x** speedup was achieved.

## RTL Optimizations

After the development and verification of the baseline accelerator, we identified several performance bottlenecks across the four RTL subsystems. Although the baseline design supported parallel computation through a 32 × 32 systolic array, sequential data transfers, pipeline stalls, and resource underutilization introduced additional latency during inference. Our primary objective was to reduce the number of clock cycles per token while preserving the numerical correctness of the original design and maintaining compatibility with the existing hardware interfaces.

### T1: Matrix Multiplication Engine

In the baseline implementation, the matrix multiplication engine processed output tiles sequentially, requiring each tile to complete its computation and writeback before processing the next tile. To reduce pipeline stalls, we modified the controller to support continuous streaming of output tiles during decoding. Additionally, we introduced a 32-entry circular buffer to prefetch quantization scales, implemented zero-stride memory requests to replay input activations, and simplified the requantization arithmetic.

For a 2048 × 2048 GEMV operation under ideal memory conditions, execution decreased from 9,265 to 4,171 clock cycles, achieving a 2.2× speedup and increasing systolic array utilization from 44.2% to 98.2%. When evaluated through the simulated 32-port HBM interface, execution decreased from 13,517 to 4,848 clock cycles, achieving a 2.8× speedup.

### T2: Attention Unit

The baseline attention unit performed RoPE and softmax computations sequentially, introducing significant latency as the context length increased. To improve parallelism, we modified the RoPE unit to process four pairs of elements simultaneously and redesigned the softmax unit to process four attention scores in parallel. We also replaced the sequential divider with four pipelined dividers and eliminated unnecessary softmax computations for the first token, where the attention probability is always one.

When evaluated using 32 attention heads at token position 2047, corresponding to the maximum supported context length of 2,048 tokens, execution decreased from 738,237 to 65,642 clock cycles. This represents an 11.2× speedup and a 91.1% reduction in execution cycles, making T2 the subsystem with the largest observed improvement in the individual benchmarks. This test used modeled matrix multiplication operations.

### T3: MLP and Vector Processing Unit

The baseline vector processing unit required input operands to be buffered before computation could begin. We optimized this process by buffering the first operand and processing the second operand as it arrives, allowing memory access and computation to overlap. Additionally, we optimized RMSNorm by replacing division by TinyLlama's hidden dimension of 2,048 with an equivalent 11-bit right shift and modified SwiGLU memory accesses to process multiple tiles within a single request.

In the MLP block simulation, the optimized implementation reduced read requests from 512 to 64 and write requests from 256 to 32 while transferring the same amount of data. Overall, the SwiGLU block required 2,324 clock cycles compared to the original 7,460 cycles, achieving a 3.2× speedup with modeled matrix multiplication operations.

### T4: Memory Subsystem

The baseline activation buffer's read scheduling logic underestimated the available capacity of its output FIFO, introducing unnecessary idle cycles during continuous data transfers. We modified the controller to utilize all five available storage locations, including the output register, while reserving sufficient capacity for outstanding memory reads. We also corrected the FIFO occupancy calculation to prevent incorrect values during pointer wraparound.

In the activation replay benchmark, eight rows of 64 data beats were transferred through the activation buffer. The optimized implementation reduced execution from 702 to 512 clock cycles, achieving a 1.4× speedup. This enabled a sustained transfer rate of one data beat per clock cycle during continuous replay under the tested conditions.

Baseline and optimized RTL simulation performance comparison is listed below.

| Benchmark | Baseline cycles | Optimized cycles | Cycle reduction | Speedup |
|---|---|---|---|---|
| T1 - GEMV (ideal memory) | 9,265 | 4,147 | 55.0% | 2.2× |
| T1 - GEMV (32-port HBM) | 13,517 | 4,848 | 64.1% | 2.8× |
| T2 - Attention (2048 tokens) | 738,237 | 65,642 | 91.1% | 11.2× |
| T3 - SwiGLU block | 7,460 | 2,324 | 68.8% | 3.2× |
| T4 - Activation replay | 702 | 512 | 27.1% | 1.4× |
| **Integrated decode (per token)** | **12,475** | **4,306** | **65.5%** | **2.9×** |

*Table 1: Performance improvement per module after RTL optimizations.*

## PCIe Optimizations

The accelerator runs the TinyLlama-1.1B on Alveo u55c. The weight sits in the HBM, and a host program drives the kernel over PCIe, one kernel call per token. The baseline host program works mainly in five steps. First, load TinyLlama, quantize it with the same code as simulations, and pack the weights, the 137-instruction program and the KV cache into a sparse HBM image of 1MB page, one set per HBM bank. Second, allocate one buffer per HBM port (16 banks), copy the pages in, and sync each whole buffer to the card. Third, write all 21 arguments as 38 21-bit register writes, then read the next token and the cycle count. Fourth, full program every time, including the LM head, for prompt and generated tokens alike. Finally the token loops on the host as each result token is fed back as the next input and detokenized in Python.

In the baseline code, we found three sources of avoidable costs:

- The host program keeps uploading empty memory as the baseline syncs every bank's whole buffer, which is 4.4GB, almost 4x more than packed HBM real data, which delays every start of the program.
- Re-sending constant arguments. Of the 21 kernel arguments, 18 never change between tokens: the program base and the 16 HBM buffer pointers. The baseline still writes all of them for every token, so 38 PCIe registers write per token where 3 would do. Each register write is a separate PCIe transaction with roughly microsecond latency, and it sits on the critical path between two kernel calls.
- Computing outputs nobody ever reads. During prefill, the kernel runs the full program for every prompt token, including the LM head (a GEMM over the 32,000-word vocabulary plus ARGMAX). Only the last prompt token's prediction is used, so the LM head work for the other prompt tokens is thrown away.

Targeting these extra costs in the baseline, we implemented an optimized version of the host code. The host merges pages into contiguous runs and issues one sync per run instead of one sync per whole buffer. Also, the host sets the constant arguments once, then updates only what changes per token. Moreover, it will skip the LM head during prefill. The results we get compared to the baseline host program is displayed as the following:

| Metric | Baseline | PCIe-Optimized | Change |
|---|---|---|---|
| HBM upload: data sent | 4.48GB (16 syncs) | 1.21 GB (36 syncs) | 3.7x less |
| HBM upload: time | 1.84 sec | 1.58 sec | 14% faster |
| Register writes per kernel call | 39 | 4 | 9.8x fewer |
| Host argument setup per call (decode) | 56.0 microseconds | 11.2 microseconds | 5.0x less |
| Host + PCIe overhead per token, prefill | 0.093 ms | 0.018 ms | 5.2x less |
| Host + PCIe overhead per token, decode | 0.085 ms | 0.042 ms | 2.0x less |
| Kernel Cycle per prefill token | 4,020,422 | 3,791,773 | 5.7% fewer |
| Wall time per prefill token | 40.30ms | 37.94ms | 5.9% fewer |
| Kernel time per decode token | 44.45 ms | 44.45 ms | unchanged |
| Wall time per decode token | 44.53 ms | 44.49 ms | 0.1% faster |
| Output vs CPU golden model | bit-exact | bit-exact | same |

*Table 2: Performance improvement after PCIe optimizations.*

## Timing Closure

The first full builds of the optimized design did not work on the U55C for various reasons. The problems as well as their fixes are listed below.

| Build (Target Frequency) | Problem | Fix |
|---|---|---|
| Build 1 (200 MHz) | Routing failed due to congestion at SLR0 where 88% of logic cells were utilized. | Place compute(RTL modules T1, T2, and T3) in SLR1 |
| Build 2 (200 MHz) | Timing failed by WNS of -5.1 where critical path was on argmax with 23 logic levels | Split argmax into 3 pipelined stages |
| Build 3 (250 MHz) | 8192-bit weight bus crossed dies with no register | Define a register slice in the appropriate location |
| Build 4 (100 MHz) | Routing failed on u_rope/output_head because 256-bit write bus went from SLR1 into the memory router | Define register slices on all nine client buses, so all crossings between the dies are register to register. |
| Build 5 (100 MHz) | Timing Met! | Max clock frequency of 102.1 MHz. |

*Table 3: Issues faced during optimization building.*

The first couple of builds of the baseline have very similar issues. The problems and corresponding fixes are displayed as well.

| Build (Target Frequency) | Problem | Fix |
|---|---|---|
| Build 1 (300MHz) | Routing failed with congestion level 7 because almost all logic was placed in SLR0 next to the HBM (88% of SLR0 logic cells used, against 32% in SLR1 and 13% in SLR2). WNS was −6.04 ns. | Find the congested region and module usage with SLR and congestion reports from the failed checkpoints |
| Build 2 (200MHz) | Routing failed again at congestion level 7 (WNS −5.12 ns). The register slices and the pipelined weight stream added registers to the crowded SLR0 and didn't reduce wiring demand. | Revert to the original RTL and place compute (T1, T2, T3 and controller) in SLR1 with a floorplan script |
| Build 3 (200MHz) | The floorplan cut SLR0 use from 88% to 68%, but routing still hit level 7 with 632,186 overlapping nodes. The 32-port, 8,192-bit HBM-to-array weight path was too dense, and the 23 GB machine ran out of memory. | Cut to 16 HBM ports and a 16×32 array, halving the weight path to 4,096 bits, and build on a 30 GB lab machine |
| Build 4 (200MHz) | Routing still congested (levels 6/7/6, 359,238 overlaps), because this run had no floorplan and logic packed into SLR0 again | Turn the floorplan back on for the 16-port design and lower the target to 100 MHz |
| Build 5 (100MHz) | Routing passed: overlaps went from 63,260 to 0. Setup was off by only −0.026 ns before final optimization, and hold timing was met. | xclbin built at 100 MHz with no clock scaling, and it passed the bit-exact check on the U55C (hft01) |

*Table 4: Issues faced during baseline building*

## Optimization Results

The final design was tested on hft01's Alveo U55C (xilinx_u55c_gen3x16_xdma_base_3 shell, XRT 2.19). The host quantizes TinyLlama-1.1B to int8, uploads 1.21 GB of weights and program to HBM in 2.8 s, then runs each token and reads the result and cycle count from the kernels registers.

Across all four runs(two prompts, two prefill modes), each FPGA token matches the golden model exactly. The output of "Field Programmable Gateway", although inaccurate, is the intended output of the int8 TinyLlama model, since the golden model outputs the same answer.

![Figure 2](figures/fig2_fpga_output.png)

*Figure 2: LLM output displaying "An FPGA (Field Programmable Gateway).*

Both the baseline and optimized design ran at 100 MHz. The optimized design takes 1.43 M cycles per decode(14.3 ms, 70 tok/s) compared to 4.16 M (41.6 ms, 24 tok/s) for baseline: a 2.9x speedup. Even so, the design streams weights at only 72 GB/s, roughly 16% of U55C's HBM bandwidth, which leaves room for further performance improvements through optimizing memory access.

| Metric | Baseline | Optimized | Speedup |
|---|---|---|---|
| Decode cycles per token | 4,158,458 | 1,431,218 | 2.9x |
| Decode latency per token | 41.6 ms | 14.3 ms | 2.9x |
| Decode throughput | 24 tok/s | 70 tok/s | 2.9x |
| Prefill latency per token | 41.1 ms | 13.1 ms | 3.1x |
| Matches golden model | ✓ | ✓ | |

*Table 5: Overall speedup*

## CUDA vs RTL Accuracy Comparison

Running an LLM entirely in integer arithmetic reflects a fundamental hardware tradeoff. GPUs rely on floating-point formats whose movable exponents handle tiny and huge values effortlessly, at the cost of greater memory traffic and more complex arithmetic logic. Our Alveo U55C accelerator instead executes the full decode path in fixed-point integers, using 8-bit weights and activations, 16-bit residuals, lookup-table nonlinearities, and rounded 0 to 127 attention weights to match HBM bandwidth and keep area compact. Only the opening beginning-of-sequence token, or BOS token, runs in full precision on the host to initialize the cache. To measure what this design costs in model quality, we compared a bit-exact Python mirror of the accelerator arithmetic against CUDA execution on TinyLlama-1.1B-Chat-v1.0 using identical input token sequences. Because the integer model executes on a CPU to reproduce hardware numerics, its runtime reflects simulation overhead rather than FPGA latency.

Across all 22 layers, the floating-point GPU baselines stayed virtually indistinguishable from CUDA FP32, since floating exponents naturally absorb changes in tensor scale without clipping or severe rounding. Our integer path behaved very differently. Because fixed-point arithmetic imposes a rigid step size across each tensor, small rounding errors accumulated immediately and jumped sharply across Layers 7 and 8, reaching roughly 65% relative L2 error as cosine similarity dipped near 0.80. Relative error then eased through the middle layers before ending near 53% at Layer 21. That partial recovery does not mean earlier errors vanished; rather, residual magnitudes grow in deeper layers and each block adds fresh normalized updates, diluting earlier drift. More importantly, greedy prediction depends on which output token ranks highest rather than exact vector magnitude, which is why the final logits still agreed with FP32's top token 87% of the time despite large internal distance.

![Figure 3](figures/fig3_per_layer_error.png)

*Figure 3: Precision error due to INT8 quantization compared to FP32*

The generated text reinforced this distinction between numerical drift and usable quality. Across three diverse prompts, GPU FP32 and FP16 produced identical replies and BF16 shifted only slightly. The integer model remained fluent and on-topic across all prompts, yet diverged earlier whenever two plausible words sat close enough in score for quantization noise to flip the top choice. Once greedy decoding selects an alternate word, every subsequent step conditions on it, which explains why the ocean poem branched smoothly into a different stanza while the definition substituted "Field Programmable Gateway" for "Field Programmable Gate Array" and the final explanation introduced brief repetition. In short, integer quantization introduces mild phrasing instability rather than catastrophic breakdown.

| Prompt | CUDA FP32 / FP16 | CUDA BF16 | FPGA Integer Model | First Diff vs. FP32 (BF16 / FPGA) |
|---|---|---|---|---|
| What is an FPGA? Answer in one sentence. | An FPGA (Field Programmable Gate Array) is a type of integrated circuit that can be programmed to | An FPGA (Field Programmable Gate Array) is a type of programmable logic device that can be | An FPGA (Field Programmable Gateway) is a type of integrated circuit that can be programmed to | Token 16 / Token 10 |
| Write a short poem about the ocean. | The waves crash on the shore, / A symphony of sound and motion, / A melody that echoes through | The waves crash against the shore, / A symphony of sound and motion. / The salty breeze car | The waves of the sea / Rush and crash and roar / A symphony of sound / A melody that | Token 3 / Token 2 |
| Explain why fixed-point arithmetic differs from floating-point. | Fixed-point arithmetic is a type of arithmetic that uses a fixed number of bits to represent numbers. In contrast, floating | Same as FP32 / FP16 | Fixed-point arithmetic, also known as fixed-point arithmetic, is a type of arithmetic that uses a fixed point, | None / Token 4 |

*Table 6: Precision error breakdown due to quantization.*

A single-token ablation revealed why a single hybrid choice mattered far more than all nonlinear approximations combined. When the opening BOS token passed through the integer datapath instead of full precision on the host, KL divergence surged nearly 19× and the true top token fell to rank 9. Transformer models often concentrate unusually large outlier activations on the first token as an attention sink; clipping those outliers in fixed-point range corrupts the cached entry that every subsequent token attends to. By contrast, replacing all lookup-table and integer nonlinear units simultaneously with floating-point math left error in the same ballpark as the full integer pipeline. **This shows that the compact nonlinear hardware is already accurate enough at short contexts**, and that quantization precision and static scaling, not lookup-table fidelity, set the real accuracy floor. Because the ablation covers one token, smaller gaps among the remaining cases reflect rounding variance rather than dependable rankings.

![Figure 4](figures/fig4_ablation.png)

*Figure 4: RTL approximation ablation*

Finally, testing longer prompts exposed the core structural weakness of fixed 0 to 127 attention rounding. Because any probability smaller than half of one step rounds straight to zero, spreading attention across a longer history increasingly erases subtle context. By 256 tokens, over 91% of attention weights collapsed to zero and roughly 14.5% of total probability mass was lost. Although KL divergence appeared low at that length, that result was masked by repeated test prose, which concentrated attention onto predictable matches instead of diffuse reasoning. Taken together, these findings validate pure-integer inference as a practical design when extreme outliers such as the BOS token are protected in full precision, while pointing to Layer 7 scaling, non-repeating long-context evaluation, and wider-range softmax scaling as the most meaningful targets for future improvement.

![Figure 5](figures/fig5_context_length.png)

*Figure 5: Relationship between context length and various error metrics.*

## Prefill Exploration

Before a reply is generated, the accelerator must first run every token of the prompt, otherwise known as the prefill stage. In the baseline, each prompt token runs the full decode program, including the last layer's MLP and LM head. However, only the last prompt token's output is used to pick the first generated word. A redesign of the prefill process where MLP and LM head process for every prompt token was skipped, with the exception of the last, found an improvement of 7.5% in prefill time. The gain is slightly below the predicted 9.7% that is predicted by the model because other processes such as attention, KV-cache writes, and instruction fetch, still need to run for every token. Larger prefill speedups would need hardware changes, such as processing several prompt tokens per pass so each weight is read once and used several times. The model predicts that prefill could be sped up to 3.6-4.8x with 4 lanes.

| Prompt Size | Baseline Prefill Time | Optimized Prefill Time | Reduction |
|---|---|---|---|
| 28 tokens | 381.0 ms | 352.6 ms | 7.5% |
| 57 tokens | 795.2 ms | 734.8 ms | 7.6% |

*Table 7: Prefill performance improvements.*

## UVM Environment

To verify the accelerator, a pyUVM environment was developed using cocotb and Verilator. Each of the computational/memory RTL modules (T1-T4) were tested individually as a DUT, and the full design (llm_top with llm_ctrl as the control module) was tested as a multi-DUT system that ran a full token-by-token decode cycle. In order to verify accuracy, the values for the output, observed by the out monitor, were compared against values supplied to the scoreboard by a Python golden reference model.

![Figure 6](figures/fig6_uvm.png)

*Figure 6: Standard UVM architecture.*

This environment follows the standard UVM test structure: a sequence creates test transactions, the sequencer passes those transactions to the driver, the driver sends each command to the DUT through a bus functional model, the bus functional model(BFM) then drives a valid/ready handshake every clock cycle to make sure the DUT does not drop any values. Alongside this, other BFMs act as a memory around the DUT: memory modules, a 32-port HBM model, and a matrix engine model answers the DUT request and adds random stalls. After a cycle finishes and a value is observed at the OUT monitor, its result is sent through a virtual interface analysis port to the scoreboard.

The DUTs were tested under various conditions: different matrix sizes and odd edge sizes, backpressure, back-to-back commands, 4 KB memory boundary crossing, multiple modules accessing memory at once, AXI error responses, and multi-token decode. In total, 31 tests were run and all 31 tests passed. The goal of this environment was to ensure the output matches the golden model without needing to fully build and run the design on the U55C, which was a multi-hour process.

| Bench | DUT | Odd sizes | Backpressure | Back-to-Back calls | 4 KB crossing | Multiple Memory Accesses | AXI errors | Position extremes | Argmax ties | Multitoken decode |
|---|---|---|---|---|---|---|---|---|---|---|
| T1 | mm_engine | ✓ | ✓ | ✓ | - | - | - | - | - | - |
| T2 | attn_unit | ✓ | - | - | - | - | - | ✓ | - | - |
| T3 | mlp_unit/vec_unit | ✓ | - | - | - | ✓ | - | - | ✓ | - |
| T4 | Mem_subs + ctrl_regs | - | - | - | ✓ | ✓ | ✓ | - | - | - |
| Top | llm_top | ✓ | ✓ | ✓ | ✓ | ✓ | - | - | - | ✓ |

*Table 8: Edge cases tested per module.*

| Bench(DUT) | Tests | Specific Verification Purpose | Result |
|---|---|---|---|
| T1 (mm_engine) | 6 | All output formats; ragged K/N; strided B operand; M>1 prefill GEMM; tagged back-to-back commands; output stalls during streaming | 6/6 |
| T2 (attn_unit) | 5 | Decode attention at positions 0, 37 and MAX_SEQ−1 with GQA; partial tiles; KV-cache write and read address/tag format | 5/5 |
| T3 (mlp_unit / vec_unit) | 6 | RMSNorm, residual add, SiLU×mul; argmax ties across the full vocabulary; full SwiGLU block; MLP and vector unit sharing the port | 6/6 |
| T4 (mem_subsys) | 10 | Activation buffer and replay; narrow HBM with 4 KB crossings; weight-stream layout and bandwidth; KV scatter; DMA; control registers; concurrent clients; AXI error response | 10/10 |
| Top (llm_top) | 4 | Multi-token autoregressive decode (token, residual, logits and KV cache checked every token); stress with backpressure; cross-tile shapes; 2048×2048 projection through the 32-port HBM | 4/4 |
| Total | 31 | | 31/31 |

*Table 9: Breakdown of predicted edge cases per module + tests.*

## Conclusion

This project implemented a TinyLlama-1.1B inference accelerator in SystemVerilog and ran it on an AMD Alveo U55C. The first goal was a functional accelerator whose output matches the golden reference model token for token, and it was met: across every hardware run, each FPGA token matched the golden model exactly. A pyUVM environment with 31 tests across T1–T4 and the full design caught bugs before each multi-hour FPGA build, and its cycle measurements correctly predicted the speedup later seen on hardware.

The second goal was to reduce cycles per token. Module-level RTL optimizations cut decode from 4.16 M to 1.43 M cycles per token, a 2.9× speedup at 100 MHz (41.6 ms to 14.3 ms, 24 to 70 tok/s). Host-side PCIe optimizations reduced upload data by 3.7× and per-token host overhead by up to 5.2×, and the prefill program cut prefill time by a further 7.5%. Getting the optimized design onto the board required timing closure across the U55C's three dies: floorplanning compute into SLR1, pipelining argmax, and register-slicing every bus between dies.

Numerical evaluation against CUDA floating-point baselines quantified the accuracy cost of pure integer inference. Although internal residual error peaked near 65% around Layers 7 and 8 and ended at 52.6% at Layer 21, the integer model still matched full-precision top-token predictions 87% of the time and produced fluent, on-topic completions with only minor wording shifts and occasional repetition. Ablations showed that full-precision handling of the opening BOS token is critical, as running it through the integer datapath worsened KL divergence nearly 19×, whereas the compact nonlinear lookup tables contributed comparatively little short-context error. Extending prompts to 256 tokens also revealed that fixed 0 to 127 attention rounding zeroes over 91% of weights, making improved Layer 7 scaling, wider-range softmax precision, and non-repeating long-context evaluation clear priorities alongside the hardware optimizations above.

The results also show where the design can still improve. The accelerator uses only about 16% of the U55C's HBM bandwidth, and it runs at 100 MHz. Future work includes closing timing at 200–300 MHz, reducing stalls so the datapath keeps up with HBM, and batched multi-lane prefill, which the model predicts would make prefill 3.6 -- 4.8× faster with 4 lanes.

## File Hierarchy Overview

```
fpgallm/
├── rtl/                     Synthesizable SystemVerilog for the LLM kernel
│   ├── llm_top.sv           Top level: wires T1–T4 and the controller together
│   ├── common/              Shared package (model dims, quant params), interfaces, instruction controller
│   ├── t1_compute/          T1: systolic-array matrix engine (GEMMs, requantization)
│   ├── t2_attention/        T2: attention, RoPE, KV-cache reads
│   ├── t3_mlp/              T3: MLP / vector operations
│   └── t4_memory/           T4: HBM interface, weight streamer, activation buffer, KV cache
├── vitis/                   Bitstream build for the Alveo U55C
│   ├── build.sh             One-command build: RTL → .xo → .xclbin
│   ├── package_xo.tcl       Packages the RTL as a Vitis kernel (.xo)
│   ├── llm_kernel.v, kernel.xml   AXI wrapper and register map (from gen_kernel.py)
│   ├── u55c.cfg             v++ link config: 16 HBM port mappings
│   ├── vivado.cfg           Vivado settings: RAM limit, threads, floorplan hook
│   └── floorplan.tcl        Places T1/T2/T3/controller in SLR1 (the routing fix)
├── host/                    Runs on the server with the card
│   ├── run_llm.py           Host program: quantize, pack HBM, drive kernel via XRT, --check, --pcie-opt
│   └── bench_pcie.sh        Baseline vs PCIe-optimized benchmark
├── verif/                   Python (cocotb-style) verification
│   ├── llmtb/               Golden model, quantization, HF loader, bus models, perf model
│   ├── tests/               Per-block tests (T1–T4) and the full-pipeline test
│   └── hdl/                 Testbench tops
├── tb/                      Standalone SystemVerilog testbenches
├── scripts/                 Out-of-context synthesis, RoPE table generator, quantization tools, regression
├── study/                   CPU/GPU comparison notebook
├── docs/                    BUILD.md (build and hft01 run steps), T2.md
└── Makefile, .github/workflows/lint.yml
```

The code is split by layer: the RTL kernel (rtl/), split into four tiles T1–T4 that match the hardware blocks; the Vitis build that turns it into a U55C bitstream (vitis/); the host program that loads the model and drives the card over PCIe (host/); and the verification environment, which checks every block against a bit-exact Python golden model (verif/). The PCIe optimization is contained entirely in host/run_llm.py, and the routing fix in vitis/floorplan.tcl and vitis/u55c.cfg. tb/ holds standalone testbenches for the lowest-level blocks. Each one drives the block with random stimulus. study/ is an accuracy study experiment comparing the FPGA datapath with a normal GPU implementation. It runs the bit-exact integer golden model (verif/llmtb/[golden.py](../verif/llmtb/golden.py), the same math the RTL is verified against) side by side with PyTorch on CUDA in fp32, fp16, and bf16.
