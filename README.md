# CNNs on the GPU from Scratch: C++/CUDA, cuDNN and Custom Convolution Kernels

**Diploma thesis** · Department of Informatics and Computer Engineering, University of West Attica · 2026

📄 **[Read the thesis (PDF)](https://github.com/AchilleasRakovitis/uniwa-thesis/blob/main/main.pdf)** · 📝 LaTeX source: **[uniwa-thesis](https://github.com/AchilleasRakovitis/uniwa-thesis)**

A complete convolutional neural network built **without any deep-learning framework**, and four
**hand-written CUDA convolution kernels** that replace cuDNN's forward convolution.

The kernels were implemented using P. Lopes's paper as a guide: *"Open CUDA convolution neural network
inference implementation"*, Cluster Computing, 2026 ([doi:10.1007/s10586-025-05895-9](https://doi.org/10.1007/s10586-025-05895-9)).
Its tile hierarchy and arithmetic-intensity criterion shaped every optimized kernel in this repository.

> [!IMPORTANT]
> **Faster than cuDNN on this network.** The custom outer-product kernel beats all three cuDNN algorithms
> measured (implicit-GEMM, Winograd, Winograd non-fused) on **every** convolution layer of the network:
> **3.2×** faster on layer 1, **1.2–1.4×** on layer 2 and **1.1×** on layer 3.
> *Conditions: NVIDIA TITAN RTX, FP32, batch 64, 3×3 filters, CIFAR-10 layer shapes.*

**Stack:** C++ · CUDA · cuDNN 9.3 · cuBLAS · NVIDIA TITAN RTX (Turing, sm_75) · FP32

## Aim

1. **Build and train a CNN on the GPU with no framework.** Only C++/CUDA and NVIDIA's cuDNN and cuBLAS
   libraries, with no PyTorch or TensorFlow, so that every step is written and verified by hand:
   data loading, the forward pass, gradients and weight updates.
2. **Replace the core operation with custom CUDA kernels.** Convolution dominates a CNN's cost. Write
   kernels of increasing optimization, following the tile hierarchy of Lopes (2026), and measure them
   against cuDNN on the same layers with the same data.

## Achievements

- **A complete, trainable Mini-VGG for CIFAR-10** in C++/CUDA: data pipeline, forward and backward
  passes, He initialization and SGD. It was verified step by step with an untrained-loss check, a numerical
  gradient check and an overfit test, and reaches **66.87% test accuracy**.
- **A reproducibility problem found and fixed:** on a shared GPU, cuDNN's automatic algorithm search picked
  different algorithms from run to run. Pinning the forward algorithm gave a stable baseline for all comparisons.
- **Four custom convolution kernels**, each adding one level of data reuse:
  naive → shared-memory tiled → register-tiled → **outer-product**.
- **Bit-exact correctness:** all four kernels reproduce cuDNN's output exactly, with a max abs difference
  of 0.0 over 1,835,008 outputs.
- **A kernel designed from the hardware's numbers, not by trial and error:** following Lopes's A_I ≥ A_G criterion, the outer-product kernel reaches
  arithmetic intensity 2, which matches what Turing's shared memory needs (A_G = 64 cores / 32 banks). It
  tiles output channels × positions, so no thread is idle on any layer, and it fits in 64 registers with no spills.
- **The fastest implementation on every layer:** up to **3.2× faster** than cuDNN's implicit-GEMM baseline,
  and faster than the best measured cuDNN algorithm on every layer.
- **A reproducible benchmark harness:** CUDA-event timing, warm-up, the median of 100 calls, GFLOP/s and % of
  peak, with repeated runs reported.

## Results

The benchmark times one forward convolution call on each of the network's three convolution layers,
with real CIFAR-10 data:

| Layer | Channels C→K | Image H×W | Work per call |
|---|---|---|---|
| L1 | 3 → 16 | 32 × 32 | 56.6 MFLOP |
| L2 | 16 → 32 | 16 × 16 | 151.0 MFLOP |
| L3 | 32 → 64 | 8 × 8 | 151.0 MFLOP |

**Median time per call in µs** (lower is better). The program was run twice in a row in the same
session, shown as run 1 / run 2. The fastest implementation is in bold.

| Implementation | L1 | L2 | L3 |
|---|---|---|---|
| cuDNN implicit-GEMM (pinned baseline) | 58.4 / 58.0 | 62.0 / 61.5 | 71.4 / 84.0 |
| cuDNN Winograd | 81.9 / 81.7 | 41.3 / 47.1 | 47.2 / 47.1 |
| cuDNN Winograd non-fused | 125.9 / 126.8 | 66.8 / 75.2 | 49.0 / 49.1 |
| Naive (custom) | 78.0 / 78.1 | 177.8 / 177.7 | 285.4 / 404.0 |
| Shared-memory tiled (custom) | 83.2 / 83.3 | 199.7 / 199.5 | 343.4 / 367.4 |
| Register-tiled (custom) | 35.5 / 35.6 | 286.3 / 286.7 | 806.9 / 800.5 |
| **Outer-product (custom)** | **17.9 / 17.9** | **29.9 / 38.8** | **43.1 / 43.0** |

**Outer-product kernel speed-up**

| | L1 | L2 | L3 |
|---|---|---|---|
| vs cuDNN implicit-GEMM (pinned baseline) | **3.2×** | **1.6–2.1×** | **1.7–2.0×** |
| vs the fastest cuDNN algorithm on that layer | **3.2×** (implicit-GEMM) | **1.2–1.4×** (Winograd) | **1.1×** (Winograd) |
| % of FP32 peak (16,300 GFLOP/s) | 19.4% | 23.8–31.0% | 21.5% |

For comparison, the pinned cuDNN baseline uses only 6–15% of the GPU's peak on these layers.

### The four kernels

| Kernel | Idea | Outputs per thread | Arithmetic intensity | Registers / shared mem | Idle threads L1 / L2 / L3 |
|---|---|---|---|---|---|
| Naive | one thread computes one output directly | 1 | — | 33 / 0 B | 0 / 0 / 75% |
| Shared-memory tiled | stage an input tile (+ halo) in shared memory | 1 | 1 | 61 / 1,296 B | 0 / 0 / 75% |
| Register-tiled | 2×2 outputs per thread, each weight reused 4× | 2×2 | 1 | 64 / 4,624 B | 0 / 75 / 94% |
| **Outer-product** | 16 channels × 64 positions per block; 4 weights × 4 inputs → 16 multiply-adds per thread | 4 ch × 4 pos | **2** | 64 / 1,600 B | **0 / 0 / 0%** |

All four kernels use 0 register spills and match cuDNN bit for bit on all three layers.

The tiled kernel uses Lopes's block tile in shared memory (T1), and the register-tiled and outer-product
kernels add his thread tile in registers (T4). The naive kernel is a first-principles baseline that is not part of his paper.

### Key findings

- **The tile must fit the layer.** Fixed square tiles left up to 94% of threads idle on the smaller layers.
  Tiling over output channels × positions removed idle threads entirely, and that is why the outer-product
  kernel wins everywhere.
- **Arithmetic intensity has to match the hardware.** Raising it from 1 to 2, Turing's A_G, means shared
  memory stops being the bottleneck.
- **Shared-memory tiling alone did not beat the naive kernel on Turing.** Most likely, Turing's L1 cache
  already gives the naive kernel most of that data reuse for free.
- **cuDNN's best algorithm changes with the layer.** Winograd loses at 3 input channels and wins at 16–32,
  so the outer-product kernel's lead shrinks from 3.2× to 1.1× as channel counts grow. On much larger
  layers (256+ channels), Winograd is expected to overtake it.

### How it was measured

20 untimed warm-up calls, then 100 calls each timed on its own with CUDA events, and the median is reported.
Every implementation goes through the same dispatch function and gets the same input data.
GFLOP/s = 2·N·K·C·R·S·H·W / median time, and % of peak uses the TITAN RTX's 16,300 GFLOP/s FP32.
Winograd figures are *effective* throughput.

**Scope.** These results hold for three small layers of one network (batch 64, 3×3 filters, FP32) on one GPU,
against three of cuDNN's algorithms. They do not show that the kernel is faster than cuDNN in general.
The GPU was on a shared university server, and some layer 2/3 timings varied by up to 42% between runs.
Both runs are reported for that reason, and the ranking was the same in both.
Full details and analysis are in Chapter 6 of the [thesis](https://github.com/AchilleasRakovitis/uniwa-thesis/blob/main/main.pdf).

## Build and run

Requirements: CUDA ≥ 11.5, cuDNN 9.x, cuBLAS and an NVIDIA GPU. The Makefile targets `sm_75` (Turing);
change `-arch` for other GPUs.
```bash
export CUDNN_PATH=/path/to/cudnn     # folder containing include/ and lib/
# CIFAR-10, binary version, extracted into ./cifar-10-batches-bin
wget https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz && tar -xzf cifar-10-binary.tar.gz
make minivgg
./minivgg
```

With `RUN_BENCHMARK = true` in `src/main.cu` (as frozen for the thesis), the program benchmarks all seven
implementations and writes `benchmark_results.csv`. Set it to `false` to train the network for 20 epochs.

`-std=c++14` is deliberate: with CUDA 11.5 and GCC 11, `cudnn.h` fails to parse under C++17.

## Repository layout
- `src/main.cu`: network setup, training loop, benchmark entry point
- `src/conv_kernels.cu`: the four custom convolution kernels and their verification against cuDNN
- `src/benchmark.cu`: timing harness (CUDA events, warm-up, median/min, GFLOP/s, CSV)
- `src/conv_layer.cu`: convolution blocks on cuDNN (conv, bias, ReLU, max-pool; forward and backward)
- `src/fc_layer.cu`: fully-connected layers on cuBLAS (forward and backward)
- `src/loss_layer.cu`: log-softmax + cross-entropy loss and its gradient
- `src/gradcheck.cu`: numerical gradient check
- `src/data_loader.cpp`: CIFAR-10 binary loader
- `include/`: headers

## Next steps

The outer-product kernel covers only part of Lopes's design. Planned next:
- `float4` vector loads, and staging several input channels per barrier pair
- the T0 split with per-tile mutexes, and warp-level tiles
- a sweep over larger VGG and ResNet layer shapes, timing all cuDNN algorithms
- automatic per-layer tile selection (analytic or auto-tuned)
- profiling with Nsight Compute
- custom backward-pass kernels, so the network trains entirely on its own convolution code

## References

- P. Lopes, "Open CUDA convolution neural network inference implementation," *Cluster Computing*, 2026.
  doi:[10.1007/s10586-025-05895-9](https://doi.org/10.1007/s10586-025-05895-9). The tile hierarchy and the
  A_I ≥ A_G criterion come from this paper. Its reference implementation,
  [cuDconv](https://github.com/paclopes/cuDconv) (MIT), is credited in the kernel headers.
- S. Chetlur et al., "cuDNN: Efficient Primitives for Deep Learning," 2014.
- A. Lavin and S. Gray, "Fast Algorithms for Convolutional Neural Networks," CVPR 2016.

The code exactly as used for the thesis results is tagged
[`v1.0-thesis`](https://github.com/AchilleasRakovitis/cuda-cnn-thesis-wip/tree/v1.0-thesis), which also
contains the raw benchmark CSVs.
