# ParallelConv

The same 3×3 image convolution written eight ways, from a sequential loop to CUDA, to measure what each optimization is really worth.

On a 20.7 MP image, the best CUDA version is **23.7× faster** than the sequential loop and **2.4× faster** than the best CPU version, transfers included.

| Input | `edge_detect` |
|---|---|
| ![Earthset seen from the Orion spacecraft](docs/input.jpg) | ![Same image after edge detection](docs/edge_detect.jpg) |

*Input image: NASA, Artemis II, [art002e009288](https://www.nasa.gov/image-detail/art002e009288/).*

## Versions

| Version | Technique |
|---|---|
| `ConvSeq` | Sequential reference |
| `ConvOpenMP` | Rows split between CPU threads |
| `ConvAVX` | 8 of the 9 products computed in one AVX register |
| `ConvOpenMPAVX` | Both combined |
| `ConvCuda1` | One thread per pixel, mask in global memory |
| `ConvCuda2` | Mask in constant memory |
| `ConvCuda3` | `ConvCuda2` + 16×16 tiles in shared memory |
| `ConvCuda4` | `ConvCuda2` + pinned host memory for faster transfers |

## Build

Requires `g++` (C++17), the CUDA toolkit and an NVIDIA GPU. The Makefile targets the RTX 30 series (`-arch=sm_86`); change this flag for another GPU.

```bash
make
mkdir -p img
```

## Usage

```bash
./ParallelConv <image> <mask> <mode>
```

- **mask**: `blur`, `sobelX`, `sobelY`, `sharpen`, `emboss`, `edge_detect`
- **mode**:
  - a version name, such as `ConvCuda2`: runs it and writes `img/imgResult.jpg`
  - `test`: compares every version to `ConvSeq`, pixel by pixel
  - `bench`: prints the table shown in [Results](#results)
  - `all`: runs every version once

`test` accepts a difference of 1 gray level, because floating-point sums are not rounded the same way in every version. It returns a non-zero exit code if a version fails.

```
$ ./ParallelConv photo.jpg edge_detect test
[OK]    ConvSeq (écart max : 0)
[OK]    ConvOpenMP (écart max : 0)
...
[OK]    ConvCuda4 (écart max : 0)
```

## Results

5568 × 3712 grayscale image (20.7 MP), `edge_detect` mask, median of 11 runs after one warm-up run.
Intel Core i5-11300H (4 cores), NVIDIA RTX 3060 Laptop, CUDA 12.0, Ubuntu 24.04.

| Version         | Compute (ms) | Transfers (ms) | Total (ms) | Speedup |
|-----------------|-------------:|---------------:|-----------:|--------:|
| `ConvSeq`       |       202.07 |              - |     202.07 |    1.0× |
| `ConvOpenMP`    |        59.09 |              - |      59.09 |    3.4× |
| `ConvAVX`       |        94.75 |              - |      94.75 |    2.1× |
| `ConvOpenMPAVX` |        20.35 |              - |      20.35 |    9.9× |
| `ConvCuda1`     |         0.69 |           9.74 |      10.43 |   19.4× |
| `ConvCuda2`     |         0.43 |          10.26 |      10.69 |   18.9× |
| `ConvCuda3`     |         0.68 |          10.28 |      10.97 |   18.4× |
| `ConvCuda4`     |         0.43 |           8.10 |       8.53 |   23.7× |

### What I learned

- **Transfers dominate the GPU time.** About 95% of the total is spent copying the image to the GPU and back. The kernel itself takes less than 1 ms, so making it faster barely changes the total.
- **The fair comparison is 2.4×, not 23.7×.** That is the best GPU version against the best CPU version, not against a sequential loop.
- **Constant memory helps.** Moving the mask from global to constant memory makes the kernel 1.6× faster.
- **Tiling does not pay off for a 3×3 mask.** Loading a tile into shared memory and synchronizing the threads makes the kernel 1.6× slower. Each thread only reads 9 pixels, so there is little to save.
- **Pinned memory cuts transfer time by 21%**, from 10.3 to 8.1 ms.

GPU allocations and memory pinning are not included in the timings: they are one-time costs when many images are processed with the same buffers.

## Limitations

- Grayscale images and 3×3 masks only.
- Border pixels are dropped, so the output is 2 pixels smaller in each dimension.
- The AVX versions work on one output pixel at a time. Computing 8 neighbouring output pixels at once on a contiguous buffer should be faster.

## Credits

Image loading and writing: [stb](https://github.com/nothings/stb).
