# loom-llama.cpp

A llama.cpp fork for the **Facet** model family and the RDNA3 inference path.

Facet is importance-aware IQ quantization for Qwen4 MoE. This engine adds the
`Q4_0_G128` PLE table container (type 147), the separate PLE shard, in-file
MTP, and the F16 vision projector.

The **Scion** ternary container types (`Q2_0_G128`, `TQ1_0_G128`, `Q4X160`)
are not part of the v1.0.1 build. Scion users should stay on
[`loom-v1.0.0`](https://github.com/sky-is-green/loom-llama.cpp/releases/tag/loom-v1.0.0).
Scion is ternary plus trained corrections; Facet is non-ternary IQ
quantization. The model files do not mix.

## v1.0.1 engine

v1.0.1 is built from the RDNA3-optimized fork
[`stew675/llama-cpp-rdna-boosts`](https://github.com/stew675/llama-cpp-rdna-boosts)
release **r463** (upstream `8e821c729`), with these Loom changes:

- `Q4_0_G128` (type 147) for the Facet PLE table: CPU and HIP/CUDA
  dequantization, get-rows, conversion, and type traits.
- One GPU by default (`LLAMA_SPLIT_MODE_NONE`). Multiple `--device` entries
  require an explicit `--split-mode layer`, `row`, or `tensor`.
- The Loom release and model-card documentation.

The fork's RDNA3 work includes the tile/band flash-attention family, quantized
MMVQ/MMQ paths, MoE MMB and top-k routing, small-kernel fusion, and adaptive
MTP. The full r463 patch set is present in the branch history.

### Measured on one RX 7900 XT

Facet Qwen4 35B A4B, IQ2_XS/IQ2_S body + Q4_0_G128 PLE table, 16k context,
`-np 1 -ngl 99 -fa on`, 512 generated tokens, temperature 0:

| engine | MTP | decode tok/s | draft acceptance |
|---|---|---:|---:|
| Loom v1.0.0 | off | 61.2 | — |
| Loom v1.0.0 | `draft-mtp` n=2 | 76.7 | 0.507 |
| **Loom v1.0.1** | off | **78.6** | — |
| **Loom v1.0.1** | `draft-mtp` n=2 | **114.7** | 0.556 |

Vision (368-token image prompt): 526.5 -> 666.1 prefill tok/s, 58.2 -> 76.5
decode tok/s. Fixed MTP n=2 was faster than the fork's adaptive mode on this
workload (107.0 tok/s), so the recommended setting stays fixed at n=2.

## Facet Qwen4 quickstart

```bash
./bin/llama-server \
  -m Facet-Qwen4-35B-A4B-small-IQ2_XS-IQ2_S.gguf \
  --ple Facet-Qwen4-35B-A4B-table-PLE.gguf \
  --mmproj Facet-Qwen4-35B-A4B-mmproj-F16.gguf \
  -c 16384 -np 1 -ngl 99 -fa on -t 8 \
  --spec-type draft-mtp --spec-draft-n-max 2 \
  --jinja
```

The Facet body and table are on Hugging Face. The table is 10.56 GB and stays
on host/SSD; the projector is 0.90 GB. See the Facet repository for the model
cards, hashes, and method.

## Container types

| id | name | layout | family |
|---:|---|---|---|
| 147 | `Q4_0_G128` | 128 weights per block, 4-bit, group 128 | Facet |

The Facet body and expert types are standard IQ2/IQ3, Q6_K, Q5_K, Q8_0, and
F16.

## Build

HIP:

```bash
cmake -B build-hip -DGGML_HIP=ON -DCMAKE_BUILD_TYPE=Release \
  -DAMDGPU_TARGETS=gfx1100 \
  -DGGML_HIP_NO_VMM=ON -DGGML_HIP_RCCL=OFF \
  -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF \
  -DLLAMA_CURL=OFF
cmake --build build-hip -j
```

CUDA:

```bash
cmake -B build-cuda -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES="75;80;86;89;90" \
  -DCMAKE_BUILD_TYPE=Release \
  -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF \
  -DGGML_CUDA_NCCL=OFF -DLLAMA_CURL=OFF
cmake --build build-cuda -j
```

`LLAMA_USE_PREBUILT_UI=OFF` is required on hosts that cannot reach the HF UI
bucket. `GGML_CUDA_NCCL=OFF` is the single-GPU build; NCCL 2.14 lacks
`maxCTAs`.

## Links

- Facet family: https://github.com/sky-is-green/Facet
- Engine: https://github.com/sky-is-green/loom-llama.cpp
- RDNA fork: https://github.com/stew675/llama-cpp-rdna-boosts
- Upstream: https://github.com/ggml-org/llama.cpp

## License

MIT, same as upstream llama.cpp. See `LICENSE`. The RDNA3 kernel work is from
`stew675/llama-cpp-rdna-boosts` and is used under the same MIT license.
