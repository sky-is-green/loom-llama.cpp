# loom-llama.cpp

A llama.cpp fork for two model families:

- **Scion**: ternary experts with trained corrections (`Q2_0_G128`,
  `TQ1_0_G128`, `Q4X160`).
- **Facet**: importance-aware IQ quantization for Qwen4 MoE, with the full PLE
  table as a separate shard (`Q4_0_G128`), MTP, and the F16 vision projector.

Based on upstream [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp)
tag **v1.0.0** (`b1b770d90`). MIT licensed, same as upstream.

Scion is ternary plus trained corrections. Facet is non-ternary IQ
quantization. The engine supports both; the model files do not mix.

## Prebuilt release

[`loom-v1.0.0`](https://github.com/sky-is-green/loom-llama.cpp/releases/tag/loom-v1.0.0)
is built from commit `d74cdfa06`:

| archive | backend | status |
|---|---|---|
| `loom-llama.cpp-d74cdfa06-linux-x64-cuda12.4.tar.gz` | Linux CUDA 12.4 | compile-checked in CI; runtime path validated on RTX 4090 |
| `loom-llama.cpp-d74cdfa06-linux-x64-rocm-gfx1100.tar.gz` | Linux ROCm gfx1100 | hardware-verified on RX 7900 XT |
| `loom-llama.cpp-d74cdfa06-linux-x64-cpu.tar.gz` | Linux CPU | version and library check |
| `loom-llama.cpp-d74cdfa06-windows-x64-cuda12.4.zip` | Windows CUDA 12.4 | compile-checked in CI |
| `loom-llama.cpp-d74cdfa06-windows-x64-cpu.zip` | Windows CPU | compile-checked in CI |
| `loom-llama.cpp-d74cdfa06-macos-arm64-cpu.tar.gz` | macOS arm64 CPU | compile-checked in CI |

The packages include `llama-server`, `llama-cli`, `llama-mtmd-cli`, and
`llama-perplexity`. The Linux ROCm package also includes the shared libraries;
set `LD_LIBRARY_PATH` as shown in `RUNNING.md`.

## Facet Qwen4 quickstart

```bash
./bin/llama-server \
  -m Facet-Qwen4-35B-A4B-small-IQ2_XS-IQ2_S.gguf \
  --ple Facet-Qwen4-35B-A4B-table-PLE.gguf \
  --mmproj Facet-Qwen4-35B-A4B-mmproj-F16.gguf \
  -c 16384 -ngl 99 -fa on \
  --spec-type draft-mtp --spec-draft-n-max 2
# A3B speed point:
#   --override-kv qwen4exp.expert_used_count=int:8
```

The Facet body and table are on Hugging Face. The table is 10.56 GB and stays
on host/SSD; the projector is 0.90 GB. See the Facet repository for the model
cards, hashes, and method.

## Scion quickstart

```bash
./bin/llama-server \
  -m Scion-35B-A3B-Q4_0-GateUp-TQ1Down-v1corr.gguf \
  -ngl 99 -c 40960 -np 1 -t 8 \
  --host 127.0.0.1 --port 8083
```

Use the Scion model cards for the Q2/Q4/MTP files and the correction variants.

## Container types

| id | name | layout | family |
|---:|---|---|---|
| 142 | `Q2_0_G128` | 128 weights per block, 2-bit, group 128 | Scion |
| 143 | `TQ1_0_G128` | 128 weights per block, ternary, 5 trits per byte + `qh` | Scion |
| 146 | `Q4X160` | 160 weights per row, 16-level codebook | Scion |
| 147 | `Q4_0_G128` | 128 weights per block, 4-bit, group 128 | Scion/Facet |

The Facet PLE table uses type 147. The Facet body and expert types are standard
IQ2/IQ3, Q6_K, Q5_K, Q8_0, and F16.

## Build

HIP:

```bash
cmake -B build-hip -DGGML_HIP=ON -DCMAKE_BUILD_TYPE=Release \
  -DAMDGPU_TARGETS=gfx1100 \
  -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF \
  -DGGML_HIP_RCCL=OFF -DLLAMA_CURL=OFF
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
- Scion exporter: https://github.com/sky-is-green/scion
- Upstream: https://github.com/ggml-org/llama.cpp

## License

MIT, same as upstream llama.cpp. See `LICENSE`.
