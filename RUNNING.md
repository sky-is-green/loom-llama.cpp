# Loom llama.cpp v1.1.1

Unified Facet/Scion engine with the RDNA3 inference path.

- Facet: non-ternary IQ quantization for Qwen4 MoE, the `Q4_0_G128` PLE table,
  in-file MTP, and the F16 vision projector.
- Scion: `Q2_0_G128` / `TQ1_0_G128` / `Q4X160` containers, embedded adapters,
  and the MoE correction hook.
- PLE-on-SSD: `per_layer_token_embd.weight` is read on demand from the GGUF
  mapping (`--lazy-mode auto`). The 10.56 GB table is not admitted to VRAM.
- Expert streaming: `-cmoe` keeps the 9.2 GiB expert set in host RAM; an
  explicit `MOE_EXPERT_CACHE_MIB` caps the device expert-cache arena.

No model weights are included in this archive.

## Single GPU by default

The engine uses one GPU unless you ask for more. A second `--device` entry
requires an explicit split mode:

```bash
--device 0,1 --split-mode layer
```

Available modes are `layer`, `row`, and `tensor`. `--split-mode none` is the
default.

## Linux CUDA

A CUDA 12.4 runtime and a compatible NVIDIA driver are required.

```bash
./bin/llama-server \
  -m Facet-Qwen4-35B-A4B-small-IQ2_XS-IQ2_S.gguf \
  --ple Facet-Qwen4-35B-A4B-table-PLE.gguf \
  --mmproj Facet-Qwen4-35B-A4B-mmproj-F16.gguf \
  -c 16384 -np 1 -ngl 99 -fa on -t 8 \
  --spec-type draft-mtp --spec-draft-n-max 2 \
  --jinja
```

## Linux GPU (default archive)

The default Linux GPU package includes the shared libraries in `bin/`.

```bash
export LD_LIBRARY_PATH="$PWD/bin:/opt/rocm/lib:$LD_LIBRARY_PATH"

./bin/llama-server \
  -m Facet-Qwen4-35B-A4B-small-IQ2_XS-IQ2_S.gguf \
  --ple Facet-Qwen4-35B-A4B-table-PLE.gguf \
  --mmproj Facet-Qwen4-35B-A4B-mmproj-F16.gguf \
  -c 16384 -np 1 -ngl 99 -fa on -t 8 \
  --spec-type draft-mtp --spec-draft-n-max 2 \
  --jinja
```

The default Linux GPU archive is built for the RDNA3 family (`gfx1100`,
`gfx1101`, `gfx1102`), not one card. The verified target is the RX 7900 XT
(gfx1100). NVIDIA users should use the `linux-x64-cuda12.4` archive.

## 6 GB-class streaming

The PLE table stays on host/SSD and the expert weights stream from host RAM.
`MOE_EXPERT_CACHE_MIB` is the per-device expert-cache budget; it also caps the
device arena, so a small value keeps the whole run small.

Pure streaming, ~4.1 GB device memory:

```bash
MOE_EXPERT_CACHE_MIB=0 ./bin/llama-server \
  -m Facet-Qwen4-35B-A4B-small-IQ2_XS-IQ2_S.gguf \
  --ple Facet-Qwen4-35B-A4B-table-PLE.gguf \
  -c 2048 -np 1 -ngl 99 -cmoe -fa on -t 8 \
  --spec-type draft-mtp --spec-draft-n-max 2 \
  --jinja
```

2 GiB expert cache, ~8.7 GB device memory and faster decode:

```bash
MOE_EXPERT_CACHE_MIB=2048 ./bin/llama-server \
  -m Facet-Qwen4-35B-A4B-small-IQ2_XS-IQ2_S.gguf \
  --ple Facet-Qwen4-35B-A4B-table-PLE.gguf \
  -c 2048 -np 1 -ngl 99 -cmoe --moe-cache-mib 2048 -fa on -t 8 \
  --spec-type draft-mtp --spec-draft-n-max 2 \
  --jinja
```

## Windows

The CUDA release is split into two archives:

- `...-windows-x64-cuda12.4.zip` — executables, `README.md`, `RUNNING.md`,
  `LICENSE`.
- `...-windows-x64-cuda12.4-runtime.zip` — the CUDA 12.4 runtime DLLs.

Extract both into the same directory, then run:

```bat
bin\llama-server.exe ^
  -m Facet-Qwen4-35B-A4B-small-IQ2_XS-IQ2_S.gguf ^
  --ple Facet-Qwen4-35B-A4B-table-PLE.gguf ^
  --mmproj Facet-Qwen4-35B-A4B-mmproj-F16.gguf ^
  -c 16384 -np 1 -ngl 99 -fa on -t 8 ^
  --spec-type draft-mtp --spec-draft-n-max 2 ^
  --jinja
```

## Facet

- Download the body, table, and mmproj from the Facet model package.
- The table is 10.56 GB and stays on host/SSD; the projector is 0.90 GB.
- Text only: drop `--mmproj`.
- A3B speed point: add
  `--override-kv qwen4exp.expert_used_count=int:8`.
- Fixed MTP n=2 is the recommended setting; the fork's adaptive mode was
  slower on the 7900 XT.
- Vision CLI:

```bash
./bin/llama-mtmd-cli \
  -m Facet-Qwen4-35B-A4B-small-IQ2_XS-IQ2_S.gguf \
  --ple Facet-Qwen4-35B-A4B-table-PLE.gguf \
  --mmproj Facet-Qwen4-35B-A4B-mmproj-F16.gguf \
  --image image.png \
  -p '<__media__> Describe the image.'
```

## Notes

- The packages have no embedded web UI. The OpenAI-compatible API works.
- CUDA packages are compile-checked in CI; the runtime path was validated on an
  RTX 4090 (16k text + MTP).
- The default Linux GPU archive is hardware-verified on the RX 7900 XT; it
  also contains code objects for the other RDNA3 parts. NVIDIA users should
  use the CUDA archive.
- The PLE table is read from its GGUF mapping on demand. It must be present;
  it is not copied into VRAM and it is not compressed into the body.
- macOS is CPU-only.
- MIT licensed, same as upstream llama.cpp. The RDNA3 kernel work is from
  `stew675/llama-cpp-rdna-boosts`, used under the same license.
