# Loom llama.cpp

Prebuilt engine for the Scion and Facet model families.

- Scion: ternary experts + trained corrections (`Q2_0_G128`, `TQ1_0_G128`,
  `Q4X160`).
- Facet: non-ternary IQ quantization for Qwen4 MoE, plus the `Q4_0_G128` PLE
  table, MTP, and the F16 vision projector.

No model weights are included in this archive.

## Linux CUDA

A CUDA 12.4 runtime and a compatible NVIDIA driver are required.

```bash
./bin/llama-server \
  -m Facet-Qwen4-35B-A4B-small-IQ2_XS-IQ2_S.gguf \
  --ple Facet-Qwen4-35B-A4B-table-PLE.gguf \
  --mmproj Facet-Qwen4-35B-A4B-mmproj-F16.gguf \
  -c 16384 -ngl 99 -fa on \
  --spec-type draft-mtp --spec-draft-n-max 2
```

## Linux ROCm

The ROCm package includes the shared libraries in `bin/`.

```bash
export LD_LIBRARY_PATH="$PWD/bin:/opt/rocm/lib:$LD_LIBRARY_PATH"

./bin/llama-server \
  -m Facet-Qwen4-35B-A4B-small-IQ2_XS-IQ2_S.gguf \
  --ple Facet-Qwen4-35B-A4B-table-PLE.gguf \
  --mmproj Facet-Qwen4-35B-A4B-mmproj-F16.gguf \
  -c 16384 -ngl 99 -fa on \
  --spec-type draft-mtp --spec-draft-n-max 2
```

## Windows

Run from the package directory:

```bat
bin\llama-server.exe ^
  -m Facet-Qwen4-35B-A4B-small-IQ2_XS-IQ2_S.gguf ^
  --ple Facet-Qwen4-35B-A4B-table-PLE.gguf ^
  --mmproj Facet-Qwen4-35B-A4B-mmproj-F16.gguf ^
  -c 16384 -ngl 99 -fa on ^
  --spec-type draft-mtp --spec-draft-n-max 2
```

The CUDA package bundles the CUDA runtime DLLs next to the executables.

## Facet

- Download the body, table, and mmproj from the Facet model package.
- The table is 10.56 GB and stays on host/SSD; the projector is 0.90 GB.
- Text only: drop `--mmproj`.
- A3B speed point: add
  `--override-kv qwen4exp.expert_used_count=int:8`.
- Vision CLI:

```bash
./bin/llama-mtmd-cli \
  -m Facet-Qwen4-35B-A4B-small-IQ2_XS-IQ2_S.gguf \
  --ple Facet-Qwen4-35B-A4B-table-PLE.gguf \
  --mmproj Facet-Qwen4-35B-A4B-mmproj-F16.gguf \
  --image image.png \
  -p '<__media__> Describe the image.'
```

## Scion

```bash
./bin/llama-server \
  -m Scion-35B-A3B-Q4_0-GateUp-TQ1Down-v1corr.gguf \
  -ngl 99 -c 40960 -np 1 -t 8 \
  --host 127.0.0.1 --port 8083
```

Use the Scion model cards for the Q2/Q4/MTP files.

## Notes

- The packages have no embedded web UI. The OpenAI-compatible API works.
- CUDA packages are compile-checked in CI; the runtime path was validated on an
  RTX 4090 (16k text + MTP).
- Linux ROCm is the hardware-verified path on RX 7900 XT (gfx1100).
- macOS is CPU-only; the Scion custom types have no Metal kernels.
- MIT licensed, same as upstream llama.cpp.
