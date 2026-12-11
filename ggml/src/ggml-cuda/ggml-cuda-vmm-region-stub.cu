// CUDA-side stubs for the HIP-only VMM region and the allreduce stage hook.
//
// The VMM region is the HIP KV-residency primitive; CUDA keeps its plain allocation path.  The
// stubs make the shared references link and force every capability probe to "not available".
#include "ggml-cuda-vmm-region.h"
#include "allreduce.cuh"

#if !defined(GGML_USE_HIP)

ggml_cuda_vmm_region * ggml_cuda_vmm_region_create(int, size_t, size_t, char *, size_t) { return nullptr; }
bool   ggml_cuda_vmm_region_grow        (ggml_cuda_vmm_region *, size_t) { return false; }
bool   ggml_cuda_vmm_region_map_span    (ggml_cuda_vmm_region *, size_t, size_t, bool) { return false; }
bool   ggml_cuda_vmm_region_ensure_span (ggml_cuda_vmm_region *, size_t, size_t, bool) { return false; }
size_t ggml_cuda_vmm_region_mapped_host (const ggml_cuda_vmm_region *) { return 0; }
size_t ggml_cuda_vmm_region_granularity (int) { return 0; }
bool   ggml_cuda_vmm_region_grow_span   (ggml_cuda_vmm_region *, size_t, size_t) { return false; }
bool   ggml_cuda_vmm_region_is_mapped   (const ggml_cuda_vmm_region *, size_t, size_t) { return false; }
void   ggml_cuda_vmm_region_clear       (ggml_cuda_vmm_region *, uint8_t) {}
size_t ggml_cuda_vmm_region_mapped      (const ggml_cuda_vmm_region *) { return 0; }
size_t ggml_cuda_vmm_region_size        (const ggml_cuda_vmm_region *) { return 0; }
size_t ggml_cuda_vmm_region_unit        (const ggml_cuda_vmm_region *) { return 0; }
void * ggml_cuda_vmm_region_base        (const ggml_cuda_vmm_region *) { return nullptr; }
void   ggml_cuda_vmm_region_free        (ggml_cuda_vmm_region *) {}
bool   ggml_cuda_vmm_region_dump        (ggml_cuda_vmm_region *, const char *) { return false; }
void   ggml_cuda_vmm_region_verify_host (ggml_cuda_vmm_region *, const char *) {}
bool   ggml_cuda_vmm_region_available   (int) { return false; }
bool   ggml_cuda_vmm_region_capable     (int) { return false; }
bool   ggml_cuda_vmm_region_selftest    (int) { return false; }

void ggml_cuda_ar_stage_hook_run(int, cudaStream_t, const float *, int64_t) {}

#endif // !GGML_USE_HIP
