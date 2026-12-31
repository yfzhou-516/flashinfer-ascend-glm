// Only the existing TorchNPU adapter sees the versioned Torch/NPU C++ APIs.
// The stable launcher exchanges opaque handles and C callbacks across this boundary.
#pragma once
#include <torch/csrc/inductor/aoti_torch/c/shim.h>

struct FiStableBridge {
    // The pinned AOTI headers do not expose dtype queries for MXFP4/E8M0.
    int32_t fp4_dtype, e8m0_dtype;
    // A non-current input device needs a guard through submission. The common
    // current-device case returns a null guard and allocates nothing.
    const char* (*prepare)(const AtenTensorHandle* tensors, size_t count, const int64_t* spans, void** stream,
                           void** guard, bool* supported);
    void (*release_guard)(void* guard);
    const char* (*empty_nd)(AtenTensorHandle like, int32_t dtype, const int64_t* sizes, size_t rank,
                            AtenTensorHandle* out);
    // Temporary bytes are owned and released on the producer thread.
    const char* (*allocate)(uint64_t bytes, void** data, void** owner);
    void (*release)(void* owner);
    // Takes ownership of context, including on an enqueue failure.
    const char* (*enqueue)(const char* name, void* context, int (*run)(void*), void (*destroy)(void*));
};

// Generated entries borrow inputs and write into initially undefined ATen
// destinations. A false hit is only legal before workspace query or enqueue.
using FiEagerGenerated = const char* (*)(int64_t, const AtenTensorHandle*, size_t, AtenTensorHandle*, size_t,
                                         bool*) noexcept;

// Borrowed until the synchronous workspace query. The Stable library owns
// the ACL descriptors until the queued launch. Empty slots represent nullptr.
struct FiModelView {
    const int64_t *sizes, *strides, *storage_sizes;
    int64_t rank, storage_rank, offset;
    int32_t format;
    void* storage;
    int64_t elements, unit;
};
using FiModelSubmit = const char* (*)(int64_t, const FiModelView*, size_t, void*, bool*) noexcept;

// A CATLASS launch uses the compiler's packed ABI. Offsets are byte positions
// of single pointers or allocated/aligned pairs in an address-free template.
// A null offset array means the caller packed a live, single-use payload.
struct FiCatlassSlot {
    size_t offset, words;
};
struct FiCatlassKernel {
    void* function;
    uint32_t blocks;
    const char* payload;
    size_t bytes;
};
struct FiCatlassCall {
    const char* name;
    FiCatlassKernel first;
    // Optional dependent kernel with a live payload, submitted on the same stream.
    FiCatlassKernel second;
    const FiCatlassSlot* slots;
    const AtenTensorHandle* tensors;
    size_t count;
    void* storage;
    void (*release_storage)(void*);
};
using FiCatlassSubmit = const char* (*)(const FiStableBridge*, const FiCatlassCall*, bool*) noexcept;
