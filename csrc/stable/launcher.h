// Adapted from flash-linear-attention-npu, torch_custom/fla_npu/csrc/include/stable/
// (boxed.h, acl_meta.h, exec.h). Copyright (c) 2026 Tianjin University. See LICENSE.
#pragma once
#include "bridge.h"
#include <torch/csrc/stable/library.h>
#include <torch/csrc/stable/tensor.h>
#include <aclnn/acl_meta.h>
#include <acl/acl_rt.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <memory>
#include <optional>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

namespace fi_stable {
using torch::stable::Tensor;
using OptionalTensor = std::optional<Tensor>;
using Launch = aclnnStatus (*)(void*, uint64_t, aclOpExecutor*, aclrtStream);

// Each typed slot is permanently tied to the verified vendor functions.
// Distinct tags must not share a slot even if their C signatures coincide.
template <class Tag, class QueryFn>
struct Kernel {
    using Query = QueryFn;
    struct Binding {
        const FiStableBridge* bridge;
        Query get_workspace;
        Launch launch;
    };
    inline static std::atomic<const Binding*> binding{nullptr};

    static int bind(const FiStableBridge* bridge, Query query, Launch launch)
    {
        if (!bridge || !query || !launch) return -1;
        static const Binding verified{bridge, query, launch};
        if (bridge != verified.bridge || query != verified.get_workspace || launch != verified.launch) return -1;
        binding.store(&verified, std::memory_order_release);
        return 0;
    }

    static const Binding* get()
    {
        return binding.load(std::memory_order_acquire);
    }
};

#define FI_STABLE_BIND(name, op)                                                                                    \
    extern "C" __attribute__((visibility("default"))) int fi_bind_##name(const FiStableBridge* bridge,              \
                                                                         op::Query query, fi_stable::Launch launch) \
    {                                                                                                               \
        return op::bind(bridge, query, launch);                                                                     \
    }

inline void check(bool ok, const char* message)
{
    if (!ok) throw std::runtime_error(message);
}

inline void check_status(aclnnStatus status, const char* api)
{
    if (status != 0) {
        const auto* detail = aclGetRecentErrMsg();
        throw std::runtime_error(std::string(api) + " failed (" + std::to_string(status) + ") " +
                                 (detail ? detail : ""));
    }
}

inline AtenTensorHandle handle(const OptionalTensor& t)
{
    return t ? t->get() : nullptr;
}

// Keep a fresh result singly owned until it needs to enter the boxed API.
// The eager caller only needs the C handle, never a shared Tensor wrapper.
struct ReleaseTensor {
    void operator()(AtenTensorHandle tensor) const
    {
        TORCH_ERROR_CODE_CHECK(aoti_torch_delete_tensor_object(tensor));
    }
};
using OwnedTensor = std::unique_ptr<AtenTensorOpaque, ReleaseTensor>;

// Keep the device guard alive until all producer-side allocations have been
// released. A cached Python facade can be called from a different NPU thread.
struct Submission {
    const FiStableBridge& bridge;
    void* stream = nullptr;
    std::unique_ptr<void, void (*)(void*)> guard;

    template <size_t N>
    Submission(const FiStableBridge& api, const AtenTensorHandle (&tensors)[N], bool* supported, const int64_t* spans)
        : bridge(api), guard(nullptr, api.release_guard)
    {
        void* state = nullptr;
        if (const char* error = api.prepare(tensors, N, spans, &stream, &state, supported))
            throw std::runtime_error(error);
        guard.reset(state);
    }

    OwnedTensor empty_handle(AtenTensorHandle like, int32_t dtype, const int64_t* sizes, size_t rank) const
    {
        AtenTensorHandle out = nullptr;
        if (const char* error = bridge.empty_nd(like, dtype, sizes, rank, &out)) throw std::runtime_error(error);
        return OwnedTensor(out);
    }
};

// Allocate raw, stream-ordered bytes for private storage and workspace. They
// never need a TensorImpl, a Torch dispatcher call, or a stable Tensor handle.
struct Temporary {
    void* data = nullptr;
    std::unique_ptr<void, void (*)(void*)> owner;

    Temporary(const FiStableBridge& bridge, uint64_t bytes) : owner(nullptr, bridge.release)
    {
        if (!bytes) return;
        void* allocation = nullptr;
        if (const char* error = bridge.allocate(bytes, &data, &allocation)) throw std::runtime_error(error);
        owner.reset(allocation);
    }
};

// Metadata is borrowed only until aclCreateTensor. For contiguous views the
// logical first element is data_ptr(), including any nonzero storage offset.
struct TensorMeta {
    int64_t rank;
    int64_t *sizes, *strides;
    int32_t dtype;
    void* data;

    explicit TensorMeta(const Tensor& tensor) : TensorMeta(tensor.get()) {}

    explicit TensorMeta(AtenTensorHandle t)
    {
        TORCH_ERROR_CODE_CHECK(aoti_torch_get_dim(t, &rank));
        TORCH_ERROR_CODE_CHECK(aoti_torch_get_data_ptr(t, &data));
        TORCH_ERROR_CODE_CHECK(aoti_torch_get_sizes(t, &sizes));
        TORCH_ERROR_CODE_CHECK(aoti_torch_get_strides(t, &strides));
        TORCH_ERROR_CODE_CHECK(aoti_torch_get_dtype(t, &dtype));
    }
};

inline void check_disjoint(size_t output, const AtenTensorHandle* tensors, size_t count, const int64_t* spans)
{
    auto range = [&](size_t index) {
        const auto t = tensors[index];
        const TensorMeta meta(t);
        int64_t numel = spans ? spans[index] : 0;
        if (!numel) TORCH_ERROR_CODE_CHECK(aoti_torch_get_numel(t, &numel));
        const auto start = reinterpret_cast<uintptr_t>(meta.data);
        return std::make_pair(start, start + numel * aoti_torch_dtype_element_size(meta.dtype));
    };
    const auto [start, end] = range(output);
    if (start == end) return;
    for (size_t i = 0; i < count; ++i) {
        if (!tensors[i] || i == output) continue;
        const auto [begin, stop] = range(i);
        check(begin == stop || end <= begin || stop <= start, "output tensors must not overlap other arguments");
    }
}

inline auto nd_tensor(const TensorMeta& meta, aclDataType dtype, int64_t span = 0)
{
    auto* desc = aclCreateTensor(meta.sizes, meta.rank, dtype, meta.strides, 0, ACL_FORMAT_ND,
                                 span ? &span : meta.sizes, span ? 1 : meta.rank, meta.data);
    check(desc, "aclCreateTensor failed");
    return std::unique_ptr<aclTensor, decltype(&aclDestroyTensor)>(desc, aclDestroyTensor);
}

inline auto nd_tensor(AtenTensorHandle tensor, aclDataType dtype)
{
    if (tensor) return nd_tensor(TensorMeta(tensor), dtype);
    return std::unique_ptr<aclTensor, decltype(&aclDestroyTensor)>(nullptr, aclDestroyTensor);
}

template <class Held>
struct QueuedLaunch {
    Launch launch;
    void* stream;
    void* workspace;
    uint64_t bytes;
    aclOpExecutor* executor;
    Held descriptors;

    static int run(void* ptr)
    {
        auto& job = *static_cast<QueuedLaunch*>(ptr);
        return job.launch(job.workspace, job.bytes, job.executor, job.stream);
    }

    static void destroy(void* ptr)
    {
        delete static_cast<QueuedLaunch*>(ptr);
    }
};

// As in FLA, the task owns the ACL descriptors through submission. The
// stream-ordered allocator releases workspace on the producer thread.
template <class Held>
void enqueue(const FiStableBridge& bridge, const char* name, void* stream, Launch launch, uint64_t bytes,
             aclOpExecutor* executor, Held&& held)
{
    check(executor, "ACLNN returned a null executor");
    Temporary workspace(bridge, bytes);
    using Job = QueuedLaunch<Held>;
    auto* job = new Job{launch, stream, workspace.data, bytes, executor, std::move(held)};
    if (const char* error = bridge.enqueue(name, job, Job::run, Job::destroy)) throw std::runtime_error(error);
}
}  // namespace fi_stable
