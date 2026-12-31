// Torch entry for package-specific, compiled vLLM-Ascend EXEC_NPU_CMD calls.
#include "call.h"
#include "../stable/bridge.h"
#include <torch/csrc/inductor/aoti_torch/utils.h>
#include <torch/library.h>
#include <ATen/EmptyTensor.h>
#include <ATen/record_function.h>
#include "torch_npu/csrc/core/npu/NPUCachingAllocator.h"
#include "torch_npu/csrc/core/npu/NPUGraphsUtils.h"
#include "torch_npu/csrc/core/npu/NPUGuard.h"
#include "torch_npu/csrc/core/npu/NPUFormat.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"
#if __has_include(<torch_npu/csrc/core/NPUStorageImpl.h>)
#include <torch_npu/csrc/core/NPUStorageImpl.h>
#endif
#include "torch_npu/csrc/framework/OpCommand.h"
#include <functional>
#include <memory>
#include <mutex>
#include <unordered_map>

namespace {
using namespace flashinfer_aclnn;
struct Binding {
    Submit submit;
    void* workspace;
    void* launch;
    std::atomic<int64_t> bytes{-1};
    Binding(Submit s, void* w, void* l) : submit(s), workspace(w), launch(l) {}
};
std::mutex mutex;
std::unordered_map<std::string, std::unique_ptr<Binding>> bindings;
thread_local std::string error_message;

Binding& lookup(const std::string& token)
{
    std::lock_guard<std::mutex> lock(mutex);
    auto it = bindings.find(token);
    TORCH_CHECK(it != bindings.end(), "Unknown verified ACLNN binding");
    return *it->second;
}
void execute(const std::string& token, at::TensorList inputs, at::TensorList outputs,
             const c10::List<c10::IValue>& attributes, at::IntArrayRef widths)
{
    auto& binding = lookup(token);
    // Output lists may be empty. A wrapped number or a host operand can precede the NPU input.
    auto device = [](at::TensorList tensors) -> c10::optional<c10::Device> {
        for (const auto& t : tensors)
            if (t.device().is_privateuseone()) return t.device();
        return c10::nullopt;
    };
    auto npu = device(outputs);
    if (!npu) npu = device(inputs);
    TORCH_CHECK(npu, "ACLNN requires an NPU operand");
    c10_npu::NPUGuard guard(*npu);
    binding.submit({inputs, outputs, attributes, widths, binding.workspace, binding.launch, binding.bytes});
}
std::vector<int64_t> storage_formats(at::TensorList tensors)
{
    std::vector<int64_t> formats;
    for (const auto& t : tensors)
        formats.push_back(t.device().is_privateuseone() ? at_npu::native::get_npu_format(t) : -1);
    return formats;
}
}  // namespace

extern "C" __attribute__((visibility("default"))) int fi_bind_package(const char* token,
                                                                      flashinfer_aclnn::Submit submit, void* workspace,
                                                                      void* launch) noexcept
{
    try {
        TORCH_CHECK(token && submit && workspace && launch, "Incomplete verified ACLNN package");
        std::lock_guard<std::mutex> lock(mutex);
        auto& binding = bindings[token];
        if (!binding) binding = std::make_unique<Binding>(submit, workspace, launch);
        TORCH_CHECK(binding->submit == submit && binding->workspace == workspace && binding->launch == launch,
                    "Cannot replace an immutable ACLNN binding");
        return 0;
    } catch (const std::exception& e) {
        error_message = e.what();
        return -1;
    }
}
extern "C" __attribute__((visibility("default"))) const char* fi_aclnn_last_error() noexcept
{
    return error_message.c_str();
}
// Called through ctypes.CDLL so a host task may acquire the GIL while the
// submitting thread waits for pending queue entries. No device synchronization.
extern "C" __attribute__((visibility("default"))) int fi_aclnn_drain_stream(void** stream) noexcept
{
    try {
        TORCH_CHECK(stream, "Missing output for the current NPU stream");
        *stream = c10_npu::getCurrentNPUStream().stream(true);
        return 0;
    } catch (const std::exception& e) {
        error_message = e.what();
        return -1;
    }
}
extern "C" __attribute__((visibility("default"))) int fi_aclnn_last_workspace_size(const char* token,
                                                                                   uint64_t* size) noexcept
{
    try {
        TORCH_CHECK(token && size, "Invalid ACLNN workspace observation");
        auto bytes = lookup(token).bytes.load();
        TORCH_CHECK(bytes >= 0, "ACLNN binding has no observed workspace query");
        *size = static_cast<uint64_t>(bytes);
        return 0;
    } catch (const std::exception& e) {
        error_message = e.what();
        return -1;
    }
}

TORCH_LIBRARY(flashinfer_aclnn, m)
{
    m.def("_execute(str token, Tensor[] inputs, Tensor(a!)[] outputs, Any[] attributes, int[] widths) -> ()");
    m.def("_storage_formats(Tensor[] tensors) -> int[]");
}
TORCH_LIBRARY_IMPL(flashinfer_aclnn, PrivateUse1, m)
{
    m.impl("_execute", TORCH_FN(execute));
    m.impl("_storage_formats", TORCH_FN(storage_formats));
}

// These TorchNPU operations have no equivalent in the Torch Stable ABI.
// Resolve them once alongside the verified package, outside the dispatcher.
namespace {
template <bool Catlass = false>
const char* prepare_stable(const AtenTensorHandle* handles, size_t count, const int64_t* spans, void** raw_stream,
                           void** guard_out, bool* supported) noexcept
{
    try {
        size_t first = 0;
        while (first < count && !handles[first]) ++first;
        TORCH_CHECK(first < count, "Stable ACLNN requires an NPU tensor");
        const auto device = torch::aot_inductor::tensor_handle_to_tensor_pointer(handles[first])->device();
        TORCH_CHECK(device.is_privateuseone(), "Stable ACLNN requires NPU inputs");
        std::unique_ptr<c10_npu::NPUGuard> guard;
        if (device.index() != c10_npu::current_device()) guard = std::make_unique<c10_npu::NPUGuard>(device);
        const auto stream = c10_npu::getCurrentNPUStream();
        if (c10_npu::currentStreamCaptureStatusMayInitCtx() != c10_npu::CaptureStatus::None) {
            // Generated eager bindings defer to the original operator's graph
            // contract. A dedicated non-capturable launcher must reject it.
            TORCH_CHECK(supported, "Stable ACLNN graph_capability=NOT_CAPTURABLE");
            *supported = false;
            return nullptr;
        }
        auto* allocator = c10_npu::NPUCachingAllocator::get();
        for (size_t i = 0; i < count; ++i) {
            if (!handles[i]) continue;
            const auto& t = *torch::aot_inductor::tensor_handle_to_tensor_pointer(handles[i]);
            const bool valid = t.device() == device && t.layout() == at::kStrided &&
                               (Catlass || t.is_contiguous() || (spans && spans[i] > 0));
            if (supported && !valid) {
                *supported = false;
                return nullptr;
            }
            TORCH_CHECK(valid, "Stable ACLNN requires supported tensors on the current NPU");
            if constexpr (!Catlass) {
                const auto format = at_npu::native::get_npu_format(t);
                const bool dense = format == 0 || format == 1 || format == 2 || format == 30;
                if (supported && !dense) {
                    *supported = false;
                    return nullptr;
                }
                TORCH_CHECK(dense, "Stable ACLNN requires dense ND storage");
            }
            if (t.numel()) allocator->recordStream(t.storage().data_ptr(), stream);
        }
        // Non-flushing stream reads must be paired with queue-ordered submission.
        *raw_stream = stream.stream(false);
        *guard_out = guard.release();
        return nullptr;
    } catch (const std::exception& error) {
        error_message = error.what();
        return error_message.c_str();
    }
}

void release_guard(void* guard) noexcept
{
    delete static_cast<c10_npu::NPUGuard*>(guard);
}

// Use the registered TorchNPU factory only for fresh dense inference outputs.
// Never retain an output TensorImpl or its device storage across calls.
at::Tensor empty_like_nd(const at::Tensor& ref, int32_t dtype, at::IntArrayRef shape)
{
    const auto type = dtype < 0 ? ref.dtype() : c10::scalarTypeToTypeMeta(static_cast<at::ScalarType>(dtype));
    at::detail::check_size_nonnegative(shape);
    const auto bytes = at::detail::computeStorageNbytesContiguous(shape, type.itemsize());
    const int64_t n = static_cast<int64_t>(bytes / type.itemsize());
#if __has_include(<torch_npu/csrc/core/NPUStorageImpl.h>)
    if (c10::InferenceMode::is_enabled() && !at::hasCallbacks()) {
        if (auto factory = c10::GetStorageImplCreate(c10::DeviceType::PrivateUse1)) {
            auto* allocator = c10_npu::NPUCachingAllocator::get();
            auto storage = factory(c10::StorageImpl::use_byte_size_t(), bytes, allocator->allocate(bytes), allocator,
                                   /*resizable=*/true);
            // Match the flat ND allocation below. The device storage and
            // storage descriptor both come from this build of torch_npu.
            auto& desc = static_cast<torch_npu::NPUStorageImpl*>(storage.get())->npu_desc_;
            desc.base_sizes_ = {n};
            desc.base_strides_ = {1};
            desc.storage_sizes_ = {n};
            desc.origin_format_ = desc.npu_format_ = ACL_FORMAT_ND;
            desc.data_type_ = type;
            return at::detail::make_tensor<at::TensorImpl>(c10::Storage(std::move(storage)),
                                                           c10::DispatchKeySet(c10::DispatchKey::PrivateUse1), type);
        }
    }
#endif
    auto options = ref.options();
    if (dtype >= 0) options = options.dtype(static_cast<at::ScalarType>(dtype));
    return at_npu::native::empty_with_format({n}, options, ACL_FORMAT_ND, /*keep_format=*/true);
}

const char* empty_nd(AtenTensorHandle like, int32_t dtype, const int64_t* sizes, size_t rank,
                     AtenTensorHandle* out) noexcept
{
    try {
        const auto& ref = *torch::aot_inductor::tensor_handle_to_tensor_pointer(like);
        // TorchNPU can label even a keep_format=true 4-D allocation NCHW.
        // Set the logical contiguous shape on the fresh, unaliased tensor
        // before publishing it. Its flat ND storage and numel do not change.
        const at::IntArrayRef shape(sizes, rank);
        auto t = empty_like_nd(ref, dtype, shape);
        t.unsafeGetTensorImpl()->set_sizes_contiguous(shape);
        *out = torch::aot_inductor::new_tensor_handle(std::move(t));
        return nullptr;
    } catch (const std::exception& error) {
        error_message = error.what();
        return error_message.c_str();
    }
}

const char* allocate_temp(uint64_t bytes, void** data, void** owner) noexcept
{
    try {
        auto allocation = c10_npu::NPUCachingAllocator::get()->allocate(bytes);
        *data = allocation.get();
        *owner = new c10::DataPtr(std::move(allocation));
        return nullptr;
    } catch (const std::exception& error) {
        error_message = error.what();
        return error_message.c_str();
    }
}

void release_temp(void* owner) noexcept
{
    delete static_cast<c10::DataPtr*>(owner);
}

// Use the current stream and TorchNPU's normal queue, error and profiler
// handling. V3 skips V2's extra enqueue timing. Older headers only expose V2.
template <class Command>
auto enqueue_api(const std::string& name, const std::function<int()>& run,
                 int) -> decltype(Command::RunOpApiV3(name, run))
{
    Command::RunOpApiV3(name, run);
}

template <class Command>
void enqueue_api(const std::string& name, const std::function<int()>& run, long)
{
    Command::RunOpApiV2(name, run);
}

const char* enqueue_stable(const char* name, void* context, int (*run)(void*), void (*destroy)(void*)) noexcept
{
    try {
        std::shared_ptr<void> owner(context, destroy);
        auto callback = [owner = std::move(owner), run]() {
            const int status = run(owner.get());
            if (status != 0) {
                const auto* detail = aclGetRecentErrMsg();
                TORCH_CHECK(false, "Stable kernel launch failed: ", status, " ", detail ? detail : "");
            }
            return status;
        };
        using Command = at_npu::native::OpCommand;
        enqueue_api<Command>(name, std::move(callback), 0);
        return nullptr;
    } catch (const std::exception& error) {
        error_message = error.what();
        return error_message.c_str();
    }
}
}  // namespace

extern "C" __attribute__((visibility("default"))) const FiStableBridge* fi_stable_bridge_v4()
{
    static const FiStableBridge bridge{static_cast<int32_t>(at::ScalarType::Float4_e2m1fn_x2),
                                       static_cast<int32_t>(at::ScalarType::Float8_e8m0fnu),
                                       prepare_stable<>,
                                       release_guard,
                                       empty_nd,
                                       allocate_temp,
                                       release_temp,
                                       enqueue_stable};
    return &bridge;
}

// DSL runners validate their own physical layouts, including NZ and paged
// views. The ACLNN dense-layout contract stays unchanged for every other op.
extern "C" __attribute__((visibility("default"))) const FiStableBridge* fi_catlass_bridge_v1()
{
    static const auto bridge = [] {
        auto dsl = *fi_stable_bridge_v4();
        dsl.prepare = prepare_stable<true>;
        return dsl;
    }();
    return &bridge;
}
