// Metadata-only specialization of an already verified, single-package call.
// This optional CPython extension shares the generated typed query and
// queue-ordered Stable ABI launcher. No ATen C++ type crosses the Torch Stable ABI boundary.
#pragma once
#include <torch_npu/csrc/core/npu/NPUCachingAllocator.h>
#include <ATen/Functions.h>
#include <chrono>
#include <pybind11/stl.h>
#include <torch_npu/csrc/core/npu/NPUGraphsUtils.h>
#include <torch_npu/csrc/core/npu/NPUGuard.h>
#include "../stable/bridge.h"
#include <model_validators.inc>

namespace fi_model {
namespace py = pybind11;
constexpr auto capsule = "flashinfer.model_plan";
inline thread_local uint64_t hits = 0;
inline thread_local bool profiling = false;
inline thread_local uint64_t times[6]{};

struct Timer {
    using Clock = std::chrono::steady_clock;
    Clock::time_point last;
    bool enabled = profiling;
    Timer()
    {
        if (enabled) last = Clock::now();
    }
    void mark(int i)
    {
        if (!enabled) return;
        auto now = Clock::now();
        times[i] += std::chrono::duration_cast<std::chrono::nanoseconds>(now - last).count();
        last = now;
    }
};

struct Layout {
    at::ScalarType type;
    std::vector<int64_t> sizes, strides, physical;
    int format;
    bool normalize_nd = false;
    uint64_t bytes = 0, page = 0, pitch = 0;
    explicit Layout(const at::Tensor& t)
        : type(t.scalar_type()),
          sizes(t.sizes().vec()),
          strides(t.strides().vec()),
          format(at_npu::native::get_npu_format(t))
    {
        // A strided page may span more than numel() elements. Compute its
        // full extent once. The storage offset and backing size remain live.
        if (format == ACL_FORMAT_FRACTAL_NZ) physical = at_npu::native::get_npu_storage_sizes(t);
        if (!t.numel()) return;
        bytes = t.element_size();
        for (const auto i : c10::irange(t.dim())) {
            TORCH_CHECK(t.stride(i) >= 0 && t.size(i) > 0, "Invalid model view");
            const uint64_t n = t.size(i) - 1;
            const uint64_t stride = t.stride(i);
            TORCH_CHECK(!n || stride <= (UINT64_MAX - bytes) / n / t.element_size(), "Invalid model span");
            bytes += n * stride * t.element_size();
        }
    }
    bool matches(const at::Tensor& t, int device) const
    {
        if (type != t.scalar_type() || t.device().index() != device || t.layout() != at::kStrided ||
            !t.sizes().equals(sizes) || !t.strides().equals(strides) || t.storage_offset() < 0)
            return false;
        const auto current = at_npu::native::get_npu_format(t);
        if (format != current && !(normalize_nd && current == ACL_FORMAT_NCHW && t.is_contiguous())) return false;
        if (!physical.empty() && physical != at_npu::native::get_npu_storage_sizes(t)) return false;
        const auto capacity = t.storage().nbytes();
        return bytes <= capacity && static_cast<uint64_t>(t.storage_offset()) <= (capacity - bytes) / t.element_size();
    }
};

enum Transform { Identity, SqueezeFirst, ToFloat, Contiguous, UniformOffsets, FlatSpan, ConcatLast };
struct Validator {
    ValidatorFn check;
    std::vector<int64_t> slots;
};

struct Plan {
    const FiStableBridge* bridge;
    FiModelSubmit submit;
    int64_t token;
    int device;
    std::vector<Layout> inputs, outputs;
    std::vector<int64_t> kinds, writes, aligned, nd_aliases, output_map;
    std::vector<Validator> validators;
    // (source input, transform, extra parameter). Omitted optional operands
    // have no entry here. Their empty slot remains in the verified ABI list.
    std::vector<std::array<int64_t, 3>> input_map;

    explicit Plan(const FiStableBridge* api, FiModelSubmit launch, const py::dict& spec)
        : bridge(api), submit(launch), token(spec["token"].cast<int64_t>()), device(spec["device"].cast<int>())
    {
        const auto samples = spec["inputs"].cast<py::tuple>();
        for (auto obj : samples) {
            TORCH_CHECK(THPVariable_CheckExact(obj.ptr()), "Expected a plain tensor");
            inputs.emplace_back(THPVariable_Unpack(obj.ptr()));
        }
        for (auto obj : spec["outputs"].cast<py::tuple>()) {
            TORCH_CHECK(THPVariable_CheckExact(obj.ptr()), "Expected a plain tensor");
            outputs.emplace_back(THPVariable_Unpack(obj.ptr()));
        }
        kinds = spec["kinds"].cast<std::vector<int64_t>>();
        writes = spec["writes"].cast<std::vector<int64_t>>();
        nd_aliases = spec["nd_aliases"].cast<std::vector<int64_t>>();
        aligned = spec["aligned"].cast<std::vector<int64_t>>();
        input_map = spec["input_map"].cast<decltype(input_map)>();
        output_map = spec["output_map"].cast<std::vector<int64_t>>();
        // 0 = omitted, 1 = normal, 2 = a non-contiguous cache whose
        // backing span is described as one dimension by the package.
        TORCH_CHECK(std::count_if(kinds.begin(), kinds.end(), [](int64_t k) { return k != 0; }) ==
                        int64_t(input_map.size() + output_map.size()),
                    "Invalid model arity");
        TORCH_CHECK(!inputs.empty() && (!outputs.empty() || !writes.empty()), "Invalid model plan");
        for (const auto& indices : {writes, aligned, nd_aliases})
            for (auto i : indices) TORCH_CHECK(i >= 0 && size_t(i) < inputs.size(), "Invalid input index");
        // Resolve the operator's predicates once. Only function pointers and slot indices survive admission.
        using Request = std::pair<std::string, std::vector<int64_t>>;
        for (auto& [key, slots] : spec["validators"].cast<std::vector<Request>>()) {
            const auto check = find_validator(key, slots.size());
            TORCH_CHECK(check, "Unknown or incompatible model validator: ", key);
            for (auto i : slots) TORCH_CHECK(i >= 0 && size_t(i) < inputs.size(), "Invalid validator input: ", key);
            validators.push_back({check, std::move(slots)});
        }
        size_t input = 0;
        for (auto kind : kinds) {
            if (!kind) continue;
            if (input == input_map.size()) break;
            const auto& map = input_map[input++];
            TORCH_CHECK(map[0] >= 0 && size_t(map[0]) < inputs.size(), "Invalid native source");
            if (kind != 2) continue;
            auto& layout = inputs[map[0]];
            TORCH_CHECK(map[1] == Identity && !layout.sizes.empty(), "Invalid page mapping");
            const auto& t = THPVariable_Unpack(samples[map[0]].ptr());
            if (t.is_contiguous()) continue;
            TORCH_CHECK(t.size(0) > 1 && t.stride(0) > 0, "Invalid page layout");
            layout.page = t.nbytes() / t.size(0);
            layout.pitch = t.stride(0) * t.element_size();
        }
        for (auto i : nd_aliases) {
            TORCH_CHECK(inputs[i].format == ACL_FORMAT_ND, "Expected a normalized cache");
            inputs[i].normalize_nd = true;
        }
        for (const auto& a : input_map)
            TORCH_CHECK(a[0] >= 0 && size_t(a[0]) < inputs.size() && a[1] >= Identity && a[1] <= ConcatLast &&
                            (a[1] == ConcatLast ? a[2] >= 0 && size_t(a[2]) < inputs.size()
                                                : a[1] < UniformOffsets || a[2] > 0),
                        "Invalid native input mapping");
        for (auto i : output_map)
            TORCH_CHECK(i >= -int64_t(inputs.size()) && i < int64_t(outputs.size() * 2), "Invalid output index");
    }

    at::Tensor allocate(const at::Tensor& ref, const Layout& layout, bool placeholder = false) const
    {
        using namespace torch::aot_inductor;
        const int64_t one = 1;
        AtenTensorHandle result = nullptr;
        const char* err = bridge->empty_nd(tensor_pointer_to_tensor_handle(const_cast<at::Tensor*>(&ref)),
                                           static_cast<int32_t>(layout.type), placeholder ? &one : layout.sizes.data(),
                                           placeholder ? 1 : layout.sizes.size(), &result);
        TORCH_CHECK(!err, err ? err : "");
        std::unique_ptr<at::Tensor> owner(tensor_handle_to_tensor_pointer(result));
        return std::move(*owner);
    }

    bool run(const AtenTensorHandle* handles, int64_t n, at::Tensor* results, int64_t m, Timer& timer) const
    {
        if (size_t(n) != inputs.size() || size_t(m) != outputs.size() || c10_npu::current_device() != device ||
            c10_npu::currentStreamCaptureStatusMayInitCtx() != c10_npu::CaptureStatus::None)
            return false;
        c10::SmallVector<at::Tensor, 24> tensors;
        for (int64_t i = 0; i < n; ++i) {
            if (!handles[i]) return false;
            const auto& t = *torch::aot_inductor::tensor_handle_to_tensor_pointer(handles[i]);
            if (!inputs[i].matches(t, device)) return false;
            tensors.push_back(t);
        }
        for (auto i : aligned)
            if (reinterpret_cast<uintptr_t>(tensors[i].data_ptr()) % 32 ||
                (tensors[i].storage_offset() * tensors[i].element_size()) % 32)
                return false;
        for (auto i : writes) {
            const auto& left = inputs[i];
            const auto a = reinterpret_cast<uintptr_t>(tensors[i].data_ptr());
            for (int64_t j = 0; j < n; ++j) {
                const auto& right = inputs[j];
                if (i == j || !left.bytes || !right.bytes) continue;
                // A packed NZ operand owns the full physical allocation.
                const auto& t = tensors[j];
                const bool packed = !right.physical.empty();
                const auto b = reinterpret_cast<uintptr_t>(packed ? t.storage().data() : t.data_ptr());
                const auto extent = packed ? t.storage().nbytes() : right.bytes;
                if (a >= b + extent || b >= a + left.bytes) continue;
                // Two caches can be interleaved in a single backing allocation.
                // Only skip the overlap rejection for proven disjoint pages.
                if (left.pitch && left.pitch == right.pitch) {
                    const auto pitch = left.pitch;
                    const auto delta = b >= a ? (b - a) % pitch : (pitch - (a - b) % pitch) % pitch;
                    if (delta >= left.page && pitch - delta >= right.page) continue;
                }
                return false;
            }
        }
        timer.mark(1);
        // A rejected value goes through the public diagnostic before any aliases, allocations or writes.
        for (const auto& validator : validators)
            if (!validator.check(tensors.data(), validator.slots.data())) return false;
        // A freshly allocated base-format cache can require the same ND
        // relabel as cold admission. Never substitute a copy for a live alias.
        for (auto i : nd_aliases) {
            auto& t = tensors[i];
            if (at_npu::native::get_npu_format(t) == ACL_FORMAT_ND) continue;
            auto* data = t.data_ptr();
            auto* base = t.storage().data();
            const auto offset = t.storage_offset();
            auto nd = at_npu::native::npu_format_cast(t, ACL_FORMAT_ND);
            if (nd.data_ptr() != data || nd.storage().data() != base || nd.storage_offset() != offset ||
                at_npu::native::get_npu_format(nd) != ACL_FORMAT_ND || !inputs[i].matches(nd, device))
                return false;
            t = std::move(nd);
        }
        c10::SmallVector<at::Tensor, 24> in;
        for (const auto& a : input_map) {
            const auto& t = tensors[a[0]];
            switch (a[1]) {
                case SqueezeFirst:
                    in.push_back(t.squeeze(0));
                    break;
                case ToFloat:
                    in.push_back(t.to(at::kFloat));
                    break;
                case Contiguous:
                    in.push_back(t.contiguous());
                    break;
                case ConcatLast:
                    in.push_back(at::cat({t, tensors[a[2]]}, -1));
                    break;
                case FlatSpan:
                    in.push_back(t.as_strided({a[2]}, {1}));
                    break;
                case UniformOffsets:
                    in.push_back(
                        at::arange(0, (a[2] + 1) * (t.size(0) / a[2]), t.size(0) / a[2], t.options().dtype(at::kInt)));
                    break;
                default:
                    in.push_back(t);
            }
        }
        timer.mark(2);
        for (int64_t i = 0; i < m; ++i) results[i] = allocate(tensors.front(), outputs[i]);
        c10::SmallVector<at::Tensor, 8> out;
        for (auto idx : output_map) {
            // Negative slots alias current inputs. A disabled optional result
            // has a public empty tensor and a separate native placeholder.
            if (idx < 0)
                out.push_back(tensors[-idx - 1]);
            else if (idx < m)
                out.push_back(results[idx]);
            else
                out.push_back(allocate(tensors.front(), outputs[idx - m], true));
        }
        timer.mark(3);
        const auto stream = c10_npu::getCurrentNPUStream();
        auto* allocator = c10_npu::NPUCachingAllocator::get();
        // Size the array before taking pointers into its fields.
        c10::SmallVector<FiModelView, 32> views(kinds.size(), FiModelView{});
        size_t j = 0;
        c10::SmallVector<std::vector<int64_t>, 4> physical;
        for (size_t i = 0; i < kinds.size(); ++i) {
            if (!kinds[i]) continue;
            const auto& t = j < in.size() ? in[j] : out[j - in.size()];
            ++j;
            if (t.numel()) allocator->recordStream(t.storage().data_ptr(), stream);
            auto& v = views[i];
            if (kinds[i] == 2 && !t.is_contiguous()) {
                v.elements = (t.size(0) - 1) * t.stride(0) + t.numel() / t.size(0);
                v.unit = 1;
                v.sizes = v.storage_sizes = &v.elements;
                v.strides = &v.unit;
                v.rank = v.storage_rank = 1;
                v.format = ACL_FORMAT_ND;
                v.storage = t.data_ptr();
                continue;
            }
            v.sizes = t.sizes().data();
            v.strides = t.strides().data();
            v.rank = t.dim();
            v.offset = t.storage_offset();
            v.storage = const_cast<void*>(t.storage().data());
            if (at_npu::native::get_npu_format(t) == ACL_FORMAT_FRACTAL_NZ) {
                const auto& dims = physical.emplace_back(at_npu::native::get_npu_storage_sizes(t));
                v.format = ACL_FORMAT_FRACTAL_NZ;
                v.storage_sizes = dims.data();
                v.storage_rank = dims.size();
            } else {
                // Mirror the ordinary package adapter's base-format conversion.
                v.format = v.rank == 3   ? ACL_FORMAT_NCL
                           : v.rank == 4 ? ACL_FORMAT_NCHW
                           : v.rank == 5 ? ACL_FORMAT_NCDHW
                                         : ACL_FORMAT_ND;
                v.elements = t.storage().nbytes() / t.element_size();
                v.storage_sizes = &v.elements;
                v.storage_rank = 1;
            }
        }
        bool hit = false;
        const auto* error = submit(token, views.data(), views.size(), stream.stream(false), &hit);
        TORCH_CHECK(!error, error ? error : "");
        if (!hit) return false;
        // The warmed entry bypasses the public mutable Torch registration.
        // Preserve its version bump on ordinary tensors passed in inference mode.
        for (auto i : writes) tensors[i].unsafeGetTensorImpl()->bump_version();
        timer.mark(4);
        ++hits;
        return true;
    }
};
}  // namespace fi_model
