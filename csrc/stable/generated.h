// Common implementation for declaration-generated Stable ABI operators.
#pragma once
#include "executor_reuse.h"
#include "segments.h"
#include <cstring>
#include <limits>
#include <string>
#include <type_traits>

namespace fi_stable {
inline thread_local uint64_t direct_calls = 0, executor_hits = 0;

extern "C" __attribute__((visibility("default"))) void fi_generated_stats(uint64_t* direct, uint64_t* reused)
{
    *direct = direct_calls;
    *reused = executor_hits;
}

// Cold-path C ABI. All sizes, attributes and strings are copied before
// returning to Python. Neither the cache nor a queued task borrows Python data.
struct SpecArg {
    const char* dtype;
    const int64_t* sizes;
    size_t rank;
    bool clear, placeholder;
    const int64_t* strides;
};

struct AttrArg {
    int64_t integer;
    double real;
    const char* text;
};

struct Attribute {
    int64_t integer;
    double real;
    std::string text;

    template <class T>
    T as() const
    {
        if constexpr (std::is_same_v<T, const char*>)
            return text.c_str();
        else if constexpr (std::is_floating_point_v<T>)
            return static_cast<T>(real);
        else
            return static_cast<T>(integer);
    }
};

struct TensorSpec {
    std::vector<int64_t> shape, expected_strides;
    int32_t dtype = -1;
    aclDataType acl = ACL_DT_UNDEFINED;
    bool clear, placeholder;

    TensorSpec(const SpecArg& arg, const FiStableBridge& bridge) : clear(arg.clear), placeholder(arg.placeholder)
    {
        if (!arg.dtype) return;
        shape.assign(arg.sizes, arg.sizes + arg.rank);
        if (placeholder) {
            check(!clear && shape.size() == 1 && shape[0] == 1, "Invalid native placeholder");
            shape[0] = 0;  // Public result. The ACL descriptor gets a separate one-element buffer.
        }
        // Match the Stable ABI's runtime dtype codes, never ATen enum literals.
#define FI_DTYPE(name, kind)                  \
    if (std::strcmp(arg.dtype, #name) == 0) { \
        dtype = aoti_torch_dtype_##name();    \
        acl = kind;                           \
        return;                               \
    }
        FI_DTYPE(float16, ACL_FLOAT16)
        FI_DTYPE(bfloat16, ACL_BF16)
        FI_DTYPE(float32, ACL_FLOAT)
        FI_DTYPE(float8_e4m3fn, ACL_FLOAT8_E4M3FN)
        FI_DTYPE(int16, ACL_INT16)
        FI_DTYPE(uint16, ACL_UINT16)
        FI_DTYPE(uint32, ACL_UINT32)
        FI_DTYPE(int32, ACL_INT32)
        FI_DTYPE(int64, ACL_INT64)
        FI_DTYPE(int8, ACL_INT8)
        FI_DTYPE(uint8, ACL_UINT8)
        FI_DTYPE(bool, ACL_BOOL)
#undef FI_DTYPE
        if (std::strcmp(arg.dtype, "float4_e2m1fn_x2:float4_e2m1") == 0) {
            dtype = bridge.fp4_dtype;
            acl = ACL_FLOAT4_E2M1;
            return;
        }
        if (std::strcmp(arg.dtype, "float8_e8m0fnu:float8_e8m0") == 0) {
            dtype = bridge.e8m0_dtype;
            acl = ACL_FLOAT8_E8M0;
            return;
        }
        if (std::strcmp(arg.dtype, "int64:uint64") == 0) {
            dtype = aoti_torch_dtype_int64();
            acl = ACL_UINT64;
            return;
        }
        if (std::strcmp(arg.dtype, "int32:int4") == 0) {
            dtype = aoti_torch_dtype_int32();
            acl = ACL_INT4;
            return;
        }
        throw std::invalid_argument("Unsupported Stable ABI dtype");
    }

    int64_t admit_strides(const int64_t* strides)
    {
        expected_strides.assign(strides, strides + shape.size());
        int64_t span = 1;
        for (size_t i = 0; i < shape.size(); ++i) {
            check(shape[i] > 0 && strides[i] >= 0, "Invalid pitched KV input");
            if (shape[i] == 1) continue;
            check(strides[i] > 0 && strides[i] <= (std::numeric_limits<int64_t>::max() - span) / (shape[i] - 1),
                  "Invalid pitched KV storage span");
            span += (shape[i] - 1) * strides[i];
        }
        return span;
    }

    auto descriptor(AtenTensorHandle tensor, void* scratch, int64_t span) const
    {
        if (placeholder) {
            static constexpr int64_t one = 1;
            auto* desc = aclCreateTensor(&one, 1, acl, &one, 0, ACL_FORMAT_ND, &one, 1, scratch);
            check(desc, "aclCreateTensor failed for a private output");
            return std::unique_ptr<aclTensor, decltype(&aclDestroyTensor)>(desc, aclDestroyTensor);
        }
        if (!tensor) return nd_tensor(tensor, acl);
        if (span) {
            int64_t storage, offset;
            TORCH_ERROR_CODE_CHECK(aoti_torch_get_storage_numel(tensor, &storage));
            TORCH_ERROR_CODE_CHECK(aoti_torch_get_storage_offset(tensor, &offset));
            check(offset >= 0 && span <= storage - offset, "KV input exceeds storage");
        }
        TensorMeta meta(tensor);
        if (acl != ACL_INT4 && acl != ACL_FLOAT4_E2M1) return nd_tensor(meta, acl, span);
        // Packed ND storage holds eight INT4 per int32 or two FP4 per byte.
        const int64_t multiplier = acl == ACL_INT4 ? 8 : 2;
        // data_ptr already includes the storage offset, as for other ND views.
        check(meta.rank > 0 && meta.strides[meta.rank - 1] == 1, "Invalid packed 4-bit view");
        auto sizes = shape;
        std::vector<int64_t> strides(meta.strides, meta.strides + meta.rank);
        auto expand = [multiplier](int64_t& n) {
            check(n >= 0 && n <= std::numeric_limits<int64_t>::max() / multiplier, "Invalid packed dimension");
            n *= multiplier;
        };
        expand(sizes.back());
        expand(span);
        for (size_t i = 0; i + 1 < strides.size(); ++i) expand(strides[i]);
        meta.sizes = sizes.data();
        meta.strides = strides.data();
        return nd_tensor(meta, acl, span);
    }

    bool matches(AtenTensorHandle tensor, bool& reusable, void*& address) const
    {
        if (!tensor) return dtype == -1;
        const TensorMeta meta(tensor);
        if (reusable && !placeholder) {
            reusable = executor_reuse::canonical(meta);
            address = meta.data;
        }
        return dtype == meta.dtype && meta.rank == static_cast<int64_t>(shape.size()) &&
               std::equal(shape.begin(), shape.end(), meta.sizes) &&
               std::equal(expected_strides.begin(), expected_strides.end(), meta.strides);
    }
};

struct Plan {
    int64_t id;
    int32_t device;
    uint64_t workspace_limit;
    std::vector<TensorSpec> tensors;
    std::vector<Attribute> attrs;
    std::vector<size_t> private_slots;
    std::unique_ptr<int64_t[]> spans;  // Positive only for admitted pitched input views.
};

// Parameters are in CANN's exact input, attribute, output order. The generated
// specialization and runtime recipe also agree on the names and optionality.
template <size_t>
using TensorArg = const aclTensor*;
template <size_t... I, size_t... O, class... A>
auto query_type(std::index_sequence<I...>, std::index_sequence<O...>,
                std::tuple<A...>*) -> aclnnStatus (*)(TensorArg<I>..., A..., TensorArg<O>..., uint64_t*,
                                                      aclOpExecutor**);

template <class Tag, size_t Inputs, size_t Outputs, class... Attrs>
struct Generated
    : Kernel<Tag, decltype(query_type(std::make_index_sequence<Inputs>{}, std::make_index_sequence<Outputs>{},
                                      static_cast<std::tuple<Attrs...>*>(nullptr)))> {
    static constexpr size_t Count = Inputs + Outputs;
    static constexpr size_t Capacity = 64;
    static constexpr size_t writable = 0;
    static constexpr SegmentLayout segments{};
    inline static std::shared_ptr<const Plan> plans[Capacity];
    inline static std::atomic<int64_t> next_id{1};

    static int64_t admit(const char* wire, const SpecArg* specs, size_t n, const AttrArg* attrs, size_t m,
                         int32_t device, uint64_t limit) noexcept
    {
        if (!wire || !specs || n != Count || m != sizeof...(Attrs) || (m && !attrs)) return -1;
        if (std::none_of(std::begin(Tag::wires), std::end(Tag::wires),
                         [wire](const char* allowed) { return std::strcmp(wire, allowed) == 0; }))
            return -1;
        try {
            const auto* binding = Tag::get();
            if (!binding) return -1;
            auto plan = std::make_shared<Plan>();
            plan->device = device;
            plan->workspace_limit = limit;
            for (size_t i = 0; i < n; ++i) {
                if ((specs[i].clear || specs[i].placeholder) && (i < Inputs || !specs[i].dtype)) return -1;
                if (specs[i].placeholder) plan->private_slots.push_back(i);
                plan->tensors.emplace_back(specs[i], *binding->bridge);
                if (specs[i].strides) {
                    if (i >= Inputs || !specs[i].dtype || !specs[i].rank) return -1;
                    if (!plan->spans) plan->spans = std::make_unique<int64_t[]>(Count);
                    plan->spans[i] = plan->tensors.back().admit_strides(specs[i].strides);
                }
            }
            if constexpr (Tag::segments.boundaries >= 0) {
                const auto& layout = Tag::segments;
                if (plan->tensors[layout.source].shape.size() <= static_cast<size_t>(layout.axis)) return -1;
            }
            for (size_t i = 0; i < m; ++i)
                plan->attrs.push_back({attrs[i].integer, attrs[i].real, attrs[i].text ? attrs[i].text : ""});
            const auto id = next_id.fetch_add(1, std::memory_order_relaxed);
            plan->id = id;
            std::atomic_store(&plans[id % Capacity], std::shared_ptr<const Plan>(std::move(plan)));
            return id;
        } catch (...) {
            return -1;
        }
    }

    using Descriptor = decltype(nd_tensor(TensorMeta(std::declval<Tensor&>()), ACL_FLOAT));
    struct Arguments {
        std::shared_ptr<const Plan> plan;
        std::vector<Descriptor> descriptors;
        std::optional<IntArray> host;

        template <class T>
        T attribute(size_t i) const
        {
            if constexpr (std::is_same_v<T, const aclIntArray*>)
                return host->get();
            else
                return plan->attrs[i].template as<T>();
        }

        template <size_t... I, size_t... A, size_t... O>
        aclnnStatus query(uint64_t* bytes, aclOpExecutor** executor, std::index_sequence<I...>,
                          std::index_sequence<A...>, std::index_sequence<O...>) const
        {
            return Tag::get()->get_workspace(descriptors[I].get()..., attribute<Attrs>(A)...,
                                             descriptors[Inputs + O].get()..., bytes, executor);
        }
    };

    static std::pair<uint64_t, aclOpExecutor*> query_workspace(const Arguments& args)
    {
        uint64_t bytes = 0;
        aclOpExecutor* executor = nullptr;
        check_status(args.query(&bytes, &executor, std::make_index_sequence<Inputs>{},
                                std::index_sequence_for<Attrs...>{}, std::make_index_sequence<Outputs>{}),
                     Tag::entry);
        check(bytes <= args.plan->workspace_limit, "ACLNN workspace exceeds declared limit");
        return {bytes, executor};
    }

    // Model plans supply physical storage, including NZ weights, page spans
    // and aliases. Use the very same typed query and stream-ordered launch.
    static const char* model(int64_t id, const FiModelView* views, size_t count, void* stream, bool* hit) noexcept
    {
        try {
            *hit = false;
            check(id > 0 && count == Count, "Invalid model submission");
            auto plan = std::atomic_load(&plans[id % Capacity]);
            if (!plan || plan->id != id) return nullptr;
            const auto* binding = Tag::get();
            check(binding, "Unbound model operator");
            Arguments args{plan, {}, {}};
            args.descriptors.reserve(Count);
            for (size_t i = 0; i < Count; ++i) {
                const auto& spec = plan->tensors[i];
                const auto& v = views[i];
                if (spec.dtype < 0) {
                    check(!v.storage, "Expected absent optional tensor");
                    args.descriptors.emplace_back(nullptr, aclDestroyTensor);
                    continue;
                }
                auto* desc =
                    aclCreateTensor(v.sizes, v.rank, spec.acl, v.strides, v.offset, static_cast<aclFormat>(v.format),
                                    v.storage_sizes, v.storage_rank, v.storage);
                check(desc, "aclCreateTensor failed for model view");
                args.descriptors.emplace_back(desc, aclDestroyTensor);
            }
            auto [bytes, executor] = query_workspace(args);
            enqueue(*binding->bridge, Tag::entry, stream, binding->launch, bytes, executor, std::move(args));
            *hit = true;
            return nullptr;
        } catch (const std::exception& e) {
            static thread_local std::string error;
            error = e.what();
            return error.c_str();
        }
    }

    // Public writable arguments precede returned outputs. ACLNN expects them
    // after the regular outputs. Keep native order throughout query and replay.
    static constexpr size_t native_index(size_t public_index)
    {
        if (public_index < Inputs) return public_index;
        if (public_index < Inputs + Tag::writable) return public_index + Outputs - Tag::writable;
        return public_index - Tag::writable;
    }

    // A miss is possible only before submission. A failed query/launch throws
    // and must never cause Python to submit a second time.
    static bool execute(int64_t id, AtenTensorHandle (&handles)[Count], OwnedTensor* allocated)
    {
        constexpr size_t returned = Outputs - Tag::writable;
        if (id <= 0) return false;
        auto plan = std::atomic_load(&plans[id % Capacity]);
        if (!plan || plan->id != id) return false;
        const auto* binding = Tag::get();
        check(binding, "Unbound generated Stable ABI operator");
        executor_reuse::Addresses<Count> addresses{};
        bool reusable = Tag::repeatable && !plan->spans && !Tag::segments.live(handles) && executor_reuse::available();
        AtenTensorHandle first = nullptr;
        bool omitted = false;
        for (size_t i = 0; i < Inputs; ++i) {
            // A trailing optional tail leaves all live input indices intact.
            // Never assume how a vendor numbers a hole before a live input.
            if (!handles[i]) omitted = true;
            if (omitted && handles[i]) reusable = false;
            if (!plan->tensors[i].matches(handles[i], reusable, addresses[i])) return false;
            if (!first) first = handles[i];
        }
        if (!first) return false;
        int32_t device;
        TORCH_ERROR_CODE_CHECK(aoti_torch_get_device_index(first, &device));
        if (device != plan->device) return false;
        bool supported = true;
        const auto* spans = plan->spans.get();
        const Submission submission(*binding->bridge, handles, &supported, spans);
        if (!supported) return false;

        const bool supplied = bool(handles[Inputs]);
        for (size_t i = Inputs; i < Count; ++i) {
            const auto& spec = plan->tensors[i];
            auto& output = handles[i];
            if (i >= Inputs + returned) {
                if (spec.placeholder) {
                    if (output) return false;
                    continue;
                }
                if (!output) return false;
            } else {
                check(bool(output) == supplied, "out must supply every declared output Tensor");
                if (!supplied) {
                    allocated[i - Inputs] =
                        submission.empty_handle(first, spec.dtype, spec.shape.data(), spec.shape.size());
                    output = allocated[i - Inputs].get();
                    // The bridge allocates canonical ND storage.
                    if (reusable && !spec.placeholder) {
                        TORCH_ERROR_CODE_CHECK(aoti_torch_get_data_ptr(output, &addresses[i]));
                        reusable = executor_reuse::aligned(addresses[i]);
                    }
                    continue;
                }
            }
            check(spec.matches(output, reusable, addresses[i]),
                  "out shape/dtype differs from operator output metadata");
            check_disjoint(i, handles, Count, spans);
        }

        executor_reuse::Lease slot;
        if (reusable) slot = executor_reuse::GeneratedPool::acquire(device, submission.stream, plan.get());
        Arguments args{plan, {}, {}};
        if constexpr (Tag::segments.boundaries >= 0) {
            constexpr auto layout = Tag::segments;
            if (!slot || !slot->executor)
                args.host.emplace(layout.read(handles, plan->tensors[layout.source].shape[layout.axis]));
        }
        // Validate all live metadata and overlaps before the first write.
        for (size_t i = Inputs; i < Count; ++i)
            if (plan->tensors[i].clear) TORCH_ERROR_CODE_CHECK(aoti_torch_zero_(handles[i]));
        if (slot && slot->executor) {
            executor_reuse::replay(*binding->bridge, Tag::entry, binding->launch, std::move(slot), addresses,
                                   plan->private_slots);
            ++executor_hits;
            return true;
        }
        Temporary scratch(*binding->bridge, 32 * plan->private_slots.size());
        executor_reuse::bind_private(plan->private_slots, addresses, scratch.data);
        args.descriptors.reserve(Count);
        for (size_t i = 0; i < Count; ++i)
            args.descriptors.push_back(plan->tensors[i].descriptor(handles[i], addresses[i], spans ? spans[i] : 0));
        auto [bytes, executor] = query_workspace(args);
        if (slot)
            executor_reuse::start(*binding->bridge, Tag::entry, binding->launch, std::move(slot), Inputs, bytes,
                                  executor, addresses, std::move(args));
        else
            enqueue(*binding->bridge, Tag::entry, submission.stream, binding->launch, bytes, executor, std::move(args));
        return true;
    }

    static const char* eager(int64_t id, const AtenTensorHandle* inputs, size_t n, AtenTensorHandle* outputs, size_t m,
                             bool* hit) noexcept
    {
        try {
            check(n == Inputs + Tag::writable && m == Outputs - Tag::writable, "Generated eager arity mismatch");
            AtenTensorHandle handles[Count]{};
            for (size_t i = 0; i < n; ++i) handles[native_index(i)] = inputs[i];
            OwnedTensor allocated[Outputs];
            *hit = execute(id, handles, allocated);
            if (*hit) {
                for (size_t i = 0; i < m; ++i)
                    TORCH_ERROR_CODE_CHECK(aoti_torch_assign_tensors(allocated[i].get(), outputs[i]));
                ++direct_calls;
            }
            return nullptr;
        } catch (const std::exception& e) {
            static thread_local std::string error;
            error = e.what();
            return error.c_str();
        }
    }

    static void run(StableIValue* stack, uint64_t inputs, uint64_t outputs)
    {
        check(inputs == Count + 1 && outputs == Outputs - Tag::writable, "Generated Stable ABI arity mismatch");
        const int64_t id = to<int64_t>(stack[0]);
        OptionalTensor tensors[Count];
        for (size_t i = 0; i < Count; ++i) tensors[native_index(i)] = to<OptionalTensor>(stack[1 + i]);
        AtenTensorHandle handles[Count];
        for (size_t i = 0; i < Count; ++i) handles[i] = handle(tensors[i]);
        OwnedTensor allocated[Outputs];
        const bool hit = execute(id, handles, allocated);
        for (size_t i = 0; i < outputs; ++i) {
            if (allocated[i]) tensors[Inputs + i].emplace(allocated[i].release());
            stack[i] = hit ? from(tensors[Inputs + i]) : from(std::nullopt);
        }
    }
};

#define FI_STABLE_PLAN(name)                                                                              \
    FI_STABLE_BIND(name, Op_##name)                                                                       \
    extern "C" __attribute__((visibility("default"))) int64_t fi_plan_v4_##name(                          \
        const char* wire, const SpecArg* specs, size_t n, const AttrArg* attrs, size_t m, int32_t device, \
        uint64_t limit)                                                                                   \
    {                                                                                                     \
        return Op_##name::admit(wire, specs, n, attrs, m, device, limit);                                 \
    }

#define FI_STABLE_GENERATED(name)                                                                                      \
    FI_STABLE_PLAN(name)                                                                                               \
    extern "C" __attribute__((visibility("default"))) const char* fi_eager_##name(                                     \
        int64_t id, const AtenTensorHandle* inputs, size_t n, AtenTensorHandle* outputs, size_t m, bool* hit) noexcept \
    {                                                                                                                  \
        return Op_##name::eager(id, inputs, n, outputs, m, hit);                                                       \
    }                                                                                                                  \
    static_assert(std::is_same_v<FiEagerGenerated, decltype(&fi_eager_##name)>);

#define FI_STABLE_MODEL(name)                                                                                     \
    FI_STABLE_PLAN(name)                                                                                          \
    extern "C" __attribute__((visibility("default")))                                                             \
    const char* fi_model_##name(int64_t id, const FiModelView* views, size_t n, void* stream, bool* hit) noexcept \
    {                                                                                                             \
        return Op_##name::model(id, views, n, stream, hit);                                                       \
    }                                                                                                             \
    static_assert(std::is_same_v<FiModelSubmit, decltype(&fi_model_##name)>);
}  // namespace fi_stable
