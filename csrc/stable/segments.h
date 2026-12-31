// Value-dependent attributes must be read from this invocation, never from
// the specialization or the address of an earlier tensor.
#pragma once
#include "launcher.h"

namespace fi_stable {
// Some ACLNN versions borrow the backing values until the queued launch.
struct IntArray {
    static constexpr int64_t zero = 0;
    std::vector<int64_t> values;
    std::unique_ptr<aclIntArray, decltype(&aclDestroyIntArray)> descriptor;

    IntArray(const int64_t* data, size_t length)
        : values(data, data + length),
          descriptor(aclCreateIntArray(length ? values.data() : &zero, length ? length : 1), aclDestroyIntArray)
    {
        check(descriptor != nullptr, "aclCreateIntArray failed");
    }
    const aclIntArray* get() const
    {
        return descriptor.get();
    }
};

inline Tensor read_host(AtenTensorHandle tensor)
{
    const TensorMeta meta(tensor);
    check(meta.rank == 1 && meta.dtype == aoti_torch_dtype_int64(), "Expected a vector of int64 segment metadata");
    const int64_t count = meta.sizes[0], stride = 1;
    AtenTensorHandle out = nullptr;
    TORCH_ERROR_CODE_CHECK(
        aoti_torch_empty_strided(1, &count, &stride, aoti_torch_dtype_int64(), aoti_torch_device_type_cpu(), -1, &out));
    Tensor host(out);
    TORCH_ERROR_CODE_CHECK(aoti_torch_copy_(host.get(), tensor, /*non_blocking=*/0));
    return host;
}

struct SegmentLayout {
    int boundaries = -1;
    int source = -1;
    int axis = -1;
    int offsets = -1;
    int64_t alignment = 1;
    const char* boundary_name = nullptr;
    const char* offset_name = nullptr;

    bool live(const AtenTensorHandle* handles) const
    {
        return (boundaries >= 0 && handles[boundaries]) || (offsets >= 0 && handles[offsets]);
    }

    IntArray read(const AtenTensorHandle* handles, int64_t extent) const
    {
        if (!live(handles)) return IntArray(&IntArray::zero, 0);
        OptionalTensor cpu;
        const int64_t* values = &IntArray::zero;
        int64_t count = 0;
        if (handles[boundaries]) {
            cpu.emplace(read_host(handles[boundaries]));
            values = static_cast<const int64_t*>(cpu->data_ptr());
            count = cpu->numel();
            if (count < 2 || values[0] != 0 || values[count - 1] != extent ||
                std::adjacent_find(values, values + count, std::greater_equal<int64_t>()) != values + count)
                throw std::invalid_argument(std::string(boundary_name) +
                                            " must be strictly increasing from zero to the declared extent");
        }
        if (offsets >= 0 && handles[offsets]) {
            const auto positions = read_host(handles[offsets]);
            const auto* steps = static_cast<const int64_t*>(positions.data_ptr());
            const int64_t segments = count ? count - 1 : 1;
            if (positions.numel() != segments)
                throw std::invalid_argument(std::string(offset_name) + " must contain one offset per segment");
            for (int64_t i = 0; i < segments; ++i) {
                const int64_t length = count ? values[i + 1] - values[i] : extent;
                if (steps[i] < 0 || steps[i] > length || steps[i] % alignment)
                    throw std::invalid_argument(std::string(offset_name) + " must be aligned and within each segment");
            }
        }
        return IntArray(values, count);
    }
};
}  // namespace fi_stable
