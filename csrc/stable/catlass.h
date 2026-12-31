// Queue compiler-produced CATLASS function handles through the same stream and
// task queue as ACLNN. Only stable handles and C callbacks cross this boundary.
#pragma once
#include "launcher.h"
#include <cstring>

namespace fi_stable {
struct CatlassPacket {
    aclrtFuncHandle function;
    uint32_t blocks;
    size_t first_bytes;
    aclrtFuncHandle second;
    uint32_t second_blocks;
    aclrtStream stream;
    std::vector<char> bytes;
    std::unique_ptr<void, void (*)(void*)> storage;

    static int run(void* context)
    {
        auto& p = *static_cast<CatlassPacket*>(context);
        int status = aclrtLaunchKernelWithHostArgs(p.function, p.blocks, p.stream, nullptr, p.bytes.data(),
                                                   p.first_bytes, nullptr, 0);
        if (status || !p.second) return status;
        return aclrtLaunchKernelWithHostArgs(p.second, p.second_blocks, p.stream, nullptr,
                                             p.bytes.data() + p.first_bytes, p.bytes.size() - p.first_bytes, nullptr,
                                             0);
    }
};
}  // namespace fi_stable

extern "C" __attribute__((visibility("default"))) const char* fi_catlass_submit(const FiStableBridge* bridge,
                                                                                const FiCatlassCall* call,
                                                                                bool* hit) noexcept
{
    using namespace fi_stable;
    *hit = false;
    std::unique_ptr<void, void (*)(void*)> storage(call->storage, call->release_storage);
    try {
        const auto& first = call->first;
        const auto& second = call->second;
        if (!first.function || !first.blocks || !first.payload || !first.bytes || !call->count) return nullptr;
        if (second.function && (!second.blocks || !second.payload || !second.bytes || call->slots)) return nullptr;
        const size_t extra = second.function ? second.bytes : 0;
        if (first.bytes > SIZE_MAX - extra) return nullptr;
        bool supported = true;
        void* stream = nullptr;
        void* guard = nullptr;
        if (auto err = bridge->prepare(call->tensors, call->count, nullptr, &stream, &guard, &supported)) return err;
        std::unique_ptr<void, void (*)(void*)> device(guard, bridge->release_guard);
        if (!supported) return nullptr;

        auto packet = std::unique_ptr<CatlassPacket>(
            new CatlassPacket{first.function, first.blocks, first.bytes, second.function, second.blocks, stream,
                              std::vector<char>(first.bytes + extra), std::move(storage)});
        std::memcpy(packet->bytes.data(), first.payload, first.bytes);
        if (extra) std::memcpy(packet->bytes.data() + first.bytes, second.payload, extra);
        if (call->slots) {
            for (size_t i = 0; i < call->count; ++i) {
                const auto [offset, words] = call->slots[i];
                if (words < 1 || words > 2 || offset > first.bytes || first.bytes - offset < words * sizeof(void*))
                    return nullptr;
                void* ptr = nullptr;
                TORCH_ERROR_CODE_CHECK(aoti_torch_get_data_ptr(call->tensors[i], &ptr));
                std::memcpy(packet->bytes.data() + offset, &ptr, sizeof(ptr));
                if (words == 2) std::memcpy(packet->bytes.data() + offset + sizeof(ptr), &ptr, sizeof(ptr));
            }
        }
        if (auto err = bridge->enqueue(call->name, packet.release(), CatlassPacket::run,
                                       [](void* p) { delete static_cast<CatlassPacket*>(p); }))
            return err;
        *hit = true;
        return nullptr;
    } catch (const std::exception& ex) {
        static thread_local std::string error;
        error = ex.what();
        return error.c_str();
    }
}
