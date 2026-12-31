// Repeatable ACLNN execution for kernels whose tiling depends only on admitted
// metadata. A lease is exclusive from address updates through the queued launch.
#pragma once
#include "launcher.h"
#include <cstdlib>
#include <dlfcn.h>

namespace fi_stable::executor_reuse {
struct Api {
    using Unary = aclnnStatus (*)(aclOpExecutor*);
    using Update = aclnnStatus (*)(aclOpExecutor*, size_t, aclTensor*, void*);
    using Resource = aclError (*)(aclrtDevResLimitType, uint32_t*);
    Resource resource = reinterpret_cast<Resource>(dlsym(RTLD_DEFAULT, "aclrtGetResInCurrentThread"));
    Unary repeat = reinterpret_cast<Unary>(dlsym(RTLD_DEFAULT, "aclSetAclOpExecutorRepeatable"));
    Update input = reinterpret_cast<Update>(dlsym(RTLD_DEFAULT, "aclSetInputTensorAddr"));
    Update output = reinterpret_cast<Update>(dlsym(RTLD_DEFAULT, "aclSetOutputTensorAddr"));
};

inline const Api& api()
{
    static const Api symbols{};
    return symbols;
}

inline bool disabled(const char* name)
{
    const char* off = std::getenv(name);
    return off && off[0] == '1' && !off[1];
}

inline bool available()
{
    return !disabled("FLASHINFER_NPU_DISABLE_EXECUTOR_REUSE") && api().repeat && api().input && api().output &&
           api().resource;
}

template <size_t N>
using Addresses = std::array<void*, N>;

inline bool aligned(void* data)
{
    return data && reinterpret_cast<uintptr_t>(data) % 32 == 0;
}

// Contiguity alone permits different strides on size-one axes. Reusing the
// original descriptors requires identical strides, even for those axes.
inline bool canonical(const TensorMeta& t)
{
    int64_t stride = 1;
    for (int64_t i = t.rank; i-- > 0;) {
        if (t.sizes[i] <= 0 || t.strides[i] != stride) return false;
        stride *= t.sizes[i];
    }
    return aligned(t.data);
}

template <class Signature>
struct Pool {
    struct Key {
        int32_t device;
        aclrtContext context;
        aclrtStream stream;
        uint32_t cube, vector;
        Signature signature;

        bool operator==(const Key& k) const
        {
            return device == k.device && context == k.context && stream == k.stream && cube == k.cube &&
                   vector == k.vector && signature == k.signature;
        }
    };

    struct Slot {
        std::atomic<bool> busy{false};
        bool valid = false;
        Key key{};
        uint64_t bytes = 0;
        aclOpExecutor* executor = nullptr;
        std::shared_ptr<void> descriptors;
        size_t inputs = 0;
        std::vector<aclTensor*> tensors;
        std::vector<void*> addresses;

        template <size_t N, class Held>
        void initialize(size_t input_count, uint64_t size, aclOpExecutor* exec, const Addresses<N>& current,
                        std::vector<aclTensor*> ordered, Held&& held)
        {
            check(exec, "ACLNN returned a null executor");
            check(ordered.size() == N && input_count < N, "Invalid repeatable ACLNN tensor layout");
            inputs = input_count;
            bytes = size;
            executor = exec;
            tensors = std::move(ordered);
            addresses.assign(current.begin(), current.end());
            descriptors = std::make_shared<Held>(std::move(held));
            check_status(api().repeat(executor), "aclSetAclOpExecutorRepeatable");
        }

        template <size_t N>
        void rebind(const Addresses<N>& next)
        {
            // A setter may partially mutate the executor on failure. Quarantine
            // it on any error or cancellation until a successful launch.
            valid = false;
            check(tensors.size() == N, "Repeatable ACLNN tensor count changed");
            for (size_t i = 0; i < N; ++i) {
                if (addresses[i] == next[i]) continue;
                const auto set = i < inputs ? api().input : api().output;
                check_status(set(executor, i < inputs ? i : i - inputs, tensors[i], next[i]),
                             i < inputs ? "aclSetInputTensorAddr" : "aclSetOutputTensorAddr");
                addresses[i] = next[i];
            }
        }
    };

    struct Release {
        void operator()(Slot* slot) const noexcept
        {
            slot->busy.store(false, std::memory_order_release);
        }
    };
    using Lease = std::unique_ptr<Slot, Release>;

    static Lease acquire(int32_t device, aclrtStream stream, Signature signature)
    {
        // Resource limits may change on a live stream without changing its handle.
        Key key{device, nullptr, stream, 0, 0, signature};
        if (api().resource(ACL_RT_DEV_RES_CUBE_CORE, &key.cube) != ACL_SUCCESS ||
            api().resource(ACL_RT_DEV_RES_VECTOR_CORE, &key.vector) != ACL_SUCCESS ||
            aclrtGetCurrentContext(&key.context) != ACL_SUCCESS || !key.context)
            return {};

        // CANN 9.2 retains host memory when repeatable executors are repeatedly
        // destroyed and rebuilt. Bound lifetime creations, including failed slots.
        // A queued launch can outlive the producing thread and CANN can shut down
        // before static destruction. No slot owns user tensors or device storage.
        constexpr size_t capacity = 64, max_per_key = 8;
        static auto* pool = new std::array<Slot, capacity>();
        static std::atomic<size_t> created{0};
        // One producer owns each slot. Only the queue consumer can republish it.
        static thread_local std::array<Slot*, capacity> owned{};
        static thread_local size_t count = 0;
        static thread_local std::optional<Key> previous_miss;
        size_t matching = 0;
        for (size_t i = 0; i < count; ++i) {
            Slot* slot = owned[i];
            if (!(slot->key == key)) continue;
            ++matching;
            if (slot->busy.load(std::memory_order_acquire) || !slot->valid) continue;
            slot->busy.store(true, std::memory_order_relaxed);
            std::swap(owned[0], owned[i]);
            return Lease(slot);
        }
        if (matching >= max_per_key || created.load(std::memory_order_relaxed) >= capacity) return {};
        if (!previous_miss || !(*previous_miss == key)) {
            previous_miss = key;
            return {};
        }
        const auto index = created.fetch_add(1, std::memory_order_relaxed);
        if (index >= capacity) return {};
        Slot* slot = &(*pool)[index];
        slot->key = key;
        slot->busy.store(true, std::memory_order_relaxed);
        owned[count++] = slot;
        return Lease(slot);
    }

    struct Job {
        Lease lease;
        Launch launch;
        void* workspace;

        static int run(void* ptr)
        {
            auto& job = *static_cast<Job*>(ptr);
            auto slot = std::move(job.lease);
            if (!slot) return -1;
            const int status = job.launch(job.workspace, slot->bytes, slot->executor, slot->key.stream);
            slot->valid = status == 0;
            return status;
        }

        static void destroy(void* ptr)
        {
            delete static_cast<Job*>(ptr);
        }
    };

    static void enqueue(const FiStableBridge& bridge, const char* name, Launch launch, Lease slot, void* workspace)
    {
        auto* job = new Job{std::move(slot), launch, workspace};
        if (const char* error = bridge.enqueue(name, job, Job::run, Job::destroy)) throw std::runtime_error(error);
    }
};

// All generated operators share one bounded pool. The immutable plan is unique
// across operators and includes shapes, dtypes and every scalar attribute. Each
// initialized slot keeps it alive through Arguments, preventing pointer reuse.
using GeneratedPool = Pool<const void*>;
using Lease = GeneratedPool::Lease;

// A private one-element output still needs a distinct, aligned descriptor.
// On a replay embed those slots after the workspace in the same allocation.
// Omitted inputs retain their original ABI indices and a null address.
template <size_t N>
void bind_private(const std::vector<size_t>& slots, Addresses<N>& addresses, void* memory, uint64_t offset = 0)
{
    for (auto index : slots) {
        addresses[index] = static_cast<char*>(memory) + offset;
        offset += 32;
    }
}

template <size_t N, class Arguments>
void start(const FiStableBridge& bridge, const char* name, Launch launch, Lease slot, size_t inputs, uint64_t bytes,
           aclOpExecutor* executor, const Addresses<N>& addresses, Arguments&& args)
{
    std::vector<aclTensor*> ordered;
    ordered.reserve(N);
    for (const auto& descriptor : args.descriptors) ordered.push_back(descriptor.get());
    slot->initialize(inputs, bytes, executor, addresses, std::move(ordered), std::move(args));
    Temporary workspace(bridge, bytes);
    GeneratedPool::enqueue(bridge, name, launch, std::move(slot), workspace.data);
}

template <size_t N>
void replay(const FiStableBridge& bridge, const char* name, Launch launch, Lease slot, Addresses<N>& addresses,
            const std::vector<size_t>& private_slots)
{
    const uint64_t padded = private_slots.empty() ? slot->bytes : ((slot->bytes + 31) & ~uint64_t{31});
    Temporary workspace(bridge, padded + 32 * private_slots.size());
    bind_private(private_slots, addresses, workspace.data, padded);
    slot->rebind(addresses);
    GeneratedPool::enqueue(bridge, name, launch, std::move(slot), workspace.data);
}
}  // namespace fi_stable::executor_reuse
