// Optional, SOABI-specific entry. No CPython or ATen C++ symbols are added to
// the stable kernel library. The dispatcher remains the general-purpose path.
#include <algorithm>
#include <cmath>
#include <cstring>
#include <torch/csrc/DynamicTypes.h>
#include <torch/csrc/utils/python_tuples.h>
#include "torch_npu/csrc/core/npu/NPUFormat.h"
#include <torch/csrc/jit/frontend/tracer.h>
#include <torch/csrc/autograd/python_variable.h>
#include <torch/csrc/utils/object_ptr.h>
#include <torch/csrc/inductor/aoti_torch/utils.h>
#include <ATen/PythonTorchFunctionTLS.h>
#include <ATen/TensorSubclassLikeUtils.h>
#include <ATen/record_function.h>
#include "model_plan.h"

namespace {
bool policy_matches(PyObject* policy)
{
    enum Field { Checks, Scope, Selected, Plan, HotName, Hot };
    auto get = [&](Field i) { return PyTuple_GET_ITEM(policy, i); };
    // All keys are exact strings or bytes. Identity is conservative: a
    // replacement with the same value simply re-enters the Python guard.
    auto* checks = get(Checks);
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(checks); ++i) {
        auto* test = PyTuple_GET_ITEM(checks, i);
        auto* value = PyDict_GetItemWithError(PyTuple_GET_ITEM(test, 0), PyTuple_GET_ITEM(test, 1));
        if ((value ? value : Py_None) != PyTuple_GET_ITEM(test, 2)) return false;
    }
    if (PyErr_Occurred() || torch::jit::tracer::isTracing()) return false;
    PyObject* scoped = nullptr;
    if (PyContextVar_Get(get(Scope), Py_None, &scoped) < 0) return false;
    const bool selected = scoped == get(Selected);
    Py_DECREF(scoped);
    if (!selected) return false;
    PyObject* hot = PyObject_GetAttr(get(Plan), get(HotName));
    if (!hot) return false;
    const bool active = hot == get(Hot);
    Py_DECREF(hot);
    return active;
}

bool count_hit(PyObject* hits, unsigned amount = 1)
{
    auto* previous = PyList_GetItem(hits, 0);
    if (!previous) return false;
    auto counter = PyLong_AsUnsignedLongLong(previous);
    if (PyErr_Occurred()) return false;
    auto* next = PyLong_FromUnsignedLongLong(counter + amount);
    return next && PyList_SetItem(hits, 0, next) == 0;
}

// The cold binder supplies immutable defaults and scalar values, never user
// tensors. The native input map is derived from the admitted invocation, so
// public order, native order and optional slots may differ.
constexpr auto generated_capsule = "flashinfer.generated";
constexpr Py_ssize_t max_args = 64, max_outputs = 26;
enum GeneratedField { Original, Snapshot, Counter, Token, Positional, Names, DefaultValues, Expected, Inputs, Outputs };

bool same_scalar(PyObject* value, PyObject* expected)
{
    if (value == expected) return true;
    if (Py_TYPE(value) != Py_TYPE(expected)) return false;
    if (PyFloat_CheckExact(value)) {
        const double a = PyFloat_AS_DOUBLE(value), b = PyFloat_AS_DOUBLE(expected);
        return a == b && (a != 0 || std::signbit(a) == std::signbit(b));
    }
    // Only exact built-in scalars pass cold admission. In particular do not
    // call a user override while comparing a tensor with a missing default.
    return (PyLong_CheckExact(value) || PyUnicode_CheckExact(value)) &&
           PyObject_RichCompareBool(value, expected, Py_EQ) == 1;
}

PyObject* public_generated(PyObject* self, PyObject* args, PyObject* keywords)
{
    HANDLE_TH_ERRORS
    fi_model::Timer timer;
    auto* context = PyTuple_GET_ITEM(self, 0);
    auto get = [&](GeneratedField field) { return PyTuple_GET_ITEM(context, field); };
    auto fallback = [&]() -> PyObject* {
        return PyErr_Occurred() ? nullptr : PyObject_Call(get(Original), args, keywords);
    };
    if (!c10::InferenceMode::is_enabled() || at::impl::torch_function_mode_enabled() || at::hasCallbacks() ||
        c10::impl::dispatch_mode_enabled() || !policy_matches(get(Snapshot)))
        return fallback();
    const auto provided = PyTuple_GET_SIZE(args);
    const auto total = PyTuple_GET_SIZE(get(Expected));
    if (provided > PyLong_AsSsize_t(get(Positional))) return fallback();
    PyObject* values[max_args];
    for (Py_ssize_t i = 0; i < total; ++i)
        values[i] = i < provided ? PyTuple_GET_ITEM(args, i) : PyTuple_GET_ITEM(get(DefaultValues), i);
    Py_ssize_t pos = 0;
    PyObject *key, *value;
    while (keywords && PyDict_Next(keywords, &pos, &key, &value)) {
        if (!PyUnicode_CheckExact(key)) return fallback();
        auto* index = PyDict_GetItemWithError(get(Names), key);
        if (!index) return fallback();  // Includes out, backend and kernel_id.
        auto i = PyLong_AsSsize_t(index);
        if (i < provided || i >= total) return fallback();
        values[i] = value;
    }
    for (Py_ssize_t i = 0; i < total; ++i) {
        auto* expected = PyTuple_GET_ITEM(get(Expected), i);
        if (expected != Py_Ellipsis && !same_scalar(values[i], expected)) return fallback();
    }
    using torch::aot_inductor::tensor_pointer_to_tensor_handle;
    AtenTensorHandle inputs[max_args]{}, outputs[max_outputs];
    const auto n = PyTuple_GET_SIZE(get(Inputs));
    const auto m = PyLong_AsSsize_t(get(Outputs));
    for (Py_ssize_t i = 0; i < n; ++i) {
        auto* source = PyTuple_GET_ITEM(get(Inputs), i);
        if (source == Py_None) continue;
        const auto j = PyLong_AsSsize_t(source);
        if (j < 0 || j >= total || !THPVariable_CheckExact(values[j])) return fallback();
        const auto& t = THPVariable_Unpack(values[j]);
        if (!t.defined() || !t.device().is_privateuseone() || t.requires_grad() || t.is_neg() || t.is_conj() ||
            t.is_nested() || !(t.key_set() & at::kTensorSubclassLike).empty())
            return fallback();
        inputs[i] = tensor_pointer_to_tensor_handle(const_cast<at::Tensor*>(&t));
    }
    at::Tensor results[max_outputs];
    auto* capsule = PyTuple_GET_ITEM(self, 1);
    const bool model = PyCapsule_IsValid(capsule, fi_model::capsule);
    if (model) {
        auto* plan = static_cast<fi_model::Plan*>(PyCapsule_GetPointer(capsule, fi_model::capsule));
        if (!plan->run(inputs, n, results, m, timer)) return fallback();
    } else {
        auto submit =
            reinterpret_cast<FiEagerGenerated>(PyCapsule_GetPointer(PyTuple_GET_ITEM(self, 1), generated_capsule));
        const auto token = PyLong_AsLongLong(get(Token));
        if (!submit || PyErr_Occurred()) return nullptr;
        for (Py_ssize_t i = 0; i < m; ++i) outputs[i] = tensor_pointer_to_tensor_handle(&results[i]);
        bool hit = false;
        if (const char* error = submit(token, inputs, n, outputs, m, &hit))
            return PyErr_Format(PyExc_RuntimeError, "%s", error);
        if (!hit) return fallback();
    }
    if (!count_hit(get(Counter))) return nullptr;
    auto finish = [&](PyObject* result) {
        if (result && model && timer.enabled) {
            timer.mark(5);
            ++fi_model::times[0];
        }
        return result;
    };
    if (m == 0) return finish(Py_NewRef(Py_None));
    if (m == 1) return finish(THPVariable_Wrap(results[0]));
    THPObjectPtr result(PyTuple_New(m));
    if (!result) return nullptr;
    for (Py_ssize_t i = 0; i < m; ++i) {
        PyObject* item = THPVariable_Wrap(results[i]);
        if (!item) return nullptr;
        PyTuple_SET_ITEM(result.get(), i, item);
    }
    return finish(result.release());
    END_HANDLE_TH_ERRORS
}

PyObject* make_public(PyObject* context, THPObjectPtr capsule)
{
    static PyMethodDef method{"_generated", reinterpret_cast<PyCFunction>(public_generated),
                              METH_VARARGS | METH_KEYWORDS, nullptr};
    PyObject *fallback, *policy, *hits, *names, *defaults, *expected, *inputs;
    long long token;
    Py_ssize_t positional_count, outputs;
    if (!PyArg_ParseTuple(context, "OO!O!LnO!O!O!O!n", &fallback, &PyTuple_Type, &policy, &PyList_Type, &hits, &token,
                          &positional_count, &PyDict_Type, &names, &PyTuple_Type, &defaults, &PyTuple_Type, &expected,
                          &PyTuple_Type, &inputs, &outputs))
        return nullptr;
    if (!capsule || token <= 0 || PyTuple_GET_SIZE(policy) != 6 || !PyTuple_Check(PyTuple_GET_ITEM(policy, 0)) ||
        PyTuple_GET_SIZE(defaults) != PyTuple_GET_SIZE(expected) || positional_count < 0 ||
        positional_count > PyTuple_GET_SIZE(expected) || outputs < 0 ||
        (!outputs && !PyCapsule_IsValid(capsule.get(), fi_model::capsule)))
        return PyErr_Format(PyExc_TypeError, "Invalid generated eager binding");
    if (PyTuple_GET_SIZE(expected) > max_args || PyTuple_GET_SIZE(inputs) > max_args || outputs > max_outputs)
        Py_RETURN_NONE;
    THPObjectPtr owner(PyTuple_Pack(2, context, capsule.get()));
    return owner ? PyCFunction_New(&method, owner.get()) : nullptr;
}

}  // namespace

extern "C" __attribute__((visibility("default"))) PyObject* fi_public_generated(FiEagerGenerated submit,
                                                                                PyObject* context)
{
    THPObjectPtr capsule(PyCapsule_New(reinterpret_cast<void*>(submit), generated_capsule, nullptr));
    if (!capsule) return nullptr;
    return make_public(context, std::move(capsule));
}

extern "C" __attribute__((visibility("default"))) PyObject* fi_public_model(const FiStableBridge* bridge,
                                                                            FiModelSubmit submit, PyObject* context,
                                                                            PyObject* spec)
{
    HANDLE_TH_ERRORS
    if (!bridge || !submit || !PyDict_CheckExact(spec)) return PyErr_Format(PyExc_TypeError, "Invalid model binding");
    auto plan = std::make_unique<fi_model::Plan>(bridge, submit, pybind11::reinterpret_borrow<pybind11::dict>(spec));
    THPObjectPtr capsule(PyCapsule_New(plan.get(), fi_model::capsule, [](PyObject* obj) {
        delete static_cast<fi_model::Plan*>(PyCapsule_GetPointer(obj, fi_model::capsule));
    }));
    if (!capsule) return nullptr;
    plan.release();
    return make_public(context, std::move(capsule));
    END_HANDLE_TH_ERRORS
}

extern "C" __attribute__((visibility("default"))) uint64_t fi_model_hits()
{
    return fi_model::hits;
}

extern "C" __attribute__((visibility("default"))) void fi_public_timing(uint64_t* counts, bool enabled)
{
    for (int i = 0; i < 6; ++i) {
        counts[i] = fi_model::times[i];
        fi_model::times[i] = 0;
    }
    fi_model::profiling = enabled;
}

// Inspect all live model inputs under the GIL. Only immutable metadata can be
// kept in a dispatch profile. Writable aliases and current addresses stay in
// each runner, including for views with noncanonical page strides.
extern "C" __attribute__((visibility("default"))) PyObject* fi_model_metadata(PyObject* inputs, int device)
{
    HANDLE_TH_ERRORS
    if (!PyTuple_CheckExact(inputs) || at::impl::torch_function_mode_enabled() || at::hasCallbacks() ||
        c10::impl::dispatch_mode_enabled())
        Py_RETURN_NONE;
    const auto count = PyTuple_GET_SIZE(inputs);
    THPObjectPtr result(PyTuple_New(count));
    if (!result) return nullptr;
    for (Py_ssize_t i = 0; i < count; ++i) {
        auto* obj = PyTuple_GET_ITEM(inputs, i);
        if (obj == Py_None) {
            Py_INCREF(Py_None);
            PyTuple_SET_ITEM(result.get(), i, Py_None);
            continue;
        }
        if (reinterpret_cast<PyObject*>(Py_TYPE(obj)) != THPVariableClass) Py_RETURN_NONE;
        const auto& t = THPVariable_Unpack(obj);
        if (!t.defined() || !t.device().is_privateuseone() || t.device().index() != device ||
            t.layout() != at::kStrided || t.requires_grad() || t.is_nested() || t.is_neg() || t.is_conj() ||
            !(t.key_set() & at::kTensorSubclassLike).empty())
            Py_RETURN_NONE;
        THPObjectPtr sizes(THPUtils_packInt64Array(t.dim(), t.sizes().data()));
        THPObjectPtr strides(THPUtils_packInt64Array(t.dim(), t.strides().data()));
        auto* dtype = reinterpret_cast<PyObject*>(torch::getTHPDtype(t.scalar_type()));
        auto* value = Py_BuildValue("(OOOi)", dtype, sizes.get(), strides.get(),
                                    static_cast<int>(at_npu::native::get_npu_format(t)));
        if (!value) return nullptr;
        PyTuple_SET_ITEM(result.get(), i, value);
    }
    return result.release();
    END_HANDLE_TH_ERRORS
}

namespace {
namespace py = pybind11;

struct CatlassTemplate {
    std::vector<fi_model::Layout> layouts;
    std::vector<FiCatlassSlot> slots;
    int device;
};

struct CatlassEntry {
    const FiStableBridge* bridge;
    FiCatlassSubmit submit;
    py::object hits;

    bool run(const std::string& name, uintptr_t function, uint32_t blocks, const std::string& payload,
             const py::tuple& tensors, const CatlassTemplate* plan = nullptr) const
    {
        c10::SmallVector<const at::Tensor*, 32> args;
        for (const auto obj : tensors) {
            if (!THPVariable_CheckExact(obj.ptr())) return false;
            args.push_back(&THPVariable_Unpack(obj.ptr()));
        }
        return run_native(name.c_str(), function, blocks, payload.data(), payload.size(), args.data(), args.size(),
                          plan);
    }

    bool run_native(const char* name, uintptr_t function, uint32_t blocks, const char* payload, size_t bytes,
                    const at::Tensor* const* tensors, size_t count, const CatlassTemplate* plan = nullptr,
                    FiCatlassKernel second = {}) const
    {
        if (!c10::InferenceMode::is_enabled() || at::impl::torch_function_mode_enabled() ||
            c10::impl::dispatch_mode_enabled() || torch::jit::tracer::isTracing() || !count ||
            (plan && count != plan->layouts.size()))
            return false;
        using Storages = c10::SmallVector<c10::Storage, 16>;
        auto owners = std::make_unique<Storages>();
        owners->reserve(count);
        c10::SmallVector<AtenTensorHandle, 32> handles;
        const int device = c10_npu::current_device();
        if (plan && device != plan->device) return false;
        for (size_t i = 0; i < count; ++i) {
            const auto& t = *tensors[i];
            if (!t.defined() || !t.device().is_privateuseone() || t.device().index() != device || !t.has_storage() ||
                t.layout() != at::kStrided || t.is_nested() || t.is_neg() || t.is_conj() ||
                !(t.key_set() & at::kTensorSubclassLike).empty() ||
                (plan && !plan->layouts[handles.size()].matches(t, device)))
                return false;
            // A live packet can reference several views of one allocation.
            // Replay templates still need one handle per patchable pointer.
            if (second.function && std::any_of(owners->begin(), owners->end(), [&](const auto& storage) {
                    return storage.unsafeGetStorageImpl() == t.storage().unsafeGetStorageImpl();
                }))
                continue;
            handles.emplace_back(torch::aot_inductor::tensor_pointer_to_tensor_handle(const_cast<at::Tensor*>(&t)));
            // A queue worker must never destroy a Python-backed TensorImpl.
            owners->push_back(t.storage());
        }
        FiCatlassCall call{name,
                           {reinterpret_cast<void*>(function), blocks, payload, bytes},
                           second,
                           plan ? plan->slots.data() : nullptr,
                           handles.data(),
                           handles.size(),
                           owners.release(),
                           [](void* p) { delete static_cast<Storages*>(p); }};
        bool hit = false;
        if (auto error = submit(bridge, &call, &hit)) throw std::runtime_error(error);
        if (hit && !count_hit(hits.ptr(), second.function ? 2 : 1)) throw py::error_already_set();
        return hit;
    }
};

// Fixed-address runners also cache materialized weights. Recheck weak
// identity and mutation versions in addition to the logical address and shape.
bool versioned_buffers_match(const py::tuple& snapshot, const py::tuple& buffers)
{
    if (buffers.size() != snapshot.size()) return false;
    for (size_t i = 0; i < buffers.size(); ++i) {
        auto* obj = PyTuple_GET_ITEM(buffers.ptr(), i);
        auto* item = PyTuple_GET_ITEM(snapshot.ptr(), i);
        if (!THPVariable_CheckExact(obj) || !PyTuple_CheckExact(item) || PyTuple_GET_SIZE(item) != 6) return false;
        THPObjectPtr original(PyObject_CallNoArgs(PyTuple_GET_ITEM(item, 0)));
        if (!original) throw py::error_already_set();
        if (original.get() != obj) return false;
        const auto& t = THPVariable_Unpack(obj);
        auto* version = PyTuple_GET_ITEM(item, 1);
        auto* shape = PyTuple_GET_ITEM(item, 3);
        auto* strides = PyTuple_GET_ITEM(item, 5);
        if ((version != Py_None && (t.is_inference() || t._version() != PyLong_AsLongLong(version))) ||
            t.data_ptr() != PyLong_AsVoidPtr(PyTuple_GET_ITEM(item, 2)) || !PyTuple_Check(shape) ||
            !PyTuple_Check(strides) || t.dim() != PyTuple_GET_SIZE(shape) || t.dim() != PyTuple_GET_SIZE(strides) ||
            reinterpret_cast<PyObject*>(torch::getTHPDtype(t.scalar_type())) != PyTuple_GET_ITEM(item, 4))
            return false;
        for (int64_t j = 0; j < t.dim(); ++j)
            if (t.size(j) != PyLong_AsLongLong(PyTuple_GET_ITEM(shape, j)) ||
                t.stride(j) != PyLong_AsLongLong(PyTuple_GET_ITEM(strides, j)))
                return false;
    }
    return true;
}

// Native DSL extensions are built for this same Torch ABI. Avoid recreating
// Python tensors just to hand their storage back to the eager adapter.
bool catlass_native(PyObject* capsule, const char* name, uintptr_t function, uint32_t blocks, const char* payload,
                    size_t bytes, const at::Tensor* const* tensors, size_t count, uintptr_t second_handle,
                    uint32_t second_blocks, const char* second_payload, size_t second_size)
{
    auto* entry = static_cast<CatlassEntry*>(PyCapsule_GetContext(capsule));
    if (!entry) throw py::error_already_set();
    return entry->run_native(name, function, blocks, payload, bytes, tensors, count, nullptr,
                             {reinterpret_cast<void*>(second_handle), second_blocks, second_payload, second_size});
}
}  // namespace

// Launch a compiler packet, bind address-free replay or guard an admitted
// profile. Python owns the executors and supplies the active policy.
extern "C" __attribute__((visibility("default"))) PyObject* fi_public_catlass(const FiStableBridge* bridge,
                                                                              FiCatlassSubmit submit, PyObject* hits)
{
    HANDLE_TH_ERRORS
    CatlassEntry entry{bridge, submit, py::reinterpret_borrow<py::object>(hits)};
    auto launch = py::cpp_function(
        [entry](const std::string& name, uintptr_t function, uint32_t blocks, const std::string& payload,
                const py::tuple& tensors) { return entry.run(name, function, blocks, payload, tensors); });
    auto bind = py::cpp_function([entry](std::string name, uintptr_t function, std::string payload,
                                         const py::tuple& tensors,
                                         const std::vector<std::pair<size_t, size_t>>& offsets) -> py::object {
        if (offsets.size() != tensors.size() || offsets.empty()) return py::none();
        CatlassTemplate plan{{}, {}, c10_npu::current_device()};
        for (const auto obj : tensors) {
            if (!THPVariable_CheckExact(obj.ptr())) return py::none();
            const auto& t = THPVariable_Unpack(obj.ptr());
            const auto [offset, words] = offsets[plan.layouts.size()];
            plan.slots.push_back({offset, words});
            if (words < 1 || words > 2 || offset > payload.size() || payload.size() - offset < words * sizeof(void*))
                return py::none();
            const void* ptr = t.data_ptr();
            for (size_t i = 0; i < words; ++i) {
                const auto pos = offset + i * sizeof(ptr);
                if (std::memcmp(payload.data() + pos, &ptr, sizeof(ptr))) return py::none();
                std::memset(payload.data() + pos, 0, sizeof(ptr));
            }
            plan.layouts.emplace_back(t);
        }
        return py::cpp_function([entry, name = std::move(name), function, payload = std::move(payload),
                                 plan = std::move(plan)](const py::tuple& tensors, uint32_t blocks) {
            return entry.run(name, function, blocks, payload, tensors, &plan);
        });
    });
    // Specialize only an already selected default runner. Keep exact tensor
    // metadata and policy identities, never a tensor, stream or device address.
    auto guard = py::cpp_function([](py::tuple policy, const py::tuple& sample) -> py::object {
        if (policy.size() != 6 || sample.empty()) return py::none();
        const int device = c10_npu::current_device();
        std::vector<fi_model::Layout> layouts;
        for (auto obj : sample) {
            if (reinterpret_cast<PyObject*>(Py_TYPE(obj.ptr())) != THPVariableClass) return py::none();
            const auto& t = THPVariable_Unpack(obj.ptr());
            if (!t.device().is_privateuseone() || t.device().index() != device || t.layout() != at::kStrided ||
                t.is_nested() || !t.has_storage() || t.requires_grad())
                return py::none();
            layouts.emplace_back(t);
        }
        return py::cpp_function(
            [policy = std::move(policy), device, layouts = std::move(layouts)](const py::tuple& xs) {
                if (xs.size() != layouts.size() || !c10::InferenceMode::is_enabled() ||
                    at::impl::torch_function_mode_enabled() || c10::impl::dispatch_mode_enabled() ||
                    at::hasCallbacks() || !policy_matches(policy.ptr()) || c10_npu::current_device() != device ||
                    c10_npu::currentStreamCaptureStatusMayInitCtx() != c10_npu::CaptureStatus::None)
                    return false;
                for (size_t i = 0; i < xs.size(); ++i) {
                    auto* x = PyTuple_GET_ITEM(xs.ptr(), i);
                    if (reinterpret_cast<PyObject*>(Py_TYPE(x)) != THPVariableClass) return false;
                    const auto& t = THPVariable_Unpack(x);
                    if (!t.device().is_privateuseone() || t.requires_grad() || !t.has_storage() || t.is_nested() ||
                        t.is_neg() || t.is_conj() || !(t.key_set() & at::kTensorSubclassLike).empty() ||
                        !layouts[i].matches(t, device))
                        return false;
                }
                return true;
            });
    });
    auto state = std::make_unique<CatlassEntry>(entry);
    auto native = py::capsule(reinterpret_cast<void*>(catlass_native), "flashinfer.catlass.v2",
                              [](PyObject* obj) { delete static_cast<CatlassEntry*>(PyCapsule_GetContext(obj)); });
    if (PyCapsule_SetContext(native.ptr(), state.get()) < 0) throw py::error_already_set();
    state.release();
    return py::make_tuple(launch, bind, native, py::cpp_function(versioned_buffers_match), guard).release().ptr();
    END_HANDLE_TH_ERRORS
}
