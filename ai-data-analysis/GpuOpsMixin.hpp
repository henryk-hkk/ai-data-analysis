#pragma once
#include "GpuBuffer.hpp"
template<typename Derived, arithmetic T>
class GpuOpsMixin {
    Derived& self() noexcept { return static_cast<Derived&>(*this); }
    const Derived& self() const noexcept { return static_cast<const Derived&>(*this); }

protected:
    ~GpuOpsMixin() = default;

public:
    static constexpr bool supports_gpu = GpuBuffer<T>::supports_gpu;
    static bool gpuAvailable() { return GpuBuffer<T>::gpuAvailable(); }

    void to_device() const { self().buffer().to_device(); }
    void to_host() const { self().buffer().to_host(); }
    void sync_to_device() const { self().buffer().sync_to_device(); }
    void sync_to_host() const { self().buffer().sync_to_host(); }
    void release_device() { self().buffer().release_device(); }

    [[nodiscard]] size_t element_count() const noexcept { return self().buffer().size(); }
    [[nodiscard]] size_t size() const noexcept { return self().buffer().size(); }
    [[nodiscard]] bool empty() const noexcept { return self().buffer().empty(); }
    [[nodiscard]] bool is_device_valid() const noexcept { return self().buffer().is_device_valid(); }
    [[nodiscard]] bool is_host_dirty() const noexcept { return self().buffer().is_host_dirty(); }
    [[nodiscard]] bool is_device_dirty() const noexcept { return self().buffer().is_device_dirty(); }

    void fill(T val = T{ 0 }) { self().buffer().fill(val); }

    Derived& operator*=(T a) {
        self().buffer().scale_inplace(a);
        return self();
    }
};