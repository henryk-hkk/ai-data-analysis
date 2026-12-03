#pragma once
#include <vector>
#include <execution>
#include "Concepts.h"
#include "GpuBackend.hpp"

template<arithmetic T>
class GpuBuffer {
protected:
    size_t count_ = 0;
    mutable std::vector<T> host_;
    mutable GpuBackend::DeviceBuffer<T> device_;
    mutable bool host_dirty_ = false;
    mutable bool device_dirty_ = true;

    GpuBuffer& equals(const GpuBuffer& other) {
        const size_t n = size();

        if (n == 0) {
            host_.clear();
            host_dirty_ = false;
            device_dirty_ = true;
            return *this;
        }

        if constexpr (supports_gpu) {
            if (other.is_device_valid()) {
                device_.ensureCapacity(n);
                GpuBackend::copy_Device2Device(device_.get(), other.device_.get(), n * sizeof(T));
                host_dirty_ = true;
                device_dirty_ = false;
                return *this;
            }
        }

        host_ = other.host_;
        host_dirty_ = false;
        device_dirty_ = true;
        return *this;
    }
public:
    static constexpr bool supports_gpu =
        std::is_same_v<T, float> || std::is_same_v<T, double> || std::is_same_v<T, int>;
    GpuBuffer() = default;
    explicit GpuBuffer(size_t n) : count_(n), host_(n, T{}) {}
    explicit GpuBuffer(std::vector<T> content)
        : count_(content.size()), host_(std::move(content)) {
    }

    [[nodiscard]] static GpuBuffer create_on_device(size_t n) {
        GpuBuffer buf;
        buf.count_ = n;
        if constexpr (supports_gpu) {
            if (n > 0) {
                buf.device_.ensureCapacity(n);
                buf.host_dirty_ = true;
                buf.device_dirty_ = false;
                return buf;
            }
        }
        buf.host_.resize(n);
        return buf;
    }
    GpuBuffer(const GpuBuffer& other) : count_(other.count_) {
        if (count_ == 0) return;

        if constexpr (supports_gpu) {
            if (other.is_device_valid()) {
                device_.ensureCapacity(count_);
                GpuBackend::copy_Device2Device(device_.get(), other.device_.get(), count_ * sizeof(T));
                host_dirty_ = true;
                device_dirty_ = false;
                return;
            }
        }

        host_ = other.host_;
        host_dirty_ = false;
        device_dirty_ = true;
    }

    GpuBuffer(GpuBuffer&& other) noexcept
        : count_(std::exchange(other.count_, 0)),
        host_(std::move(other.host_)),
        device_(std::move(other.device_)),
        host_dirty_(std::exchange(other.host_dirty_, false)),
        device_dirty_(std::exchange(other.device_dirty_, true)) {
    }

    GpuBuffer& operator=(const GpuBuffer& other) {
        if (this != &other) {
            GpuBuffer tmp(other);
            swap(tmp);
        }
        return *this;
    }

    GpuBuffer& operator=(GpuBuffer&& other) noexcept {
        if (this != &other) {
            count_ = std::exchange(other.count_, 0);
            host_ = std::move(other.host_);
            device_ = std::move(other.device_);
            host_dirty_ = std::exchange(other.host_dirty_, false);
            device_dirty_ = std::exchange(other.device_dirty_, true);
        }
        return *this;
    }

    ~GpuBuffer() = default;

    void swap(GpuBuffer& other) noexcept {
        using std::swap;
        swap(count_, other.count_);
        swap(host_, other.host_);
        swap(device_, other.device_);
        swap(host_dirty_, other.host_dirty_);
        swap(device_dirty_, other.device_dirty_);
    }
    [[nodiscard]] size_t size() const noexcept { return count_; }
    [[nodiscard]] bool empty() const noexcept { return count_ == 0; }
    [[nodiscard]] bool is_device_valid() const noexcept { return device_.allocated() && !device_dirty_; }
    [[nodiscard]] bool is_host_dirty() const noexcept { return host_dirty_; }
    [[nodiscard]] bool is_device_dirty() const noexcept { return device_dirty_; }
    static bool gpuAvailable() {
        if constexpr (supports_gpu) {
            static const bool hardware_available = GpuBackend::deviceAvailable();
            return hardware_available;
        }
        return false;
    }
    void sync_to_device() const {
        if constexpr (!supports_gpu) return;
        const size_t n = size();
        if (n == 0 || is_device_valid()) return;

        device_.ensureCapacity(n);
        if (host_.size() != n) {
            host_.resize(n, T{});
        }
        GpuBackend::copy_Host2Device(device_.get(), host_.data(), n * sizeof(T));
        device_dirty_ = false;
    }
    void sync_to_host() const {
        if (!host_dirty_) return;
        const size_t n = size();
        host_.resize(n);
        if constexpr (supports_gpu) {
            if (n > 0 && device_.allocated()) {
                GpuBackend::copy_Device2Host(host_.data(), device_.get(), n * sizeof(T));
            }
        }
        host_dirty_ = false;
    }
    void to_device() const {
        if (gpuAvailable()) sync_to_device();
    }
    void to_host() const {
        sync_to_host();
    }
    void release_device() {
        sync_to_host();
        device_.release();
        device_dirty_ = true;
    }
    [[nodiscard]] const std::vector<T>& host_read() const {
        sync_to_host();
        return host_;
    }

    [[nodiscard]] std::vector<T>& host_write() {
        sync_to_host();
        device_dirty_ = true;
        return host_;
    }

    [[nodiscard]] std::vector<T>& host_overwrite() {
        host_.resize(count_);
        host_dirty_ = false;
        device_dirty_ = true;
        return host_;
    }

    void set_host_data(std::vector<T> content) {
        count_ = content.size();
        host_ = std::move(content);
        host_dirty_ = false;
        device_dirty_ = true;
    }

    void resize(size_t n) {
        sync_to_host();
        count_ = n;
        host_.resize(n);
        device_dirty_ = true;
    }

    [[nodiscard]] const T* device_read() const {
        sync_to_device();
        return device_.get();
    }

    [[nodiscard]] T* device_write() {
        sync_to_device();
        host_dirty_ = true;
        device_dirty_ = false;
        return device_.get();
    }

    [[nodiscard]] T* device_overwrite() {
        device_.ensureCapacity(count_);
        host_dirty_ = true;
        device_dirty_ = false;
        return device_.get();
    }

    void scale_inplace(const T a) {
        if (count_ == 0) return;
        if constexpr (supports_gpu) {
            if (gpuAvailable() && is_device_valid()) {
                GpuBackend::scale_inplace<T>(device_write(), a, count_);
                return;
            }
        }
        auto& h = host_write();
        std::for_each(std::execution::par_unseq, h.begin(), h.end(),
            [a](T& v) { v *= a; });
    }
    void fill(T val = T{ 0 }) {
        if (count_ == 0) return;
        if constexpr (supports_gpu) {
            if (is_device_valid()) {
                GpuBackend::fill(device_overwrite(), count_ * sizeof(T), val);
                return;
            }
        }
        host_.assign(count_, val);
        host_dirty_ = false;
        device_dirty_ = true;
    }
};