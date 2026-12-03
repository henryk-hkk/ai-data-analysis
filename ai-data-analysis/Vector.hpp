#pragma once
#include "Concepts.h"
#include "GpuOpsMixin.hpp"
template<typename T = float, bool Transposed = false>
    requires arithmetic<T>
class Vector : public GpuOpsMixin<Vector<T, Transposed>, T> {
private:
    GpuBuffer<T> buf_;
public:
    [[nodiscard]] GpuBuffer<T>& buffer() noexcept { return buf_; }
    [[nodiscard]] const GpuBuffer<T>& buffer() const noexcept { return buf_; }

    Vector() = default;
    Vector(size_t size) : buf_(size) {}
    Vector(std::vector<T> content) : buf_(content) {}

    [[nodiscard]] size_t empty() const noexcept { return buf_.empty(); }
};