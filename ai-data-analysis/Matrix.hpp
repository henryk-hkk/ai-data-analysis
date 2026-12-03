#pragma once

#include <algorithm>
#include <cassert>
#include <cmath>
#include <execution>
#include <functional>
#include <iomanip>
#include <ios>
#include <iostream>
#include <random>
#include <ranges>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "Dimensions.h"
#include "GpuOpsMixin.hpp"
#include "MatrixLayout.h"

template<typename T = float, MatrixLayout L = MatrixLayout::RowMajor>
    requires arithmetic<T>
class Matrix : public GpuOpsMixin<Matrix<T, L>, T> {
    size_t width = 0;
    size_t height = 0;
    GpuBuffer<T> buf_;

    static constexpr size_t DEFAULT_PRINT_PRECISION = 6;

    Matrix(size_t rows, size_t cols, GpuBuffer<T> buf)
        : width(cols), height(rows), buf_(std::move(buf)) {
    }

    static Matrix createOnDevice(size_t rows, size_t cols) {
        return Matrix(rows, cols, GpuBuffer<T>::create_on_device(rows * cols));
    }

public:
    using MeanType = std::conditional_t<std::is_floating_point_v<T>, T, double>;

    constexpr size_t index(size_t x, size_t y) const noexcept {
        assert(x < width && y < height && "Matrix index out of bounds");
        if constexpr (L == MatrixLayout::RowMajor)
            return y * width + x;
        else
            return x * height + y;
    }

    [[nodiscard]] GpuBuffer<T>& buffer() noexcept { return buf_; }
    [[nodiscard]] const GpuBuffer<T>& buffer() const noexcept { return buf_; }

    Matrix() = default;
    Matrix(size_t rows, size_t cols) : width(cols), height(rows), buf_(rows* cols) {}

    Matrix(size_t rows, size_t cols, std::vector<T> content)
        : width(cols), height(rows) {
        if (content.size() != cols * rows) {
            throw std::invalid_argument("Vector size does not match matrix dimensions.");
        }
        buf_ = GpuBuffer<T>(std::move(content));
    }

    Matrix(const std::vector<std::vector<T>>& content) {
        if (content.empty()) return;

        height = content.size();
        width = content[0].size();

        for (const auto& row : content) {
            if (row.size() != width) {
                throw std::invalid_argument("All rows in 2D vector must have the same length.");
            }
        }

        buf_ = GpuBuffer<T>(width * height);
        auto& out = buf_.host_overwrite();
        for (size_t y = 0; y < height; ++y) {
            for (size_t x = 0; x < width; ++x) {
                out[index(x, y)] = content[y][x];
            }
        }
    }

    [[nodiscard]] Matrix add_horizontal(const Matrix& rowVec) const {
        if (rowVec.height != 1 || rowVec.width != width) {
            throw std::invalid_argument("Row matrix must have dimensions 1 x matrix_width.");
        }
        if (buf_.empty()) return Matrix(height, width);

        if constexpr (GpuBuffer<T>::supports_gpu) {
            if (GpuBuffer<T>::gpuAvailable() && (buf_.is_device_valid() || rowVec.buf_.is_device_valid())) {
                Matrix result = createOnDevice(height, width);
                GpuBackend::add_horizontal<T>(
                    buf_.device_read(), rowVec.buf_.device_read(), result.buf_.device_overwrite(),
                    height, width, L == MatrixLayout::RowMajor, T{ 1 }
                );
                return result;
            }
        }

        const auto& rhs = rowVec.buf_.host_read();
        Matrix result(*this);
        auto& out = result.buf_.host_write();
        auto row_indices = std::views::iota(size_t(0), height);
        std::for_each(std::execution::par_unseq, row_indices.begin(), row_indices.end(), [&](size_t y) {
            for (size_t x = 0; x < width; ++x) {
                out[result.index(x, y)] += rhs[x];
            }
            });
        return result;
    }

    [[nodiscard]] Matrix add_horizontal(const std::vector<T>& horizontalVec) const {
        if (horizontalVec.size() != width) {
            throw std::invalid_argument("Vector size must match matrix width.");
        }
        if (buf_.empty()) return Matrix(height, width);

        if constexpr (GpuBuffer<T>::supports_gpu) {
            if (buf_.is_device_valid()) {
                GpuBackend::DeviceBuffer<T> d_vec;
                d_vec.ensureCapacity(width);
                GpuBackend::copy_Host2Device(d_vec.get(), horizontalVec.data(), width * sizeof(T));

                Matrix result = createOnDevice(height, width);
                GpuBackend::add_horizontal<T>(
                    buf_.device_read(), d_vec.get(), result.buf_.device_overwrite(),
                    height, width, L == MatrixLayout::RowMajor, T{ 1 }
                );
                return result;
            }
        }

        Matrix result(*this);
        auto& out = result.buf_.host_write();
        auto row_indices = std::views::iota(size_t(0), height);
        std::for_each(std::execution::par_unseq, row_indices.begin(), row_indices.end(), [&](size_t y) {
            for (size_t x = 0; x < width; ++x) {
                out[result.index(x, y)] += horizontalVec[x];
            }
            });
        return result;
    }

    [[nodiscard]] Matrix subtract_horizontal(const Matrix& rowVec) const {
        if (rowVec.height != 1 || rowVec.width != width) {
            throw std::invalid_argument("Row matrix must have dimensions 1 x matrix_width.");
        }
        if (buf_.empty()) return Matrix(height, width);

        if constexpr (GpuBuffer<T>::supports_gpu) {
            if (GpuBuffer<T>::gpuAvailable() && (buf_.is_device_valid() || rowVec.buf_.is_device_valid())) {
                Matrix result = createOnDevice(height, width);
                GpuBackend::add_horizontal<T>(
                    buf_.device_read(), rowVec.buf_.device_read(), result.buf_.device_overwrite(),
                    height, width, L == MatrixLayout::RowMajor, static_cast<T>(-1)
                );
                return result;
            }
        }

        const auto& rhs = rowVec.buf_.host_read();
        Matrix result(*this);
        auto& out = result.buf_.host_write();
        auto row_indices = std::views::iota(size_t(0), height);
        std::for_each(std::execution::par_unseq, row_indices.begin(), row_indices.end(), [&](size_t y) {
            for (size_t x = 0; x < width; ++x) {
                out[result.index(x, y)] -= rhs[x];
            }
            });
        return result;
    }

    template<arithmetic U>
    [[nodiscard]] Matrix subtract_horizontal(const std::vector<U>& horizontalVec) const {
        if (horizontalVec.size() != width) {
            throw std::invalid_argument("Vector size must match matrix width.");
        }
        if (buf_.empty()) return Matrix(height, width);

        if constexpr (GpuBuffer<T>::supports_gpu && std::is_same_v<T, U>) {
            if (buf_.is_device_valid()) {
                GpuBackend::DeviceBuffer<T> d_vec;
                d_vec.ensureCapacity(width);
                GpuBackend::copy_Host2Device(d_vec.get(), horizontalVec.data(), width * sizeof(T));

                Matrix result = createOnDevice(height, width);
                GpuBackend::add_horizontal<T>(
                    buf_.device_read(), d_vec.get(), result.buf_.device_overwrite(),
                    height, width, L == MatrixLayout::RowMajor, static_cast<T>(-1)
                );
                return result;
            }
        }

        Matrix result(*this);
        auto& out = result.buf_.host_write();
        auto row_indices = std::views::iota(size_t(0), height);
        std::for_each(std::execution::par_unseq, row_indices.begin(), row_indices.end(), [&](size_t y) {
            for (size_t x = 0; x < width; ++x) {
                out[result.index(x, y)] -= static_cast<T>(horizontalVec[x]);
            }
            });
        return result;
    }

    [[nodiscard]] Matrix operator-(const Matrix& other) const {
        if (width != other.width || height != other.height) {
            throw std::invalid_argument("Matrix dimensions must match for subtraction.");
        }

        if constexpr (GpuBuffer<T>::supports_gpu) {
            if (GpuBuffer<T>::gpuAvailable() && (buf_.is_device_valid() || other.buf_.is_device_valid())) {
                Matrix result = createOnDevice(height, width);
                GpuBackend::subtract<T>(
                    buf_.device_read(), other.buf_.device_read(),
                    result.buf_.device_overwrite(), buf_.size()
                );
                return result;
            }
        }

        Matrix result(height, width);
        const auto& l = buf_.host_read();
        const auto& r = other.buf_.host_read();
        auto& out = result.buf_.host_overwrite();
        std::transform(std::execution::par_unseq, l.begin(), l.end(), r.begin(), out.begin(), std::minus<>{});
        return result;
    }

    [[nodiscard]] Matrix operator*(const T a) const {
        if constexpr (GpuBuffer<T>::supports_gpu) {
            if (buf_.is_device_valid()) {
                Matrix result = createOnDevice(height, width);
                GpuBackend::scale<T>(buf_.device_read(), a, result.buf_.device_overwrite(), buf_.size());
                return result;
            }
        }

        Matrix result(*this);
        auto& out = result.buf_.host_write();
        std::for_each(std::execution::par_unseq, out.begin(), out.end(), [a](T& v) {
            v *= a;
            });
        return result;
    }

    void sub_scaled_inplace(const Matrix& grad, T lr) {
        if (width != grad.width || height != grad.height) {
            throw std::invalid_argument("Matrix dimensions must match for in-place update.");
        }

        if constexpr (GpuBuffer<T>::supports_gpu) {
            if (GpuBuffer<T>::gpuAvailable() && (buf_.is_device_valid() || grad.buf_.is_device_valid())) {
                GpuBackend::axpy_subtract_inplace<T>(
                    buf_.device_write(), grad.buf_.device_read(), lr, buf_.size()
                );
                return;
            }
        }

        auto& data = buf_.host_write();
        const auto& rhs = grad.buf_.host_read();
        std::transform(std::execution::par_unseq, data.begin(), data.end(), rhs.begin(), data.begin(),
            [lr](T a, T b) { return a - lr * b; });
    }

    template<MatrixLayout L2>
    [[nodiscard]] Matrix operator*(const Matrix<T, L2>& m2) const {
        if (width != m2.get_height()) {
            throw std::invalid_argument("Matrix dimensions do not match for multiplication.");
        }

        constexpr size_t GPU_OPS_THRESHOLD = 128ULL * 128ULL * 128ULL;
        const size_t total_ops = height * width * m2.get_width();

        if constexpr (GpuBuffer<T>::supports_gpu) {
            if (GpuBuffer<T>::gpuAvailable() &&
                (buf_.is_device_valid() || m2.is_device_valid() || total_ops >= GPU_OPS_THRESHOLD)) {
                return multiply_gpu(m2);
            }
        }
        return multiply_cpu(m2);
    }

    template<MatrixLayout L2>
    [[nodiscard]] Matrix multiply_gpu(const Matrix<T, L2>& m2) const {
        const size_t m2_width = m2.get_width();
        Matrix result = createOnDevice(height, m2_width);
        GpuBackend::matmul<T>(
            buf_.device_read(), height, width, L == MatrixLayout::RowMajor,
            m2.buffer().device_read(), m2_width, L2 == MatrixLayout::RowMajor,
            result.buf_.device_overwrite(), L == MatrixLayout::RowMajor
        );
        return result;
    }

    template<MatrixLayout L2>
    [[nodiscard]] Matrix multiply_cpu(const Matrix<T, L2>& m2) const {
        const size_t m2_width = m2.get_width();
        Matrix result(height, m2_width);

        const auto& lhs = buf_.host_read();
        const auto& rhs = m2.buffer().host_read();
        auto& out = result.buf_.host_overwrite();

        if constexpr (L == MatrixLayout::RowMajor && L2 == MatrixLayout::RowMajor) {
            auto row_indices = std::views::iota(size_t(0), height);
            std::for_each(std::execution::par_unseq, row_indices.begin(), row_indices.end(), [&](size_t y) {
                for (size_t k = 0; k < width; ++k) {
                    const T r = lhs[index(k, y)];
                    for (size_t x = 0; x < m2_width; ++x) {
                        out[result.index(x, y)] += r * rhs[m2.index(x, k)];
                    }
                }
                });
        }
        else if constexpr (L == MatrixLayout::RowMajor && L2 == MatrixLayout::ColumnMajor) {
            auto row_indices = std::views::iota(size_t(0), height);
            std::for_each(std::execution::par_unseq, row_indices.begin(), row_indices.end(), [&](size_t y) {
                for (size_t x = 0; x < m2_width; ++x) {
                    T sum = T{ 0 };
                    for (size_t k = 0; k < width; ++k) {
                        sum += lhs[index(k, y)] * rhs[m2.index(x, k)];
                    }
                    out[result.index(x, y)] = sum;
                }
                });
        }
        else {
            auto col_indices = std::views::iota(size_t(0), m2_width);
            std::for_each(std::execution::par_unseq, col_indices.begin(), col_indices.end(), [&](size_t x) {
                for (size_t k = 0; k < width; ++k) {
                    const T r = rhs[m2.index(x, k)];
                    for (size_t y = 0; y < height; ++y) {
                        out[result.index(x, y)] += lhs[index(k, y)] * r;
                    }
                }
                });
        }

        return result;
    }

    template<typename Func>
    [[nodiscard]] Matrix apply(Func&& func) const {
        Matrix result(height, width);
        const auto& data = buf_.host_read();
        auto& out = result.buf_.host_overwrite();
        std::transform(std::execution::par_unseq, data.begin(), data.end(), out.begin(),
            [&](const T& val) {
                return static_cast<T>(func(val));
            });
        return result;
    }

    [[nodiscard]] Matrix apply_activation(GpuBackend::ActivationOp op) const {
        if constexpr (GpuBuffer<T>::supports_gpu) {
            if (buf_.is_device_valid()) {
                Matrix result = createOnDevice(height, width);
                GpuBackend::activation<T>(buf_.device_read(), result.buf_.device_overwrite(), buf_.size(), op);
                return result;
            }
        }

        return apply([op](T x) -> double {
            const double d = static_cast<double>(x);
            switch (op) {
            case GpuBackend::ActivationOp::ReLU:    return d > 0.0 ? d : 0.0;
            case GpuBackend::ActivationOp::Sigmoid: return 1.0 / (1.0 + std::exp(-d));
            case GpuBackend::ActivationOp::Tanh:    return std::tanh(d);
            case GpuBackend::ActivationOp::Linear:
            default:                                return d;
            }
            });
    }

    [[nodiscard]] Matrix apply_activation_derivative(GpuBackend::ActivationOp op) const {
        if constexpr (GpuBuffer<T>::supports_gpu) {
            if (buf_.is_device_valid()) {
                Matrix result = createOnDevice(height, width);
                GpuBackend::activation_deriv<T>(buf_.device_read(), result.buf_.device_overwrite(), buf_.size(), op);
                return result;
            }
        }

        return apply([op](T a) -> double {
            const double d = static_cast<double>(a);
            switch (op) {
            case GpuBackend::ActivationOp::ReLU:    return d > 0.0 ? 1.0 : 0.0;
            case GpuBackend::ActivationOp::Sigmoid: return d * (1.0 - d);
            case GpuBackend::ActivationOp::Tanh:    return 1.0 - d * d;
            case GpuBackend::ActivationOp::Linear:
            default:                                return 1.0;
            }
            });
    }

    [[nodiscard]] Matrix softmax_rows() const {
        if constexpr (GpuBuffer<T>::supports_gpu) {
            if (buf_.is_device_valid()) {
                Matrix result = createOnDevice(height, width);
                GpuBackend::softmax_rows<T>(
                    buf_.device_read(), result.buf_.device_overwrite(),
                    height, width, L == MatrixLayout::RowMajor
                );
                return result;
            }
        }

        Matrix result(height, width);
        const auto& in = buf_.host_read();
        auto& out = result.buf_.host_overwrite();

        for (size_t y = 0; y < height; ++y) {
            if (width == 0) continue;
            double maxVal = static_cast<double>(in[index(0, y)]);
            for (size_t x = 1; x < width; ++x) {
                maxVal = std::max(maxVal, static_cast<double>(in[index(x, y)]));
            }
            double sumExp = 0.0;
            for (size_t x = 0; x < width; ++x) {
                const double e = std::exp(static_cast<double>(in[index(x, y)]) - maxVal);
                out[result.index(x, y)] = static_cast<T>(e);
                sumExp += e;
            }
            for (size_t x = 0; x < width; ++x) {
                out[result.index(x, y)] = static_cast<T>(
                    static_cast<double>(out[result.index(x, y)]) / sumExp
                    );
            }
        }
        return result;
    }

    [[nodiscard]] Matrix hadamard(const Matrix& other) const {
        if (width != other.width || height != other.height) {
            throw std::invalid_argument("Matrix dimensions must match for Hadamard product.");
        }

        if constexpr (GpuBuffer<T>::supports_gpu) {
            if (GpuBuffer<T>::gpuAvailable() && (buf_.is_device_valid() || other.buf_.is_device_valid())) {
                Matrix result = createOnDevice(height, width);
                GpuBackend::hadamard<T>(
                    buf_.device_read(), other.buf_.device_read(),
                    result.buf_.device_overwrite(), buf_.size()
                );
                return result;
            }
        }

        Matrix result(height, width);
        const auto& l = buf_.host_read();
        const auto& r = other.buf_.host_read();
        auto& out = result.buf_.host_overwrite();
        std::transform(std::execution::par_unseq, l.begin(), l.end(), r.begin(), out.begin(), std::multiplies<>{});
        return result;
    }

    friend std::ostream& operator<<(std::ostream& os, const Matrix& matrix) {
        return os << matrix.toString();
    }

    [[nodiscard]] static Matrix identity(size_t n) {
        Matrix m(n, n);
        auto& out = m.buf_.host_overwrite();
        constexpr T one = static_cast<T>(1);
        for (size_t i = 0; i < n; ++i) {
            out[m.index(i, i)] = one;
        }
        return m;
    }

    std::string toString(size_t precision = DEFAULT_PRINT_PRECISION) const {
        const auto& data = buf_.host_read();
        std::ostringstream oss;
        oss << std::fixed << std::setprecision(precision);

        for (size_t y = 0; y < height; ++y) {
            for (size_t x = 0; x < width; ++x) {
                oss << std::setw(10) << data[index(x, y)] << "\t";
            }
            oss << "\n";
        }
        return oss.str();
    }

    void print(size_t precision = DEFAULT_PRINT_PRECISION) const {
        std::cout << toString(precision);
    }

    [[nodiscard]] std::span<const T> getRow(size_t row) const
        requires (L == MatrixLayout::RowMajor)
    {
        if (width == 0) return {};
        return { buf_.host_read().data() + index(0, row), width };
    }

    [[nodiscard]] std::span<T> getRow(size_t row)
        requires (L == MatrixLayout::RowMajor)
    {
        if (width == 0) return {};
        return { buf_.host_write().data() + index(0, row), width };
    }

    [[nodiscard]] std::vector<T> getCol(size_t col) const {
        const auto& data = buf_.host_read();
        std::vector<T> column(height);
        for (size_t y = 0; y < height; ++y) {
            column[y] = data[index(col, y)];
        }
        return column;
    }

    [[nodiscard]] std::vector<std::vector<T>> getCols(size_t begin, int end = -1) const {
        const size_t actual_end = (end < 0) ? width : static_cast<size_t>(end);
        if (begin > actual_end || actual_end > width) {
            throw std::out_of_range("Column range out of bounds.");
        }
        std::vector<std::vector<T>> content(actual_end - begin);
        for (size_t col = begin; col < actual_end; ++col) {
            content[col - begin] = getCol(col);
        }
        return content;
    }

    [[nodiscard]] std::vector<std::vector<T>> getCols2DVec(size_t begin, int end = -1) const {
        const size_t actual_end = (end < 0) ? width : static_cast<size_t>(end);
        if (begin > actual_end || actual_end > width) {
            throw std::out_of_range("Column range out of bounds.");
        }
        const size_t cols_count = actual_end - begin;
        std::vector<std::vector<T>> content(height, std::vector<T>(cols_count));
        const auto& data = buf_.host_read();
        for (size_t row = 0; row < height; ++row) {
            for (size_t col = begin; col < actual_end; ++col) {
                content[row][col - begin] = data[index(col, row)];
            }
        }
        return content;
    }

    void resize(size_t rows, size_t cols) {
        width = cols;
        height = rows;
        buf_.resize(rows * cols);
    }

    void fillRandom(int a, int b) {
        static std::random_device rd;
        thread_local std::mt19937 gen(rd());

        auto& data = buf_.host_overwrite();
        if constexpr (std::is_integral_v<T>) {
            std::uniform_int_distribution<T> dist(static_cast<T>(a), static_cast<T>(b));
            for (auto& val : data) val = dist(gen);
        }
        else {
            std::uniform_real_distribution<T> dist(static_cast<T>(a), static_cast<T>(b));
            for (auto& val : data) val = dist(gen);
        }
    }

    [[nodiscard]] const std::vector<T>& get_content() const {
        return buf_.host_read();
    }

    void set_content(std::vector<T> newContent) {
        if (newContent.size() != width * height) {
            throw std::invalid_argument("Size mismatch.");
        }
        buf_.set_host_data(std::move(newContent));
    }

    [[nodiscard]] Dimensions get_dimensions() const noexcept { return { width, height }; }
    [[nodiscard]] size_t get_width() const noexcept { return width; }
    [[nodiscard]] size_t get_height() const noexcept { return height; }

    [[nodiscard]] T get_value(size_t x, size_t y) const {
        return buf_.host_read()[index(x, y)];
    }

    void set_value(size_t x, size_t y, T value) {
        buf_.host_write()[index(x, y)] = value;
    }

    [[nodiscard]] Matrix<MeanType, L> mean_columns_matrix() const {
        if (height == 0 || width == 0) {
            return Matrix<MeanType, L>(1, width);
        }

        if constexpr (GpuBuffer<T>::supports_gpu && std::is_floating_point_v<T>) {
            if (buf_.is_device_valid()) {
                Matrix<T, L> result = createOnDevice(1, width);
                GpuBackend::mean_columns<T>(
                    buf_.device_read(), result.buf_.device_overwrite(),
                    height, width, L == MatrixLayout::RowMajor
                );
                return result;
            }
        }

        Matrix<MeanType, L> result(1, width);
        const auto& rhs = buf_.host_read();
        auto& lhs = result.buffer().host_overwrite();

        for (size_t y = 0; y < height; ++y) {
            for (size_t x = 0; x < width; ++x) {
                lhs[x] += static_cast<MeanType>(rhs[index(x, y)]);
            }
        }
        const MeanType invHeight = MeanType{ 1 } / static_cast<MeanType>(height);
        for (size_t x = 0; x < width; ++x) {
            lhs[x] *= invHeight;
        }
        return result;
    }

    [[nodiscard]] std::vector<double> getMeanColumns() const {
        if (height == 0 || width == 0) {
            return std::vector<double>(width, 0.0);
        }
        auto m = mean_columns_matrix();
        const auto& content = m.get_content();
        if constexpr (std::is_same_v<MeanType, double>) {
            return content;
        }
        else {
            std::vector<double> res(content.size());
            std::transform(content.begin(), content.end(), res.begin(),
                [](MeanType v) { return static_cast<double>(v); });
            return res;
        }
    }

    [[nodiscard]] double getGrandMean() const {
        if (buf_.empty()) return 0.0;
        double sum = 0.0;
        for (const auto& val : buf_.host_read()) {
            sum += static_cast<double>(val);
        }
        return sum / static_cast<double>(buf_.size());
    }

    [[nodiscard]] Matrix transposed() const {
        if constexpr (GpuBuffer<T>::supports_gpu) {
            if (buf_.is_device_valid()) {
                Matrix transposedM = createOnDevice(width, height);
                GpuBackend::transpose<T>(
                    buf_.device_read(), transposedM.buf_.device_overwrite(),
                    height, width, L == MatrixLayout::RowMajor
                );
                return transposedM;
            }
        }

        Matrix transposedM(width, height);
        auto row_indices = std::views::iota(size_t(0), height);
        auto& lhs = transposedM.buf_.host_overwrite();
        const auto& rhs = buf_.host_read();

        std::for_each(std::execution::par_unseq, row_indices.begin(), row_indices.end(), [&](size_t y) {
            for (size_t x = 0; x < width; ++x) {
                lhs[transposedM.index(y, x)] = rhs[index(x, y)];
            }
            });
        return transposedM;
    }
};