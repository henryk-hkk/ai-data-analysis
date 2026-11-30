#pragma once
#include <concepts>
#include <string>
template <typename T>
concept arithmetic = std::integral<T> || std::floating_point<T>;
template <typename T>
concept gpu_compatible = std::is_same_v<T, float> || std::is_same_v<T, double> || std::is_same_v<T, int>;
template <typename T>
concept file_parseable = arithmetic<T> || std::is_same_v<T, std::string> || std::is_same_v<T, char*>;