#pragma once

#include "Dataset.h"
#include "ObjectFNN.h"
#include <conio.h>
#include <string>
#include <fstream>
#include <sstream>
#include <direct.h>
#include <stdexcept>
#include <charconv>
#include <string_view>
#include <cstddef>
#include <cstring>
#include <ctime>
#include <iomanip>
#include <io.h>

class FileManager {
public:
    static std::string loadFile(const std::string& filePath) {
        std::ifstream file(filePath, std::ios::binary | std::ios::ate);
        if (!file)
            throw std::invalid_argument("Provided file is incorrect: " + filePath);

        const std::streampos size = file.tellg();
        if (size <= 0)
            throw std::invalid_argument("Provided file has invalid size: " + std::to_string(size));

        std::string buffer(static_cast<std::size_t>(size), '\0');
        file.seekg(0, std::ios::beg);
        file.read(buffer.data(), size);
        buffer.resize(static_cast<std::size_t>(file.gcount()));
        return buffer;
    }

    template<gpu_compatible T>
    [[nodiscard]] static Matrix<T, MatrixLayout::RowMajor> parseCSV(std::string_view fileData, char separator = ',', bool hasHeader = true) noexcept {
        const char* ptr = fileData.data();
        const char* end = ptr + fileData.size();

        if (ptr == end)
            return Matrix<T, MatrixLayout::RowMajor>(0, 0);

        const char* first_nl = static_cast<const char*>(std::memchr(ptr, '\n', end - ptr));
        const char* first_end = first_nl ? first_nl : end;
        size_t cols = 1 + static_cast<std::size_t>(std::count(ptr, first_end, separator));

        if (hasHeader) {
            ptr = first_nl ? first_nl + 1 : end;
        }
        size_t capacity_rows = static_cast<size_t>(std::count(ptr, end, '\n'))
            + (ptr < end && *(end - 1) != '\n' ? 1 : 0);

        std::vector<const char*> new_lines(capacity_rows);
        std::vector<const char*> line_ends(capacity_rows);

        size_t row{};
        new_lines[0] = ptr;

        while (ptr < end) {
            // seek line ending
            const char* line_end = static_cast<const char*>(std::memchr(ptr, '\n', end - ptr));
            const char* next_line = line_end ? line_end + 1 : end;

            // if the current line is last
            if (!line_end) line_end = end;
            // CRLF
            if (line_end > ptr && *(line_end - 1) == '\r') --line_end;

            // skipping empty line
            if (ptr == line_end) {
                ptr = next_line;
                //row++;
                continue;
            }

            if (row >= capacity_rows) {
                capacity_rows = row + 1;
                new_lines.resize(capacity_rows);
                line_ends.resize(capacity_rows);
            }

            line_ends[row] = line_end;
            if (row < capacity_rows - 1) new_lines[row + 1] = next_line;
            ptr = next_line;
            ++row;
        }
        if (row + 1 < capacity_rows) {
            capacity_rows = row + 1;
            new_lines.resize(capacity_rows);
            line_ends.resize(capacity_rows);
        }

        std::vector<T> content(capacity_rows * cols);

        auto row_indices = std::views::iota(size_t(0), capacity_rows);
        std::for_each(std::execution::par_unseq, row_indices.begin(), row_indices.end(), [&](size_t row) {
            const char* cell_start = new_lines[row];
            size_t col{};
            const char* line_end = line_ends[row];
            while (col < cols) {
                const char* sep = static_cast<const char*>(
                    std::memchr(cell_start, separator, line_end - cell_start)
                    );
                const char* cell_end = (sep && col < cols - 1) ? sep : line_end;

                while (cell_start < cell_end && (*cell_start == ' ' || *cell_start == '\t')) {
                    ++cell_start;
                }

                if (cell_start < cell_end && *cell_start == '"') ++cell_start;
                if (cell_end > cell_start && *(cell_end - 1) == '"') --cell_end;

                T value{};
                auto [p, ec] = std::from_chars(cell_start, cell_end, value);
                if (ec != std::errc{})
                    std::cerr << "Parse error at (" << row << "," << col << "): ["
                    << std::string_view(cell_start, cell_end - cell_start) << "]\n";

                content[col + row * cols] = value;
                ++col;

                if (!sep) break;
                cell_start = sep + 1;
            }

            while (col < cols) {
                content[col + row * cols] = T{ 0 };
                ++col;
            }
            });

        return Matrix<T, MatrixLayout::RowMajor>(capacity_rows, cols, content);
    }

    template<std::floating_point T>
    static Dataset<T> getMnistDatasetFromCSV(const std::string& filePath, char separator = ',', bool hasHeader = true) {
        Dataset<T> dataset;
        
        std::string file = loadFile(filePath);

        Matrix<T> mat = parseCSV<T>(file, separator, hasHeader);

        std::vector<T> desiredDigits = mat.getCol(0);

        dataset.desiredOutputVector.resize(desiredDigits.size());
        for (size_t i = 0; i < desiredDigits.size(); i++) {
            dataset.desiredOutputVector[i].resize(10);
            dataset.desiredOutputVector[i] = mfuncs::convertDigitToOutputVector<T>(desiredDigits[i]);
        }
        
        mat *= (1 / 255.f);

        dataset.inputVector = mat.getColsMatrix(1);

        return dataset;
    }

    static std::vector<double> getInputVectorFrom28x28BMP(const std::string& filePath) {
        std::vector<double> inputVec;
        inputVec.reserve(784); //28 * 28
        std::ifstream file;

        file.open(filePath, std::ios::in | std::ios::binary);

        uint32_t dataOffset{};
        file.seekg(10);
        file.read(reinterpret_cast<char*>(&dataOffset), 4);
        file.seekg(dataOffset);
        //file header + information

        int rowSize = ((24 * 28 + 31) / 32) * 4;
        int padding = rowSize - 28 * 3;

        for (int y{27}; y >= 0; y--) {
            for (int x{}; x < 28; x++) {
                unsigned char r{}, g{}, b{};
                file.read(reinterpret_cast<char*>(&b), 1);
                file.read(reinterpret_cast<char*>(&g), 1);
                file.read(reinterpret_cast<char*>(&r), 1);

                double gray = (r + g + b) / 3.0;

                double mnistPixel = gray;

                inputVec.push_back(mnistPixel);
            }
            file.ignore(padding);
        }
        return inputVec;
    }
    template<arithmetic T>
    static void SaveDatasetToCSV(const Dataset<T> &dataset, const std::string& filePath) {
        std::ofstream file(filePath);
        for (size_t i{}; i < dataset.inputVector.size(); i++) {
            file << mfuncs::convertOutputVectorToDigit(dataset.desiredOutputVector[i]) << ",";
            for (size_t inputPixel{}; inputPixel < dataset.inputVector[i].size(); inputPixel++) {
                file << dataset.inputVector[i][inputPixel] << ",";
            }
            file << "\n";
        }
        file.close();
    }
    static void saveObjectFNN(const ObjectFNN<double>& fnn, std::string savePath) {
        std::tm time = getLocalTime();
        size_t layerCount = fnn.layers.size();
        std::ostringstream oss;
        oss << "/neural_network_" << std::put_time(&time, "%Y-%m-%d_%H-%M-%S");
        savePath += oss.str();

        int status = _mkdir(savePath.c_str());
        if (status != 0) {
            std::cout << "saving failed!";
            return;
        }
        saveFNNInputLayerToCSV(fnn.layers[0], savePath + "/layer0");
        for (size_t i{1}; i < layerCount; i++) {
            saveFNNLayerToCSV(fnn.layers[i], savePath + "/layer" + std::to_string(i));
        }
        saveFNNActivationFunctionsToCSV(fnn, savePath);
    }
    static ObjectFNN<double> loadObjectFNN(std::string loadPath) {
        ObjectFNN<double> fnn;
        //add load path validation
        int fileCount = getFolderFileCount(loadPath);
        
        std::ifstream inputLayer(loadPath + "/layer0_input.csv");
        std::string inputLayerSizeStr;
        std::getline(inputLayer, inputLayerSizeStr);
        size_t inputLayerSize = stoi(inputLayerSizeStr);
        fnn.addInputLayer(inputLayerSize);
        inputLayer.close();

        fileCount -= 2;//ommiting the input layer file and activation functions files
        size_t layerCount = static_cast<size_t>(fileCount / 2) + 1;

        auto funcs = getActivationFunctions(loadPath + "/functions.csv");
        fnn.setLayerActivationFunction(0, funcs[0]);
        for (size_t i{ 1 }; i < layerCount; i++) {
            auto lV = getObjectFNNLayerVectors(loadPath + "/layer" + std::to_string(i));
            size_t neuronCount = lV.biases.size();
            if (i == layerCount - 1) fnn.addOutputLayer(neuronCount);
            else fnn.addLayer(neuronCount);
            fnn.layers[i]->weights = lV.weights;
            for (size_t j{}; j < neuronCount; j++)
                fnn.layers[i]->neurons[j]->bias = lV.biases[j];
            fnn.setLayerActivationFunction(i, funcs[i]);
        }

        return fnn;
    }
private:
    static void saveFNNLayerToCSV(const std::unique_ptr<FNNLayer<double>>& layer, const std::string& filePath) {
        LayerVectors lV = layer->getLayerVectors();
        std::ofstream weights(filePath + "_weights.csv"), biases(filePath + "_biases.csv");
        bool firstLineFlag = true;
        for (size_t neuron = 0; neuron < lV.weights.size(); ++neuron) {
            if (neuron > 0) {
                biases << ",";
                weights << "\n";
            }
            biases << lV.biases[neuron];

            for (size_t prev = 0; prev < lV.weights[neuron].size(); ++prev) {
                if (prev > 0) weights << ",";
                weights << lV.weights[neuron][prev];
            }
        }
        weights.close();
        biases.close();
    }
    static void saveFNNInputLayerToCSV(const std::unique_ptr<FNNLayer<double>>& inputLayer, const std::string& filePath) {
        std::ofstream input(filePath + "_input.csv");
        input << inputLayer->neuronCount;
        input.close();
        return;
    }
    static void saveFNNActivationFunctionsToCSV(const ObjectFNN<double>& fnn, const std::string& savePath) {
        std::ofstream functions(savePath + "/functions.csv");
        for (size_t layer{}; layer < fnn.layers.size(); layer++) {
            functions << static_cast<int>(fnn.layers[layer]->activationFunc) << ",";
        }
        functions.close();
    }
protected:
    static LayerVectors<double> getObjectFNNLayerVectors(const std::string& filePath) {
        std::string line, cell;

        std::vector<double> biases;
        std::vector<std::vector<double>> weights;

        std::ifstream layerBiasFile(filePath + "_biases.csv");
        std::getline(layerBiasFile, line);
        std::stringstream ss(line);

        while (std::getline(ss, cell, ','))
            biases.push_back(std::stod(cell));

        layerBiasFile.close();

        std::vector<double> row;
        std::ifstream layerWeightsFile(filePath + "_weights.csv");
        while (std::getline(layerWeightsFile, line)) {
            std::stringstream ss(line);
            while (std::getline(ss, cell, ','))
                row.push_back(std::stod(cell));
            weights.push_back(row);
            row.clear();
        }
        layerWeightsFile.close();

        LayerVectors lV{ weights, biases };
        return lV;

    }

    static std::vector<AFunc> getActivationFunctions(const std::string& filePath) {
        std::ifstream activationFunctionsFile(filePath);
        std::string line, cell;
        std::vector<AFunc> activationFunctions;
        while (std::getline(activationFunctionsFile, line)) { //file should only contain one line anyway
            std::stringstream ss(line);
            while (std::getline(ss, cell, ','))
                activationFunctions.push_back(static_cast<AFunc>(std::stoi(cell)));
        }
        return activationFunctions;
    }

    static std::tm getLocalTime() {
        std::time_t t = std::time(nullptr);
        std::tm time{};
        localtime_s(&time, &t);
        return time;
    }
    static int getFolderFileCount(const std::string& path) {
        _finddata_t data;
        intptr_t handle = _findfirst((path + "\\*").c_str(), &data);
        int count = (handle != -1);

        while (_findnext(handle, &data) == 0)
            ++count;

        _findclose(handle);
        return count - 2;
    }
};

