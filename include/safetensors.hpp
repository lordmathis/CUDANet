// SPDX-License-Identifier: MIT

// Adapted from https://github.com/carsonpo/safetensors.cpp
// (libtorch dependency replaced with CUDANet)

// MIT License

// Copyright (c) 2024 Carson Poole
// Copyright (c) 2026 Matúš Námešný

// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:

// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.

// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#ifndef SAFETENSORS_HPP
#define SAFETENSORS_HPP

// Arbitrary but reasonable limits; change them if you so desire.
#define SAFETENSORS_MAX_DIM           8
#define SAFETENSORS_MAX_TENSORS       2048
#define SAFETENSORS_MAX_FILE_SIZE     (2ULL << 40)  // 2 TiB
#define SAFETENSORS_MAX_STRING_SIZE   2048
#define SAFETENSORS_MAX_METADATA_SIZE 8192

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <algorithm>
#include <array>
#include <cstring>
#include <fstream>
#include <string>
#include <unordered_map>
#include <vector>

#include "tensor.hpp"

namespace CUDANet::safetensors {

// Exception class
class SafetensorsException : public std::runtime_error {
  public:
    explicit SafetensorsException(const std::string& message)
        : std::runtime_error(message) {}
};

// Struct definitions
struct TensorInfo {
    std::string           dtype;
    std::vector<int64_t>  shape;
    std::array<size_t, 2> data_offsets;
};

struct TensorData {
    CUDANet::Shape shape;
    CUDANet::DType dtype;
    std::vector<char> data;
};

// Function declarations
inline CUDANet::DType get_cudanet_dtype(const std::string& dtype_str);
inline std::string    get_safetensors_dtype(CUDANet::DType dtype);
inline void
validate_string_length(const std::string& str, const std::string& context);

// Class definitions
class SimpleJSONParser {
  private:
    const char* json;
    size_t      pos;

    inline void skipWhitespace() {
        while (json[pos] == ' ' || json[pos] == '\n' || json[pos] == '\r' ||
               json[pos] == '\t')
            pos++;
    }

    inline std::string parseString() {
        std::string result;
        pos++;  // Skip opening quote
        while (json[pos] != '"') {
            if (json[pos] == '\\') {
                pos++;
                if (json[pos] == 'u') {
                    // Handle Unicode escape (simplified)
                    pos += 4;
                }
            }
            result += json[pos++];
        }
        pos++;  // Skip closing quote
        return result;
    }

    inline std::vector<int64_t> parseArray() {
        std::vector<int64_t> result;
        pos++;  // Skip opening bracket
        while (json[pos] != ']') {
            skipWhitespace();
            size_t num_start = pos;
            while (std::isdigit(json[pos])) pos++;
            result.push_back(
                std::stoll(std::string(json + num_start, pos - num_start))
            );
            skipWhitespace();
            if (json[pos] == ',') pos++;
        }
        pos++;  // Skip closing bracket
        return result;
    }

    inline std::array<size_t, 2> parseDataOffsets() {
        std::array<size_t, 2> result;
        pos++;  // Skip opening bracket
        skipWhitespace();
        size_t num_start = pos;
        while (std::isdigit(json[pos])) pos++;
        result[0] = std::stoull(std::string(json + num_start, pos - num_start));
        skipWhitespace();
        pos++;  // Skip comma
        skipWhitespace();
        num_start = pos;
        while (std::isdigit(json[pos])) pos++;
        result[1] = std::stoull(std::string(json + num_start, pos - num_start));
        skipWhitespace();
        pos++;  // Skip closing bracket
        return result;
    }

    inline TensorInfo parseTensorInfo() {
        TensorInfo info;
        pos++;  // Skip opening brace
        while (json[pos] != '}') {
            skipWhitespace();
            std::string key = parseString();
            skipWhitespace();
            pos++;  // Skip colon
            skipWhitespace();
            if (key == "dtype") {
                info.dtype = parseString();
            } else if (key == "shape") {
                info.shape = parseArray();
            } else if (key == "data_offsets") {
                info.data_offsets = parseDataOffsets();
            } else {
                // Skip unknown fields
                while (json[pos] != ',' && json[pos] != '}') pos++;
            }
            skipWhitespace();
            if (json[pos] == ',') pos++;
        }
        pos++;  // Skip closing brace
        return info;
    }

  public:
    inline SimpleJSONParser(const char* json_str) : json(json_str), pos(0) {}

    inline std::unordered_map<std::string, TensorInfo> parse() {
        std::unordered_map<std::string, TensorInfo> result;
        skipWhitespace();
        if (json[pos++] != '{') throw SafetensorsException("Expected object");
        while (json[pos] != '}') {
            skipWhitespace();
            std::string key = parseString();
            skipWhitespace();
            pos++;  // Skip colon
            skipWhitespace();
            if (key != "__metadata__") {
                result[key] = parseTensorInfo();
            } else {
                // Skip metadata
                while (json[pos] != ',' && json[pos] != '}') pos++;
            }
            skipWhitespace();
            if (json[pos] == ',') pos++;
        }
        return result;
    }
};

// Function implementations
inline CUDANet::DType get_cudanet_dtype(const std::string& dtype_str) {
    static const std::unordered_map<std::string, CUDANet::DType> dtype_map = {
        {"F32", CUDANet::DType::FLOAT32},
        {"I64", CUDANet::DType::INT64}

    };

    auto it = dtype_map.find(dtype_str);
    if (it != dtype_map.end()) {
        return it->second;
    }
    throw SafetensorsException("Unsupported dtype: " + dtype_str);
}

inline std::string get_safetensors_dtype(CUDANet::DType dtype) {
    static const std::unordered_map<CUDANet::DType, std::string> dtype_map = {
        {CUDANet::DType::FLOAT32, "F32"},
        {CUDANet::DType::INT64, "I64"}
    };

    auto it = dtype_map.find(dtype);
    if (it != dtype_map.end()) {
        return it->second;
    }
    throw SafetensorsException("Unsupported dtype");
}

inline std::unordered_map<std::string, TensorInfo>
parse_safetensors_header_info(const char* data, size_t size) {
    if (size < 8) throw SafetensorsException("Invalid file size");

    uint64_t header_size;
    std::memcpy(&header_size, data, sizeof(uint64_t));

    if (8 + header_size > size)
        throw SafetensorsException("Invalid header size");

    SimpleJSONParser parser(data + 8);
    return parser.parse();
}

inline void
validate_string_length(const std::string& str, const std::string& context) {
    if (str.length() > SAFETENSORS_MAX_STRING_SIZE) {
        throw SafetensorsException(context + " exceeds maximum allowed length");
    }
}

inline std::unordered_map<std::string, TensorData>
load_safetensors(const std::string& filename) {
    int fd = open(filename.c_str(), O_RDONLY);
    if (fd == -1) {
        throw SafetensorsException("Failed to open file: " + filename);
    }

    struct stat sb;
    if (fstat(fd, &sb) == -1) {
        close(fd);
        throw SafetensorsException("Failed to get file size");
    }
    size_t file_size = sb.st_size;

    if (file_size > SAFETENSORS_MAX_FILE_SIZE) {
        close(fd);
        throw SafetensorsException("File size exceeds maximum allowed size");
    }

    void* mapped_file = mmap(nullptr, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (mapped_file == MAP_FAILED) {
        close(fd);
        throw SafetensorsException("Failed to memory map file");
    }

    try {
        uint64_t header_size;
        std::memcpy(&header_size, mapped_file, sizeof(uint64_t));

        if (8 + header_size > file_size)
            throw SafetensorsException("Invalid header size");

        auto tensor_infos = parse_safetensors_header_info(
            static_cast<char*>(mapped_file), file_size
        );

        if (tensor_infos.size() > SAFETENSORS_MAX_TENSORS) {
            throw SafetensorsException(
                "Number of tensors exceeds maximum allowed"
            );
        }

        std::unordered_map<std::string, TensorData> tensors;
        char* data_start = static_cast<char*>(mapped_file) + 8 + header_size;

        for (const auto& [name, info] : tensor_infos) {
            validate_string_length(name, "Tensor name");

            if (info.data_offsets[0] > info.data_offsets[1]) {
                throw SafetensorsException(
                    "Invalid tensor data offsets"
                );
            }

            if (info.shape.size() > SAFETENSORS_MAX_DIM) {
                throw SafetensorsException(
                    "Tensor dimension exceeds maximum allowed"
                );
            }

            std::vector<size_t> shape_vec;
            shape_vec.reserve(info.shape.size());
            for (size_t i = 0; i < info.shape.size(); i++) {
                auto elm = info.shape[i];
                if (elm > std::numeric_limits<size_t>::max() || elm < 0) {
                    throw SafetensorsException(
                        "Invalid vector shape dimension"
                    );
                }
                shape_vec.push_back((size_t) elm);
            }

            CUDANet::DType dtype = get_cudanet_dtype(info.dtype);
            CUDANet::Shape tensor_shape = CUDANet::Shape{shape_vec};

            if (data_start + info.data_offsets[1] > (char *) mapped_file + file_size) {
                throw SafetensorsException("Tensor data exceeds file lenght");
            }

            auto tensor_data = TensorData{
                tensor_shape,
                dtype,
                std::vector<char>(data_start + info.data_offsets[0], data_start + info.data_offsets[1])
            };

            tensors[name] = tensor_data;
        }

        munmap(mapped_file, file_size);
        close(fd);

        return tensors;
    } catch (...) {
        munmap(mapped_file, file_size);
        close(fd);
        throw;
    }
}

}  // namespace CUDANet::safetensors

#endif  // SAFETENSORS_HPP