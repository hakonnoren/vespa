// Copyright Vespa.ai. Licensed under the terms of the Apache 2.0 license. See LICENSE in the project root.

#pragma once

#include <cstdint>

namespace search::attribute {

enum class DistanceMetric : uint8_t {
    Euclidean,
    Angular,
    GeoDegrees,
    InnerProduct,
    Hamming,
    PrenormalizedAngular,
    Dotproduct,
    RQAngular,       // 8-bit Rotational Quantization with Angular distance
    RQEuclidean,     // 8-bit Rotational Quantization with Euclidean distance
    RQDotproduct     // 8-bit Rotational Quantization with Dotproduct distance
};

}
