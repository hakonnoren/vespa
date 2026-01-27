// Copyright Vespa.ai. Licensed under the terms of the Apache 2.0 license. See LICENSE in the project root.

#pragma once

#include <cstdint>

namespace search::tensor::rq {

/**
 * Metadata stored with each quantized vector (16 bytes).
 * This is appended after the quantized codes in storage.
 *
 * Storage format per vector: [codes (D bytes)][metadata (16 bytes)]
 *
 * The metadata enables accurate distance estimation from quantized codes:
 *   ⟨q,x⟩ ≈ D·l_q·l_x + l_q·Δ_x·Σc(x) + l_x·Δ_q·Σc(q) + Δ_q·Δ_x·⟨c(q),c(x)⟩
 */
struct RQMetadata {
    float l_x;          // Midpoint value: min + 128*delta
    float delta_x;      // Step size = (max - min) / 255
    float norm_sq;      // Original squared norm ||x||²
    int32_t code_sum;   // Sum of all codes Σc(x)_i for fast IP computation

    RQMetadata() noexcept : l_x(0), delta_x(0), norm_sq(0), code_sum(0) {}
    RQMetadata(float l, float d, float n, int32_t s) noexcept
        : l_x(l), delta_x(d), norm_sq(n), code_sum(s) {}
};

static_assert(sizeof(RQMetadata) == 16, "RQMetadata must be 16 bytes");

} // namespace search::tensor::rq
