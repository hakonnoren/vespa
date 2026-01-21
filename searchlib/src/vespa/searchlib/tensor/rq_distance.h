// Copyright Vespa.ai. Licensed under the terms of the Apache 2.0 license. See LICENSE in the project root.

#pragma once

#include "distance_function_factory.h"
#include "rq/rq_metadata.h"
#include <memory>
#include <vector>

namespace search::tensor {

/**
 * Distance function for 8-bit Rotational Quantization using angular (cosine) distance.
 *
 * Expects pre-encoded vectors from Java side. Both query and document vectors
 * are stored as: [codes (D bytes)][metadata (16 bytes)]
 *
 * Estimates inner product from quantized vectors:
 *   ⟨q,x⟩ ≈ D·l_q·l_x + l_q·Δ_x·Σc(x) + l_x·Δ_q·Σc(q) + Δ_q·Δ_x·⟨c(q),c(x)⟩
 *
 * Then converts to angular distance:
 *   distance = 1 - cosine_similarity = 1 - ⟨q,x⟩/(||q||·||x||)
 */
class BoundRQAngularDistance : public BoundDistanceFunction {
public:
    /**
     * Create from pre-encoded query data.
     * @param query_codes Quantized codes (D elements)
     * @param query_meta Query metadata
     * @param dimension Vector dimension
     */
    BoundRQAngularDistance(std::vector<uint8_t> query_codes,
                           rq::RQMetadata query_meta,
                           uint32_t dimension);

    double calc(TypedCells rhs) const noexcept override;
    double calc_with_limit(TypedCells rhs, double limit) const noexcept override;
    double convert_threshold(double threshold) const noexcept override;
    double to_rawscore(double distance) const noexcept override;

private:
    double estimate_inner_product(const uint8_t* db_codes,
                                  const rq::RQMetadata* db_meta) const noexcept;

    std::vector<uint8_t> _query_codes;
    rq::RQMetadata _query_meta;
    uint32_t _dimension;
};

/**
 * Distance function for 8-bit Rotational Quantization using Euclidean distance.
 *
 * Uses the identity: ||q-x||² = ||q||² + ||x||² - 2⟨q,x⟩
 */
class BoundRQEuclideanDistance : public BoundDistanceFunction {
public:
    BoundRQEuclideanDistance(std::vector<uint8_t> query_codes,
                             rq::RQMetadata query_meta,
                             uint32_t dimension);

    double calc(TypedCells rhs) const noexcept override;
    double calc_with_limit(TypedCells rhs, double limit) const noexcept override;
    double convert_threshold(double threshold) const noexcept override;
    double to_rawscore(double distance) const noexcept override;

private:
    double estimate_inner_product(const uint8_t* db_codes,
                                  const rq::RQMetadata* db_meta) const noexcept;

    std::vector<uint8_t> _query_codes;
    rq::RQMetadata _query_meta;
    uint32_t _dimension;
};

/**
 * Distance function for 8-bit Rotational Quantization using inner product (MIPS).
 *
 * Returns negative inner product so that lower = better (more similar).
 */
class BoundRQDotproductDistance : public BoundDistanceFunction {
public:
    BoundRQDotproductDistance(std::vector<uint8_t> query_codes,
                              rq::RQMetadata query_meta,
                              uint32_t dimension);

    double calc(TypedCells rhs) const noexcept override;
    double calc_with_limit(TypedCells rhs, double limit) const noexcept override;
    double convert_threshold(double threshold) const noexcept override;
    double to_rawscore(double distance) const noexcept override;

private:
    double estimate_inner_product(const uint8_t* db_codes,
                                  const rq::RQMetadata* db_meta) const noexcept;

    std::vector<uint8_t> _query_codes;
    rq::RQMetadata _query_meta;
    uint32_t _dimension;
};

/**
 * Factory for RQ Angular distance functions.
 * Expects pre-encoded vectors (codes + metadata packed together).
 */
class RQAngularDistanceFunctionFactory : public DistanceFunctionFactory {
public:
    explicit RQAngularDistanceFunctionFactory(uint32_t dimension);
    BoundDistanceFunction::UP for_query_vector(TypedCells lhs) const override;
    BoundDistanceFunction::UP for_insertion_vector(TypedCells lhs) const override;

private:
    uint32_t _dimension;
};

/**
 * Factory for RQ Euclidean distance functions.
 */
class RQEuclideanDistanceFunctionFactory : public DistanceFunctionFactory {
public:
    explicit RQEuclideanDistanceFunctionFactory(uint32_t dimension);
    BoundDistanceFunction::UP for_query_vector(TypedCells lhs) const override;
    BoundDistanceFunction::UP for_insertion_vector(TypedCells lhs) const override;

private:
    uint32_t _dimension;
};

/**
 * Factory for RQ Dotproduct distance functions.
 */
class RQDotproductDistanceFunctionFactory : public DistanceFunctionFactory {
public:
    explicit RQDotproductDistanceFunctionFactory(uint32_t dimension);
    BoundDistanceFunction::UP for_query_vector(TypedCells lhs) const override;
    BoundDistanceFunction::UP for_insertion_vector(TypedCells lhs) const override;

private:
    uint32_t _dimension;
};

} // namespace search::tensor