// Copyright Vespa.ai. Licensed under the terms of the Apache 2.0 license. See LICENSE in the project root.

#include "rq_distance.h"
#include <algorithm>
#include <cmath>

using vespalib::eval::TypedCells;

namespace search::tensor {

namespace {

/**
 * Compute dot product of two uint8 vectors.
 * TODO: Move to hwaccelerated for SIMD optimization.
 */
int64_t dot_product_u8(const uint8_t* a, const uint8_t* b, size_t size) noexcept {
    int64_t sum = 0;
    for (size_t i = 0; i < size; ++i) {
        sum += static_cast<int64_t>(a[i]) * b[i];
    }
    return sum;
}

/**
 * Extract codes and metadata from a quantized vector stored as TypedCells.
 * The storage format is: [codes (D bytes)][metadata (16 bytes)]
 */
void extract_rq_data(TypedCells rhs, uint32_t dimension,
                     const uint8_t*& codes, const rq::RQMetadata*& meta) noexcept {
    // The data is stored as int8/uint8, so we interpret it directly
    codes = static_cast<const uint8_t*>(rhs.data);
    meta = reinterpret_cast<const rq::RQMetadata*>(codes + dimension);
}

/**
 * Extract pre-encoded query data from TypedCells.
 * Returns codes vector and metadata.
 */
void extract_query_data(TypedCells lhs, uint32_t dimension,
                        std::vector<uint8_t>& codes, rq::RQMetadata& meta) {
    const uint8_t* data = static_cast<const uint8_t*>(lhs.data);
    codes.assign(data, data + dimension);
    const auto* meta_ptr = reinterpret_cast<const rq::RQMetadata*>(data + dimension);
    meta = *meta_ptr;
}

} // anonymous namespace

// ============== BoundRQAngularDistance ==============

BoundRQAngularDistance::BoundRQAngularDistance(std::vector<uint8_t> query_codes,
                                               rq::RQMetadata query_meta,
                                               uint32_t dimension)
    : _query_codes(std::move(query_codes)),
      _query_meta(query_meta),
      _dimension(dimension)
{
}

double
BoundRQAngularDistance::estimate_inner_product(const uint8_t* db_codes,
                                               const rq::RQMetadata* db_meta) const noexcept
{
    // ⟨q,x⟩ ≈ D·l_q·l_x + l_q·Δ_x·Σc(x) + l_x·Δ_q·Σc(q) + Δ_q·Δ_x·⟨c(q),c(x)⟩
    double term1 = static_cast<double>(_dimension) * _query_meta.l_x * db_meta->l_x;
    double term2 = _query_meta.l_x * db_meta->delta_x * db_meta->code_sum;
    double term3 = db_meta->l_x * _query_meta.delta_x * _query_meta.code_sum;

    int64_t dot = dot_product_u8(_query_codes.data(), db_codes, _dimension);
    double term4 = _query_meta.delta_x * db_meta->delta_x * static_cast<double>(dot);

    return term1 + term2 + term3 + term4;
}

double
BoundRQAngularDistance::calc(TypedCells rhs) const noexcept
{
    const uint8_t* db_codes;
    const rq::RQMetadata* db_meta;
    extract_rq_data(rhs, _dimension, db_codes, db_meta);

    double ip = estimate_inner_product(db_codes, db_meta);

    // Angular distance = 1 - cosine_similarity
    double denom = std::sqrt(_query_meta.norm_sq * db_meta->norm_sq);
    if (denom <= 0.0) {
        return 1.0;  // Undefined, return middle distance
    }
    double cosine = ip / denom;
    cosine = std::clamp(cosine, -1.0, 1.0);  // Clamp for numerical stability
    return 1.0 - cosine;  // Range [0, 2]
}

double
BoundRQAngularDistance::calc_with_limit(TypedCells rhs, double) const noexcept
{
    return calc(rhs);  // No early termination optimization for now
}

double
BoundRQAngularDistance::convert_threshold(double threshold) const noexcept
{
    // Angular distance threshold is used directly
    return threshold;
}

double
BoundRQAngularDistance::to_rawscore(double distance) const noexcept
{
    // Convert angular distance to rawscore
    // rawscore = 1 / (1 + angular_distance_in_radians)
    double cosine_similarity = 1.0 - distance;
    cosine_similarity = std::clamp(cosine_similarity, -1.0, 1.0);
    double angle_distance = std::acos(cosine_similarity);  // [0, pi]
    return 1.0 / (1.0 + angle_distance);
}

// ============== BoundRQEuclideanDistance ==============

BoundRQEuclideanDistance::BoundRQEuclideanDistance(std::vector<uint8_t> query_codes,
                                                   rq::RQMetadata query_meta,
                                                   uint32_t dimension)
    : _query_codes(std::move(query_codes)),
      _query_meta(query_meta),
      _dimension(dimension)
{
}

double
BoundRQEuclideanDistance::estimate_inner_product(const uint8_t* db_codes,
                                                 const rq::RQMetadata* db_meta) const noexcept
{
    double term1 = static_cast<double>(_dimension) * _query_meta.l_x * db_meta->l_x;
    double term2 = _query_meta.l_x * db_meta->delta_x * db_meta->code_sum;
    double term3 = db_meta->l_x * _query_meta.delta_x * _query_meta.code_sum;

    int64_t dot = dot_product_u8(_query_codes.data(), db_codes, _dimension);
    double term4 = _query_meta.delta_x * db_meta->delta_x * static_cast<double>(dot);

    return term1 + term2 + term3 + term4;
}

double
BoundRQEuclideanDistance::calc(TypedCells rhs) const noexcept
{
    const uint8_t* db_codes;
    const rq::RQMetadata* db_meta;
    extract_rq_data(rhs, _dimension, db_codes, db_meta);

    double ip = estimate_inner_product(db_codes, db_meta);

    // ||q-x||² = ||q||² + ||x||² - 2⟨q,x⟩
    double squared_dist = _query_meta.norm_sq + db_meta->norm_sq - 2.0 * ip;
    return std::max(0.0, squared_dist);  // Ensure non-negative
}

double
BoundRQEuclideanDistance::calc_with_limit(TypedCells rhs, double) const noexcept
{
    return calc(rhs);  // No early termination optimization for now
}

double
BoundRQEuclideanDistance::convert_threshold(double threshold) const noexcept
{
    // Euclidean threshold in external units (distance) -> internal (squared distance)
    return threshold * threshold;
}

double
BoundRQEuclideanDistance::to_rawscore(double distance) const noexcept
{
    // distance is squared Euclidean distance
    double d = std::sqrt(distance);
    return 1.0 / (1.0 + d);
}

// ============== BoundRQDotproductDistance ==============

BoundRQDotproductDistance::BoundRQDotproductDistance(std::vector<uint8_t> query_codes,
                                                     rq::RQMetadata query_meta,
                                                     uint32_t dimension)
    : _query_codes(std::move(query_codes)),
      _query_meta(query_meta),
      _dimension(dimension)
{
}

double
BoundRQDotproductDistance::estimate_inner_product(const uint8_t* db_codes,
                                                  const rq::RQMetadata* db_meta) const noexcept
{
    double term1 = static_cast<double>(_dimension) * _query_meta.l_x * db_meta->l_x;
    double term2 = _query_meta.l_x * db_meta->delta_x * db_meta->code_sum;
    double term3 = db_meta->l_x * _query_meta.delta_x * _query_meta.code_sum;

    int64_t dot = dot_product_u8(_query_codes.data(), db_codes, _dimension);
    double term4 = _query_meta.delta_x * db_meta->delta_x * static_cast<double>(dot);

    return term1 + term2 + term3 + term4;
}

double
BoundRQDotproductDistance::calc(TypedCells rhs) const noexcept
{
    const uint8_t* db_codes;
    const rq::RQMetadata* db_meta;
    extract_rq_data(rhs, _dimension, db_codes, db_meta);

    double ip = estimate_inner_product(db_codes, db_meta);

    // Return negative inner product (lower = better, so higher IP = lower distance)
    return -ip;
}

double
BoundRQDotproductDistance::calc_with_limit(TypedCells rhs, double) const noexcept
{
    return calc(rhs);  // No early termination optimization for now
}

double
BoundRQDotproductDistance::convert_threshold(double threshold) const noexcept
{
    // Threshold is on negative IP, so negate
    return -threshold;
}

double
BoundRQDotproductDistance::to_rawscore(double distance) const noexcept
{
    // distance is negative inner product
    double ip = -distance;
    // Scale to [0, 1] range - this matches Vespa's MIPS distance handling
    if (ip < 0) {
        return 1.0 / (1.0 - ip);
    } else {
        return 1.0 + ip;
    }
}

// ============== Factories ==============

RQAngularDistanceFunctionFactory::RQAngularDistanceFunctionFactory(uint32_t dimension)
    : _dimension(dimension)
{
}

BoundDistanceFunction::UP
RQAngularDistanceFunctionFactory::for_query_vector(TypedCells lhs) const
{
    std::vector<uint8_t> codes;
    rq::RQMetadata meta;
    extract_query_data(lhs, _dimension, codes, meta);
    return std::make_unique<BoundRQAngularDistance>(std::move(codes), meta, _dimension);
}

BoundDistanceFunction::UP
RQAngularDistanceFunctionFactory::for_insertion_vector(TypedCells lhs) const
{
    return for_query_vector(lhs);
}

RQEuclideanDistanceFunctionFactory::RQEuclideanDistanceFunctionFactory(uint32_t dimension)
    : _dimension(dimension)
{
}

BoundDistanceFunction::UP
RQEuclideanDistanceFunctionFactory::for_query_vector(TypedCells lhs) const
{
    std::vector<uint8_t> codes;
    rq::RQMetadata meta;
    extract_query_data(lhs, _dimension, codes, meta);
    return std::make_unique<BoundRQEuclideanDistance>(std::move(codes), meta, _dimension);
}

BoundDistanceFunction::UP
RQEuclideanDistanceFunctionFactory::for_insertion_vector(TypedCells lhs) const
{
    return for_query_vector(lhs);
}

RQDotproductDistanceFunctionFactory::RQDotproductDistanceFunctionFactory(uint32_t dimension)
    : _dimension(dimension)
{
}

BoundDistanceFunction::UP
RQDotproductDistanceFunctionFactory::for_query_vector(TypedCells lhs) const
{
    std::vector<uint8_t> codes;
    rq::RQMetadata meta;
    extract_query_data(lhs, _dimension, codes, meta);
    return std::make_unique<BoundRQDotproductDistance>(std::move(codes), meta, _dimension);
}

BoundDistanceFunction::UP
RQDotproductDistanceFunctionFactory::for_insertion_vector(TypedCells lhs) const
{
    return for_query_vector(lhs);
}

} // namespace search::tensor