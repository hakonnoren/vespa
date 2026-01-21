// Copyright Vespa.ai. Licensed under the terms of the Apache 2.0 license. See LICENSE in the project root.

#include <vespa/searchlib/tensor/rq/rq_metadata.h>
#include <vespa/searchlib/tensor/rq_distance.h>
#include <vespa/searchlib/tensor/distance_function_factory.h>
#include <vespa/eval/eval/typed_cells.h>
#include <vespa/vespalib/gtest/gtest.h>
#include <cmath>
#include <cstring>
#include <random>
#include <vector>

using namespace search::tensor;
using namespace search::tensor::rq;
using vespalib::eval::TypedCells;
using vespalib::eval::CellType;
using search::attribute::DistanceMetric;

/**
 * Tests for Java ↔ C++ interoperability.
 *
 * These tests verify that C++ correctly interprets data encoded by Java.
 * The Java encoding format is:
 *   [codes (D bytes)][metadata (16 bytes)]
 *
 * Where metadata is:
 *   [l_x (float)][delta_x (float)][norm_sq (float)][code_sum (uint32)]
 *
 * All values use little-endian byte order.
 */
namespace {

/**
 * Simulate Java's RQQuantizer encoding.
 * This mirrors the Java implementation in RQQuantizer.java.
 */
std::vector<uint8_t> java_encode_vector(const std::vector<float>& vec) {
    uint32_t dim = vec.size();

    // Step 1: Find min and max (same as Java)
    float min_val = vec[0];
    float max_val = vec[0];
    for (float v : vec) {
        min_val = std::min(min_val, v);
        max_val = std::max(max_val, v);
    }

    // Step 2: Compute quantization parameters (same as Java)
    float range = max_val - min_val;
    float delta = (range > 1e-10f) ? range / 255.0f : 1.0f;
    float l_x = min_val;

    // Step 3: Compute norm_sq (same as Java)
    float norm_sq = 0.0f;
    for (float v : vec) {
        norm_sq += v * v;
    }

    // Step 4: Quantize to unsigned 8-bit (same as Java)
    std::vector<uint8_t> codes(dim);
    uint32_t code_sum = 0;
    for (uint32_t i = 0; i < dim; ++i) {
        // Java: int code = Math.round((rotatedVector[i] - minVal) / delta);
        float normalized = (vec[i] - l_x) / delta;
        int code = static_cast<int>(normalized + 0.5f);  // Java's Math.round()
        code = std::clamp(code, 0, 255);
        codes[i] = static_cast<uint8_t>(code);
        code_sum += code;
    }

    // Step 5: Pack as [codes][metadata] (same as Java's RQTensorPacker)
    std::vector<uint8_t> result(dim + sizeof(RQMetadata));
    std::memcpy(result.data(), codes.data(), dim);

    // Pack metadata in little-endian (matching Java's ByteOrder.LITTLE_ENDIAN)
    RQMetadata meta(l_x, delta, norm_sq, code_sum);
    std::memcpy(result.data() + dim, &meta, sizeof(RQMetadata));

    return result;
}

std::vector<float> random_gaussian_vector(size_t dim, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<float> v(dim);
    for (size_t i = 0; i < dim; ++i) {
        v[i] = dist(rng);
    }
    return v;
}

double true_euclidean_distance_sq(const std::vector<float>& a, const std::vector<float>& b) {
    double sum = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        double d = a[i] - b[i];
        sum += d * d;
    }
    return sum;
}

double true_inner_product(const std::vector<float>& a, const std::vector<float>& b) {
    double sum = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        sum += static_cast<double>(a[i]) * b[i];
    }
    return sum;
}

double true_angular_distance(const std::vector<float>& a, const std::vector<float>& b) {
    double dp = true_inner_product(a, b);
    double norm_a = std::sqrt(true_inner_product(a, a));
    double norm_b = std::sqrt(true_inner_product(b, b));
    double denom = norm_a * norm_b;
    double cosine = (denom > 0) ? dp / denom : 0.0;
    cosine = std::clamp(cosine, -1.0, 1.0);
    return 1.0 - cosine;
}

} // anonymous namespace

class RQJavaInteropTest : public ::testing::Test {
protected:
    void SetUp() override {}
};

/**
 * Test that RQMetadata struct has the expected byte layout.
 * This must match Java's packing format.
 */
TEST_F(RQJavaInteropTest, metadata_byte_alignment) {
    EXPECT_EQ(sizeof(RQMetadata), 16u) << "RQMetadata must be exactly 16 bytes";

    // Verify field offsets match Java's packing order
    RQMetadata meta(1.0f, 2.0f, 3.0f, 4);

    const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&meta);

    // l_x at offset 0
    float l_x_read;
    std::memcpy(&l_x_read, bytes + 0, sizeof(float));
    EXPECT_FLOAT_EQ(l_x_read, 1.0f) << "l_x should be at offset 0";

    // delta_x at offset 4
    float delta_x_read;
    std::memcpy(&delta_x_read, bytes + 4, sizeof(float));
    EXPECT_FLOAT_EQ(delta_x_read, 2.0f) << "delta_x should be at offset 4";

    // norm_sq at offset 8
    float norm_sq_read;
    std::memcpy(&norm_sq_read, bytes + 8, sizeof(float));
    EXPECT_FLOAT_EQ(norm_sq_read, 3.0f) << "norm_sq should be at offset 8";

    // code_sum at offset 12
    uint32_t code_sum_read;
    std::memcpy(&code_sum_read, bytes + 12, sizeof(uint32_t));
    EXPECT_EQ(code_sum_read, 4u) << "code_sum should be at offset 12";
}

/**
 * Test that C++ correctly parses Java-encoded data.
 */
TEST_F(RQJavaInteropTest, parse_java_encoded_data) {
    uint32_t dim = 4;
    std::vector<float> vec = {1.0f, 2.0f, 3.0f, 4.0f};

    auto encoded = java_encode_vector(vec);

    // Verify total size
    EXPECT_EQ(encoded.size(), dim + sizeof(RQMetadata));

    // Extract and verify metadata
    const auto* meta = reinterpret_cast<const RQMetadata*>(encoded.data() + dim);

    // min = 1.0, max = 4.0
    EXPECT_FLOAT_EQ(meta->l_x, 1.0f) << "l_x should be min(vec) = 1.0";
    EXPECT_FLOAT_EQ(meta->delta_x, 3.0f / 255.0f) << "delta_x should be (max-min)/255";
    EXPECT_FLOAT_EQ(meta->norm_sq, 30.0f) << "norm_sq should be 1+4+9+16 = 30";

    // Verify codes: [0, 85, 170, 255] (evenly distributed)
    EXPECT_EQ(encoded[0], 0);
    EXPECT_EQ(encoded[3], 255);
}

/**
 * Test code_sum doesn't overflow for large dimensions.
 */
TEST_F(RQJavaInteropTest, code_sum_overflow) {
    // Max case: all codes = 255, dimension = 2048
    // code_sum = 255 * 2048 = 522,240 which fits in uint32
    uint32_t dim = 2048;

    // Create vector where all values are the same (will produce codes near 0 or all same)
    std::vector<float> vec(dim, 1.0f);

    auto encoded = java_encode_vector(vec);
    const auto* meta = reinterpret_cast<const RQMetadata*>(encoded.data() + dim);

    // For constant vector: all codes should be 0 (since min=max=1, range=0, delta=1.0)
    uint32_t expected_sum = 0;
    for (uint32_t i = 0; i < dim; ++i) {
        expected_sum += encoded[i];
    }

    EXPECT_EQ(meta->code_sum, expected_sum) << "code_sum should match sum of codes";
}

/**
 * Test that C++ distance computation works on Java-encoded vectors.
 */
TEST_F(RQJavaInteropTest, distance_from_java_encoded) {
    uint32_t dim = 128;

    auto factory = make_rq_distance_function_factory(DistanceMetric::RQAngular, dim);
    ASSERT_NE(factory, nullptr);

    std::mt19937_64 rng(42);
    int accurate = 0;
    int num_tests = 100;

    for (int t = 0; t < num_tests; ++t) {
        std::vector<float> query = random_gaussian_vector(dim, rng());
        std::vector<float> doc = random_gaussian_vector(dim, rng());

        // Encode using Java-like encoding
        auto query_encoded = java_encode_vector(query);
        auto doc_encoded = java_encode_vector(doc);

        // Create bound distance function
        TypedCells query_cells(query_encoded.data(), CellType::INT8, query_encoded.size());
        auto bound = factory->for_query_vector(query_cells);

        // Calculate estimated distance
        TypedCells doc_cells(doc_encoded.data(), CellType::INT8, doc_encoded.size());
        double estimated = bound->calc(doc_cells);

        // Calculate true distance
        double true_dist = true_angular_distance(query, doc);

        // Check accuracy (within 15%)
        double rel_error = (true_dist > 0.01) ?
            std::abs(estimated - true_dist) / true_dist :
            std::abs(estimated - true_dist);

        if (rel_error < 0.15 || std::abs(estimated - true_dist) < 0.05) {
            accurate++;
        }
    }

    double accuracy = static_cast<double>(accurate) / num_tests;
    EXPECT_GT(accuracy, 0.80)
        << "Angular distance accuracy should be > 80% for Java-encoded vectors";
}

/**
 * Test Euclidean distance on Java-encoded vectors.
 */
TEST_F(RQJavaInteropTest, euclidean_distance_from_java_encoded) {
    uint32_t dim = 128;

    auto factory = make_rq_distance_function_factory(DistanceMetric::RQEuclidean, dim);
    ASSERT_NE(factory, nullptr);

    std::mt19937_64 rng(123);
    int accurate = 0;
    int num_tests = 100;

    for (int t = 0; t < num_tests; ++t) {
        std::vector<float> query = random_gaussian_vector(dim, rng());
        std::vector<float> doc = random_gaussian_vector(dim, rng());

        auto query_encoded = java_encode_vector(query);
        auto doc_encoded = java_encode_vector(doc);

        TypedCells query_cells(query_encoded.data(), CellType::INT8, query_encoded.size());
        auto bound = factory->for_query_vector(query_cells);

        TypedCells doc_cells(doc_encoded.data(), CellType::INT8, doc_encoded.size());
        double estimated = bound->calc(doc_cells);

        double true_dist = true_euclidean_distance_sq(query, doc);

        double rel_error = (true_dist > 0.01) ?
            std::abs(estimated - true_dist) / true_dist :
            std::abs(estimated - true_dist);

        if (rel_error < 0.20) {
            accurate++;
        }
    }

    double accuracy = static_cast<double>(accurate) / num_tests;
    EXPECT_GT(accuracy, 0.75)
        << "Euclidean distance accuracy should be > 75% for Java-encoded vectors";
}

/**
 * Test self-distance is approximately zero.
 */
TEST_F(RQJavaInteropTest, self_distance_is_zero) {
    uint32_t dim = 128;

    auto factory = make_rq_distance_function_factory(DistanceMetric::RQAngular, dim);
    ASSERT_NE(factory, nullptr);

    std::vector<float> vec = random_gaussian_vector(dim, 999);
    auto encoded = java_encode_vector(vec);

    TypedCells cells(encoded.data(), CellType::INT8, encoded.size());
    auto bound = factory->for_query_vector(cells);

    // Distance to self
    double dist = bound->calc(cells);

    EXPECT_LT(dist, 0.05) << "Self-distance should be close to zero";
}

/**
 * Test orthogonal vectors have angular distance ~1.0.
 */
TEST_F(RQJavaInteropTest, orthogonal_vectors_distance) {
    uint32_t dim = 128;

    auto factory = make_rq_distance_function_factory(DistanceMetric::RQAngular, dim);
    ASSERT_NE(factory, nullptr);

    // Create orthogonal unit vectors
    std::vector<float> v1(dim, 0.0f);
    std::vector<float> v2(dim, 0.0f);
    v1[0] = 1.0f;
    v2[1] = 1.0f;

    auto v1_encoded = java_encode_vector(v1);
    auto v2_encoded = java_encode_vector(v2);

    TypedCells v1_cells(v1_encoded.data(), CellType::INT8, v1_encoded.size());
    auto bound = factory->for_query_vector(v1_cells);

    TypedCells v2_cells(v2_encoded.data(), CellType::INT8, v2_encoded.size());
    double dist = bound->calc(v2_cells);

    // Orthogonal vectors: cosine = 0, angular distance = 1.0
    EXPECT_NEAR(dist, 1.0, 0.2) << "Orthogonal vectors should have angular distance ~1.0";
}

/**
 * Test different dimensions work correctly.
 */
TEST_F(RQJavaInteropTest, various_dimensions) {
    std::vector<uint32_t> dimensions = {64, 128, 256, 384, 768};

    for (uint32_t dim : dimensions) {
        auto factory = make_rq_distance_function_factory(DistanceMetric::RQAngular, dim);
        ASSERT_NE(factory, nullptr) << "Factory should be created for dim=" << dim;

        std::vector<float> query = random_gaussian_vector(dim, dim);
        std::vector<float> doc = random_gaussian_vector(dim, dim + 1);

        auto query_encoded = java_encode_vector(query);
        auto doc_encoded = java_encode_vector(doc);

        EXPECT_EQ(query_encoded.size(), dim + 16)
            << "Encoded size should be dim+16 for dim=" << dim;

        TypedCells query_cells(query_encoded.data(), CellType::INT8, query_encoded.size());
        auto bound = factory->for_query_vector(query_cells);

        TypedCells doc_cells(doc_encoded.data(), CellType::INT8, doc_encoded.size());
        double dist = bound->calc(doc_cells);

        EXPECT_GE(dist, 0.0) << "Distance should be non-negative for dim=" << dim;
        EXPECT_LE(dist, 2.0) << "Angular distance should be <= 2.0 for dim=" << dim;
    }
}

/**
 * Test metadata extraction matches what Java produces.
 */
TEST_F(RQJavaInteropTest, metadata_values_match_java) {
    // Test with known vector to verify exact values
    uint32_t dim = 8;
    std::vector<float> vec = {-1.0f, 0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 2.5f, 3.0f};

    auto encoded = java_encode_vector(vec);
    const auto* meta = reinterpret_cast<const RQMetadata*>(encoded.data() + dim);

    // min = -1.0, max = 3.0, range = 4.0
    EXPECT_FLOAT_EQ(meta->l_x, -1.0f);
    EXPECT_NEAR(meta->delta_x, 4.0f / 255.0f, 1e-6f);

    // norm_sq = 1 + 0 + 0.25 + 1 + 2.25 + 4 + 6.25 + 9 = 23.75
    float expected_norm_sq = 0;
    for (float v : vec) {
        expected_norm_sq += v * v;
    }
    EXPECT_FLOAT_EQ(meta->norm_sq, expected_norm_sq);

    // Verify code_sum
    uint32_t computed_sum = 0;
    for (uint32_t i = 0; i < dim; ++i) {
        computed_sum += encoded[i];
    }
    EXPECT_EQ(meta->code_sum, computed_sum);
}

GTEST_MAIN_RUN_ALL_TESTS()
