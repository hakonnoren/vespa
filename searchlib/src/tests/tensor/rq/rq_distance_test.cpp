// Copyright Vespa.ai. Licensed under the terms of the Apache 2.0 license. See LICENSE in the project root.

#include <vespa/searchlib/tensor/rq_distance.h>
#include <vespa/searchlib/tensor/rq/rq_metadata.h>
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

namespace {

/**
 * Helper to create pre-encoded data (simulating what Java would produce).
 * This mimics the encoding that would be done in Java:
 * 1. (Optional rotation in Java - not tested here)
 * 2. Find min/max → compute l_x, delta_x
 * 3. Quantize to -128 to 127 (int8 range)
 * 4. Pack as [codes][metadata]
 */
std::vector<int8_t> encode_vector(const std::vector<float>& vec) {
    uint32_t dim = vec.size();

    // Find min and max
    float min_val = vec[0];
    float max_val = vec[0];
    for (float v : vec) {
        min_val = std::min(min_val, v);
        max_val = std::max(max_val, v);
    }

    // Compute quantization parameters
    float range = max_val - min_val;
    float delta = (range > 0) ? range / 255.0f : 1.0f;
    // For int8: l_x is the midpoint (center), so codes are centered around 0
    float l_x = min_val + 128.0f * delta;  // This equals (min_val + max_val) / 2

    // Compute norm_sq
    float norm_sq = 0.0f;
    for (float v : vec) {
        norm_sq += v * v;
    }

    // Quantize to [-128, 127] and compute code_sum
    std::vector<int8_t> codes(dim);
    int32_t code_sum = 0;
    for (uint32_t i = 0; i < dim; ++i) {
        float normalized = (vec[i] - l_x) / delta;
        int code = static_cast<int>(std::round(normalized));
        code = std::clamp(code, -128, 127);
        codes[i] = static_cast<int8_t>(code);
        code_sum += code;
    }

    // Pack as [codes (dim bytes)][metadata (16 bytes)]
    std::vector<int8_t> result(dim + sizeof(RQMetadata));
    std::memcpy(result.data(), codes.data(), dim);

    RQMetadata meta(l_x, delta, norm_sq, code_sum);
    std::memcpy(result.data() + dim, &meta, sizeof(RQMetadata));

    return result;
}

std::vector<float> random_vector(size_t dim, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<float> v(dim);
    for (size_t i = 0; i < dim; ++i) {
        v[i] = dist(rng);
    }
    return v;
}

double true_dot_product(const std::vector<float>& a, const std::vector<float>& b) {
    double sum = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        sum += static_cast<double>(a[i]) * b[i];
    }
    return sum;
}

double true_angular_distance(const std::vector<float>& a, const std::vector<float>& b) {
    double dp = true_dot_product(a, b);
    double norm_a = std::sqrt(true_dot_product(a, a));
    double norm_b = std::sqrt(true_dot_product(b, b));
    double denom = norm_a * norm_b;
    double cosine = (denom > 0) ? dp / denom : 0.0;
    cosine = std::clamp(cosine, -1.0, 1.0);
    return 1.0 - cosine;
}

double true_euclidean_distance_sq(const std::vector<float>& a, const std::vector<float>& b) {
    double sum = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        double d = a[i] - b[i];
        sum += d * d;
    }
    return sum;
}

} // anonymous namespace

class RQDistanceTest : public ::testing::Test {
protected:
    void verify_angular_distance_accuracy(uint32_t dimension, int num_tests = 100) {
        auto factory = make_rq_distance_function_factory(DistanceMetric::RQAngular, dimension);
        ASSERT_NE(factory, nullptr);

        std::mt19937_64 rng(42);
        int good_estimates = 0;

        for (int t = 0; t < num_tests; ++t) {
            std::vector<float> query = random_vector(dimension, rng());
            std::vector<float> db_vec = random_vector(dimension, rng());

            // Encode both vectors (simulating Java encoding)
            auto query_encoded = encode_vector(query);
            auto db_encoded = encode_vector(db_vec);

            // Create bound distance function from encoded query
            TypedCells query_cells(query_encoded.data(), CellType::INT8, query_encoded.size());
            auto bound = factory->for_query_vector(query_cells);

            // Calculate estimated distance
            TypedCells db_cells(db_encoded.data(), CellType::INT8, db_encoded.size());
            double estimated_dist = bound->calc(db_cells);

            // Calculate true distance
            double true_dist = true_angular_distance(query, db_vec);

            // Check relative error (allow 10% error due to quantization)
            double rel_error = (true_dist > 0.01) ?
                std::abs(estimated_dist - true_dist) / true_dist :
                std::abs(estimated_dist - true_dist);

            if (rel_error < 0.1) {
                good_estimates++;
            }
        }

        // At least 90% of estimates should be within 10% of true value
        double accuracy = static_cast<double>(good_estimates) / num_tests;
        EXPECT_GT(accuracy, 0.90)
            << "Angular distance accuracy: " << accuracy * 100 << "% (dimension=" << dimension << ")";
    }

    void verify_euclidean_distance_accuracy(uint32_t dimension, int num_tests = 100) {
        auto factory = make_rq_distance_function_factory(DistanceMetric::RQEuclidean, dimension);
        ASSERT_NE(factory, nullptr);

        std::mt19937_64 rng(42);
        int good_estimates = 0;

        for (int t = 0; t < num_tests; ++t) {
            std::vector<float> query = random_vector(dimension, rng());
            std::vector<float> db_vec = random_vector(dimension, rng());

            // Encode both vectors
            auto query_encoded = encode_vector(query);
            auto db_encoded = encode_vector(db_vec);

            // Create bound distance function from encoded query
            TypedCells query_cells(query_encoded.data(), CellType::INT8, query_encoded.size());
            auto bound = factory->for_query_vector(query_cells);

            // Calculate estimated distance
            TypedCells db_cells(db_encoded.data(), CellType::INT8, db_encoded.size());
            double estimated_dist_sq = bound->calc(db_cells);

            // Calculate true distance
            double true_dist_sq = true_euclidean_distance_sq(query, db_vec);

            // Check relative error
            double rel_error = (true_dist_sq > 0.01) ?
                std::abs(estimated_dist_sq - true_dist_sq) / true_dist_sq :
                std::abs(estimated_dist_sq - true_dist_sq);

            if (rel_error < 0.15) {
                good_estimates++;
            }
        }

        double accuracy = static_cast<double>(good_estimates) / num_tests;
        EXPECT_GT(accuracy, 0.85)
            << "Euclidean distance accuracy: " << accuracy * 100 << "% (dimension=" << dimension << ")";
    }
};

TEST_F(RQDistanceTest, angular_factory_creation) {
    auto factory = make_rq_distance_function_factory(DistanceMetric::RQAngular, 128);
    EXPECT_NE(factory, nullptr);
}

TEST_F(RQDistanceTest, euclidean_factory_creation) {
    auto factory = make_rq_distance_function_factory(DistanceMetric::RQEuclidean, 128);
    EXPECT_NE(factory, nullptr);
}

TEST_F(RQDistanceTest, dotproduct_factory_creation) {
    auto factory = make_rq_distance_function_factory(DistanceMetric::RQDotproduct, 128);
    EXPECT_NE(factory, nullptr);
}

TEST_F(RQDistanceTest, non_rq_metric_returns_null) {
    auto factory = make_rq_distance_function_factory(DistanceMetric::Angular, 128);
    EXPECT_EQ(factory, nullptr);
}

TEST_F(RQDistanceTest, angular_distance_basic) {
    uint32_t dim = 128;

    auto factory = make_rq_distance_function_factory(DistanceMetric::RQAngular, dim);
    ASSERT_NE(factory, nullptr);

    // Create two orthogonal vectors
    std::vector<float> v1(dim, 0.0f);
    std::vector<float> v2(dim, 0.0f);
    v1[0] = 1.0f;
    v2[1] = 1.0f;

    // Encode both
    auto v1_encoded = encode_vector(v1);
    auto v2_encoded = encode_vector(v2);

    // Create bound distance for v1
    TypedCells v1_cells(v1_encoded.data(), CellType::INT8, v1_encoded.size());
    auto bound = factory->for_query_vector(v1_cells);

    // Calculate distance to v2
    TypedCells v2_cells(v2_encoded.data(), CellType::INT8, v2_encoded.size());
    double dist = bound->calc(v2_cells);

    // Orthogonal vectors have angular distance = 1 (cosine = 0)
    // Allow some error due to quantization
    EXPECT_NEAR(dist, 1.0, 0.15) << "Orthogonal vectors should have angular distance ~1.0";
}

TEST_F(RQDistanceTest, angular_distance_identical) {
    uint32_t dim = 128;

    auto factory = make_rq_distance_function_factory(DistanceMetric::RQAngular, dim);
    ASSERT_NE(factory, nullptr);

    std::vector<float> v = random_vector(dim, 1000);

    // Encode the vector
    auto encoded = encode_vector(v);

    // Create bound distance for same vector
    TypedCells query_cells(encoded.data(), CellType::INT8, encoded.size());
    auto bound = factory->for_query_vector(query_cells);

    // Calculate distance to encoded self
    TypedCells db_cells(encoded.data(), CellType::INT8, encoded.size());
    double dist = bound->calc(db_cells);

    // Same vector should have very small angular distance
    EXPECT_LT(dist, 0.1) << "Identical vectors should have angular distance ~0";
}

TEST_F(RQDistanceTest, angular_distance_accuracy_128d) {
    verify_angular_distance_accuracy(128);
}

TEST_F(RQDistanceTest, angular_distance_accuracy_768d) {
    verify_angular_distance_accuracy(768);
}

TEST_F(RQDistanceTest, angular_distance_accuracy_1536d) {
    verify_angular_distance_accuracy(1536);
}

TEST_F(RQDistanceTest, euclidean_distance_accuracy_128d) {
    verify_euclidean_distance_accuracy(128);
}

TEST_F(RQDistanceTest, euclidean_distance_accuracy_768d) {
    verify_euclidean_distance_accuracy(768);
}

TEST_F(RQDistanceTest, to_rawscore_positive) {
    uint32_t dim = 128;

    auto factory = make_rq_distance_function_factory(DistanceMetric::RQAngular, dim);
    std::vector<float> v(dim, 0.0f);
    v[0] = 1.0f;

    auto encoded = encode_vector(v);
    TypedCells cells(encoded.data(), CellType::INT8, encoded.size());
    auto bound = factory->for_query_vector(cells);

    // rawscore should be positive for any valid distance
    for (double dist : {0.0, 0.5, 1.0, 1.5, 2.0}) {
        double rawscore = bound->to_rawscore(dist);
        EXPECT_GT(rawscore, 0.0) << "rawscore should be positive for distance " << dist;
    }
}

TEST_F(RQDistanceTest, metadata_extraction) {
    // Test that metadata is correctly extracted from packed data
    uint32_t dim = 4;
    std::vector<float> v = {1.0f, 2.0f, 3.0f, 4.0f};

    auto encoded = encode_vector(v);

    // Verify the size is correct: dim bytes for codes + 16 bytes for metadata
    EXPECT_EQ(encoded.size(), dim + sizeof(RQMetadata));

    // Extract and verify metadata
    const auto* meta = reinterpret_cast<const RQMetadata*>(encoded.data() + dim);

    // For int8: l_x is the midpoint = min + 128*delta = 1.0 + 128*(3/255) = 2.506
    float expected_delta = 3.0f / 255.0f;  // (max-min)/255
    float expected_l_x = 1.0f + 128.0f * expected_delta;  // midpoint
    EXPECT_FLOAT_EQ(meta->l_x, expected_l_x);
    EXPECT_FLOAT_EQ(meta->delta_x, expected_delta);
    EXPECT_FLOAT_EQ(meta->norm_sq, 1.0f + 4.0f + 9.0f + 16.0f);  // 30

    // Codes should be centered around 0:
    // 1.0: (1.0 - 2.506)/(3/255) ≈ -128
    // 4.0: (4.0 - 2.506)/(3/255) ≈ +127
    EXPECT_EQ(static_cast<int>(encoded[0]), -128);
    EXPECT_EQ(static_cast<int>(encoded[3]), 127);
}

GTEST_MAIN_RUN_ALL_TESTS()
