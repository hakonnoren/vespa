// Copyright Vespa.ai. Licensed under the terms of the Apache 2.0 license. See LICENSE in the project root.
//
// Comprehensive tests for RQ (Rotational Quantization) distance functions.
// These tests complement rq_distance_test.cpp and rq_java_interop_test.cpp
// with additional edge cases, symmetry tests, and ranking preservation tests.

#include <vespa/searchlib/tensor/rq_distance.h>
#include <vespa/searchlib/tensor/rq/rq_metadata.h>
#include <vespa/searchlib/tensor/distance_function_factory.h>
#include <vespa/eval/eval/typed_cells.h>
#include <vespa/vespalib/gtest/gtest.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

using namespace search::tensor;
using namespace search::tensor::rq;
using vespalib::eval::TypedCells;
using vespalib::eval::CellType;
using search::attribute::DistanceMetric;

namespace {

// Helper to encode a vector (simulating Java encoding)
std::vector<int8_t> encode_vector(const std::vector<float>& vec) {
    uint32_t dim = vec.size();

    float min_val = *std::min_element(vec.begin(), vec.end());
    float max_val = *std::max_element(vec.begin(), vec.end());

    float range = max_val - min_val;
    float delta = (range > 0) ? range / 255.0f : 1.0f;
    // For int8: l_x is the midpoint (center), so codes are centered around 0
    float l_x = min_val + 128.0f * delta;  // This equals (min_val + max_val) / 2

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

std::vector<float> random_uniform_vector(size_t dim, uint64_t seed, float min_val, float max_val) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<float> dist(min_val, max_val);
    std::vector<float> v(dim);
    for (size_t i = 0; i < dim; ++i) {
        v[i] = dist(rng);
    }
    return v;
}

double true_inner_product(const std::vector<float>& a, const std::vector<float>& b) {
    double sum = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        sum += static_cast<double>(a[i]) * b[i];
    }
    return sum;
}

double true_euclidean_sq(const std::vector<float>& a, const std::vector<float>& b) {
    double sum = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        double d = a[i] - b[i];
        sum += d * d;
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

// ============== Dotproduct Distance Tests ==============

class RQDotproductTest : public ::testing::Test {
protected:
    void verify_dotproduct_accuracy(uint32_t dimension, int num_tests = 100) {
        auto factory = make_rq_distance_function_factory(DistanceMetric::RQDotproduct, dimension);
        ASSERT_NE(factory, nullptr);

        std::mt19937_64 rng(42);
        int accurate = 0;

        for (int t = 0; t < num_tests; ++t) {
            std::vector<float> query = random_vector(dimension, rng());
            std::vector<float> doc = random_vector(dimension, rng());

            auto query_encoded = encode_vector(query);
            auto doc_encoded = encode_vector(doc);

            TypedCells query_cells(query_encoded.data(), CellType::INT8, query_encoded.size());
            auto bound = factory->for_query_vector(query_cells);

            TypedCells doc_cells(doc_encoded.data(), CellType::INT8, doc_encoded.size());
            double estimated_neg_ip = bound->calc(doc_cells);

            double true_ip = true_inner_product(query, doc);

            // RQ dotproduct returns negative IP, so compare -estimated vs true
            double estimated_ip = -estimated_neg_ip;

            double rel_error = (std::abs(true_ip) > 0.01) ?
                std::abs(estimated_ip - true_ip) / std::abs(true_ip) :
                std::abs(estimated_ip - true_ip);

            if (rel_error < 0.20) {
                accurate++;
            }
        }

        double accuracy = static_cast<double>(accurate) / num_tests;
        EXPECT_GT(accuracy, 0.75)
            << "Dotproduct accuracy: " << accuracy * 100 << "% (dimension=" << dimension << ")";
    }
};

TEST_F(RQDotproductTest, factory_creation) {
    auto factory = make_rq_distance_function_factory(DistanceMetric::RQDotproduct, 128);
    EXPECT_NE(factory, nullptr);
}

TEST_F(RQDotproductTest, positive_correlation) {
    uint32_t dim = 128;
    auto factory = make_rq_distance_function_factory(DistanceMetric::RQDotproduct, dim);
    ASSERT_NE(factory, nullptr);

    // Create positively correlated vectors
    std::vector<float> v1(dim, 1.0f);
    std::vector<float> v2(dim, 1.0f);

    auto v1_enc = encode_vector(v1);
    auto v2_enc = encode_vector(v2);

    TypedCells v1_cells(v1_enc.data(), CellType::INT8, v1_enc.size());
    auto bound = factory->for_query_vector(v1_cells);

    TypedCells v2_cells(v2_enc.data(), CellType::INT8, v2_enc.size());
    double dist = bound->calc(v2_cells);

    // Positive IP → negative distance (lower is better)
    EXPECT_LT(dist, 0.0) << "Positive correlation should yield negative distance";
}

TEST_F(RQDotproductTest, negative_correlation) {
    uint32_t dim = 128;
    auto factory = make_rq_distance_function_factory(DistanceMetric::RQDotproduct, dim);
    ASSERT_NE(factory, nullptr);

    // Create negatively correlated vectors
    std::vector<float> v1(dim, 1.0f);
    std::vector<float> v2(dim, -1.0f);

    auto v1_enc = encode_vector(v1);
    auto v2_enc = encode_vector(v2);

    TypedCells v1_cells(v1_enc.data(), CellType::INT8, v1_enc.size());
    auto bound = factory->for_query_vector(v1_cells);

    TypedCells v2_cells(v2_enc.data(), CellType::INT8, v2_enc.size());
    double dist = bound->calc(v2_cells);

    // Negative IP → positive distance
    EXPECT_GT(dist, 0.0) << "Negative correlation should yield positive distance";
}

TEST_F(RQDotproductTest, accuracy_128d) {
    verify_dotproduct_accuracy(128);
}

TEST_F(RQDotproductTest, accuracy_768d) {
    verify_dotproduct_accuracy(768);
}

TEST_F(RQDotproductTest, to_rawscore_positive_ip) {
    uint32_t dim = 128;
    auto factory = make_rq_distance_function_factory(DistanceMetric::RQDotproduct, dim);

    std::vector<float> v(dim, 1.0f);
    auto encoded = encode_vector(v);

    TypedCells cells(encoded.data(), CellType::INT8, encoded.size());
    auto bound = factory->for_query_vector(cells);

    // Test rawscore conversion
    double rawscore = bound->to_rawscore(-100.0);  // -100 distance = 100 IP
    EXPECT_GT(rawscore, 100.0) << "High positive IP should yield high rawscore";
}

// ============== Edge Case Tests ==============

class RQEdgeCaseTest : public ::testing::Test {};

TEST_F(RQEdgeCaseTest, constant_vector) {
    uint32_t dim = 128;
    auto factory = make_rq_distance_function_factory(DistanceMetric::RQAngular, dim);
    ASSERT_NE(factory, nullptr);

    // All elements the same - tests delta=1.0 fallback
    std::vector<float> v(dim, 5.0f);
    auto encoded = encode_vector(v);

    // Verify metadata
    // For constant vectors: min=max=5.0, range=0, delta=1.0 (fallback)
    // l_x = min + 128*delta = 5.0 + 128*1.0 = 133.0
    const auto* meta = reinterpret_cast<const RQMetadata*>(encoded.data() + dim);
    EXPECT_FLOAT_EQ(meta->l_x, 133.0f);
    EXPECT_FLOAT_EQ(meta->delta_x, 1.0f) << "Constant vector should have delta=1.0";
    EXPECT_FLOAT_EQ(meta->norm_sq, 25.0f * dim);
}

TEST_F(RQEdgeCaseTest, near_zero_vector) {
    uint32_t dim = 128;
    auto factory = make_rq_distance_function_factory(DistanceMetric::RQEuclidean, dim);
    ASSERT_NE(factory, nullptr);

    std::vector<float> small(dim, 1e-8f);
    std::vector<float> normal = random_vector(dim, 42);

    auto small_enc = encode_vector(small);
    auto normal_enc = encode_vector(normal);

    TypedCells small_cells(small_enc.data(), CellType::INT8, small_enc.size());
    auto bound = factory->for_query_vector(small_cells);

    TypedCells normal_cells(normal_enc.data(), CellType::INT8, normal_enc.size());
    double dist = bound->calc(normal_cells);

    // Should not crash or return NaN
    EXPECT_FALSE(std::isnan(dist)) << "Near-zero vector should not produce NaN";
    EXPECT_FALSE(std::isinf(dist)) << "Near-zero vector should not produce Inf";
    EXPECT_GE(dist, 0.0) << "Euclidean distance should be non-negative";
}

TEST_F(RQEdgeCaseTest, large_magnitude_vector) {
    uint32_t dim = 128;
    auto factory = make_rq_distance_function_factory(DistanceMetric::RQAngular, dim);
    ASSERT_NE(factory, nullptr);

    std::vector<float> large(dim, 1e6f);
    std::vector<float> normal = random_vector(dim, 42);

    auto large_enc = encode_vector(large);
    auto normal_enc = encode_vector(normal);

    TypedCells large_cells(large_enc.data(), CellType::INT8, large_enc.size());
    auto bound = factory->for_query_vector(large_cells);

    TypedCells normal_cells(normal_enc.data(), CellType::INT8, normal_enc.size());
    double dist = bound->calc(normal_cells);

    EXPECT_FALSE(std::isnan(dist)) << "Large vector should not produce NaN";
    EXPECT_GE(dist, 0.0) << "Angular distance should be >= 0";
    EXPECT_LE(dist, 2.0) << "Angular distance should be <= 2";
}

TEST_F(RQEdgeCaseTest, opposite_vectors) {
    uint32_t dim = 128;
    auto factory = make_rq_distance_function_factory(DistanceMetric::RQAngular, dim);
    ASSERT_NE(factory, nullptr);

    std::vector<float> v1 = random_vector(dim, 123);
    std::vector<float> v2(dim);
    for (size_t i = 0; i < dim; ++i) {
        v2[i] = -v1[i];
    }

    auto v1_enc = encode_vector(v1);
    auto v2_enc = encode_vector(v2);

    TypedCells v1_cells(v1_enc.data(), CellType::INT8, v1_enc.size());
    auto bound = factory->for_query_vector(v1_cells);

    TypedCells v2_cells(v2_enc.data(), CellType::INT8, v2_enc.size());
    double dist = bound->calc(v2_cells);

    // Opposite vectors have angular distance = 2 (cosine = -1)
    EXPECT_NEAR(dist, 2.0, 0.3) << "Opposite vectors should have angular distance ~2.0";
}

TEST_F(RQEdgeCaseTest, small_dimension) {
    // Test very small dimensions
    for (uint32_t dim : {2, 4, 8, 16}) {
        auto factory = make_rq_distance_function_factory(DistanceMetric::RQAngular, dim);
        ASSERT_NE(factory, nullptr) << "Factory should handle dim=" << dim;

        std::vector<float> v1 = random_vector(dim, 1);
        std::vector<float> v2 = random_vector(dim, 2);

        auto v1_enc = encode_vector(v1);
        auto v2_enc = encode_vector(v2);

        EXPECT_EQ(v1_enc.size(), dim + 16) << "Encoded size should be dim+16";

        TypedCells v1_cells(v1_enc.data(), CellType::INT8, v1_enc.size());
        auto bound = factory->for_query_vector(v1_cells);

        TypedCells v2_cells(v2_enc.data(), CellType::INT8, v2_enc.size());
        double dist = bound->calc(v2_cells);

        EXPECT_GE(dist, 0.0);
        EXPECT_LE(dist, 2.0);
    }
}

// ============== Symmetry Tests ==============

class RQSymmetryTest : public ::testing::Test {};

TEST_F(RQSymmetryTest, euclidean_symmetry) {
    uint32_t dim = 128;
    auto factory = make_rq_distance_function_factory(DistanceMetric::RQEuclidean, dim);
    ASSERT_NE(factory, nullptr);

    std::vector<float> v1 = random_vector(dim, 100);
    std::vector<float> v2 = random_vector(dim, 200);

    auto v1_enc = encode_vector(v1);
    auto v2_enc = encode_vector(v2);

    // Distance v1 -> v2
    TypedCells v1_cells(v1_enc.data(), CellType::INT8, v1_enc.size());
    auto bound1 = factory->for_query_vector(v1_cells);
    TypedCells v2_cells(v2_enc.data(), CellType::INT8, v2_enc.size());
    double dist_1_to_2 = bound1->calc(v2_cells);

    // Distance v2 -> v1
    auto bound2 = factory->for_query_vector(v2_cells);
    double dist_2_to_1 = bound2->calc(v1_cells);

    // Should be approximately symmetric (may have small quantization differences)
    EXPECT_NEAR(dist_1_to_2, dist_2_to_1, dist_1_to_2 * 0.1)
        << "Euclidean distance should be approximately symmetric";
}

TEST_F(RQSymmetryTest, angular_symmetry) {
    uint32_t dim = 128;
    auto factory = make_rq_distance_function_factory(DistanceMetric::RQAngular, dim);
    ASSERT_NE(factory, nullptr);

    std::vector<float> v1 = random_vector(dim, 300);
    std::vector<float> v2 = random_vector(dim, 400);

    auto v1_enc = encode_vector(v1);
    auto v2_enc = encode_vector(v2);

    TypedCells v1_cells(v1_enc.data(), CellType::INT8, v1_enc.size());
    TypedCells v2_cells(v2_enc.data(), CellType::INT8, v2_enc.size());

    auto bound1 = factory->for_query_vector(v1_cells);
    double dist_1_to_2 = bound1->calc(v2_cells);

    auto bound2 = factory->for_query_vector(v2_cells);
    double dist_2_to_1 = bound2->calc(v1_cells);

    EXPECT_NEAR(dist_1_to_2, dist_2_to_1, 0.1)
        << "Angular distance should be approximately symmetric";
}

// ============== Ranking Preservation Tests ==============

class RQRankingTest : public ::testing::Test {};

TEST_F(RQRankingTest, euclidean_ranking_preserved) {
    // Test that RQ preserves the relative ordering of nearest neighbors
    uint32_t dim = 128;
    auto factory = make_rq_distance_function_factory(DistanceMetric::RQEuclidean, dim);
    ASSERT_NE(factory, nullptr);

    std::vector<float> query = random_vector(dim, 1000);

    // Create vectors at known distances
    std::vector<std::vector<float>> docs;
    std::vector<double> true_distances;

    std::mt19937_64 rng(2000);
    for (int i = 0; i < 20; ++i) {
        auto doc = random_vector(dim, rng());
        docs.push_back(doc);
        true_distances.push_back(true_euclidean_sq(query, doc));
    }

    // Sort by true distance
    std::vector<size_t> true_ranking(docs.size());
    std::iota(true_ranking.begin(), true_ranking.end(), 0);
    std::sort(true_ranking.begin(), true_ranking.end(), [&](size_t a, size_t b) {
        return true_distances[a] < true_distances[b];
    });

    // Compute RQ distances
    auto query_enc = encode_vector(query);
    TypedCells query_cells(query_enc.data(), CellType::INT8, query_enc.size());
    auto bound = factory->for_query_vector(query_cells);

    std::vector<double> rq_distances;
    for (const auto& doc : docs) {
        auto doc_enc = encode_vector(doc);
        TypedCells doc_cells(doc_enc.data(), CellType::INT8, doc_enc.size());
        rq_distances.push_back(bound->calc(doc_cells));
    }

    // Sort by RQ distance
    std::vector<size_t> rq_ranking(docs.size());
    std::iota(rq_ranking.begin(), rq_ranking.end(), 0);
    std::sort(rq_ranking.begin(), rq_ranking.end(), [&](size_t a, size_t b) {
        return rq_distances[a] < rq_distances[b];
    });

    // Check top-10 recall
    int matches = 0;
    for (int i = 0; i < 10; ++i) {
        for (int j = 0; j < 10; ++j) {
            if (true_ranking[i] == rq_ranking[j]) {
                matches++;
                break;
            }
        }
    }

    double recall_at_10 = static_cast<double>(matches) / 10.0;
    EXPECT_GE(recall_at_10, 0.6)
        << "Recall@10 should be at least 60%: " << recall_at_10 * 100 << "%";
}

TEST_F(RQRankingTest, angular_ranking_preserved) {
    uint32_t dim = 128;
    auto factory = make_rq_distance_function_factory(DistanceMetric::RQAngular, dim);
    ASSERT_NE(factory, nullptr);

    std::vector<float> query = random_vector(dim, 3000);

    std::vector<std::vector<float>> docs;
    std::vector<double> true_distances;

    std::mt19937_64 rng(4000);
    for (int i = 0; i < 20; ++i) {
        auto doc = random_vector(dim, rng());
        docs.push_back(doc);
        true_distances.push_back(true_angular_distance(query, doc));
    }

    std::vector<size_t> true_ranking(docs.size());
    std::iota(true_ranking.begin(), true_ranking.end(), 0);
    std::sort(true_ranking.begin(), true_ranking.end(), [&](size_t a, size_t b) {
        return true_distances[a] < true_distances[b];
    });

    auto query_enc = encode_vector(query);
    TypedCells query_cells(query_enc.data(), CellType::INT8, query_enc.size());
    auto bound = factory->for_query_vector(query_cells);

    std::vector<double> rq_distances;
    for (const auto& doc : docs) {
        auto doc_enc = encode_vector(doc);
        TypedCells doc_cells(doc_enc.data(), CellType::INT8, doc_enc.size());
        rq_distances.push_back(bound->calc(doc_cells));
    }

    std::vector<size_t> rq_ranking(docs.size());
    std::iota(rq_ranking.begin(), rq_ranking.end(), 0);
    std::sort(rq_ranking.begin(), rq_ranking.end(), [&](size_t a, size_t b) {
        return rq_distances[a] < rq_distances[b];
    });

    int matches = 0;
    for (int i = 0; i < 10; ++i) {
        for (int j = 0; j < 10; ++j) {
            if (true_ranking[i] == rq_ranking[j]) {
                matches++;
                break;
            }
        }
    }

    double recall_at_10 = static_cast<double>(matches) / 10.0;
    EXPECT_GE(recall_at_10, 0.6)
        << "Angular recall@10 should be at least 60%: " << recall_at_10 * 100 << "%";
}

// ============== Convert/Threshold Tests ==============

class RQConversionTest : public ::testing::Test {};

TEST_F(RQConversionTest, euclidean_convert_threshold) {
    uint32_t dim = 128;
    auto factory = make_rq_distance_function_factory(DistanceMetric::RQEuclidean, dim);

    std::vector<float> v(dim, 1.0f);
    auto encoded = encode_vector(v);

    TypedCells cells(encoded.data(), CellType::INT8, encoded.size());
    auto bound = factory->for_query_vector(cells);

    // Euclidean: threshold^2 conversion
    double external_threshold = 10.0;
    double internal = bound->convert_threshold(external_threshold);
    EXPECT_DOUBLE_EQ(internal, 100.0) << "Euclidean threshold should be squared";
}

TEST_F(RQConversionTest, angular_convert_threshold) {
    uint32_t dim = 128;
    auto factory = make_rq_distance_function_factory(DistanceMetric::RQAngular, dim);

    std::vector<float> v(dim, 1.0f);
    auto encoded = encode_vector(v);

    TypedCells cells(encoded.data(), CellType::INT8, encoded.size());
    auto bound = factory->for_query_vector(cells);

    // Angular: threshold is passed through directly
    double external_threshold = 0.5;
    double internal = bound->convert_threshold(external_threshold);
    EXPECT_DOUBLE_EQ(internal, 0.5) << "Angular threshold should pass through";
}

TEST_F(RQConversionTest, euclidean_to_rawscore_monotonic) {
    uint32_t dim = 128;
    auto factory = make_rq_distance_function_factory(DistanceMetric::RQEuclidean, dim);

    std::vector<float> v(dim, 1.0f);
    auto encoded = encode_vector(v);

    TypedCells cells(encoded.data(), CellType::INT8, encoded.size());
    auto bound = factory->for_query_vector(cells);

    // Rawscore should decrease as distance increases
    double prev_rawscore = bound->to_rawscore(0.0);
    for (double dist : {0.1, 1.0, 10.0, 100.0}) {
        double rawscore = bound->to_rawscore(dist);
        EXPECT_LT(rawscore, prev_rawscore)
            << "Rawscore should decrease as distance increases";
        EXPECT_GT(rawscore, 0.0) << "Rawscore should be positive";
        prev_rawscore = rawscore;
    }
}

TEST_F(RQConversionTest, angular_to_rawscore_range) {
    uint32_t dim = 128;
    auto factory = make_rq_distance_function_factory(DistanceMetric::RQAngular, dim);

    std::vector<float> v(dim, 1.0f);
    auto encoded = encode_vector(v);

    TypedCells cells(encoded.data(), CellType::INT8, encoded.size());
    auto bound = factory->for_query_vector(cells);

    // Test full range of angular distances [0, 2]
    for (double dist : {0.0, 0.5, 1.0, 1.5, 2.0}) {
        double rawscore = bound->to_rawscore(dist);
        EXPECT_GT(rawscore, 0.0) << "Rawscore should be positive for distance " << dist;
        EXPECT_FALSE(std::isnan(rawscore)) << "Rawscore should not be NaN";
        EXPECT_FALSE(std::isinf(rawscore)) << "Rawscore should not be infinite";
    }
}

// ============== Mixed Value Range Tests ==============

class RQMixedRangeTest : public ::testing::Test {};

TEST_F(RQMixedRangeTest, positive_only_vectors) {
    uint32_t dim = 128;
    auto factory = make_rq_distance_function_factory(DistanceMetric::RQAngular, dim);

    auto v1 = random_uniform_vector(dim, 1, 0.0f, 10.0f);
    auto v2 = random_uniform_vector(dim, 2, 0.0f, 10.0f);

    auto v1_enc = encode_vector(v1);
    auto v2_enc = encode_vector(v2);

    TypedCells v1_cells(v1_enc.data(), CellType::INT8, v1_enc.size());
    auto bound = factory->for_query_vector(v1_cells);

    TypedCells v2_cells(v2_enc.data(), CellType::INT8, v2_enc.size());
    double dist = bound->calc(v2_cells);

    double true_dist = true_angular_distance(v1, v2);

    EXPECT_NEAR(dist, true_dist, 0.2)
        << "Positive-only vectors: estimated=" << dist << ", true=" << true_dist;
}

TEST_F(RQMixedRangeTest, negative_only_vectors) {
    uint32_t dim = 128;
    auto factory = make_rq_distance_function_factory(DistanceMetric::RQAngular, dim);

    auto v1 = random_uniform_vector(dim, 3, -10.0f, 0.0f);
    auto v2 = random_uniform_vector(dim, 4, -10.0f, 0.0f);

    auto v1_enc = encode_vector(v1);
    auto v2_enc = encode_vector(v2);

    TypedCells v1_cells(v1_enc.data(), CellType::INT8, v1_enc.size());
    auto bound = factory->for_query_vector(v1_cells);

    TypedCells v2_cells(v2_enc.data(), CellType::INT8, v2_enc.size());
    double dist = bound->calc(v2_cells);

    double true_dist = true_angular_distance(v1, v2);

    EXPECT_NEAR(dist, true_dist, 0.2)
        << "Negative-only vectors: estimated=" << dist << ", true=" << true_dist;
}

TEST_F(RQMixedRangeTest, wide_range_vectors) {
    uint32_t dim = 128;
    auto factory = make_rq_distance_function_factory(DistanceMetric::RQEuclidean, dim);

    auto v1 = random_uniform_vector(dim, 5, -1000.0f, 1000.0f);
    auto v2 = random_uniform_vector(dim, 6, -1000.0f, 1000.0f);

    auto v1_enc = encode_vector(v1);
    auto v2_enc = encode_vector(v2);

    TypedCells v1_cells(v1_enc.data(), CellType::INT8, v1_enc.size());
    auto bound = factory->for_query_vector(v1_cells);

    TypedCells v2_cells(v2_enc.data(), CellType::INT8, v2_enc.size());
    double dist = bound->calc(v2_cells);

    // Just verify no numerical issues
    EXPECT_FALSE(std::isnan(dist));
    EXPECT_FALSE(std::isinf(dist));
    EXPECT_GE(dist, 0.0);
}

GTEST_MAIN_RUN_ALL_TESTS()
