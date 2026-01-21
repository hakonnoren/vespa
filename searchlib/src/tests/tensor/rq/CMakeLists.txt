# Copyright Vespa.ai. Licensed under the terms of the Apache 2.0 license. See LICENSE in the project root.
#
# CMakeLists.txt for RQ (Rotational Quantization) tests
# Location: searchlib/src/tests/tensor/rq/CMakeLists.txt

vespa_add_executable(searchlib_tensor_rq_distance_test_app TEST
    SOURCES
    rq_distance_test.cpp
    DEPENDS
    vespa_searchlib
    GTest::gtest
)
vespa_add_test(NAME searchlib_tensor_rq_distance_test_app COMMAND searchlib_tensor_rq_distance_test_app)

vespa_add_executable(searchlib_tensor_rq_java_interop_test_app TEST
    SOURCES
    rq_java_interop_test.cpp
    DEPENDS
    vespa_searchlib
    GTest::gtest
)
vespa_add_test(NAME searchlib_tensor_rq_java_interop_test_app COMMAND searchlib_tensor_rq_java_interop_test_app)

# NEW: Comprehensive RQ tests covering edge cases, dotproduct, symmetry, ranking
vespa_add_executable(searchlib_tensor_rq_test_app TEST
    SOURCES
    rq_test.cpp
    DEPENDS
    vespa_searchlib
    GTest::gtest
)
vespa_add_test(NAME searchlib_tensor_rq_test_app COMMAND searchlib_tensor_rq_test_app)








