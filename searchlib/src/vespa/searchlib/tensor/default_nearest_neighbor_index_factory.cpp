// Copyright Vespa.ai. Licensed under the terms of the Apache 2.0 license. See LICENSE in the project root.

  #include "default_nearest_neighbor_index_factory.h"
  #include "hnsw_index.h"
  #include "random_level_generator.h"
  #include "inv_log_level_generator.h"
  #include "distance_function_factory.h"
  #include <vespa/searchcommon/attribute/config.h>

  namespace search::tensor {

  using vespalib::eval::ValueType;
  using search::attribute::DistanceMetric;

  namespace {

  bool is_rq_metric(DistanceMetric metric) {
      return metric == DistanceMetric::RQAngular ||
             metric == DistanceMetric::RQEuclidean ||
             metric == DistanceMetric::RQDotproduct;
  }

  class LevelZeroGenerator : public RandomLevelGenerator {
      uint32_t max_level() override { return 0; }
  };

  RandomLevelGenerator::UP
  make_random_level_generator(uint32_t m)
  {
      return std::make_unique<InvLogLevelGenerator>(m);
  }

  } // namespace <unnamed>

  std::unique_ptr<NearestNeighborIndex>
  DefaultNearestNeighborIndexFactory::make(const DocVectorAccess& vectors,
                                           size_t vector_size,
                                           bool multi_vector_index,
                                           vespalib::eval::CellType cell_type,
                                           const search::attribute::HnswIndexParams& params) const
  {
      uint32_t m = params.max_links_per_node();
      HnswIndexConfig cfg(m * 2,
                          m,
                          params.neighbors_to_explore_at_insert(),
                          10000,
                          true);

      // Create appropriate distance function factory
      std::unique_ptr<DistanceFunctionFactory> distance_ff;
      if (is_rq_metric(params.distance_metric())) {
          // RQ vectors: packed_size = dimension + 16 (metadata)
          uint32_t dimension = vector_size - 16;
          distance_ff = make_rq_distance_function_factory(params.distance_metric(), dimension);
      } else {
          distance_ff = make_distance_function_factory(params.distance_metric(), cell_type);
      }

      if (multi_vector_index) {
          return std::make_unique<HnswIndex<HnswIndexType::MULTI>>(vectors,
                                                                    std::move(distance_ff),
                                                                    make_random_level_generator(m),
                                                                    cfg);
      } else {
          return std::make_unique<HnswIndex<HnswIndexType::SINGLE>>(vectors,
                                                                    std::move(distance_ff),
                                                                    make_random_level_generator(m),
                                                                    cfg);
      }
  }

  }