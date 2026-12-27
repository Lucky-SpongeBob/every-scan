#pragma once

#include "pose_geometry.hpp"

#include <cstddef>
#include <optional>
#include <string>

namespace lio_sc_pgo {
struct LoopConsensusConfig {
  std::size_t confirmations{2};
  double max_translation_m{0.20};
  double max_rotation_rad{3.0 * 3.14159265358979323846 / 180.0};
  double candidate_position_translation_m{1.0};
  double candidate_position_rotation_rad{
      20.0 * 3.14159265358979323846 / 180.0};
};

struct LoopConsensusResult {
  bool confirmed{false};
  std::size_t observations{0};
  std::string decision{"idle"};
};

// Requires repeated, geometrically consistent loop corrections before the
// pose graph is changed. A different candidate or an inconsistent residual
// starts a new confirmation sequence.
class LoopConsensusGate {
public:
  explicit LoopConsensusGate(LoopConsensusConfig config = {});

  const LoopConsensusConfig &config() const noexcept { return config_; }
  void configure(LoopConsensusConfig config);
  void reset();
  LoopConsensusResult observe(std::size_t candidate_index, std::size_t query_index,
                              const gtsam::Pose3 &residual_pose);
  LoopConsensusResult observe(
      std::size_t candidate_index,
      std::size_t query_index,
      const gtsam::Pose3 &residual_pose,
      const std::optional<gtsam::Pose3> &candidate_pose);
  std::size_t pendingCount() const noexcept { return pending_.has_value() ? pending_->observations : 0; }

private:
  void validateConfig() const;
  struct Pending {
    std::size_t candidate_index{0};
    std::size_t last_query_index{0};
    std::size_t observations{0};
    gtsam::Pose3 first_residual;
    std::optional<gtsam::Pose3> candidate_pose;
  };

  LoopConsensusConfig config_;
  std::optional<Pending> pending_;
};
} // namespace lio_sc_pgo
