#include "loop_consistency.hpp"

#include <cmath>
#include <stdexcept>

namespace lio_sc_pgo {
LoopConsensusGate::LoopConsensusGate(LoopConsensusConfig config) : config_(config) {
  validateConfig();
}

void LoopConsensusGate::validateConfig() const {
  if (config_.confirmations < 1) {
    throw std::invalid_argument("loop consensus confirmations must be at least one");
  }
  if (!std::isfinite(config_.max_translation_m) || config_.max_translation_m <= 0.0 ||
      !std::isfinite(config_.max_rotation_rad) || config_.max_rotation_rad <= 0.0 ||
      !std::isfinite(config_.candidate_position_translation_m) ||
      config_.candidate_position_translation_m <= 0.0 ||
      !std::isfinite(config_.candidate_position_rotation_rad) ||
      config_.candidate_position_rotation_rad <= 0.0) {
    throw std::invalid_argument("loop consensus tolerances must be finite and positive");
  }
}

void LoopConsensusGate::configure(LoopConsensusConfig config) {
  config_ = config;
  validateConfig();
  reset();
}

void LoopConsensusGate::reset() { pending_.reset(); }

LoopConsensusResult LoopConsensusGate::observe(std::size_t candidate_index, std::size_t query_index,
                                               const gtsam::Pose3 &residual_pose) {
  return observe(candidate_index, query_index, residual_pose, std::nullopt);
}

LoopConsensusResult LoopConsensusGate::observe(
    std::size_t candidate_index,
    std::size_t query_index,
    const gtsam::Pose3 &residual_pose,
    const std::optional<gtsam::Pose3> &candidate_pose) {
  if (!residual_pose.matrix().allFinite()) {
    reset();
    return {false, 0, "non-finite-consensus-residual"};
  }
  if (pending_ && query_index <= pending_->last_query_index) {
    return {false, pending_->observations, "duplicate-consensus-observation"};
  }

  bool same_candidate =
      pending_ && pending_->candidate_index == candidate_index;
  if (pending_ && !same_candidate &&
      candidate_pose && pending_->candidate_pose &&
      candidate_pose->matrix().allFinite() &&
      pending_->candidate_pose->matrix().allFinite()) {
    const PoseDelta candidate_shift =
        poseDelta(*pending_->candidate_pose, *candidate_pose);
    same_candidate =
        candidate_shift.translation <=
            config_.candidate_position_translation_m &&
        candidate_shift.rotation <=
            config_.candidate_position_rotation_rad;
  }
  bool restart = !same_candidate;
  if (!restart && pending_) {
    const PoseDelta difference = poseDelta(pending_->first_residual, residual_pose);
    restart = difference.translation > config_.max_translation_m ||
              difference.rotation > config_.max_rotation_rad;
  }
  if (restart) {
    pending_ =
        Pending{candidate_index, query_index, 1, residual_pose, candidate_pose};
  } else {
    ++pending_->observations;
    pending_->last_query_index = query_index;
    if (!pending_->candidate_pose && candidate_pose) {
      pending_->candidate_pose = candidate_pose;
    }
  }

  if (pending_->observations >= config_.confirmations) {
    return {true, pending_->observations, "confirmed"};
  }
  return {false, pending_->observations, "consensus-pending"};
}
} // namespace lio_sc_pgo
