#pragma once
#include "pose_geometry.hpp"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <iterator>
#include <limits>
#include <string>
#include <vector>
namespace lio_sc_pgo {
struct RelocalizationMotionSample {
  double steady_sec{0.0};
  gtsam::Pose3 pose;
};
struct RelocalizationChassisSample {
  double steady_sec{0.0};
  double speed_mps{0.0};
};
struct RelocalizationStationaryConfig {
  double window_sec{0.8};
  double max_raw_translation_m{0.03};
  double max_raw_rotation_rad{1.5 * 3.14159265358979323846 / 180.0};
  double max_chassis_speed_mps{0.05};
  double chassis_max_age_sec{0.30};
};
struct RelocalizationChassisStationaryResult {
  bool accepted{true};
  bool fresh{false};
  bool stationary{true};
  std::string reason{"not-fresh"};
};
struct RelocalizationStationaryResult {
  bool ready{false};
  bool raw_stationary{false};
  bool chassis_fresh{false};
  bool chassis_stationary{true};
  std::string reason{"not-ready"};
};
inline RelocalizationChassisStationaryResult
evaluateRelocalizationChassisStationary(
    const RelocalizationStationaryConfig &config, double now_sec,
    const std::deque<RelocalizationChassisSample> &chassis_speed_samples) {
  RelocalizationChassisStationaryResult result;
  const bool fresh =
      !chassis_speed_samples.empty() &&
      now_sec - chassis_speed_samples.back().steady_sec <=
          config.chassis_max_age_sec;
  if (!fresh) { return result; }
  result.fresh = true;
  const double cutoff = now_sec - config.window_sec;
  const auto first_chassis = std::find_if(
      chassis_speed_samples.begin(), chassis_speed_samples.end(),
      [cutoff](const RelocalizationChassisSample &sample) {
        return sample.steady_sec >= cutoff;
      });
  if (first_chassis == chassis_speed_samples.end() ||
      chassis_speed_samples.back().steady_sec -
              first_chassis->steady_sec <
          config.window_sec * 0.8) {
    result.accepted = false;
    result.reason = "chassis-window-too-short";
    return result;
  }
  result.stationary = std::all_of(
      first_chassis, chassis_speed_samples.end(),
      [&config](const RelocalizationChassisSample &sample) {
        return std::isfinite(sample.speed_mps) &&
               sample.speed_mps <= config.max_chassis_speed_mps;
      });
  if (!result.stationary) {
    result.accepted = false;
    result.reason = "chassis-moving";
    return result;
  }
  result.reason = "stationary";
  return result;
}
inline RelocalizationStationaryResult evaluateRelocalizationStationary(
    const RelocalizationStationaryConfig &config, double now_sec,
    const std::deque<RelocalizationMotionSample> &motion_samples,
    const std::deque<RelocalizationChassisSample> &chassis_speed_samples) {
  RelocalizationStationaryResult result;
  if (!std::isfinite(now_sec) || !std::isfinite(config.window_sec) ||
      config.window_sec <= 0.0) {
    result.reason = "invalid-stationary-config";
    return result;
  }
  const double cutoff = now_sec - config.window_sec;
  const auto first_motion = std::find_if(
      motion_samples.begin(), motion_samples.end(),
      [cutoff](const RelocalizationMotionSample &sample) {
        return sample.steady_sec >= cutoff;
      });
  if (first_motion == motion_samples.end() ||
      motion_samples.back().steady_sec - first_motion->steady_sec <
          // Registered scans arrive at about 5 Hz. A window boundary can
          // leave four samples spanning 0.6 s inside an 0.8 s window.
          config.window_sec * 0.7) {
    result.reason = "raw-window-too-short";
    return result;
  }
  double raw_translation = 0.0;
  double raw_rotation = 0.0;
  for (auto current = std::next(first_motion);
       current != motion_samples.end(); ++current) {
    const PoseDelta offset = poseDelta(first_motion->pose, current->pose);
    raw_translation = std::max(raw_translation, offset.translation);
    raw_rotation = std::max(raw_rotation, offset.rotation);
  }
  if (!std::isfinite(raw_translation) || !std::isfinite(raw_rotation) ||
      raw_translation > config.max_raw_translation_m ||
      raw_rotation > config.max_raw_rotation_rad) {
    result.reason = "raw-pose-moving";
    return result;
  }
  result.raw_stationary = true;

  const RelocalizationChassisStationaryResult chassis =
      evaluateRelocalizationChassisStationary(
          config, now_sec, chassis_speed_samples);
  result.chassis_fresh = chassis.fresh;
  result.chassis_stationary = chassis.stationary;
  if (!chassis.accepted) {
    result.reason = chassis.reason;
    return result;
  }
  result.ready = true;
  result.reason = "stationary";
  return result;
}

struct RelocalizationRuntimeGateConfig {
  double max_translation_m{1.20};
  double max_rotation_rad{10.0 * 3.14159265358979323846 / 180.0};
  double drift_consistency_factor{1.50};
  double drift_consistency_margin_m{0.35};
};
struct RelocalizationRuntimeGateResult {
  bool accepted{true};
  std::string decision{"accepted"};
  double allowed_translation_m{std::numeric_limits<double>::infinity()};
};
inline RelocalizationRuntimeGateResult evaluateRuntimeRelocalizationCorrection(
    const RelocalizationRuntimeGateConfig &config,
    const PoseDelta &correction, bool runtime_recovery,
    bool bridge_drift_triggered, bool drift_evidence_fresh,
    double drift_disagreement_m) {
  RelocalizationRuntimeGateResult result;
  if (!runtime_recovery) { return result; }
  if (!std::isfinite(correction.translation) ||
      !std::isfinite(correction.rotation) ||
      correction.translation < 0.0 || correction.rotation < 0.0) {
    result.accepted = false;
    result.decision = "invalid-correction";
    return result;
  }
  result.allowed_translation_m = config.max_translation_m;
  if (bridge_drift_triggered && !drift_evidence_fresh) {
    result.accepted = false;
    result.decision = "bridge-drift-evidence-unavailable";
    return result;
  }
  if (bridge_drift_triggered &&
      (!std::isfinite(drift_disagreement_m) ||
       drift_disagreement_m < 0.0)) {
    result.accepted = false;
    result.decision = "bridge-drift-evidence-invalid";
    return result;
  }
  if (bridge_drift_triggered) {
    const double drift_limit =
        drift_disagreement_m * config.drift_consistency_factor +
        config.drift_consistency_margin_m;
    result.allowed_translation_m =
        std::min(result.allowed_translation_m, drift_limit);
  }
  if (correction.translation > result.allowed_translation_m) {
    result.accepted = false;
    result.decision =
        bridge_drift_triggered
            ? "correction-inconsistent-with-bridge-drift"
            : "correction-translation-too-large";
    return result;
  }
  if (correction.rotation > config.max_rotation_rad) {
    result.accepted = false;
    result.decision = "correction-rotation-too-large";
    return result;
  }
  return result;
}
struct RelocalizationHypothesis {
  double stamp_sec{0.0};
  gtsam::Pose3 map_current;
  std::int64_t candidate_index{-1};
};
enum class RecoveryStage { kRunning, kNeedRelocalization, kWaitFastlioReset, kWaitFastlioReady, kResumeOutput };
class RelocalizationRecovery {
public:
  RecoveryStage stage() const noexcept { return stage_.load(std::memory_order_acquire); }
  bool isRunning() const noexcept {
    const RecoveryStage current = stage();
    return current == RecoveryStage::kRunning || current == RecoveryStage::kResumeOutput;
  }
  bool outputReady() const noexcept { return stage() == RecoveryStage::kRunning; }
  bool needsRelocalization() const noexcept { return stage() == RecoveryStage::kNeedRelocalization; }
  bool waitingForFastlioReset() const noexcept { return stage() == RecoveryStage::kWaitFastlioReset; }
  bool waitingForFastlioReady() const noexcept { return stage() == RecoveryStage::kWaitFastlioReady; }
  bool waitingForOutput() const noexcept { return stage() == RecoveryStage::kResumeOutput; }
  const std::string &lastDecision() const { return last_decision_; }
  void markRunning() {
    hypotheses_.clear();
    stage_.store(RecoveryStage::kRunning, std::memory_order_release);
  }
  void markOutputPending() {
    hypotheses_.clear();
    stage_.store(RecoveryStage::kResumeOutput, std::memory_order_release);
  }
  void requestRelocalization() {
    reject("required");
    stage_.store(RecoveryStage::kNeedRelocalization, std::memory_order_release);
  }
  bool observeFastlioReset() {
    if (!waitingForFastlioReset()) return false;
    stage_.store(RecoveryStage::kWaitFastlioReady, std::memory_order_release);
    return true;
  }
  void markResetFailed() {
    reject("reset-service-failed");
    stage_.store(RecoveryStage::kNeedRelocalization, std::memory_order_release);
  }
  void markResetRequested() {
    reject("reset-requested");
    stage_.store(RecoveryStage::kWaitFastlioReset, std::memory_order_release);
  }
  void clearHypotheses() { hypotheses_.clear(); }
  void reject(const std::string &decision) {
    hypotheses_.clear();
    last_decision_ = decision;
  }
  void setDecision(const std::string &decision) { last_decision_ = decision; }
  bool hasConsumedObservation(double stamp_sec) const {
    return !hypotheses_.empty() && stamp_sec <= hypotheses_.back().stamp_sec;
  }
  bool appendHypothesis(double stamp_sec, const gtsam::Pose3 &map_current, std::size_t consensus_count,
                        double max_translation, double max_rotation,
                        std::int64_t candidate_index = -1,
                        double min_time_span_sec = 0.0,
                        std::size_t max_candidate_index_delta = 0) {
    if (!std::isfinite(stamp_sec) || consensus_count == 0 ||
        !std::isfinite(min_time_span_sec) || min_time_span_sec < 0.0) {
      reject("invalid-relocalization-consensus");
      return false;
    }
    if (!hypotheses_.empty() &&
        stamp_sec <= hypotheses_.back().stamp_sec) {
      hypotheses_.clear();
    }
    for (const auto &hypothesis : hypotheses_) {
      const PoseDelta delta = poseDelta(hypothesis.map_current, map_current);
      const std::uint64_t candidate_delta =
          candidate_index >= 0 && hypothesis.candidate_index >= 0
              ? static_cast<std::uint64_t>(
                    candidate_index >= hypothesis.candidate_index
                        ? candidate_index - hypothesis.candidate_index
                        : hypothesis.candidate_index - candidate_index)
              : 0;
      if (delta.translation > max_translation ||
          delta.rotation > max_rotation ||
          candidate_delta > max_candidate_index_delta) {
        hypotheses_.clear();
        break;
      }
    }
    hypotheses_.push_back(
        RelocalizationHypothesis{stamp_sec, map_current, candidate_index});
    if (hypotheses_.size() < consensus_count) { return false; }
    return hypotheses_.back().stamp_sec -
               hypotheses_.front().stamp_sec >=
           min_time_span_sec;
  }

private:
  std::atomic<RecoveryStage> stage_{RecoveryStage::kRunning};
  std::vector<RelocalizationHypothesis> hypotheses_;
  std::string last_decision_{"not-required"};
};
} // namespace lio_sc_pgo
