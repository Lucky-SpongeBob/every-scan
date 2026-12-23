#pragma once
#include "pose_geometry.hpp"
#include <atomic>
#include <cstddef>
#include <string>
#include <vector>
namespace lio_sc_pgo {
struct RelocalizationHypothesis {
  double stamp_sec{0.0};
  gtsam::Pose3 map_current;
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
                        double max_translation, double max_rotation) {
    for (const auto &hypothesis : hypotheses_) {
      const PoseDelta delta = poseDelta(hypothesis.map_current, map_current);
      if (delta.translation > max_translation || delta.rotation > max_rotation) {
        hypotheses_.clear();
        break;
      }
    }
    hypotheses_.push_back(RelocalizationHypothesis{stamp_sec, map_current});
    return hypotheses_.size() >= consensus_count;
  }

private:
  std::atomic<RecoveryStage> stage_{RecoveryStage::kRunning};
  std::vector<RelocalizationHypothesis> hypotheses_;
  std::string last_decision_{"not-required"};
};
} // namespace lio_sc_pgo
