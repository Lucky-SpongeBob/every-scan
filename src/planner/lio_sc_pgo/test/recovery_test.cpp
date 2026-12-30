#include "recovery.hpp"
#include <deque>
#include <cstdlib>
#include <iostream>
namespace {
void require(bool condition, const char *message) {
  if (!condition) {
    std::cerr << message << '\n';
    std::exit(1);
  }
}
} // namespace
int main() {
  using namespace lio_sc_pgo;
  const gtsam::Pose3 origin;
  const gtsam::Pose3 shifted(gtsam::Rot3(), gtsam::Point3(0.1, 0.0, 0.0));
  const gtsam::Pose3 far(gtsam::Rot3(), gtsam::Point3(1.0, 0.0, 0.0));

  RelocalizationStationaryConfig stationary_config;
  RelocalizationRecovery recovery;
  require(recovery.isRunning(), "recovery should start running");
  recovery.requestRelocalization();
  require(recovery.needsRelocalization(), "request should require relocalization");
  require(!recovery.appendHypothesis(1.0, origin, 2, 0.2, 0.1), "first hypothesis must not reach consensus");
  require(recovery.hasConsumedObservation(1.0), "timestamp must be consumed");
  require(recovery.appendHypothesis(2.0, shifted, 2, 0.2, 0.1), "two consistent hypotheses must reach consensus");
  require(!recovery.appendHypothesis(3.0, far, 2, 0.2, 0.1), "incompatible hypothesis must reset the sequence");

  std::deque<RelocalizationMotionSample> stationary_motion{
      {1.2, origin}, {1.6, origin}, {2.0, origin}};
  std::deque<RelocalizationChassisSample> stationary_chassis{
      {1.2, 0.01}, {1.6, 0.01}, {2.0, 0.01}};
  auto stationary = evaluateRelocalizationStationary(
      stationary_config, 2.0, stationary_motion, stationary_chassis);
  require(stationary.ready && stationary.raw_stationary &&
              stationary.chassis_fresh && stationary.chassis_stationary,
          "both raw LIO and fresh chassis evidence must be stationary");

  std::deque<RelocalizationMotionSample> jittering_raw{
      {1.2, origin},
      {1.4, gtsam::Pose3(gtsam::Rot3(), gtsam::Point3(0.012, 0.0, 0.0))},
      {1.6, origin},
      {1.8, gtsam::Pose3(gtsam::Rot3(), gtsam::Point3(0.012, 0.0, 0.0))},
      {2.0, origin}};
  stationary = evaluateRelocalizationStationary(
      stationary_config, 2.0, jittering_raw, stationary_chassis);
  require(stationary.ready,
          "zero-mean LIO measurement jitter must not accumulate into motion");

  std::deque<RelocalizationMotionSample> sparse_raw{
      {1.25, origin}, {1.45, origin}, {1.65, origin}, {1.85, origin}};
  stationary = evaluateRelocalizationStationary(
      stationary_config, 2.0, sparse_raw, stationary_chassis);
  require(stationary.ready,
          "a 5 Hz scan window containing four samples must be sufficient");

  std::deque<RelocalizationMotionSample> moving_raw{
      {1.2, origin},
      {1.6, gtsam::Pose3(gtsam::Rot3(), gtsam::Point3(0.02, 0.0, 0.0))},
      {2.0, gtsam::Pose3(gtsam::Rot3(), gtsam::Point3(0.04, 0.0, 0.0))}};
  stationary = evaluateRelocalizationStationary(
      stationary_config, 2.0, moving_raw, stationary_chassis);
  require(!stationary.ready && stationary.reason == "raw-pose-moving",
          "a blocked robot with moving raw LIO must not relocalize");

  std::deque<RelocalizationChassisSample> moving_chassis{
      {1.2, 0.01}, {1.6, 0.20}, {2.0, 0.01}};
  stationary = evaluateRelocalizationStationary(
      stationary_config, 2.0, stationary_motion, moving_chassis);
  require(!stationary.ready && stationary.reason == "chassis-moving",
          "fresh chassis motion must veto raw LIO stationarity");

  std::deque<RelocalizationChassisSample> stale_chassis{{1.0, 0.20}};
  stationary = evaluateRelocalizationStationary(
      stationary_config, 2.0, stationary_motion, stale_chassis);
  require(stationary.ready && !stationary.chassis_fresh,
          "stale chassis data must fall back to the raw stationary window");

  RelocalizationRecovery consensus;
  consensus.requestRelocalization();
  require(!consensus.appendHypothesis(
              1.0, origin, 2, 0.2, 0.1, 42, 1.5, 2),
          "time-adjacent hypotheses must not confirm a relocalization");
  require(!consensus.appendHypothesis(
              2.4, shifted, 2, 0.2, 0.1, 43, 1.5, 2),
          "consensus must span the configured minimum time");
  require(consensus.appendHypothesis(
              2.6, shifted, 2, 0.2, 0.1, 44, 1.5, 2),
          "consistent nearby candidates across the time span must confirm");

  RelocalizationRecovery distant_candidate;
  distant_candidate.requestRelocalization();
  require(!distant_candidate.appendHypothesis(
              1.0, origin, 2, 0.2, 0.1, 100, 1.5, 2),
          "first distant-candidate hypothesis must remain pending");
  require(!distant_candidate.appendHypothesis(
              2.6, origin, 2, 0.2, 0.1, 103, 1.5, 2),
          "a distant global candidate must reset the hypothesis sequence");
  require(distant_candidate.appendHypothesis(
              4.2, origin, 2, 0.2, 0.1, 104, 1.5, 2),
          "a new consistent nearby candidate sequence must confirm");

  RelocalizationRuntimeGateConfig runtime_gate;
  const PoseDelta large_correction{2.849, 0.27};
  auto gate = evaluateRuntimeRelocalizationCorrection(
      runtime_gate, large_correction, false, true, false, 0.723);
  require(gate.accepted, "startup relocalization must remain exempt from runtime bounds");

  gate = evaluateRuntimeRelocalizationCorrection(
      runtime_gate, PoseDelta{1.50, 0.01}, true, false, false, 0.0);
  require(!gate.accepted && gate.decision == "correction-translation-too-large",
          "runtime relocalization must reject an excessive translation correction");

  gate = evaluateRuntimeRelocalizationCorrection(
      runtime_gate, large_correction, true, true, true, 0.723);
  require(!gate.accepted &&
              gate.decision == "correction-inconsistent-with-bridge-drift",
          "bridge drift evidence must reject the observed 2.849 m false correction");

  gate = evaluateRuntimeRelocalizationCorrection(
      runtime_gate, PoseDelta{0.80, 0.01}, true, true, true, 0.723);
  require(gate.accepted,
          "a runtime correction consistent with bridge drift should pass");

  gate = evaluateRuntimeRelocalizationCorrection(
      runtime_gate, PoseDelta{0.20, 0.01}, true, true, false, 0.723);
  require(!gate.accepted &&
              gate.decision == "bridge-drift-evidence-unavailable",
          "stale bridge drift evidence must reject runtime relocalization");

  gate = evaluateRuntimeRelocalizationCorrection(
      runtime_gate, PoseDelta{0.20, 0.30}, true, false, false, 0.0);
  require(!gate.accepted && gate.decision == "correction-rotation-too-large",
          "runtime relocalization must reject an excessive rotation correction");

  recovery.markResetRequested();
  require(recovery.waitingForFastlioReset(), "reset request should wait for FAST-LIO reset");
  require(recovery.observeFastlioReset(), "new FAST-LIO epoch should advance recovery");
  require(recovery.waitingForFastlioReady(), "recovery should wait for healthy FAST-LIO");
  recovery.markOutputPending();
  require(recovery.isRunning() && !recovery.outputReady(), "anchor output must wait for the next synchronized frame");
  recovery.markRunning();
  require(recovery.outputReady(), "next synchronized frame should resume output");
  recovery.markResetFailed();
  require(recovery.needsRelocalization() && recovery.lastDecision() == "reset-service-failed",
          "failed reset should request relocalization again");
  return 0;
}
