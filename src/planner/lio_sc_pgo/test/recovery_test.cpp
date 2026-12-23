#include "recovery.hpp"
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
  RelocalizationRecovery recovery;
  require(recovery.isRunning(), "recovery should start running");
  recovery.requestRelocalization();
  require(recovery.needsRelocalization(), "request should require relocalization");
  const gtsam::Pose3 origin;
  const gtsam::Pose3 shifted(gtsam::Rot3(), gtsam::Point3(0.1, 0.0, 0.0));
  require(!recovery.appendHypothesis(1.0, origin, 2, 0.2, 0.1), "first hypothesis must not reach consensus");
  require(recovery.hasConsumedObservation(1.0), "timestamp must be consumed");
  require(recovery.appendHypothesis(2.0, shifted, 2, 0.2, 0.1), "two consistent hypotheses must reach consensus");
  const gtsam::Pose3 far(gtsam::Rot3(), gtsam::Point3(1.0, 0.0, 0.0));
  require(!recovery.appendHypothesis(3.0, far, 2, 0.2, 0.1), "incompatible hypothesis must reset the sequence");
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
