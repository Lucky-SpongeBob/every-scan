#include "loop_consistency.hpp"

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
  LoopConsensusConfig config;
  config.confirmations = 2;
  config.max_translation_m = 0.20;
  config.max_rotation_rad = 3.0 * 3.14159265358979323846 / 180.0;
  LoopConsensusGate gate(config);

  const gtsam::Pose3 residual;
  auto result = gate.observe(10, 100, residual);
  require(!result.confirmed && result.observations == 1, "first loop observation must be pending");
  const gtsam::Pose3 nearby(gtsam::Rot3::Rz(0.01), gtsam::Point3(0.05, 0.0, 0.0));
  result = gate.observe(10, 101, nearby);
  require(result.confirmed && result.observations == 2, "two consistent observations must confirm a loop");

  gate.reset();
  result = gate.observe(10, 102, residual);
  require(!result.confirmed, "first observation after reset must be pending");
  result = gate.observe(10, 103, gtsam::Pose3(gtsam::Rot3(), gtsam::Point3(0.50, 0.0, 0.0)));
  require(!result.confirmed && result.observations == 1,
          "an inconsistent residual must restart consensus instead of confirming");

  result = gate.observe(11, 104, gtsam::Pose3(gtsam::Rot3(), gtsam::Point3(0.50, 0.0, 0.0)));
  require(!result.confirmed && result.observations == 1,
          "a different candidate must restart consensus");
  result = gate.observe(11, 104, residual);
  require(!result.confirmed && result.observations == 1,
          "a duplicate query keyframe must not confirm a loop");
  return 0;
}
