#pragma once
#include <gtsam/geometry/Pose3.h>
namespace lio_sc_pgo {
struct PoseDelta {
  double translation{0.0};
  double rotation{0.0};
};
inline PoseDelta poseDelta(const gtsam::Pose3 &before, const gtsam::Pose3 &after) {
  const gtsam::Pose3 delta = before.between(after);
  const gtsam::Vector3 rotation = gtsam::Rot3::Logmap(delta.rotation());
  return PoseDelta{delta.translation().norm(), rotation.norm()};
}
} // namespace lio_sc_pgo
