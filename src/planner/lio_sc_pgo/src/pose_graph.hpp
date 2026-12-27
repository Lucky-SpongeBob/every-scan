#pragma once
#include "map_store.hpp"
#include "registration.hpp"
#include <cstddef>
#include <deque>
#include <gtsam/nonlinear/ISAM2.h>
#include <gtsam/nonlinear/NonlinearFactorGraph.h>
#include <gtsam/nonlinear/Values.h>
#include <gtsam/slam/BetweenFactor.h>
#include <gtsam/slam/PriorFactor.h>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>
namespace lio_sc_pgo {
struct PoseGraphConfig {
  std::size_t max_active_keyframes{500};
  std::size_t max_global_keyframes{2000};
  double prior_variance{1e-12};
  double odom_translation_variance{1e-4};
  double odom_rotation_variance{1e-4};
  double odom_translation_variance_per_m2{2.5e-3};
  double odom_rotation_variance_per_rad2{2.5e-3};
  double loop_noise_variance{1e-4};
  double loop_cauchy_scale{1.0};
  double loop_max_predicted_distance_m{4.0};
  double scan_context_lidar_height{0.22};
  double scan_context_max_radius{25.0};
  double scan_context_distance_threshold{0.30};
  int scan_context_exclude_recent{30};
  int loop_history_search_radius{25};
};
struct SubmapView {
  gtsam::Pose3 candidate_pose;
  std::vector<std::pair<PointCloudPtr, gtsam::Pose3>> clouds;
};
struct ScanCandidate {
  bool valid{false};
  std::size_t offset{0};
  std::size_t keyframe_index{0};
  double yaw_radians{0.0};
  std::string failure;
};
class PoseGraph {
public:
  explicit PoseGraph(PoseGraphConfig config);
  const PoseGraphConfig &config() const { return config_; }
  bool addKeyframe(const gtsam::Pose3 &raw_pose, const PointCloudPtr &cloud, const gtsam::Pose3 *map_pose = nullptr);
  void resetActive();
  bool hasPendingUpdate() const;
  gtsam::Pose3 optimize();
  void commitCorrection(const gtsam::Pose3 &correction);
  PersistentMap exportPersistentMap(const std::string &map_frame) const;
  bool importPersistentMap(const PersistentMap &map, std::string &error);
  ScanCandidate findLoopCandidate() const;
  ScanCandidate findRelocalizationCandidate(const PointCloudPtr &query) const;
  bool snapshotLoop(std::size_t candidate_index, std::size_t query_index, gtsam::Pose3 &predicted_relative,
                    PointCloudPtr &source, SubmapView &view) const;
  bool snapshotHistory(std::size_t candidate_offset, SubmapView &view) const;
  bool hasAcceptedLoop(std::size_t candidate_index, std::size_t query_index) const;
  void queueLoop(std::size_t candidate_index, std::size_t query_index, const gtsam::Pose3 &relative_pose,
                 const Eigen::Matrix<double, 6, 6> &covariance);
  bool empty() const;
  bool activeEmpty() const;
  std::size_t activeCount() const;
  std::size_t globalCount() const;
  std::size_t keyframeTotal() const;
  std::size_t estimateSize() const;
  std::size_t factorCount() const;
  std::size_t factorSlots() const;
  std::size_t loopCount() const;
  std::size_t newestKeyframeIndex() const;
  gtsam::Pose3 newestRawPose() const;
  const std::optional<gtsam::Pose3> &correction() const { return correction_; }
  std::vector<std::pair<gtsam::Pose3, gtsam::Pose3>> loopSegments() const;

private:
  struct Keyframe {
    std::size_t index{0};
    gtsam::Pose3 raw_pose;
  };
  struct GlobalKeyframe {
    std::size_t index{0};
    gtsam::Pose3 pose;
    PointCloudPtr cloud;
  };
  struct LoopRecord {
    std::size_t from{0};
    std::size_t to{0};
    gtsam::Pose3 relative_pose;
    Eigen::Matrix<double, 6, 6> covariance{Eigen::Matrix<double, 6, 6>::Identity()};
  };
  struct PendingLoop {
    std::size_t from{0};
    std::size_t to{0};
    gtsam::Pose3 relative_pose;
    Eigen::Matrix<double, 6, 6> covariance{Eigen::Matrix<double, 6, 6>::Identity()};
  };
  std::unique_ptr<gtsam::ISAM2> createSolver() const;
  static gtsam::SharedNoiseModel poseNoiseModel(double rotation_variance, double translation_variance);
  gtsam::SharedNoiseModel odometryNoiseModel(const gtsam::Pose3 &relative) const;
  gtsam::SharedNoiseModel loopNoiseModel(const Eigen::Matrix<double, 6, 6> &covariance) const;
  std::size_t activeFactorCount() const;
  void rebuildSolver();
  bool keyframeOffset(std::size_t keyframe_index, std::size_t &offset) const;
  void pruneOldestKeyframes(std::size_t requested_count);
  void pruneOldestGlobalKeyframes(std::size_t requested_count);
  void updateGlobalActivePoses();
  bool snapshotSubmap(std::size_t candidate_offset, std::size_t first_offset, std::size_t excluded_offset,
                      SubmapView &view) const;
  PoseGraphConfig config_;
  std::unique_ptr<SCManager> scan_context_;
  std::unique_ptr<gtsam::ISAM2> solver_;
  gtsam::NonlinearFactorGraph pending_factors_;
  gtsam::Values pending_initial_;
  std::vector<PendingLoop> pending_loops_;
  gtsam::Values current_estimate_;
  std::deque<Keyframe> keyframes_;
  std::deque<GlobalKeyframe> global_keyframes_;
  std::deque<gtsam::Pose3> optimized_poses_;
  std::set<std::pair<std::size_t, std::size_t>> accepted_loop_pairs_;
  std::vector<LoopRecord> loop_records_;
  std::size_t next_keyframe_index_{0};
  std::size_t solver_first_keyframe_{0};
  bool solver_initialized_{false};
  std::optional<gtsam::Pose3> correction_;
};
} // namespace lio_sc_pgo
