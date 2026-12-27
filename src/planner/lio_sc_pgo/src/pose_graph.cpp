#include "pose_graph.hpp"
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>
#include <limits>
#include <pcl/common/transforms.h>
#include <stdexcept>
namespace lio_sc_pgo {
namespace {
constexpr std::size_t kSolverWindowHeadroomDivisor = 4;
}
PoseGraph::PoseGraph(PoseGraphConfig config)
    : config_(std::move(config)),
      scan_context_(std::make_unique<SCManager>(config_.scan_context_lidar_height, config_.scan_context_max_radius,
                                                config_.scan_context_distance_threshold,
                                                config_.scan_context_exclude_recent)),
      solver_(createSolver()) {}
gtsam::SharedNoiseModel PoseGraph::poseNoiseModel(double rotation_variance, double translation_variance) {
  // GTSAM Pose3 tangent order is [rotation, translation].
  gtsam::Vector noise = gtsam::Vector::Constant(6, translation_variance);
  noise.head<3>().setConstant(rotation_variance);
  return gtsam::noiseModel::Diagonal::Variances(noise);
}
gtsam::SharedNoiseModel PoseGraph::odometryNoiseModel(const gtsam::Pose3 &relative) const {
  const PoseDelta motion = poseDelta(gtsam::Pose3(), relative);
  const double translation_variance =
      std::max(config_.odom_translation_variance,
               config_.odom_translation_variance_per_m2 * motion.translation * motion.translation);
  const double rotation_variance = std::max(config_.odom_rotation_variance, config_.odom_rotation_variance_per_rad2 *
                                                                                motion.rotation * motion.rotation);
  return poseNoiseModel(rotation_variance, translation_variance);
}
gtsam::SharedNoiseModel PoseGraph::loopNoiseModel(const Eigen::Matrix<double, 6, 6> &covariance) const {
  Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, 6, 6>> solver(covariance);
  Eigen::Matrix<double, 6, 6> covariance_regularized =
      Eigen::Matrix<double, 6, 6>::Identity() * std::max(config_.loop_noise_variance, 1.0);
  if (solver.info() == Eigen::Success) {
    const Eigen::Matrix<double, 6, 1> eigenvalues = solver.eigenvalues().cwiseMax(config_.loop_noise_variance);
    covariance_regularized = solver.eigenvectors() * eigenvalues.asDiagonal() * solver.eigenvectors().transpose();
  }
  return gtsam::noiseModel::Robust::Create(gtsam::noiseModel::mEstimator::Cauchy::Create(config_.loop_cauchy_scale),
                                           gtsam::noiseModel::Gaussian::Covariance(covariance_regularized));
}
std::unique_ptr<gtsam::ISAM2> PoseGraph::createSolver() const {
  gtsam::ISAM2Params parameters;
  parameters.relinearizeThreshold = 0.01;
  parameters.relinearizeSkip = 1;
  return std::make_unique<gtsam::ISAM2>(parameters);
}
bool PoseGraph::addKeyframe(const gtsam::Pose3 &raw_pose, const PointCloudPtr &cloud, const gtsam::Pose3 *map_pose) {
  if (!cloud || cloud->empty()) { return false; }
  const std::size_t index = next_keyframe_index_++;
  scan_context_->makeAndSaveScancontextAndKeys(*cloud);
  gtsam::Pose3 initial_pose;
  if (keyframes_.empty()) {
    initial_pose = map_pose ? *map_pose : raw_pose;
    pending_factors_.add(gtsam::PriorFactor<gtsam::Pose3>(
        static_cast<gtsam::Key>(index), initial_pose, poseNoiseModel(config_.prior_variance, config_.prior_variance)));
  } else {
    const gtsam::Pose3 relative = keyframes_.back().raw_pose.between(raw_pose);
    initial_pose = optimized_poses_.back() * relative;
    pending_factors_.add(gtsam::BetweenFactor<gtsam::Pose3>(static_cast<gtsam::Key>(keyframes_.back().index),
                                                            static_cast<gtsam::Key>(index), relative,
                                                            odometryNoiseModel(relative)));
  }
  pending_initial_.insert(index, initial_pose);
  optimized_poses_.push_back(initial_pose);
  keyframes_.push_back(Keyframe{index, raw_pose});
  global_keyframes_.push_back(GlobalKeyframe{index, initial_pose, cloud});
  if (global_keyframes_.size() > config_.max_global_keyframes) {
    pruneOldestGlobalKeyframes(global_keyframes_.size() - config_.max_global_keyframes);
  }
  if (keyframes_.size() > config_.max_active_keyframes) {
    pruneOldestKeyframes(keyframes_.size() - config_.max_active_keyframes);
  }
  correction_.emplace(optimized_poses_.back() * keyframes_.back().raw_pose.inverse());
  return true;
}
void PoseGraph::resetActive() {
  keyframes_.clear();
  optimized_poses_.clear();
  pending_factors_ = gtsam::NonlinearFactorGraph();
  pending_initial_.clear();
  pending_loops_.clear();
  current_estimate_.clear();
  accepted_loop_pairs_.clear();
  loop_records_.clear();
  solver_ = createSolver();
  solver_first_keyframe_ = 0;
  solver_initialized_ = false;
}
bool PoseGraph::hasPendingUpdate() const {
  return !pending_factors_.empty() || !pending_initial_.empty() || !pending_loops_.empty();
}
std::size_t PoseGraph::activeFactorCount() const {
  if (!solver_) { return 0; }
  const auto &factors = solver_->getFactorsUnsafe();
  return static_cast<std::size_t>(std::count_if(factors.begin(), factors.end(),
                                                [](const auto &factor) { return bool(factor); }));
}
void PoseGraph::rebuildSolver() {
  if (!solver_ || keyframes_.empty()) { return; }

  gtsam::NonlinearFactorGraph graph;
  gtsam::Values initial;
  graph.reserve(keyframes_.size() * 2 + loop_records_.size());
  for (std::size_t index = 0; index < keyframes_.size(); ++index) {
    const gtsam::Key key = static_cast<gtsam::Key>(keyframes_[index].index);
    initial.insert(key, current_estimate_.exists(key) ? current_estimate_.at<gtsam::Pose3>(key)
                                                       : optimized_poses_[index]);
  }

  // A fresh graph needs one explicit global anchor. Placing it at the already
  // optimized oldest pose preserves the map frame when the window advances.
  const gtsam::Key anchor_key = static_cast<gtsam::Key>(keyframes_.front().index);
  graph.add(gtsam::PriorFactor<gtsam::Pose3>(anchor_key, initial.at<gtsam::Pose3>(anchor_key),
                                            poseNoiseModel(config_.prior_variance, config_.prior_variance)));
  for (std::size_t index = 1; index < keyframes_.size(); ++index) {
    const gtsam::Key from = static_cast<gtsam::Key>(keyframes_[index - 1].index);
    const gtsam::Key to = static_cast<gtsam::Key>(keyframes_[index].index);
    const gtsam::Pose3 relative = keyframes_[index - 1].raw_pose.between(keyframes_[index].raw_pose);
    graph.add(gtsam::BetweenFactor<gtsam::Pose3>(from, to, relative, odometryNoiseModel(relative)));
  }
  for (const auto &loop : loop_records_) {
    const gtsam::Key from = static_cast<gtsam::Key>(loop.from);
    const gtsam::Key to = static_cast<gtsam::Key>(loop.to);
    if (initial.exists(from) && initial.exists(to)) {
      graph.add(gtsam::BetweenFactor<gtsam::Pose3>(from, to, loop.relative_pose,
                                                   loopNoiseModel(loop.covariance)));
    }
  }

  auto replacement = createSolver();
  replacement->update(graph, initial);
  current_estimate_ = replacement->calculateEstimate();
  solver_ = std::move(replacement);
  solver_first_keyframe_ = keyframes_.front().index;
  solver_initialized_ = true;
}
gtsam::Pose3 PoseGraph::optimize() {
  const bool has_odometry_update = !pending_factors_.empty() || !pending_initial_.empty();
  if (pending_initial_.size() > config_.max_active_keyframes) {
    throw std::runtime_error("pending keyframes exceeded the active window");
  }
  if (has_odometry_update) {
    solver_->update(pending_factors_, pending_initial_);
    pending_factors_.resize(0);
    pending_initial_.clear();
    current_estimate_ = solver_->calculateEstimate();
    if (!solver_initialized_) {
      solver_first_keyframe_ = keyframes_.front().index;
      solver_initialized_ = true;
    }
  }
  std::size_t missing_prefix = 0;
  while (missing_prefix < keyframes_.size() &&
         !current_estimate_.exists(static_cast<gtsam::Key>(keyframes_[missing_prefix].index))) {
    ++missing_prefix;
  }
  if (missing_prefix > 0) { pruneOldestKeyframes(missing_prefix); }
  if (keyframes_.empty()) { throw std::runtime_error("solver estimate lost all active keyframes"); }
  for (const auto &keyframe : keyframes_) {
    if (!current_estimate_.exists(static_cast<gtsam::Key>(keyframe.index))) {
      throw std::runtime_error("solver estimate is missing an active keyframe");
    }
  }
  gtsam::NonlinearFactorGraph loop_factors;
  std::vector<LoopRecord> applied_loops;
  applied_loops.reserve(pending_loops_.size());
  for (const auto &loop : pending_loops_) {
    const gtsam::Key from = static_cast<gtsam::Key>(loop.from);
    const gtsam::Key to = static_cast<gtsam::Key>(loop.to);
    if (!current_estimate_.exists(from) || !current_estimate_.exists(to)) { continue; }
    loop_factors.add(gtsam::BetweenFactor<gtsam::Pose3>(
        from, to, loop.relative_pose, loopNoiseModel(loop.covariance)));
    applied_loops.push_back(LoopRecord{loop.from, loop.to, loop.relative_pose, loop.covariance});
  }
  pending_loops_.clear();
  if (!loop_factors.empty()) {
    solver_->update(loop_factors);
    current_estimate_ = solver_->calculateEstimate();
    loop_records_.insert(loop_records_.end(), applied_loops.begin(), applied_loops.end());
  }

  const std::size_t headroom =
      std::max<std::size_t>(1, config_.max_active_keyframes / kSolverWindowHeadroomDivisor);
  if (solver_initialized_ && !keyframes_.empty() &&
      keyframes_.back().index - solver_first_keyframe_ + 1 > config_.max_active_keyframes + headroom) {
    rebuildSolver();
  }
  for (std::size_t i = 0; i < keyframes_.size(); ++i) {
    optimized_poses_[i] = current_estimate_.at<gtsam::Pose3>(static_cast<gtsam::Key>(keyframes_[i].index));
  }
  updateGlobalActivePoses();
  return optimized_poses_.back() * keyframes_.back().raw_pose.inverse();
}
void PoseGraph::commitCorrection(const gtsam::Pose3 &correction) {
  correction_.emplace(correction);
}
PersistentMap PoseGraph::exportPersistentMap(const std::string &map_frame) const {
  PersistentMap output;
  output.next_keyframe_index = next_keyframe_index_;
  output.map_frame = map_frame;
  output.keyframes.reserve(global_keyframes_.size());
  for (const auto &keyframe : global_keyframes_) {
    output.keyframes.push_back(PersistentKeyframe{keyframe.index, keyframe.pose, keyframe.cloud});
  }
  return output;
}
bool PoseGraph::importPersistentMap(const PersistentMap &map, std::string &error) {
  error.clear();
  if (!global_keyframes_.empty()) {
    error = "pose graph already contains a global map";
    return false;
  }
  if (map.keyframes.empty() || map.map_frame.empty()) {
    error = "persistent map is empty or has no map frame";
    return false;
  }
  if (map.version != 1) {
    error = "persistent map version is unsupported";
    return false;
  }
  std::size_t first = 0;
  if (config_.max_global_keyframes > 0 && map.keyframes.size() > config_.max_global_keyframes) {
    first = map.keyframes.size() - config_.max_global_keyframes;
  }
  std::size_t previous_index = 0;
  bool has_previous = false;
  auto loaded_scan_context = std::make_unique<SCManager>(
      config_.scan_context_lidar_height, config_.scan_context_max_radius, config_.scan_context_distance_threshold,
      config_.scan_context_exclude_recent);
  std::deque<GlobalKeyframe> loaded_keyframes;
  for (std::size_t offset = first; offset < map.keyframes.size(); ++offset) {
    const auto &keyframe = map.keyframes[offset];
    if (has_previous && keyframe.index <= previous_index) {
      error = "persistent keyframes are not strictly ordered by index";
      return false;
    }
    if (!keyframe.cloud || keyframe.cloud->empty() || !keyframe.pose.matrix().allFinite()) {
      error = "persistent keyframe has an invalid pose or cloud";
      return false;
    }
    previous_index = keyframe.index;
    has_previous = true;
    loaded_keyframes.push_back(GlobalKeyframe{keyframe.index, keyframe.pose, keyframe.cloud});
    loaded_scan_context->makeAndSaveScancontextAndKeys(*keyframe.cloud);
  }
  if (loaded_keyframes.empty() || loaded_scan_context->size() != loaded_keyframes.size()) {
    error = "persistent map did not produce a usable Scan Context database";
    return false;
  }
  global_keyframes_ = std::move(loaded_keyframes);
  scan_context_ = std::move(loaded_scan_context);
  next_keyframe_index_ = std::max<std::uint64_t>(
      map.next_keyframe_index, static_cast<std::uint64_t>(global_keyframes_.back().index) + 1);
  keyframes_.clear();
  optimized_poses_.clear();
  pending_factors_ = gtsam::NonlinearFactorGraph();
  pending_initial_.clear();
  pending_loops_.clear();
  current_estimate_.clear();
  accepted_loop_pairs_.clear();
  loop_records_.clear();
  correction_.reset();
  solver_ = createSolver();
  solver_first_keyframe_ = 0;
  solver_initialized_ = false;
  return true;
}
ScanCandidate PoseGraph::findLoopCandidate() const {
  if (keyframes_.empty()) { return ScanCandidate{false, 0, 0, 0.0, "empty"}; }
  if (scan_context_->size() != global_keyframes_.size()) { return ScanCandidate{false, 0, 0, 0.0, "history-mismatch"}; }
  const std::size_t active_begin = global_keyframes_.size() - keyframes_.size();
  const auto matches = scan_context_->detectLoopCandidates(
      global_keyframes_.size() - 1, active_begin, 8);
  if (matches.empty()) { return ScanCandidate{false, 0, 0, 0.0, "scan-not-found"}; }
  const gtsam::Pose3 &query_pose = optimized_poses_.back();
  for (const auto &match : matches) {
    const std::size_t offset = match.history_index;
    if (offset >= global_keyframes_.size() - 1 || offset < active_begin) { continue; }
    const std::size_t active_offset = offset - active_begin;
    if (active_offset >= optimized_poses_.size()) { continue; }
    const gtsam::Pose3 &candidate_pose = optimized_poses_[active_offset];
    const gtsam::Point3 delta =
        candidate_pose.translation() - query_pose.translation();
    const double horizontal_distance = std::hypot(delta.x(), delta.y());
    if (config_.loop_max_predicted_distance_m > 0.0 &&
        horizontal_distance > config_.loop_max_predicted_distance_m) {
      continue;
    }
    return ScanCandidate{
        true, offset, global_keyframes_[offset].index,
        static_cast<double>(match.yaw_radians), {}};
  }
  return ScanCandidate{
      false, matches.front().history_index,
      global_keyframes_[matches.front().history_index].index,
      static_cast<double>(matches.front().yaw_radians),
      "candidate-too-far"};
}
ScanCandidate PoseGraph::findRelocalizationCandidate(const PointCloudPtr &query) const {
  if (scan_context_->size() != global_keyframes_.size()) { return ScanCandidate{false, 0, 0, 0.0, "history-mismatch"}; }
  // A loaded startup map has no active query keyframes to exclude. During a
  // live recovery, keep the recent descriptors out to avoid matching locally,
  // but never exclude the entire short map assembled during a new session.
  const std::size_t available_history = global_keyframes_.empty() ? 0 : global_keyframes_.size() - 1;
  const int exclude_recent =
      keyframes_.empty()
          ? 0
          : static_cast<int>(std::min<std::size_t>(
                static_cast<std::size_t>(std::max(config_.scan_context_exclude_recent, 0)),
                available_history));
  const auto result = scan_context_->detectLoopClosureIDForScan(*query, exclude_recent);
  if (result.first < 0) { return ScanCandidate{false, 0, 0, 0.0, "scan-not-found"}; }
  const std::size_t offset = static_cast<std::size_t>(result.first);
  if (offset >= global_keyframes_.size()) { return ScanCandidate{false, offset, 0, result.second, "out-of-window"}; }
  return ScanCandidate{true, offset, global_keyframes_[offset].index, static_cast<double>(result.second), {}};
}
bool PoseGraph::keyframeOffset(std::size_t keyframe_index, std::size_t &offset) const {
  if (keyframes_.empty() || keyframe_index < keyframes_.front().index) { return false; }
  offset = keyframe_index - keyframes_.front().index;
  return offset < keyframes_.size() && offset < optimized_poses_.size();
}
bool PoseGraph::snapshotSubmap(std::size_t candidate_offset, std::size_t first_offset, std::size_t excluded_offset,
                               SubmapView &view) const {
  if (candidate_offset < first_offset || candidate_offset >= global_keyframes_.size()) { return false; }
  const std::size_t radius = static_cast<std::size_t>(config_.loop_history_search_radius);
  const std::size_t begin = candidate_offset - std::min<std::size_t>(radius, candidate_offset - first_offset);
  const std::size_t end =
      candidate_offset + std::min<std::size_t>(radius, global_keyframes_.size() - 1 - candidate_offset);
  view = SubmapView{global_keyframes_[candidate_offset].pose, {}};
  view.clouds.reserve(end - begin + 1);
  for (std::size_t offset = begin; offset <= end; ++offset) {
    const auto &keyframe = global_keyframes_[offset];
    if (offset == excluded_offset || !keyframe.cloud || keyframe.cloud->empty()) { continue; }
    view.clouds.emplace_back(keyframe.cloud, view.candidate_pose.between(keyframe.pose));
  }
  return !view.clouds.empty();
}
bool PoseGraph::snapshotLoop(std::size_t candidate_index, std::size_t query_index, gtsam::Pose3 &predicted_relative,
                             PointCloudPtr &source, SubmapView &view) const {
  std::size_t candidate_offset = 0;
  std::size_t query_offset = 0;
  if (!keyframeOffset(candidate_index, candidate_offset) || !keyframeOffset(query_index, query_offset)) {
    return false;
  }
  const std::size_t active_begin = global_keyframes_.size() - keyframes_.size();
  if (!snapshotSubmap(active_begin + candidate_offset, active_begin, active_begin + query_offset, view)) {
    return false;
  }
  predicted_relative = view.candidate_pose.between(optimized_poses_[query_offset]);
  source = global_keyframes_[active_begin + query_offset].cloud;
  return true;
}
bool PoseGraph::snapshotHistory(std::size_t candidate_offset, SubmapView &view) const {
  return snapshotSubmap(candidate_offset, 0, global_keyframes_.size(), view);
}
bool PoseGraph::hasAcceptedLoop(std::size_t candidate_index, std::size_t query_index) const {
  return accepted_loop_pairs_.count(std::make_pair(candidate_index, query_index)) != 0;
}
void PoseGraph::queueLoop(std::size_t candidate_index, std::size_t query_index, const gtsam::Pose3 &relative_pose,
                          const Eigen::Matrix<double, 6, 6> &covariance) {
  accepted_loop_pairs_.insert(std::make_pair(candidate_index, query_index));
  pending_loops_.push_back(PendingLoop{candidate_index, query_index, relative_pose, covariance});
}
void PoseGraph::pruneOldestKeyframes(std::size_t requested_count) {
  const std::size_t drop_count = std::min(requested_count, keyframes_.size());
  if (drop_count == 0) { return; }
  keyframes_.erase(keyframes_.begin(), keyframes_.begin() + static_cast<std::ptrdiff_t>(drop_count));
  optimized_poses_.erase(optimized_poses_.begin(),
                         optimized_poses_.begin() +
                             static_cast<std::ptrdiff_t>(std::min(drop_count, optimized_poses_.size())));
  if (keyframes_.empty()) {
    accepted_loop_pairs_.clear();
    loop_records_.clear();
    pending_loops_.clear();
    return;
  }
  const std::size_t oldest = keyframes_.front().index;
  pending_loops_.erase(
      std::remove_if(pending_loops_.begin(), pending_loops_.end(),
                     [oldest](const PendingLoop &loop) { return loop.from < oldest || loop.to < oldest; }),
      pending_loops_.end());
  for (auto it = accepted_loop_pairs_.begin(); it != accepted_loop_pairs_.end();) {
    it = it->first < oldest || it->second < oldest ? accepted_loop_pairs_.erase(it) : std::next(it);
  }
  loop_records_.erase(
      std::remove_if(loop_records_.begin(), loop_records_.end(),
                     [oldest](const LoopRecord &record) { return record.from < oldest || record.to < oldest; }),
      loop_records_.end());
}
void PoseGraph::pruneOldestGlobalKeyframes(std::size_t requested_count) {
  const std::size_t drop_count = std::min(requested_count, global_keyframes_.size());
  global_keyframes_.erase(global_keyframes_.begin(),
                          global_keyframes_.begin() + static_cast<std::ptrdiff_t>(drop_count));
  scan_context_->popOldest(drop_count);
}
void PoseGraph::updateGlobalActivePoses() {
  const std::size_t begin = global_keyframes_.size() - keyframes_.size();
  for (std::size_t i = 0; i < keyframes_.size(); ++i) {
    global_keyframes_[begin + i].pose = optimized_poses_[i];
  }
}
bool PoseGraph::empty() const { return global_keyframes_.empty(); }
bool PoseGraph::activeEmpty() const { return keyframes_.empty(); }
std::size_t PoseGraph::activeCount() const { return keyframes_.size(); }
std::size_t PoseGraph::globalCount() const { return global_keyframes_.size(); }
std::size_t PoseGraph::keyframeTotal() const { return next_keyframe_index_; }
std::size_t PoseGraph::estimateSize() const { return current_estimate_.size(); }
std::size_t PoseGraph::factorCount() const { return activeFactorCount(); }
std::size_t PoseGraph::factorSlots() const {
  return solver_ ? solver_->getFactorsUnsafe().size() : 0;
}
std::size_t PoseGraph::loopCount() const { return loop_records_.size(); }
std::size_t PoseGraph::newestKeyframeIndex() const { return keyframes_.back().index; }
gtsam::Pose3 PoseGraph::newestRawPose() const { return keyframes_.back().raw_pose; }
std::vector<std::pair<gtsam::Pose3, gtsam::Pose3>> PoseGraph::loopSegments() const {
  std::vector<std::pair<gtsam::Pose3, gtsam::Pose3>> segments;
  for (const auto &record : loop_records_) {
    std::size_t from = 0;
    std::size_t to = 0;
    if (keyframeOffset(record.from, from) && keyframeOffset(record.to, to)) {
      segments.emplace_back(optimized_poses_[from], optimized_poses_[to]);
    }
  }
  return segments;
}
} // namespace lio_sc_pgo
