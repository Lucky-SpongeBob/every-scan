#include "lio_sc_pgo/scancontext/Scancontext.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace lio_sc_pgo
{
namespace
{
constexpr double kPi = 3.14159265358979323846;
constexpr double kNoPoint = -1000.0;
}  // namespace

float xy2theta(float x, float y)
{
  if (x == 0.0f && y == 0.0f) {
    return 0.0f;
  }
  double angle_degrees = std::atan2(
    static_cast<double>(y), static_cast<double>(x)) * 180.0 / kPi;
  if (angle_degrees < 0.0) {
    angle_degrees += 360.0;
  }
  return static_cast<float>(angle_degrees);
}

Eigen::MatrixXd circshift(const Eigen::MatrixXd & matrix, int num_shift)
{
  if (matrix.rows() == 0 || matrix.cols() == 0) {
    return matrix;
  }
  const int cols = static_cast<int>(matrix.cols());
  int normalized_shift = num_shift % cols;
  if (normalized_shift < 0) {
    normalized_shift += cols;
  }
  if (normalized_shift == 0) {
    return matrix;
  }

  Eigen::MatrixXd shifted =
    Eigen::MatrixXd::Zero(matrix.rows(), matrix.cols());
  for (int col_idx = 0; col_idx < cols; ++col_idx) {
    const int new_location = (col_idx + normalized_shift) % cols;
    shifted.col(new_location) = matrix.col(col_idx);
  }
  return shifted;
}

std::vector<float> eig2stdvec(const Eigen::MatrixXd & eig_matrix)
{
  return std::vector<float>(
    eig_matrix.data(), eig_matrix.data() + eig_matrix.size());
}

SCManager::SCManager(
  double lidar_height,
  double max_radius,
  double distance_threshold,
  int exclude_recent)
: lidar_height_(lidar_height),
  max_radius_(max_radius),
  distance_threshold_(distance_threshold),
  exclude_recent_(exclude_recent)
{
  if (!std::isfinite(lidar_height_)) {
    throw std::invalid_argument("scan context lidar height must be finite");
  }
  if (!std::isfinite(max_radius_) || max_radius_ <= 0.0) {
    throw std::invalid_argument("scan context max radius must be positive");
  }
  if (!std::isfinite(distance_threshold_) || distance_threshold_ < 0.0) {
    throw std::invalid_argument(
            "scan context distance threshold must be non-negative");
  }
  if (exclude_recent_ < 1) {
    throw std::invalid_argument(
            "scan context exclude_recent must be at least one");
  }
}

Eigen::MatrixXd SCManager::makeScancontext(
  const pcl::PointCloud<SCPointType> & scan_down) const
{
  Eigen::MatrixXd descriptor =
    kNoPoint * Eigen::MatrixXd::Ones(kRings, kSectors);

  for (const auto & raw_point : scan_down.points) {
    if (!std::isfinite(raw_point.x) ||
      !std::isfinite(raw_point.y) ||
      !std::isfinite(raw_point.z))
    {
      continue;
    }

    const double x = raw_point.x;
    const double y = raw_point.y;
    const double z = raw_point.z + lidar_height_;
    const double azimuth_range = std::hypot(x, y);
    if (azimuth_range > max_radius_) {
      continue;
    }

    const double azimuth_degrees =
      xy2theta(raw_point.x, raw_point.y);
    const int ring_idx = std::clamp(
      static_cast<int>(
        std::ceil((azimuth_range / max_radius_) * kRings)),
      1, kRings);
    const int sector_idx = std::clamp(
      static_cast<int>(
        std::ceil((azimuth_degrees / 360.0) * kSectors)),
      1, kSectors);

    const Eigen::Index ring = ring_idx - 1;
    const Eigen::Index sector = sector_idx - 1;
    if (descriptor(ring, sector) < z) {
      descriptor(ring, sector) = z;
    }
  }

  for (Eigen::Index row_idx = 0; row_idx < descriptor.rows(); ++row_idx) {
    for (Eigen::Index col_idx = 0; col_idx < descriptor.cols(); ++col_idx) {
      if (descriptor(row_idx, col_idx) == kNoPoint) {
        descriptor(row_idx, col_idx) = 0.0;
      }
    }
  }
  return descriptor;
}

Eigen::MatrixXd SCManager::makeRingkeyFromScancontext(
  const Eigen::MatrixXd & descriptor) const
{
  Eigen::MatrixXd invariant_key(descriptor.rows(), 1);
  for (Eigen::Index row_idx = 0; row_idx < descriptor.rows(); ++row_idx) {
    invariant_key(row_idx, 0) = descriptor.row(row_idx).mean();
  }
  return invariant_key;
}

Eigen::MatrixXd SCManager::makeSectorkeyFromScancontext(
  const Eigen::MatrixXd & descriptor) const
{
  Eigen::MatrixXd variant_key(1, descriptor.cols());
  for (Eigen::Index col_idx = 0; col_idx < descriptor.cols(); ++col_idx) {
    variant_key(0, col_idx) = descriptor.col(col_idx).mean();
  }
  return variant_key;
}

int SCManager::fastAlignUsingVkey(
  const Eigen::MatrixXd & vkey1,
  const Eigen::MatrixXd & vkey2) const
{
  if (vkey1.cols() == 0 || vkey1.cols() != vkey2.cols()) {
    return 0;
  }

  int best_shift = 0;
  double best_difference =
    std::numeric_limits<double>::infinity();
  for (int shift_idx = 0; shift_idx < vkey1.cols(); ++shift_idx) {
    const Eigen::MatrixXd shifted = circshift(vkey2, shift_idx);
    const double difference = (vkey1 - shifted).norm();
    if (difference < best_difference) {
      best_shift = shift_idx;
      best_difference = difference;
    }
  }
  return best_shift;
}

double SCManager::distDirectSC(
  const Eigen::MatrixXd & scan_context1,
  const Eigen::MatrixXd & scan_context2) const
{
  if (scan_context1.rows() != scan_context2.rows() ||
    scan_context1.cols() != scan_context2.cols())
  {
    return 1.0;
  }

  int effective_columns = 0;
  double similarity_sum = 0.0;
  for (Eigen::Index col_idx = 0;
    col_idx < scan_context1.cols(); ++col_idx)
  {
    const Eigen::VectorXd column1 = scan_context1.col(col_idx);
    const Eigen::VectorXd column2 = scan_context2.col(col_idx);
    const double norm1 = column1.norm();
    const double norm2 = column2.norm();
    if (norm1 == 0.0 || norm2 == 0.0) {
      continue;
    }

    const double similarity = std::clamp(
      column1.dot(column2) / (norm1 * norm2), -1.0, 1.0);
    similarity_sum += similarity;
    ++effective_columns;
  }

  if (effective_columns == 0) {
    return 1.0;
  }
  return 1.0 - similarity_sum / static_cast<double>(effective_columns);
}

std::pair<double, int> SCManager::distanceBtnScanContext(
  const Eigen::MatrixXd & scan_context1,
  const Eigen::MatrixXd & scan_context2) const
{
  if (scan_context1.cols() == 0 ||
    scan_context1.cols() != scan_context2.cols())
  {
    return {std::numeric_limits<double>::infinity(), 0};
  }

  const Eigen::MatrixXd vkey1 =
    makeSectorkeyFromScancontext(scan_context1);
  const Eigen::MatrixXd vkey2 =
    makeSectorkeyFromScancontext(scan_context2);
  const int vkey_shift = fastAlignUsingVkey(vkey1, vkey2);

  const int search_radius = static_cast<int>(std::lround(
      0.5 * kSearchRatio * static_cast<double>(scan_context1.cols())));
  std::vector<int> shifts;
  shifts.reserve(static_cast<std::size_t>(2 * search_radius + 1));
  shifts.push_back(vkey_shift);
  for (int offset = 1; offset <= search_radius; ++offset) {
    const int cols = scan_context1.cols();
    const int positive = (vkey_shift + offset + cols) % cols;
    const int negative = (vkey_shift - offset + cols) % cols;
    shifts.push_back(positive);
    shifts.push_back(negative);
  }
  std::sort(shifts.begin(), shifts.end());
  shifts.erase(std::unique(shifts.begin(), shifts.end()), shifts.end());

  int best_shift = 0;
  double best_distance = std::numeric_limits<double>::infinity();
  for (const int shift : shifts) {
    const Eigen::MatrixXd shifted =
      circshift(scan_context2, shift);
    const double distance =
      distDirectSC(scan_context1, shifted);
    if (distance < best_distance) {
      best_shift = shift;
      best_distance = distance;
    }
  }
  return {best_distance, best_shift};
}

void SCManager::makeAndSaveScancontextAndKeys(
  const pcl::PointCloud<SCPointType> & scan_down)
{
  Eigen::MatrixXd descriptor = makeScancontext(scan_down);
  Eigen::MatrixXd ringkey =
    makeRingkeyFromScancontext(descriptor);
  polarcontexts_.push_back(std::move(descriptor));
  ringkey_vectors_.push_back(eig2stdvec(ringkey));
}

void SCManager::popOldest(std::size_t count)
{
  const std::size_t drop_count = std::min(
    count, std::min(polarcontexts_.size(), ringkey_vectors_.size()));
  if (drop_count == 0) {
    return;
  }
  polarcontexts_.erase(
    polarcontexts_.begin(),
    polarcontexts_.begin() + static_cast<std::ptrdiff_t>(drop_count));
  ringkey_vectors_.erase(
    ringkey_vectors_.begin(),
    ringkey_vectors_.begin() + static_cast<std::ptrdiff_t>(drop_count));
}

std::pair<int, float> SCManager::detectLoopClosureID(
  std::size_t query_index, std::size_t history_begin)
{
  const std::vector<ScanContextMatch> candidates =
    detectLoopCandidates(query_index, history_begin, 1);
  if (candidates.empty())
  {
    return {-1, 0.0f};
  }
  return {
    static_cast<int>(candidates.front().history_index),
    candidates.front().yaw_radians};
}

std::vector<ScanContextMatch> SCManager::detectLoopCandidates(
  std::size_t query_index,
  std::size_t history_begin,
  std::size_t max_candidates) const
{
  if (query_index >= polarcontexts_.size() ||
    query_index >= ringkey_vectors_.size() ||
    query_index < static_cast<std::size_t>(exclude_recent_))
  {
    return {};
  }

  const std::size_t history_count =
    query_index - static_cast<std::size_t>(exclude_recent_) + 1;
  return detectCandidatesForDescriptor(
    polarcontexts_[query_index],
    ringkey_vectors_[query_index],
    history_begin,
    history_count,
    max_candidates);
}

std::pair<int, float> SCManager::detectLoopClosureIDForScan(
  const pcl::PointCloud<SCPointType> & scan,
  int exclude_recent) const
{
  const std::vector<ScanContextMatch> candidates =
    detectLoopCandidatesForScan(scan, exclude_recent, 1);
  if (candidates.empty())
  {
    return {-1, 0.0f};
  }
  return {
    static_cast<int>(candidates.front().history_index),
    candidates.front().yaw_radians};
}

std::vector<ScanContextMatch> SCManager::detectLoopCandidatesForScan(
  const pcl::PointCloud<SCPointType> & scan,
  int exclude_recent,
  std::size_t max_candidates) const
{
  const int excluded = exclude_recent < 0
    ? exclude_recent_
    : exclude_recent;
  if (scan.empty() || excluded < 0 ||
    polarcontexts_.size() <= static_cast<std::size_t>(excluded))
  {
    return {};
  }

  const Eigen::MatrixXd descriptor = makeScancontext(scan);
  const std::vector<float> query_key =
    eig2stdvec(makeRingkeyFromScancontext(descriptor));
  const std::size_t history_count =
    polarcontexts_.size() - static_cast<std::size_t>(excluded);
  return detectCandidatesForDescriptor(
    descriptor,
    query_key,
    0,
    history_count,
    max_candidates);
}

std::vector<ScanContextMatch> SCManager::detectCandidatesForDescriptor(
  const Eigen::MatrixXd & query_descriptor,
  const std::vector<float> & query_key,
  std::size_t history_begin,
  std::size_t history_end,
  std::size_t max_candidates) const
{
  if (max_candidates == 0 ||
    history_begin >= history_end ||
    history_end > polarcontexts_.size() ||
    history_end > ringkey_vectors_.size())
  {
    return {};
  }

  KeyMat history_keys(
    ringkey_vectors_.begin() + static_cast<std::ptrdiff_t>(history_begin),
    ringkey_vectors_.begin() +
    static_cast<std::ptrdiff_t>(history_end));
  InvKeyTree ringkey_tree(kRings, history_keys, 10);

  const std::size_t candidate_count = std::min(
    static_cast<std::size_t>(kCandidatesFromTree), history_end - history_begin);
  std::vector<std::size_t> candidate_indices(candidate_count);
  std::vector<float> candidate_distances(candidate_count);
  nanoflann::KNNResultSet<float> result_set(candidate_count);
  result_set.init(candidate_indices.data(), candidate_distances.data());

  ringkey_tree.index->findNeighbors(
    result_set, query_key.data(), nanoflann::SearchParams(10));

  const std::size_t found_count = result_set.size();
  if (found_count == 0) {
    return {};
  }

  std::vector<ScanContextMatch> matches;
  matches.reserve(max_candidates);
  for (std::size_t candidate_idx = 0;
    candidate_idx < found_count; ++candidate_idx)
  {
    const std::size_t history_index =
      history_begin + candidate_indices[candidate_idx];
    const auto match = distanceBtnScanContext(
      query_descriptor,
      polarcontexts_[history_index]);
    if (std::isfinite(match.first) &&
      match.first < distance_threshold_)
    {
      matches.push_back(ScanContextMatch{
        history_index,
        match.first,
        static_cast<float>(
          static_cast<double>(match.second) *
          kUnitSectorAngleDegrees * kPi / 180.0)});
    }
  }
  std::sort(
    matches.begin(),
    matches.end(),
    [](const ScanContextMatch & left, const ScanContextMatch & right)
    {
      if (left.distance != right.distance)
      {
        return left.distance < right.distance;
      }
      return left.history_index < right.history_index;
    });
  if (matches.size() > max_candidates)
  {
    matches.resize(max_candidates);
  }
  return matches;
}

std::size_t SCManager::size() const
{
  return polarcontexts_.size();
}

}  // namespace lio_sc_pgo
