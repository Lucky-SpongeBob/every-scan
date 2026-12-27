#pragma once

#include <cstddef>
#include <memory>
#include <utility>
#include <vector>

#include <Eigen/Dense>

#include <pcl/point_cloud.h>
#include <pcl/point_types.h>

#include "lio_sc_pgo/scancontext/KDTreeVectorOfVectorsAdaptor.h"

namespace lio_sc_pgo
{

using SCPointType = pcl::PointXYZI;
using KeyMat = std::vector<std::vector<float>>;
using InvKeyTree = KDTreeVectorOfVectorsAdaptor<KeyMat, float>;

struct ScanContextMatch
{
  std::size_t history_index{0};
  double distance{0.0};
  float yaw_radians{0.0F};
};

float xy2theta(float x, float y);
Eigen::MatrixXd circshift(const Eigen::MatrixXd & matrix, int num_shift);
std::vector<float> eig2stdvec(const Eigen::MatrixXd & eig_matrix);

class SCManager
{
public:
  SCManager(
    double lidar_height = 0.0,
    double max_radius = 80.0,
    double distance_threshold = 0.2,
    int exclude_recent = 30);

  Eigen::MatrixXd makeScancontext(
    const pcl::PointCloud<SCPointType> & scan_down) const;
  Eigen::MatrixXd makeRingkeyFromScancontext(
    const Eigen::MatrixXd & descriptor) const;
  Eigen::MatrixXd makeSectorkeyFromScancontext(
    const Eigen::MatrixXd & descriptor) const;

  int fastAlignUsingVkey(
    const Eigen::MatrixXd & vkey1,
    const Eigen::MatrixXd & vkey2) const;
  double distDirectSC(
    const Eigen::MatrixXd & scan_context1,
    const Eigen::MatrixXd & scan_context2) const;
  std::pair<double, int> distanceBtnScanContext(
    const Eigen::MatrixXd & scan_context1,
    const Eigen::MatrixXd & scan_context2) const;

  void makeAndSaveScancontextAndKeys(
    const pcl::PointCloud<SCPointType> & scan_down);

  // Restricts candidates to the saved descriptor window starting at history_begin.
  std::pair<int, float> detectLoopClosureID(
    std::size_t query_index, std::size_t history_begin);

  // Return thresholded candidates in descriptor-distance order. Pose-graph
  // callers use the additional entries to reject geometrically impossible
  // matches in repetitive corridors.
  std::vector<ScanContextMatch> detectLoopCandidates(
    std::size_t query_index,
    std::size_t history_begin,
    std::size_t max_candidates = 3) const;

  // Searches the saved history with a live scan without inserting it into the
  // descriptor database. The newest exclude_recent descriptors are ignored.
  std::pair<int, float> detectLoopClosureIDForScan(
    const pcl::PointCloud<SCPointType> & scan,
    int exclude_recent = -1) const;

  std::vector<ScanContextMatch> detectLoopCandidatesForScan(
    const pcl::PointCloud<SCPointType> & scan,
    int exclude_recent = -1,
    std::size_t max_candidates = 3) const;

  // Drop descriptors and ring keys from the bounded keyframe history.
  void popOldest(std::size_t count);

  std::size_t size() const;

private:
  std::vector<ScanContextMatch> detectCandidatesForDescriptor(
    const Eigen::MatrixXd & query_descriptor,
    const std::vector<float> & query_key,
    std::size_t history_begin,
    std::size_t history_end,
    std::size_t max_candidates) const;

  static constexpr int kRings = 20;
  static constexpr int kSectors = 60;
  static constexpr int kCandidatesFromTree = 8;
  static constexpr double kSearchRatio = 0.1;
  static constexpr double kUnitSectorAngleDegrees =
    360.0 / static_cast<double>(kSectors);

  double lidar_height_;
  double max_radius_;
  double distance_threshold_;
  int exclude_recent_;

  std::vector<Eigen::MatrixXd> polarcontexts_;
  KeyMat ringkey_vectors_;
};

}  // namespace lio_sc_pgo
