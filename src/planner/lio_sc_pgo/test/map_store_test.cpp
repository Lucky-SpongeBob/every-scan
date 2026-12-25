#include "map_store.hpp"
#include "pose_graph.hpp"

#include <cmath>
#include <cstdlib>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <unistd.h>

namespace {
void require(bool condition, const char *message) {
  if (!condition) {
    std::cerr << message << '\n';
    std::exit(1);
  }
}

lio_sc_pgo::PointCloudPtr makeCloud(float x, float y) {
  auto cloud = boost::make_shared<lio_sc_pgo::PointCloud>();
  lio_sc_pgo::SCPointType point;
  for (int row = 0; row < 8; ++row) {
    for (int column = 0; column < 8; ++column) {
      point.x = x + 0.25F * static_cast<float>(column);
      point.y = y + 0.25F * static_cast<float>(row);
      point.z = 0.15F * static_cast<float>((row + column) % 4);
      point.intensity = 10.0F + static_cast<float>(row);
      cloud->push_back(point);
    }
  }
  cloud->width = cloud->size();
  cloud->height = 1;
  cloud->is_dense = true;
  return cloud;
}
} // namespace

int main() {
  using namespace lio_sc_pgo;
  const std::filesystem::path path =
      std::filesystem::temp_directory_path() / ("sc_pgo_map_test_" + std::to_string(::getpid()) + ".bin");

  PersistentMap original;
  original.next_keyframe_index = 7;
  original.map_frame = "camera_init";
  original.keyframes.push_back(
      PersistentKeyframe{2, gtsam::Pose3(gtsam::Rot3::Rz(0.1), gtsam::Point3(0.5, -0.2, 0.1)), makeCloud(0.0F, 0.0F)});
  original.keyframes.push_back(
      PersistentKeyframe{4, gtsam::Pose3(gtsam::Rot3::Rz(-0.4), gtsam::Point3(2.0, 1.5, 0.0)), makeCloud(1.0F, -0.5F)});

  std::string error;
  require(savePersistentMap(path.string(), original, error), "persistent map save must succeed");
  require(std::filesystem::exists(path), "saved map file must exist");

  PersistentMap loaded;
  require(loadPersistentMap(path.string(), loaded, error), "persistent map load must succeed");
  require(loaded.map_frame == original.map_frame && loaded.next_keyframe_index == original.next_keyframe_index,
          "persistent map metadata must round-trip");
  require(loaded.keyframes.size() == original.keyframes.size(), "persistent map keyframe count must round-trip");
  require(loaded.keyframes.front().index == 2 && loaded.keyframes.back().index == 4,
          "persistent map indices must round-trip");
  const PoseDelta pose_error = poseDelta(original.keyframes.back().pose, loaded.keyframes.back().pose);
  require(pose_error.translation < 1e-9 && pose_error.rotation < 1e-9, "persistent poses must round-trip");
  require(loaded.keyframes.front().cloud->size() == original.keyframes.front().cloud->size(),
          "persistent clouds must round-trip");
  require(std::abs(loaded.keyframes.front().cloud->front().intensity - 10.0F) < 1e-9F,
          "point intensity must round-trip");

  PoseGraphConfig graph_config;
  graph_config.max_global_keyframes = 16;
  graph_config.scan_context_exclude_recent = 2;
  graph_config.scan_context_distance_threshold = 1.0;
  PoseGraph graph(graph_config);
  require(graph.importPersistentMap(loaded, error), "pose graph must import a valid persistent map");
  require(graph.globalCount() == loaded.keyframes.size() && graph.activeEmpty(),
          "imported map must populate history without fabricating active poses");
  const ScanCandidate candidate = graph.findRelocalizationCandidate(loaded.keyframes.back().cloud);
  require(candidate.valid && candidate.keyframe_index == loaded.keyframes.back().index,
          "loaded Scan Context history must support startup relocalization");

  {
    const std::uintmax_t file_size = std::filesystem::file_size(path);
    std::fstream corrupted(path, std::ios::binary | std::ios::in | std::ios::out);
    corrupted.seekg(static_cast<std::streamoff>(file_size - sizeof(std::uint64_t) - 1));
    char byte = 0;
    corrupted.read(&byte, 1);
    byte ^= 0x01;
    corrupted.seekp(static_cast<std::streamoff>(file_size - sizeof(std::uint64_t) - 1));
    corrupted.write(&byte, 1);
    corrupted.close();
  }
  require(!loadPersistentMap(path.string(), loaded, error), "checksum corruption must fail closed");

  {
    std::ofstream stream(path, std::ios::binary | std::ios::trunc);
    stream << "broken";
  }
  require(!loadPersistentMap(path.string(), loaded, error), "a truncated persistent map must fail closed");
  std::error_code ignored;
  std::filesystem::remove(path, ignored);
  return 0;
}
