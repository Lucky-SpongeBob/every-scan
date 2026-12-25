#pragma once

#include "registration.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace lio_sc_pgo {
struct PersistentKeyframe {
  std::uint64_t index{0};
  gtsam::Pose3 pose;
  PointCloudPtr cloud;
};

struct PersistentMap {
  std::uint32_t version{1};
  std::uint64_t next_keyframe_index{0};
  std::string map_frame;
  std::vector<PersistentKeyframe> keyframes;
};

// Writes through a same-directory temporary file, fsyncs it, and renames it
// atomically. The payload is protected by a trailing FNV-1a checksum.
bool savePersistentMap(const std::string &path, const PersistentMap &map, std::string &error);

// Fails closed on truncated, oversized, non-finite, duplicate-index, or
// checksum-invalid files. The caller must not overwrite a rejected map.
bool loadPersistentMap(const std::string &path, PersistentMap &map, std::string &error);
} // namespace lio_sc_pgo
