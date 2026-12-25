#include "map_store.hpp"

#include <array>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <limits>
#include <set>
#include <sstream>
#include <string>
#include <system_error>
#include <unistd.h>

namespace lio_sc_pgo {
namespace {
constexpr std::array<char, 8> kMagic{'S', 'C', 'P', 'G', 'O', 'M', 'A', 'P'};
constexpr std::uint32_t kFormatVersion = 1;
constexpr std::uint64_t kMaxKeyframes = 100000;
constexpr std::uint64_t kMaxPointsPerKeyframe = 2000000;
constexpr std::uint64_t kMaxTotalPoints = 50000000;
constexpr std::uint64_t kMaxMapFrameBytes = 256;
constexpr std::uint64_t kFnvOffset = 14695981039346656037ULL;
constexpr std::uint64_t kFnvPrime = 1099511628211ULL;

std::uint64_t appendChecksum(std::uint64_t checksum, const void *data, std::size_t size) {
  const auto *bytes = static_cast<const unsigned char *>(data);
  for (std::size_t index = 0; index < size; ++index) {
    checksum ^= static_cast<std::uint64_t>(bytes[index]);
    checksum *= kFnvPrime;
  }
  return checksum;
}

template <typename Value>
bool writeValue(std::ostream &stream, std::uint64_t &checksum, const Value &value) {
  stream.write(reinterpret_cast<const char *>(&value), static_cast<std::streamsize>(sizeof(Value)));
  if (!stream) { return false; }
  checksum = appendChecksum(checksum, &value, sizeof(Value));
  return true;
}

bool writeBytes(std::ostream &stream, std::uint64_t &checksum, const void *data, std::size_t size) {
  stream.write(static_cast<const char *>(data), static_cast<std::streamsize>(size));
  if (!stream) { return false; }
  checksum = appendChecksum(checksum, data, size);
  return true;
}

template <typename Value>
bool readValue(std::istream &stream, std::uint64_t &checksum, Value &value) {
  stream.read(reinterpret_cast<char *>(&value), static_cast<std::streamsize>(sizeof(Value)));
  if (!stream) { return false; }
  checksum = appendChecksum(checksum, &value, sizeof(Value));
  return true;
}

bool readBytes(std::istream &stream, std::uint64_t &checksum, void *data, std::size_t size) {
  stream.read(static_cast<char *>(data), static_cast<std::streamsize>(size));
  if (!stream) { return false; }
  checksum = appendChecksum(checksum, data, size);
  return true;
}

bool hostIsLittleEndian() {
  const std::uint16_t marker = 1;
  return *reinterpret_cast<const unsigned char *>(&marker) == 1;
}

bool validPose(const gtsam::Pose3 &pose) {
  if (!pose.matrix().allFinite()) { return false; }
  const Eigen::Quaterniond quaternion = pose.rotation().toQuaternion();
  return std::isfinite(quaternion.norm()) && quaternion.norm() > 1e-9;
}

bool writePose(std::ostream &stream, std::uint64_t &checksum, const gtsam::Pose3 &pose) {
  const auto quaternion = pose.rotation().toQuaternion();
  const gtsam::Point3 &translation = pose.translation();
  return writeValue(stream, checksum, translation.x()) && writeValue(stream, checksum, translation.y()) &&
         writeValue(stream, checksum, translation.z()) && writeValue(stream, checksum, quaternion.x()) &&
         writeValue(stream, checksum, quaternion.y()) && writeValue(stream, checksum, quaternion.z()) &&
         writeValue(stream, checksum, quaternion.w());
}

bool readPose(std::istream &stream, std::uint64_t &checksum, gtsam::Pose3 &pose) {
  double tx = 0.0;
  double ty = 0.0;
  double tz = 0.0;
  double qx = 0.0;
  double qy = 0.0;
  double qz = 0.0;
  double qw = 0.0;
  if (!readValue(stream, checksum, tx) || !readValue(stream, checksum, ty) || !readValue(stream, checksum, tz) ||
      !readValue(stream, checksum, qx) || !readValue(stream, checksum, qy) || !readValue(stream, checksum, qz) ||
      !readValue(stream, checksum, qw)) {
    return false;
  }
  Eigen::Quaterniond quaternion(qw, qx, qy, qz);
  if (!quaternion.coeffs().allFinite() || quaternion.norm() < 1e-9) { return false; }
  quaternion.normalize();
  pose = gtsam::Pose3(gtsam::Rot3::Quaternion(quaternion.w(), quaternion.x(), quaternion.y(), quaternion.z()),
                      gtsam::Point3(tx, ty, tz));
  return validPose(pose);
}

bool validateMap(const PersistentMap &map, std::string &error) {
  if (map.next_keyframe_index > std::numeric_limits<std::uint64_t>::max() / 2) {
    error = "next_keyframe_index is out of range";
    return false;
  }
  if (map.map_frame.empty() || map.map_frame.size() > kMaxMapFrameBytes) {
    error = "map_frame is empty or too long";
    return false;
  }
  if (map.keyframes.empty() || map.keyframes.size() > kMaxKeyframes) {
    error = "keyframe count is empty or exceeds the safety limit";
    return false;
  }
  std::set<std::uint64_t> indices;
  std::uint64_t total_points = 0;
  for (const auto &keyframe : map.keyframes) {
    if (!indices.insert(keyframe.index).second) {
      error = "duplicate keyframe index";
      return false;
    }
    if (keyframe.index >= map.next_keyframe_index) {
      error = "keyframe index is not lower than next_keyframe_index";
      return false;
    }
    if (!validPose(keyframe.pose)) {
      error = "keyframe pose is invalid";
      return false;
    }
    if (!keyframe.cloud || keyframe.cloud->empty() || keyframe.cloud->size() > kMaxPointsPerKeyframe) {
      error = "keyframe cloud is empty or exceeds the safety limit";
      return false;
    }
    total_points += keyframe.cloud->size();
    if (total_points > kMaxTotalPoints) {
      error = "persistent map exceeds the total point safety limit";
      return false;
    }
  }
  return true;
}
} // namespace

bool savePersistentMap(const std::string &path, const PersistentMap &map, std::string &error) {
  error.clear();
  if (!hostIsLittleEndian()) {
    error = "persistent map format requires a little-endian host";
    return false;
  }
  if (path.empty() || !validateMap(map, error)) {
    if (path.empty()) { error = "persistent map path is empty"; }
    return false;
  }
  if (map.version != kFormatVersion) {
    error = "unsupported persistent map version";
    return false;
  }

  const std::filesystem::path destination(path);
  const std::filesystem::path directory = destination.has_parent_path() ? destination.parent_path() : ".";
  std::error_code filesystem_error;
  std::filesystem::create_directories(directory, filesystem_error);
  if (filesystem_error) {
    error = "cannot create map directory: " + filesystem_error.message();
    return false;
  }
  const std::filesystem::path temporary =
      destination.string() + ".tmp." + std::to_string(static_cast<long long>(::getpid()));

  bool ok = true;
  try {
    std::ofstream stream(temporary, std::ios::binary | std::ios::trunc);
    if (!stream) {
      error = "cannot open temporary map file";
      return false;
    }
    std::uint64_t checksum = kFnvOffset;
    ok = writeBytes(stream, checksum, kMagic.data(), kMagic.size()) &&
         writeValue(stream, checksum, kFormatVersion) &&
         writeValue(stream, checksum, map.next_keyframe_index) &&
         writeValue(stream, checksum, static_cast<std::uint32_t>(map.map_frame.size())) &&
         writeBytes(stream, checksum, map.map_frame.data(), map.map_frame.size()) &&
         writeValue(stream, checksum, static_cast<std::uint32_t>(map.keyframes.size()));
    if (ok) {
      for (const auto &keyframe : map.keyframes) {
        if (!writeValue(stream, checksum, keyframe.index) || !writePose(stream, checksum, keyframe.pose) ||
            !writeValue(stream, checksum, static_cast<std::uint32_t>(keyframe.cloud->size()))) {
          ok = false;
          break;
        }
        for (const auto &point : keyframe.cloud->points) {
          if (!std::isfinite(point.x) || !std::isfinite(point.y) || !std::isfinite(point.z) ||
              !std::isfinite(point.intensity)) {
            ok = false;
            error = "keyframe cloud contains a non-finite value";
            break;
          }
          if (!writeValue(stream, checksum, point.x) || !writeValue(stream, checksum, point.y) ||
              !writeValue(stream, checksum, point.z) || !writeValue(stream, checksum, point.intensity)) {
            ok = false;
            break;
          }
        }
        if (!ok) { break; }
      }
    }
    if (ok) {
      stream.write(reinterpret_cast<const char *>(&checksum), sizeof(checksum));
      ok = static_cast<bool>(stream);
    }
    stream.flush();
    ok = ok && static_cast<bool>(stream);
    if (!ok) {
      if (error.empty()) { error = "failed while writing temporary map file"; }
      stream.close();
      std::filesystem::remove(temporary, filesystem_error);
      return false;
    }
  } catch (const std::exception &exception) {
    error = std::string("map serialization failed: ") + exception.what();
    std::filesystem::remove(temporary, filesystem_error);
    return false;
  }

  const int fd = ::open(temporary.c_str(), O_RDONLY);
  if (fd < 0 || ::fsync(fd) != 0) {
    error = std::string("cannot sync temporary map file: ") + std::strerror(errno);
    if (fd >= 0) { ::close(fd); }
    std::filesystem::remove(temporary, filesystem_error);
    return false;
  }
  ::close(fd);
  std::filesystem::rename(temporary, destination, filesystem_error);
  if (filesystem_error) {
    error = "cannot replace persistent map: " + filesystem_error.message();
    std::filesystem::remove(temporary, filesystem_error);
    return false;
  }
  return true;
}

bool loadPersistentMap(const std::string &path, PersistentMap &map, std::string &error) {
  error.clear();
  map = PersistentMap{};
  if (path.empty()) {
    error = "persistent map path is empty";
    return false;
  }
  std::ifstream stream(path, std::ios::binary);
  if (!stream) {
    error = "cannot open persistent map";
    return false;
  }
  std::uint64_t checksum = kFnvOffset;
  std::array<char, kMagic.size()> magic{};
  std::uint32_t version = 0;
  std::uint32_t frame_size = 0;
  std::uint32_t keyframe_count = 0;
  if (!readBytes(stream, checksum, magic.data(), magic.size()) || magic != kMagic ||
      !readValue(stream, checksum, version) || version != kFormatVersion ||
      !readValue(stream, checksum, map.next_keyframe_index) ||
      !readValue(stream, checksum, frame_size) || frame_size == 0 || frame_size > kMaxMapFrameBytes) {
    error = "invalid persistent map header or version";
    return false;
  }
  map.version = version;
  map.map_frame.resize(frame_size);
  if (!readBytes(stream, checksum, map.map_frame.data(), map.map_frame.size()) ||
      !readValue(stream, checksum, keyframe_count) || keyframe_count == 0 || keyframe_count > kMaxKeyframes) {
    error = "invalid persistent map metadata";
    return false;
  }
  map.keyframes.reserve(keyframe_count);
  std::uint64_t total_points = 0;
  for (std::uint32_t keyframe_number = 0; keyframe_number < keyframe_count; ++keyframe_number) {
    PersistentKeyframe keyframe;
    std::uint32_t point_count = 0;
    if (!readValue(stream, checksum, keyframe.index) || !readPose(stream, checksum, keyframe.pose) ||
        !readValue(stream, checksum, point_count) || point_count == 0 || point_count > kMaxPointsPerKeyframe) {
      error = "invalid persistent map keyframe";
      return false;
    }
    total_points += point_count;
    if (total_points > kMaxTotalPoints) {
      error = "persistent map exceeds the total point safety limit";
      return false;
    }
    keyframe.cloud = boost::make_shared<PointCloud>();
    keyframe.cloud->points.reserve(point_count);
    for (std::uint32_t point_number = 0; point_number < point_count; ++point_number) {
      SCPointType point;
      if (!readValue(stream, checksum, point.x) || !readValue(stream, checksum, point.y) ||
          !readValue(stream, checksum, point.z) || !readValue(stream, checksum, point.intensity) ||
          !std::isfinite(point.x) || !std::isfinite(point.y) || !std::isfinite(point.z) ||
          !std::isfinite(point.intensity)) {
        error = "invalid point in persistent map";
        return false;
      }
      keyframe.cloud->push_back(point);
    }
    keyframe.cloud->width = point_count;
    keyframe.cloud->height = 1;
    keyframe.cloud->is_dense = true;
    map.keyframes.push_back(std::move(keyframe));
  }
  std::uint64_t stored_checksum = 0;
  stream.read(reinterpret_cast<char *>(&stored_checksum), sizeof(stored_checksum));
  if (!stream || stored_checksum != checksum) {
    error = "persistent map checksum mismatch";
    map = PersistentMap{};
    return false;
  }
  if (stream.peek() != std::ifstream::traits_type::eof()) {
    error = "persistent map contains trailing data";
    map = PersistentMap{};
    return false;
  }
  if (!validateMap(map, error)) {
    map = PersistentMap{};
    return false;
  }
  return true;
}
} // namespace lio_sc_pgo
