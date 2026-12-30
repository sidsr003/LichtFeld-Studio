/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

// The interactive step between parallel tracking and submap merging.

#include "manual_merge.hpp"
#include "submap_merge.hpp"

#include <functional>
#include <span>

namespace lfs::slam {

    // A connection together with everything needed to place and fuse the two clips.
    struct SolvedConnection {
        ManualConnectionResult result;
        manual::Link link;                        // matches are the inliers only
        std::vector<uint32_t> keyframes_a;        // keyframe id of each link view of clip a
        std::vector<uint32_t> keyframes_b;
    };

    // Gravity in a submap's coordinates, if it can be told reliably from its cameras and points.
    [[nodiscard]] std::optional<Eigen::Vector3d> estimateSubmapDown(const TrackedSubmap& submap);

    // Matches the keyframes of the two time ranges against each other and aligns the two maps.
    // `down` holds gravity for each submap, where it could be estimated.
    [[nodiscard]] SolvedConnection solveManualConnection(const ManualConnection& connection,
                                                         std::span<const TrackedSubmap> submaps,
                                                         std::span<const std::optional<Eigen::Vector3d>> down);

    // Turns the usable connections into one rigid placement per clip: further matches are searched
    // among everything the roughly placed clips both see, and the placement is solved again with
    // them. Null if no connection is usable.
    [[nodiscard]] std::shared_ptr<const ManualPlan> planManualMerge(
        std::span<const SolvedConnection> solved, std::span<const TrackedSubmap> submaps,
        std::span<const std::optional<Eigen::Vector3d>> down, std::stop_token stop);

    // Lists each submap's keyframes with an image for each. Thumbnails are written to
    // `thumbnail_directory` for keyframes that have no saved camera image.
    [[nodiscard]] std::vector<ManualClip> describeClips(
        std::span<const TrackedSubmap> submaps, const std::vector<std::string>& labels,
        const std::vector<ParallelSubmapResult::ImagePaths>& images,
        const std::vector<std::unordered_map<uint64_t, core::Tensor>>& thumbnails,
        const std::filesystem::path& thumbnail_directory);

    // Publishes the clips and answers requests until the user asks to merge (returns the plan) or
    // `stop` is requested (returns null).
    [[nodiscard]] std::shared_ptr<const ManualPlan> runManualMatching(
        std::span<const TrackedSubmap> submaps, std::vector<ManualClip> clips, ManualMatchingMailbox& mailbox,
        const std::function<void(const ManualMatchingState&)>& publish, std::stop_token stop);

} // namespace lfs::slam
