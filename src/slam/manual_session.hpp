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

    // Matches the keyframes of the two time ranges against each other and aligns the two maps.
    [[nodiscard]] SolvedConnection solveManualConnection(const ManualConnection& connection,
                                                         std::span<const TrackedSubmap> submaps);

    // Turns the usable connections into a placement for the merge. Null if none is usable.
    [[nodiscard]] std::shared_ptr<const ManualPlan> planManualMerge(std::span<const SolvedConnection> solved,
                                                                    size_t submap_count, bool auto_rest);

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
