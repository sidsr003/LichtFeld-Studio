/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

// Capture Home: finds the moments at which several videos of a house show the same place, before
// any of them is reconstructed.

#include <cstdint>
#include <filesystem>
#include <mutex>
#include <stop_token>
#include <string>
#include <vector>

namespace lfs::slam {

    struct MatcherVideo {
        std::filesystem::path path;
        double duration = 0.0;
        std::vector<double> times;                     // of the frames that were compared
        std::vector<std::filesystem::path> thumbnails; // one per time, upright
    };

    struct VideoMatch {
        uint32_t first = 0, second = 0; // videos
        double first_time = 0.0, second_time = 0.0;
        uint32_t inliers = 0; // feature matches that fit one change of viewpoint
        uint32_t support = 0; // how many of five neighbouring moments also match
    };

    struct VideoMatches {
        std::vector<MatcherVideo> videos;
        std::vector<VideoMatch> matches; // the best few places for each pair of videos
    };

    struct MatcherProgress {
        double fraction = 0.0;
        std::string message;
    };

    class VideoMatcher {
    public:
        // Blocks until done. Thumbnails are written into `work_directory`. Throws on a video that
        // cannot be read, and once cancelled.
        [[nodiscard]] VideoMatches run(const std::vector<std::filesystem::path>& videos,
                                       const std::filesystem::path& work_directory);

        // Both may be called from another thread while run() is working.
        void cancel() { stop_.request_stop(); }
        [[nodiscard]] MatcherProgress progress() const {
            std::lock_guard lock(mutex_);
            return progress_;
        }

    private:
        void report(double fraction, std::string message) {
            std::lock_guard lock(mutex_);
            progress_ = {fraction, std::move(message)};
        }

        std::stop_source stop_;
        mutable std::mutex mutex_;
        MatcherProgress progress_;
    };

} // namespace lfs::slam
