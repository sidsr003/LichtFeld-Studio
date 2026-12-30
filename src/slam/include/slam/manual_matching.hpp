/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

// Manual clip matching: after parallel tracking, the user says which parts of which clips show
// the same place, and those connections decide how the per-clip maps are joined.

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <mutex>
#include <optional>
#include <stop_token>
#include <string>
#include <utility>
#include <vector>

namespace lfs::slam {

    // Two stretches of video that show the same place. Times are seconds from each clip's start.
    struct ManualConnection {
        uint32_t id = 0;
        uint32_t clip_a = 0;
        double a_start = 0.0;
        double a_end = 0.0;
        uint32_t clip_b = 0;
        double b_start = 0.0;
        double b_end = 0.0;

        bool operator==(const ManualConnection&) const = default;
    };

    enum class ManualStatus : uint8_t {
        Pending,     // not tested yet
        Matched,     // well constrained
        Weak,        // usable, but poorly constrained
        NoKeyframes, // a range holds no tracked keyframe
        NoMatches,   // the two ranges have too few matching features
        No3d,        // features match, but neither clip knows their 3D position
        NoFit,       // the matches do not agree on one alignment (likely a different place)
        NoScale,     // they agree, but the relative scale or rotation is undetermined
    };

    [[nodiscard]] constexpr const char* manualStatusName(const ManualStatus status) {
        switch (status) {
        case ManualStatus::Pending: return "pending";
        case ManualStatus::Matched: return "matched";
        case ManualStatus::Weak: return "weak";
        case ManualStatus::NoKeyframes: return "no_keyframes";
        case ManualStatus::NoMatches: return "no_matches";
        case ManualStatus::No3d: return "no_3d";
        case ManualStatus::NoFit: return "no_fit";
        case ManualStatus::NoScale: return "no_scale";
        }
        return "pending";
    }

    struct ManualConnectionResult {
        ManualConnection connection;
        ManualStatus status = ManualStatus::Pending;
        size_t matches = 0; // feature matches between the two ranges
        size_t inliers = 0; // of those, the ones agreeing with the alignment
        double median_px = 0.0;
        double scale_uncertainty = 0.0;        // relative, one standard deviation
        double rotation_uncertainty_deg = 0.0; // one standard deviation
        bool levelled = false;                 // both clips were kept level with gravity
        double tilt_deg = 0.0;                 // tilt these frames alone would have given
    };

    struct ManualKeyframe {
        double time = 0.0; // seconds from the start of its clip
        std::filesystem::path image;
    };

    struct ManualClip {
        std::string label;
        double duration = 0.0;
        int display_rotation = 0; // clockwise degrees the images must be turned to be upright
        std::vector<ManualKeyframe> keyframes;
    };

    // What the user interface needs while the session waits for connections.
    struct ManualMatchingState {
        bool waiting = false; // tracking is done and the session accepts requests
        bool busy = false;    // a request is being processed
        uint64_t revision = 0;
        std::vector<ManualClip> clips;
        std::vector<ManualConnectionResult> results;
    };

    struct ManualRequest {
        bool finish = false; // join the clips and continue; otherwise only test
        std::vector<ManualConnection> connections;
    };

    // Carries requests from the user interface thread to the waiting session thread.
    class ManualMatchingMailbox {
    public:
        void post(ManualRequest request) {
            {
                std::lock_guard lock(mutex_);
                requests_.push_back(std::move(request));
            }
            changed_.notify_all();
        }

        // Blocks until a request arrives. Returns nothing once `stop` is requested.
        [[nodiscard]] std::optional<ManualRequest> wait(const std::stop_token stop) {
            std::unique_lock lock(mutex_);
            if (!changed_.wait(lock, stop, [this] { return !requests_.empty(); }))
                return std::nullopt;
            ManualRequest request = std::move(requests_.front());
            requests_.pop_front();
            return request;
        }

    private:
        std::mutex mutex_;
        std::condition_variable_any changed_;
        std::deque<ManualRequest> requests_;
    };

} // namespace lfs::slam
