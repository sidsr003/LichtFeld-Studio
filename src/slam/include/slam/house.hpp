/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

// Capture Home: one map built video by video. After each video the session waits, and the next
// one continues the camera path from a moment of an earlier one, chosen by the user or found.

#include <condition_variable>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <mutex>
#include <optional>
#include <stop_token>
#include <string>
#include <vector>

namespace lfs::slam {

    struct HouseMoment {
        uint32_t video = 0; // index in HouseState::videos
        double time = 0.0;  // seconds into that video
    };

    // The next video, or a part of it, and where it starts.
    struct HouseRoom {
        std::filesystem::path video;
        std::optional<HouseMoment> start; // empty: searched for in the whole map
        double begin = 0.0;               // seconds: the part of the video to use
        std::optional<double> end;        // empty: to the end
        bool reverse = false;             // track that part backwards, from `end` to `begin`
    };

    // Where a video was found to continue.
    struct HouseJoin {
        HouseMoment from;      // the view of the map it matched
        double own_time = 0.0; // seconds into the joining video at which it matched
    };

    struct HouseKeyframe {
        double time = 0.0; // seconds from the start of its video
        std::filesystem::path image;
    };

    struct HouseVideo {
        std::filesystem::path path;
        int display_rotation = 0;             // clockwise degrees that turn the images upright
        std::vector<HouseKeyframe> keyframes; // empty if the video never joined the map
        std::optional<HouseJoin> join;        // not set for the first video
    };

    struct HouseState {
        bool waiting = false; // the map is ready for another video
        std::vector<HouseVideo> videos;
        uint32_t round = 0; // counts the times the session has asked for a video
        std::string error;  // why the last chosen video could not be opened
    };

    // Carries the user's choices from the interface to the waiting session.
    class HouseMailbox {
    public:
        // The session is ready for one choice.
        void invite() {
            std::lock_guard lock(mutex_);
            invited_ = true;
        }

        // Both are refused unless the session is waiting for a choice.
        [[nodiscard]] bool add(HouseRoom room) { return post(std::move(room)); }
        [[nodiscard]] bool finish() { return post(std::nullopt); }

        // Releases a waiting session that is shutting down for another reason.
        void close() {
            {
                std::lock_guard lock(mutex_);
                closed_ = true;
            }
            changed_.notify_all();
        }

        // Blocks until the next video is chosen. Empty once the house is finished.
        [[nodiscard]] std::optional<HouseRoom> wait(const std::stop_token stop) {
            std::unique_lock lock(mutex_);
            if (!changed_.wait(lock, stop, [this] { return closed_ || !requests_.empty(); }) || closed_)
                return std::nullopt;
            auto request = std::move(requests_.front());
            requests_.pop_front();
            return request;
        }

    private:
        bool post(std::optional<HouseRoom> request) {
            {
                std::lock_guard lock(mutex_);
                if (!invited_)
                    return false;
                invited_ = false;
                requests_.push_back(std::move(request));
            }
            changed_.notify_all();
            return true;
        }

        std::mutex mutex_;
        std::condition_variable_any changed_;
        std::deque<std::optional<HouseRoom>> requests_;
        bool invited_ = false;
        bool closed_ = false;
    };

} // namespace lfs::slam
