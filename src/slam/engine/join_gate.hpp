/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <deque>
#include <numbers>

namespace lfs::slam::engine {

    // Decides whether a video that was not told where it starts has really been found in the map.
    // One match can be a lookalike, so several frames, apart in time, have to place the camera at
    // positions that fit one walk, and clearly more of them than place it somewhere else.
    class JoinGate {
    public:
        struct Sighting {
            double time = 0.0; // seconds
            Eigen::Vector3d center = Eigen::Vector3d::Zero();
            Eigen::Matrix3d rotation = Eigen::Matrix3d::Identity(); // world to camera
            double depth = 1.0; // typical distance to what was matched; the map has no fixed unit
        };

        static constexpr size_t kNeeded = 3;
        static constexpr double kSpacing = 0.25; // closer frames show almost the same picture
        static constexpr double kMemory = 4.0;   // older sightings are forgotten

        [[nodiscard]] bool tooSoon(const double time) const {
            return !sightings_.empty() && time - sightings_.back().time < kSpacing;
        }

        // Records a sighting, and says whether it is now confirmed.
        bool add(const Sighting& sighting) {
            while (!sightings_.empty() && sighting.time - sightings_.front().time > kMemory)
                sightings_.pop_front();
            agreeing_ = 1;
            size_t disagreeing = 0;
            for (const Sighting& earlier : sightings_)
                ++(agree(earlier, sighting) ? agreeing_ : disagreeing);
            sightings_.push_back(sighting);
            return agreeing_ >= kNeeded && agreeing_ > 2 * disagreeing;
        }

        // How many remembered sightings, itself included, agreed with the last one added.
        [[nodiscard]] size_t agreeing() const { return agreeing_; }

        void clear() {
            sightings_.clear();
            agreeing_ = 0;
        }

    private:
        // Whether a hand-held camera could have got from one to the other in the time between.
        static bool agree(const Sighting& a, const Sighting& b) {
            const double seconds = std::abs(b.time - a.time);
            const double reach = 0.5 * (a.depth + b.depth) * std::min(1.0, 0.15 + 0.4 * seconds);
            const double turn = std::min(120.0, 20.0 + 60.0 * seconds) * std::numbers::pi / 180.0;
            return (a.center - b.center).norm() <= reach &&
                   Eigen::AngleAxisd(a.rotation * b.rotation.transpose()).angle() <= turn;
        }

        std::deque<Sighting> sightings_;
        size_t agreeing_ = 0;
    };

} // namespace lfs::slam::engine
