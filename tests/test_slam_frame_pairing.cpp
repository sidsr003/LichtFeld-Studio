/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "engine/frame_pairing.hpp"
#include "engine/reverse_reader.hpp"

#include <gtest/gtest.h>

using namespace lfs::slam::engine;

namespace {
    // Points in a room seen by two cameras, followed by `wrong` unrelated pairs.
    void scene(const size_t right, const size_t wrong, std::vector<Eigen::Vector2d>& first,
               std::vector<Eigen::Vector2d>& second, const double width = 3.0) {
        std::mt19937 random(7);
        std::uniform_real_distribution<double> unit(-0.5, 0.5);
        const Eigen::Matrix3d R = Eigen::AngleAxisd(0.2, Eigen::Vector3d(0.1, 1.0, 0.0).normalized()).toRotationMatrix();
        const Eigen::Vector3d t(0.4, 0.05, 0.1);
        const auto project = [](const Eigen::Vector3d& p) {
            return Eigen::Vector2d(1400.0 * p.x() / p.z() + 960.0, 1400.0 * p.y() / p.z() + 540.0);
        };
        for (size_t i = 0; i < right; ++i) {
            const Eigen::Vector3d point(width * unit(random), width * 0.6 * unit(random), 4.0 + 2.0 * unit(random));
            first.push_back(project(point));
            second.push_back(project(R * point + t));
        }
        for (size_t i = 0; i < wrong; ++i) {
            first.emplace_back(1920.0 * (unit(random) + 0.5), 1080.0 * (unit(random) + 0.5));
            second.emplace_back(1920.0 * (unit(random) + 0.5), 1080.0 * (unit(random) + 0.5));
        }
    }

    // A 30 fps video whose frames are just their times.
    struct Clip {
        struct Frame {
            double timestamp = 0.0;
        };
        int frames = 0;
        int cursor = 0;
        void seek(const double time) { cursor = std::max(0, int(time * 30.0) - 5); } // lands early, as a keyframe seek does
        bool next(Frame& frame, const double minimum) {
            while (cursor < frames && cursor / 30.0 + 1e-6 < minimum)
                ++cursor;
            if (cursor >= frames)
                return false;
            frame.timestamp = cursor++ / 30.0;
            return true;
        }
    };

    std::vector<double> readBackwards(Clip clip, const double begin, const double end) {
        ReverseReader<Clip::Frame> reader(begin, end, 1.0 / 30.0, 0.5);
        std::vector<double> times;
        Clip::Frame frame;
        while (reader.read(clip, frame))
            times.push_back(frame.timestamp);
        return times;
    }
} // namespace

TEST(SlamFramePairing, ShortlistsDifferentPlacesNotNeighbours) {
    Eigen::MatrixXf first = Eigen::MatrixXf::Zero(6, 3), second = Eigen::MatrixXf::Zero(2, 3);
    const std::vector<double> first_times{0.0, 0.5, 1.0, 10.0, 10.5, 11.0}, second_times{0.0, 10.0};
    first.col(0).head(3) << 0.9f, 1.0f, 0.9f; // one place, around 0.5 s
    first.col(1).tail(3) << 0.5f, 0.8f, 0.5f; // another, around 10.5 s
    second(0, 0) = 1.0f;
    second(1, 1) = 1.0f;
    const auto pairs = shortlistFrames(first, first_times, second, second_times, 2, 2.0);
    ASSERT_EQ(pairs.size(), 2u);
    EXPECT_EQ(pairs[0].first, 1u);
    EXPECT_EQ(pairs[0].second, 0u);
    EXPECT_EQ(pairs[1].first, 4u);
    EXPECT_EQ(pairs[1].second, 1u);
}

TEST(SlamFramePairing, CountsTheMatchesThatFitOneViewpointChange) {
    std::vector<Eigen::Vector2d> first, second;
    scene(120, 80, first, second);
    const size_t inliers = countEpipolarInliers(first, second);
    EXPECT_GE(inliers, 115u);
    EXPECT_LE(inliers, 135u);
}

TEST(SlamFramePairing, RejectsChanceAndOneSmallPatch) {
    std::vector<Eigen::Vector2d> first, second;
    scene(0, 200, first, second);
    EXPECT_LT(countEpipolarInliers(first, second), 30u);
    first.clear();
    second.clear();
    scene(100, 0, first, second, 0.1);
    EXPECT_EQ(countEpipolarInliers(first, second), 0u);
}

TEST(SlamReverseReader, HandsOutEveryFrameOnceNewestFirst) {
    const auto times = readBackwards({90}, 0.0, 2.0);
    ASSERT_EQ(times.size(), 60u);
    for (int i = 0; i < 60; ++i)
        EXPECT_NEAR(times[i], (59 - i) / 30.0, 1e-9) << i;
}

TEST(SlamReverseReader, KeepsToItsStretch) {
    const auto times = readBackwards({90}, 1.0, 10.0); // the end lies past the video
    ASSERT_EQ(times.size(), 60u);
    EXPECT_NEAR(times.front(), 89 / 30.0, 1e-9);
    EXPECT_NEAR(times.back(), 1.0, 1e-9);
    EXPECT_TRUE(readBackwards({90}, 2.0, 2.0).empty());
}
