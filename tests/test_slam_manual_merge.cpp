/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "manual_merge.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <numbers>
#include <random>
#include <thread>

namespace {

    using lfs::slam::ManualStatus;
    using lfs::slam::engine::SE3;
    using lfs::slam::engine::Sim3;
    using namespace lfs::slam::manual;

    constexpr double kFocal = 1000.0;

    double degrees(const Eigen::Matrix3d& R) {
        return Eigen::AngleAxisd(R).angle() * 180.0 / std::numbers::pi;
    }

    SE3 lookAt(const Eigen::Vector3d& centre, const Eigen::Vector3d& target) {
        const Eigen::Vector3d forward = (target - centre).normalized();
        const Eigen::Vector3d right = Eigen::Vector3d::UnitY().cross(forward).normalized();
        Eigen::Matrix3d R;
        R.row(0) = right;
        R.row(1) = forward.cross(right);
        R.row(2) = forward;
        return {R, -R * centre};
    }

    // Features on and just behind a door frame, a few metres ahead.
    std::vector<Eigen::Vector3d> doorway(std::mt19937_64& rng, const size_t count = 250) {
        std::uniform_real_distribution<double> x(-0.6, 0.6), y(-1.1, 1.1), z(3.0, 4.0);
        std::vector<Eigen::Vector3d> points(count);
        for (auto& p : points)
            p = {x(rng), y(rng), z(rng)};
        return points;
    }

    struct Scene {
        std::vector<View> views_a, views_b;
        std::vector<Match> matches;
    };

    struct SceneOptions {
        bool a_has_points = true;
        bool b_has_points = true;
        double noise_px = 0.7;
        double outlier_share = 0.0;
        double b_step = 0.25; // metres between consecutive B cameras
    };

    // Two clips filming the same points. `a_from_world` and `b_from_world` define each clip's own
    // coordinates, so the true answer is a_from_world * b_from_world^-1.
    Scene makeScene(const Sim3& a_from_world, const Sim3& b_from_world, const SceneOptions& options,
                    const unsigned seed = 1, const std::vector<Eigen::Vector3d>* shared = nullptr) {
        std::mt19937_64 rng(seed);
        std::normal_distribution<double> noise(0.0, 1.0);
        std::uniform_real_distribution<double> uniform(0.0, 1.0);
        const auto points = shared ? *shared : doorway(rng);

        const auto local_view = [](const SE3& world_view, const Sim3& local_from_world) {
            const Eigen::Vector3d centre = local_from_world * world_view.center();
            const Eigen::Matrix3d R = world_view.R * local_from_world.R.transpose();
            return View{{R, -R * centre}, kFocal};
        };
        std::vector<SE3> world_a, world_b;
        for (int i = 0; i < 5; ++i) {
            world_a.push_back(lookAt({-0.5 + 0.25 * i, 0.05 * i, 0.1 * i}, {0.0, 0.0, 3.5}));
            world_b.push_back(lookAt({0.4 - options.b_step * i, -0.1, 0.4 * options.b_step * i}, {0.1, 0.0, 3.5}));
        }
        Scene scene;
        for (const auto& view : world_a)
            scene.views_a.push_back(local_view(view, a_from_world));
        for (const auto& view : world_b)
            scene.views_b.push_back(local_view(view, b_from_world));

        const auto observe = [&](const SE3& view, const Eigen::Vector3d& X) {
            Eigen::Vector3d ray = (view * X).normalized();
            ray.x() += noise(rng) * options.noise_px / kFocal;
            ray.y() += noise(rng) * options.noise_px / kFocal;
            return ray.normalized();
        };
        for (uint32_t i = 0; i < points.size(); ++i) {
            Match m;
            m.view_a = uint32_t(rng() % world_a.size());
            m.view_b = uint32_t(rng() % world_b.size());
            m.ray_a = observe(world_a[m.view_a], points[i]);
            m.ray_b = observe(world_b[m.view_b], points[i]);
            if (uniform(rng) < options.outlier_share)
                m.ray_b = Eigen::Vector3d(uniform(rng) - 0.5, uniform(rng) - 0.5, 1.0).normalized();
            const Eigen::Vector3d jitter(noise(rng) * 0.005, noise(rng) * 0.005, noise(rng) * 0.01);
            if (options.a_has_points)
                m.point_a = a_from_world * (points[i] + jitter);
            if (options.b_has_points)
                m.point_b = b_from_world * (points[i] - jitter);
            m.observation_a = m.observation_b = i;
            scene.matches.push_back(m);
        }
        return scene;
    }

    Sim3 similarity(const double scale, const Eigen::Vector3d& axis_angle, const Eigen::Vector3d& t) {
        const double angle = axis_angle.norm();
        const Eigen::Matrix3d R = angle > 0 ? Eigen::AngleAxisd(angle, axis_angle / angle).toRotationMatrix()
                                            : Eigen::Matrix3d::Identity();
        return {scale, R, t};
    }

    const Sim3 kWorldA{};
    const Sim3 kWorldB = similarity(0.4, {0.2, 2.6, -0.3}, {5.0, -1.0, 2.0});

    void expectClose(const Sim3& found, const Sim3& truth, const double degrees_tolerance = 0.6) {
        EXPECT_LT(degrees(found.R * truth.R.transpose()), degrees_tolerance);
        EXPECT_NEAR(found.s / truth.s, 1.0, 0.03);
        // Compare where the doorway lands rather than raw translations, which are far from the data.
        const Eigen::Vector3d door(0.0, 0.0, 3.5);
        EXPECT_LT((found * (truth.inverse() * door) - door).norm(), 0.05);
    }

    TEST(SlamManualMerge, AlignsWhenOnlyOneClipKnowsThe3dPositions) {
        for (const bool a_side : {true, false}) {
            SceneOptions options;
            options.a_has_points = a_side;
            options.b_has_points = !a_side;
            const Scene scene = makeScene(kWorldA, kWorldB, options);
            const auto result = alignClips(scene.views_a, scene.views_b, scene.matches);
            ASSERT_TRUE(result.usable()) << lfs::slam::manualStatusName(result.status);
            expectClose(result.a_from_b, kWorldA * kWorldB.inverse());
            EXPECT_GT(result.inlier_count, 200u);
        }
    }

    TEST(SlamManualMerge, SurvivesManyWrongMatches) {
        SceneOptions options;
        options.outlier_share = 0.55;
        const Scene scene = makeScene(kWorldA, kWorldB, options);
        const auto result = alignClips(scene.views_a, scene.views_b, scene.matches);
        ASSERT_TRUE(result.usable()) << lfs::slam::manualStatusName(result.status);
        expectClose(result.a_from_b, kWorldA * kWorldB.inverse());
    }

    TEST(SlamManualMerge, ReportsAnUndeterminedScaleInsteadOfGuessing) {
        SceneOptions options;
        options.b_has_points = false;
        options.b_step = 0.0; // clip B never moves, so nothing fixes its scale
        const Scene scene = makeScene(kWorldA, kWorldB, options);
        const auto result = alignClips(scene.views_a, scene.views_b, scene.matches);
        EXPECT_EQ(result.status, ManualStatus::NoScale) << lfs::slam::manualStatusName(result.status);
    }

    TEST(SlamManualMerge, RejectsRangesThatShowDifferentPlaces) {
        Scene scene = makeScene(kWorldA, kWorldB, {});
        // Pair every feature of clip A with an unrelated feature of clip B.
        std::vector<Match> other = scene.matches;
        std::shuffle(other.begin(), other.end(), std::mt19937_64(9));
        for (size_t i = 0; i < other.size(); ++i) {
            scene.matches[i].view_b = other[i].view_b;
            scene.matches[i].ray_b = other[i].ray_b;
            scene.matches[i].point_b = other[i].point_b;
        }
        const auto result = alignClips(scene.views_a, scene.views_b, scene.matches);
        EXPECT_FALSE(result.usable()) << result.inlier_count;
    }

    TEST(SlamManualMerge, SaysWhyThereIsNothingToAlign) {
        SceneOptions options;
        options.a_has_points = options.b_has_points = false;
        const Scene scene = makeScene(kWorldA, kWorldB, options);
        EXPECT_EQ(alignClips(scene.views_a, scene.views_b, scene.matches).status, ManualStatus::No3d);
        EXPECT_EQ(alignClips(scene.views_a, scene.views_b, std::span(scene.matches).first(5)).status,
                  ManualStatus::NoMatches);
    }

    TEST(SlamManualMerge, PlacesLinkedClipsTogetherAndLeavesTheRestOut) {
        const std::vector<Sim3> worlds{
            kWorldA, kWorldB, similarity(2.5, {0.0, -1.2, 0.1}, {-3.0, 0.5, 1.0}),
            similarity(1.3, {0.5, 0.4, 0.2}, {1.0, 1.0, -4.0})};
        const auto link = [&](const uint32_t a, const uint32_t b, const unsigned seed) {
            const Scene scene = makeScene(worlds[a], worlds[b], {}, seed);
            const auto aligned = alignClips(scene.views_a, scene.views_b, scene.matches);
            EXPECT_TRUE(aligned.usable());
            return Link{a, b, scene.views_a, scene.views_b, scene.matches, aligned.a_from_b};
        };
        // A loop over clips 0, 1 and 2. Clip 3 is linked to nothing, clip 4 has no link either.
        const std::vector<Link> links{link(0, 1, 2), link(1, 2, 3), link(2, 0, 4)};
        const Placement placement = placeClips(5, links);

        ASSERT_EQ(placement.order.size(), 3u);
        EXPECT_FALSE(placement.world_from_clip[3].has_value());
        EXPECT_FALSE(placement.world_from_clip[4].has_value());
        const uint32_t anchor = placement.order.front();
        for (const uint32_t clip : placement.order) {
            ASSERT_TRUE(placement.world_from_clip[clip].has_value());
            // Clip coordinates -> anchor coordinates.
            expectClose(*placement.world_from_clip[clip], worlds[anchor] * worlds[clip].inverse(), 0.4);
        }
        for (const double px : placement.link_median_px)
            EXPECT_LT(px, 3.0);
    }

    // Cameras of a room sweep: heading over `degrees`, looking down by about 20°, with hand roll.
    std::vector<CameraAxes> sweep(const double degrees_covered, const Eigen::Vector3d& down, std::mt19937_64& rng) {
        std::normal_distribution<double> roll(0.0, 2.0 * std::numbers::pi / 180.0);
        const Eigen::Matrix3d tipped =
            Eigen::Quaterniond::FromTwoVectors(Eigen::Vector3d::UnitY(), down).toRotationMatrix();
        std::vector<CameraAxes> cameras;
        for (int i = 0; i < 60; ++i) {
            const double heading = degrees_covered * std::numbers::pi / 180.0 * i / 59.0;
            const SE3 view = lookAt({0.0, -0.5, 0.0}, {2.0 * std::sin(heading), 0.25, 2.0 * std::cos(heading)});
            const Eigen::AngleAxisd hand(roll(rng), view.R.row(2).transpose());
            cameras.push_back({tipped * (hand * view.R.row(0).transpose()),
                               tipped * (hand * view.R.row(1).transpose())});
        }
        return cameras;
    }

    double angleBetween(const Eigen::Vector3d& a, const Eigen::Vector3d& b) {
        return std::atan2(a.cross(b).norm(), a.dot(b)) * 180.0 / std::numbers::pi;
    }

    TEST(SlamManualMerge, FindsGravityFromAWholeClipAndSaysWhenItCannot) {
        std::mt19937_64 rng(3);
        const Eigen::Vector3d down = Eigen::Vector3d(0.3, 0.9, -0.2).normalized();
        const auto around = estimateDown(sweep(300.0, down, rng), {});
        EXPECT_TRUE(around.reliable()) << around.uncertainty_deg;
        EXPECT_LT(angleBetween(around.down, down), 1.0);

        // Looking one way only says nothing about pitch.
        const auto one_way = sweep(5.0, down, rng);
        EXPECT_FALSE(estimateDown(one_way, {}).reliable());

        // Two walls and the floor settle it.
        const Eigen::Matrix3d tipped =
            Eigen::Quaterniond::FromTwoVectors(Eigen::Vector3d::UnitY(), down).toRotationMatrix();
        std::uniform_real_distribution<double> u(-2.0, 2.0);
        std::normal_distribution<double> noise(0.0, 0.01);
        std::vector<Eigen::Vector3d> room;
        for (int i = 0; i < 600; ++i) {
            room.push_back(tipped * Eigen::Vector3d(u(rng), 1.2 + noise(rng), u(rng)));
            room.push_back(tipped * Eigen::Vector3d(2.0 + noise(rng), 0.5 * u(rng), u(rng)));
            room.push_back(tipped * Eigen::Vector3d(u(rng), 0.5 * u(rng), 2.0 + noise(rng)));
        }
        const auto walled = estimateDown(one_way, room);
        EXPECT_TRUE(walled.reliable()) << walled.uncertainty_deg;
        EXPECT_LT(angleBetween(walled.down, down), 1.0);
    }

    TEST(SlamManualMerge, KeepsClipsLevelWhateverTheDoorwaySuggests) {
        const Eigen::Vector3d down = Eigen::Vector3d::UnitY();
        AlignOptions held;
        held.down_a = down;
        held.down_b = kWorldB.R * down;

        for (const bool b_side : {true, false}) {
            SceneOptions options;
            options.a_has_points = true;
            options.b_has_points = b_side;
            const Scene scene = makeScene(kWorldA, kWorldB, options);
            const auto result = alignClips(scene.views_a, scene.views_b, scene.matches, held);
            ASSERT_TRUE(result.usable()) << lfs::slam::manualStatusName(result.status);
            EXPECT_TRUE(result.levelled);
            EXPECT_LT(angleBetween(result.a_from_b.R * *held.down_b, down), 1e-3);
            expectClose(result.a_from_b, kWorldA * kWorldB.inverse());
        }

        // Clip B's reconstruction is tipped by 6 degrees against its gravity at the doorway.
        const Sim3 tipped = similarity(1.0, {6.0 * std::numbers::pi / 180.0, 0.0, 0.0}, {0.0, 0.0, 0.0});
        const Scene scene = makeScene(kWorldA, kWorldB * tipped, {});
        const auto result = alignClips(scene.views_a, scene.views_b, scene.matches, held);
        ASSERT_TRUE(result.usable()) << lfs::slam::manualStatusName(result.status);
        EXPECT_LT(angleBetween(result.a_from_b.R * *held.down_b, down), 1e-3);
        EXPECT_NEAR(result.tilt_deg, 6.0, 1.0);

        // The joint placement keeps every clip level too.
        const std::vector<std::optional<Eigen::Vector3d>> downs{down, held.down_b};
        const std::vector<Link> links{{0, 1, scene.views_a, scene.views_b, scene.matches, result.a_from_b}};
        const Placement placement = placeClips(2, links, downs);
        ASSERT_EQ(placement.order.size(), 2u);
        const Sim3 a_from_b = placement.world_from_clip[0]->inverse() * *placement.world_from_clip[1];
        EXPECT_LT(angleBetween(a_from_b.R * *held.down_b, down), 1e-3);
    }

    TEST(SlamManualMerge, AdmitsFurtherMatchesOnlyWhereTheClipsAgreeAndReconcilesThem) {
        const Sim3 truth = kWorldA * kWorldB.inverse();
        const Scene scene = makeScene(kWorldA, kWorldB, {});
        const Match& good = scene.matches.front();
        Match elsewhere = good;
        elsewhere.point_b = *good.point_b + Eigen::Vector3d(0.6, 0.0, 0.0);
        EXPECT_TRUE(agrees(truth, scene.views_a[good.view_a], scene.views_b[good.view_b], good, 6.0));
        EXPECT_FALSE(agrees(truth, scene.views_a[good.view_a], scene.views_b[good.view_b], elsewhere, 6.0));

        const Eigen::Vector3d point(0.2, -0.1, 3.0);
        std::vector<Ray> rays;
        for (const double x : {-1.0, 0.0, 1.0})
            rays.push_back({{x, 0.0, 0.0}, (point - Eigen::Vector3d(x, 0.0, 0.0)).normalized()});
        const auto found = reconcilePoint(rays, point + Eigen::Vector3d(0.05, 0.0, 0.1));
        ASSERT_TRUE(found.has_value());
        EXPECT_LT((*found - point).norm(), 1e-9);
        EXPECT_FALSE(reconcilePoint(std::span(rays).first(1), point).has_value());
    }

    TEST(SlamManualMerge, MailboxDeliversRequestsAndReleasesOnStop) {
        lfs::slam::ManualMatchingMailbox mailbox;
        mailbox.post({true, {{7}}});
        std::stop_source source;
        const auto request = mailbox.wait(source.get_token());
        ASSERT_TRUE(request.has_value());
        EXPECT_TRUE(request->finish);
        EXPECT_EQ(request->connections.at(0).id, 7u);

        std::jthread stopper([&] {
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
            source.request_stop();
        });
        EXPECT_FALSE(mailbox.wait(source.get_token()).has_value());
    }

} // namespace
