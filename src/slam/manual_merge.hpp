/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

// Geometry of manual clip matching. No GPU or image dependencies, so it can be tested alone.

#include "engine/geometry.hpp"

#include <slam/manual_matching.hpp>

#include <Eigen/Core>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace lfs::slam::manual {

    // A posed camera in its own clip's coordinates.
    struct View {
        engine::SE3 pose_cw;
        double focal = 1000.0; // pixels, to express errors as pixels
    };

    // One feature seen in a view of clip A and a view of clip B. Either side, or both, may know
    // the feature's 3D position (in that clip's own coordinates); one side is enough.
    struct Match {
        uint32_t view_a = 0;
        uint32_t view_b = 0;
        Eigen::Vector3d ray_a = Eigen::Vector3d::UnitZ(); // unit bearing in camera a
        Eigen::Vector3d ray_b = Eigen::Vector3d::UnitZ();
        std::optional<Eigen::Vector3d> point_a;
        std::optional<Eigen::Vector3d> point_b;
        uint32_t observation_a = 0; // caller's feature index, carried through untouched
        uint32_t observation_b = 0;
    };

    // Which way is down in a clip's coordinates, and how far that can be trusted.
    struct UpEstimate {
        Eigen::Vector3d down = Eigen::Vector3d::UnitY();
        double uncertainty_deg = 90.0;

        [[nodiscard]] bool reliable() const { return uncertainty_deg <= 2.5; }
    };

    // The image's horizontal and downward axes of one camera, in clip coordinates.
    struct CameraAxes {
        Eigen::Vector3d right;
        Eigen::Vector3d down;
    };

    // Gravity from a whole clip: a held camera keeps its horizontal axis close to level whichever
    // way it turns, floors in the 3D points are level and walls are upright.
    [[nodiscard]] UpEstimate estimateDown(std::span<const CameraAxes> cameras,
                                          std::span<const Eigen::Vector3d> points);

    struct AlignOptions {
        double threshold_px = 6.0;
        size_t min_inliers = 20;
        int max_iterations = 3000;
        uint64_t seed = 0x4D414E55414CULL;
        double max_scale_uncertainty = 0.10;
        double max_rotation_uncertainty_deg = 5.0;
        // Gravity in each clip. With both set the clips can only turn about it, so the matches
        // decide heading, position and scale but cannot tilt one clip against the other.
        std::optional<Eigen::Vector3d> down_a;
        std::optional<Eigen::Vector3d> down_b;
    };

    struct Alignment {
        ManualStatus status = ManualStatus::NoMatches;
        engine::Sim3 a_from_b; // maps clip B coordinates into clip A coordinates
        std::vector<uint8_t> inliers; // per match
        size_t inlier_count = 0;
        double median_px = 0.0;
        double scale_uncertainty = 0.0;
        double rotation_uncertainty_deg = 0.0;
        bool levelled = false; // gravity was held fixed
        double tilt_deg = 0.0; // how far the matches alone would have tilted clip B

        [[nodiscard]] bool usable() const {
            return status == ManualStatus::Matched || status == ManualStatus::Weak;
        }
    };

    // Finds the rotation, translation and scale taking clip B into clip A from all matches at once:
    // RANSAC over 3D-3D and camera-pose (P3P) hypotheses, then refinement of reprojection errors.
    [[nodiscard]] Alignment alignClips(std::span<const View> views_a, std::span<const View> views_b,
                                       std::span<const Match> matches, const AlignOptions& options = {});

    // One tested connection, ready for joint placement. `matches` are its inliers.
    struct Link {
        uint32_t clip_a = 0;
        uint32_t clip_b = 0;
        std::vector<View> views_a;
        std::vector<View> views_b;
        std::vector<Match> matches;
        engine::Sim3 a_from_b;
    };

    struct Placement {
        std::vector<std::optional<engine::Sim3>> world_from_clip; // empty: not reached by any link
        std::vector<uint32_t> order;                             // placed clips, each after a neighbour
        std::vector<double> link_median_px;                      // residual of each link afterwards
    };

    // Places every linked clip in the coordinates of the best connected one, then adjusts all of
    // them together so that disagreement between links is spread instead of accumulating. Only the
    // largest linked group is placed. Each clip stays rigid: one rotation, translation and scale.
    // Clips with a known `down` (one entry per clip, or none) are kept level with the anchor.
    [[nodiscard]] Placement placeClips(size_t clip_count, std::span<const Link> links,
                                       std::span<const std::optional<Eigen::Vector3d>> down = {});

    // Whether a match fits an alignment to within `gate_px`, including in depth when both clips
    // know the point. Used to find further matches once clips are roughly placed.
    [[nodiscard]] bool agrees(const engine::Sim3& a_from_b, const View& view_a, const View& view_b,
                              const Match& match, double gate_px);

    // The point closest to all the rays that see it, if that fits them better than `current`.
    struct Ray {
        Eigen::Vector3d origin;
        Eigen::Vector3d direction; // unit
    };
    [[nodiscard]] std::optional<Eigen::Vector3d> reconcilePoint(std::span<const Ray> rays,
                                                                const Eigen::Vector3d& current);

} // namespace lfs::slam::manual
