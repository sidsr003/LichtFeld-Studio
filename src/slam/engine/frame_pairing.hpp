/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

// Finding frames of two videos that show the same place: a shortlist by similarity, then a
// check that the matched points fit one pair of camera positions.

#include <Eigen/Dense>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <vector>

namespace lfs::slam::engine {

    struct FramePair {
        size_t first = 0;
        size_t second = 0;
        float similarity = 0.0f;
    };

    // The most similar pairs of frames. `first` and `second` hold one unit-length descriptor per
    // row. Each pair returned is at least `apart` seconds from every other one in at least one of
    // the videos, so that they are different places or different passes and not neighbours.
    inline std::vector<FramePair> shortlistFrames(const Eigen::MatrixXf& first, const std::vector<double>& first_times,
                                                  const Eigen::MatrixXf& second, const std::vector<double>& second_times,
                                                  const size_t count, const double apart) {
        std::vector<FramePair> result;
        if (first.rows() == 0 || second.rows() == 0 || first.cols() != second.cols())
            return result;
        Eigen::MatrixXf similarity = first * second.transpose();
        constexpr float kTaken = -2.0f;
        while (result.size() < count) {
            Eigen::Index i = 0, j = 0;
            const float best = similarity.maxCoeff(&i, &j);
            if (best <= kTaken)
                break;
            result.push_back({static_cast<size_t>(i), static_cast<size_t>(j), best});
            for (Eigen::Index a = 0; a < similarity.rows(); ++a) {
                if (std::abs(first_times[a] - first_times[i]) >= apart)
                    continue;
                for (Eigen::Index b = 0; b < similarity.cols(); ++b) {
                    if (std::abs(second_times[b] - second_times[j]) < apart)
                        similarity(a, b) = kTaken;
                }
            }
        }
        return result;
    }

    // How many point pairs agree with one fundamental matrix (RANSAC, normalised eight points).
    // Needs no calibration. Returns 0 for agreement crowded into one small patch, which repeated
    // texture produces.
    inline size_t countEpipolarInliers(const std::vector<Eigen::Vector2d>& first,
                                       const std::vector<Eigen::Vector2d>& second,
                                       const double threshold_px = 2.0, const double min_spread_px = 60.0) {
        const size_t n = std::min(first.size(), second.size());
        if (n < 15)
            return 0;
        // Centres and scales the points, which the eight-point method needs to be stable.
        const auto normalise = [n](const std::vector<Eigen::Vector2d>& points, Eigen::Matrix3d& transform) {
            Eigen::Vector2d mean = Eigen::Vector2d::Zero();
            for (size_t i = 0; i < n; ++i)
                mean += points[i];
            mean /= double(n);
            double distance = 0.0;
            for (size_t i = 0; i < n; ++i)
                distance += (points[i] - mean).norm();
            const double scale = distance > 0.0 ? std::sqrt(2.0) * double(n) / distance : 1.0;
            transform << scale, 0.0, -scale * mean.x(), 0.0, scale, -scale * mean.y(), 0.0, 0.0, 1.0;
        };
        Eigen::Matrix3d T1, T2;
        normalise(first, T1);
        normalise(second, T2);

        const auto solve = [&](const std::vector<size_t>& sample) {
            Eigen::Matrix<double, Eigen::Dynamic, 9> A(std::max<size_t>(sample.size(), 9), 9);
            A.setZero();
            for (size_t r = 0; r < sample.size(); ++r) {
                const Eigen::Vector3d a = T1 * first[sample[r]].homogeneous();
                const Eigen::Vector3d b = T2 * second[sample[r]].homogeneous();
                A.row(r) << b.x() * a.x(), b.x() * a.y(), b.x(), b.y() * a.x(), b.y() * a.y(), b.y(), a.x(), a.y(), 1.0;
            }
            const Eigen::JacobiSVD<Eigen::MatrixXd> svd(A, Eigen::ComputeFullV);
            const Eigen::VectorXd f = svd.matrixV().col(8);
            Eigen::Matrix3d F;
            F << f(0), f(1), f(2), f(3), f(4), f(5), f(6), f(7), f(8);
            Eigen::JacobiSVD<Eigen::Matrix3d> rank(F, Eigen::ComputeFullU | Eigen::ComputeFullV);
            Eigen::Vector3d values = rank.singularValues();
            values.z() = 0.0;
            F = rank.matrixU() * values.asDiagonal() * rank.matrixV().transpose();
            return Eigen::Matrix3d(T2.transpose() * F * T1);
        };
        const auto inliersOf = [&](const Eigen::Matrix3d& F, std::vector<size_t>& inliers) {
            inliers.clear();
            for (size_t i = 0; i < n; ++i) {
                const Eigen::Vector3d a = first[i].homogeneous();
                const Eigen::Vector3d b = second[i].homogeneous();
                const Eigen::Vector3d line = F * a;
                const Eigen::Vector3d back = F.transpose() * b;
                const double norm = line.head<2>().squaredNorm() + back.head<2>().squaredNorm();
                const double residual = b.dot(line);
                if (norm > 0.0 && residual * residual / norm <= threshold_px * threshold_px)
                    inliers.push_back(i);
            }
        };

        std::mt19937 random(0x4652414DU);
        std::uniform_int_distribution<size_t> pick(0, n - 1);
        std::vector<size_t> sample, inliers, best;
        int needed = 1500;
        for (int iteration = 0; iteration < needed; ++iteration) {
            sample.clear();
            while (sample.size() < 8) {
                const size_t index = pick(random);
                if (std::find(sample.begin(), sample.end(), index) == sample.end())
                    sample.push_back(index);
            }
            inliersOf(solve(sample), inliers);
            if (inliers.size() <= best.size())
                continue;
            best = inliers;
            // Refit to everything that agreed, which usually gathers more.
            inliersOf(solve(best), inliers);
            if (inliers.size() > best.size())
                best = inliers;
            const double success = std::pow(double(best.size()) / double(n), 8.0);
            if (success > 1e-9 && success < 1.0)
                needed = std::min(needed, int(std::ceil(std::log(0.001) / std::log1p(-success))));
            else if (success >= 1.0)
                break;
        }
        if (best.size() < 15)
            return 0;
        Eigen::Vector2d mean = Eigen::Vector2d::Zero();
        for (const size_t i : best)
            mean += first[i];
        mean /= double(best.size());
        Eigen::Vector2d variance = Eigen::Vector2d::Zero();
        for (const size_t i : best)
            variance += (first[i] - mean).cwiseAbs2();
        variance /= double(best.size());
        if (std::sqrt(variance.x()) + std::sqrt(variance.y()) < min_spread_px)
            return 0;
        return best.size();
    }

} // namespace lfs::slam::engine
