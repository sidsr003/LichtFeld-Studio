/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "manual_merge.hpp"

#include <Eigen/Dense>
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numeric>
#include <random>
#include <unordered_map>

namespace lfs::slam::manual {

    namespace {

        using engine::SE3;
        using engine::Sim3;
        using Vector7 = Eigen::Matrix<double, 7, 1>;
        using Matrix7 = Eigen::Matrix<double, 7, 7>;

        constexpr double kMinScale = 0.02;
        constexpr double kMaxScale = 50.0;
        constexpr size_t kScoreTerms = 800; // hypotheses are ranked on a subset this large
        constexpr double kStep = 1e-6;      // numeric differentiation

        // One reprojection measurement: a 3D point from one clip seen by a camera of the other.
        struct Term {
            uint32_t match = 0;
            bool into_b = false; // point from A observed in a B camera; otherwise the reverse
        };

        std::vector<Term> makeTerms(const std::span<const Match> matches) {
            std::vector<Term> terms;
            for (uint32_t i = 0; i < matches.size(); ++i) {
                if (matches[i].point_a)
                    terms.push_back({i, true});
                if (matches[i].point_b)
                    terms.push_back({i, false});
            }
            return terms;
        }

        // Pixel-scaled difference between the observed and predicted viewing directions.
        Eigen::Vector3d residual(const Sim3& a_from_b, const Sim3& b_from_a, const std::span<const View> views_a,
                                 const std::span<const View> views_b, const Match& m, const bool into_b) {
            const View& view = into_b ? views_b[m.view_b] : views_a[m.view_a];
            const Eigen::Vector3d& ray = into_b ? m.ray_b : m.ray_a;
            const Eigen::Vector3d point = into_b ? b_from_a * *m.point_a : a_from_b * *m.point_b;
            const Eigen::Vector3d p = view.pose_cw * point;
            const double n = p.norm();
            if (!std::isfinite(n) || n < 1e-9)
                return ray * (2.0 * view.focal);
            return view.focal * (p / n - ray);
        }

        std::vector<double> termErrors(const Sim3& S, const std::span<const View> views_a,
                                       const std::span<const View> views_b, const std::span<const Match> matches,
                                       const std::span<const Term> terms) {
            const Sim3 inverse = S.inverse();
            std::vector<double> errors(terms.size());
            for (size_t i = 0; i < terms.size(); ++i)
                errors[i] = residual(S, inverse, views_a, views_b, matches[terms[i].match], terms[i].into_b).norm();
            return errors;
        }

        Vector7 unit(const int axis, const double value) {
            Vector7 v = Vector7::Zero();
            v[axis] = value;
            return v;
        }

        Sim3 perturb(const Sim3& S, const Vector7& delta) { return engine::expSim3(delta) * S; }

        // Huber for a single connection, Cauchy where connections may contradict each other.
        struct Kernel {
            double width = 2.0;
            bool cauchy = false;

            [[nodiscard]] double cost(const double e) const {
                if (cauchy)
                    return width * width * std::log1p(e * e / (width * width));
                return e <= width ? e * e : 2.0 * width * e - width * width;
            }
            [[nodiscard]] double weight(const double e) const {
                if (cauchy)
                    return 1.0 / (1.0 + e * e / (width * width));
                return e <= width ? 1.0 : width / e;
            }
        };

        // Levenberg-Marquardt on one Sim3 over the chosen terms. Returns the normal matrix.
        Matrix7 refine(Sim3& S, const std::span<const View> views_a, const std::span<const View> views_b,
                       const std::span<const Match> matches, const std::span<const Term> terms) {
            const Kernel kernel;
            const auto cost_of = [&](const Sim3& candidate) {
                double cost = 0.0;
                for (const double e : termErrors(candidate, views_a, views_b, matches, terms))
                    cost += kernel.cost(e);
                return cost;
            };
            double lambda = 1e-4;
            double cost = cost_of(S);
            Matrix7 H = Matrix7::Zero();
            for (int iteration = 0; iteration < 30; ++iteration) {
                std::array<Sim3, 7> plus, plus_inverse, minus, minus_inverse;
                for (int k = 0; k < 7; ++k) {
                    plus[k] = perturb(S, unit(k, kStep));
                    plus_inverse[k] = plus[k].inverse();
                    minus[k] = perturb(S, unit(k, -kStep));
                    minus_inverse[k] = minus[k].inverse();
                }
                const Sim3 inverse = S.inverse();
                H.setZero();
                Vector7 g = Vector7::Zero();
                for (const Term& term : terms) {
                    const Match& m = matches[term.match];
                    const Eigen::Vector3d r = residual(S, inverse, views_a, views_b, m, term.into_b);
                    Eigen::Matrix<double, 3, 7> J;
                    for (int k = 0; k < 7; ++k) {
                        J.col(k) = (residual(plus[k], plus_inverse[k], views_a, views_b, m, term.into_b) -
                                    residual(minus[k], minus_inverse[k], views_a, views_b, m, term.into_b)) /
                                   (2.0 * kStep);
                    }
                    const double w = kernel.weight(r.norm());
                    H.noalias() += w * J.transpose() * J;
                    g.noalias() += w * J.transpose() * r;
                }
                Matrix7 damped = H;
                damped.diagonal() += lambda * H.diagonal().cwiseMax(1e-6);
                const Vector7 delta = damped.ldlt().solve(-g);
                if (!delta.allFinite())
                    break;
                const Sim3 candidate = perturb(S, delta);
                const double candidate_cost = cost_of(candidate);
                if (candidate.finite() && candidate_cost < cost) {
                    const double gain = (cost - candidate_cost) / std::max(cost, 1e-12);
                    S = candidate;
                    cost = candidate_cost;
                    lambda = std::max(lambda * 0.3, 1e-7);
                    if (gain < 1e-8)
                        break;
                } else {
                    lambda *= 8.0;
                    if (lambda > 1e6)
                        break;
                }
            }
            return H;
        }

        // Camera-pose hypotheses: P3P locates one camera of the `other` clip against the reference
        // clip's points. Its scale needs one more measurement from a different place.
        struct PnpGroup {
            uint32_t view = 0;              // camera of the other clip
            std::vector<uint32_t> matches; // those with a reference point
        };

        std::vector<PnpGroup> groupByView(const std::span<const Match> matches, const bool points_from_a) {
            std::unordered_map<uint32_t, size_t> index;
            std::vector<PnpGroup> groups;
            for (uint32_t i = 0; i < matches.size(); ++i) {
                const Match& m = matches[i];
                if (!(points_from_a ? m.point_a : m.point_b))
                    continue;
                const uint32_t view = points_from_a ? m.view_b : m.view_a;
                const auto [it, inserted] = index.try_emplace(view, groups.size());
                if (inserted)
                    groups.push_back({view, {}});
                groups[it->second].matches.push_back(i);
            }
            return groups;
        }

        // Appends candidate transforms from the other clip into the reference clip.
        void pnpHypotheses(const std::span<const View> other_views, const std::span<const Match> matches,
                           const bool points_from_a, const std::span<const PnpGroup> groups,
                           const std::vector<size_t>& usable_groups, std::mt19937_64& rng, std::vector<Sim3>& out) {
            if (usable_groups.empty())
                return;
            const auto point_of = [&](const Match& m) { return points_from_a ? *m.point_a : *m.point_b; };
            const auto ray_of = [&](const Match& m) { return points_from_a ? m.ray_b : m.ray_a; };
            const auto view_of = [&](const Match& m) { return points_from_a ? m.view_b : m.view_a; };

            const PnpGroup& group = groups[usable_groups[rng() % usable_groups.size()]];
            std::array<uint32_t, 3> pick{};
            for (int k = 0; k < 3; ++k) {
                pick[k] = group.matches[rng() % group.matches.size()];
                for (int j = 0; j < k; ++j) {
                    if (pick[j] == pick[k])
                        return;
                }
            }
            const std::array<Eigen::Vector3d, 3> rays{ray_of(matches[pick[0]]), ray_of(matches[pick[1]]),
                                                      ray_of(matches[pick[2]])};
            const std::array<Eigen::Vector3d, 3> points{point_of(matches[pick[0]]), point_of(matches[pick[1]]),
                                                        point_of(matches[pick[2]])};
            const View& camera = other_views[group.view];
            const Eigen::Vector3d centre_other = camera.pose_cw.center();

            for (const SE3& located : engine::solveP3P(rays, points)) { // reference world -> this camera
                const Eigen::Matrix3d R = located.R.transpose() * camera.pose_cw.R; // other -> reference
                const Eigen::Vector3d centre_reference = located.center();
                const auto emit = [&](const double s) {
                    if (std::isfinite(s) && s > kMinScale && s < kMaxScale)
                        out.push_back({s, engine::orthonormalizeSO3(R), centre_reference - s * (R * centre_other)});
                };
                const size_t before = out.size();
                // A feature that has 3D in both clips gives the scale as a ratio of distances.
                for (const uint32_t i : group.matches) {
                    const Match& m = matches[i];
                    if (m.point_a && m.point_b) {
                        const Eigen::Vector3d own = points_from_a ? *m.point_b : *m.point_a;
                        const double local = (camera.pose_cw * own).norm();
                        if (local > 1e-9) {
                            emit((point_of(m) - centre_reference).norm() / local);
                            break;
                        }
                    }
                }
                // A reference point seen by a second camera at another position fixes it linearly.
                for (int attempt = 0; groups.size() >= 2 && attempt < 3; ++attempt) {
                    const PnpGroup& second = groups[rng() % groups.size()];
                    if (second.view == group.view)
                        continue;
                    const Match& m = matches[second.matches[rng() % second.matches.size()]];
                    const View& camera2 = other_views[view_of(m)];
                    const Eigen::Vector3d ray = ray_of(m);
                    const Eigen::Vector3d fixed =
                        camera2.pose_cw.R * (R.transpose() * (point_of(m) - centre_reference));
                    const Eigen::Vector3d per_scale = camera2.pose_cw.R * (centre_other - camera2.pose_cw.center());
                    const Eigen::Vector3d u = ray.cross(fixed);
                    const Eigen::Vector3d v = ray.cross(per_scale);
                    if (v.squaredNorm() > 1e-12)
                        emit(-u.dot(v) / v.squaredNorm());
                }
                // Nothing fixed the scale. Keep the pose anyway, so that a connection which lacks only
                // the scale is reported as that and not as a mismatch.
                if (out.size() == before)
                    emit(1.0);
            }
        }

        struct Spread {
            double rotation_deg = std::numeric_limits<double>::infinity();
            double scale = std::numeric_limits<double>::infinity();
        };

        // Standard deviations from the normal matrix. A direction the data do not constrain at all
        // leaves both infinite.
        Spread uncertainty(const Matrix7& H, const double sigma_px) {
            Spread spread;
            const Vector7 scaling = H.diagonal().cwiseMax(1e-12).cwiseSqrt().cwiseInverse();
            const Matrix7 normalised = scaling.asDiagonal() * H * scaling.asDiagonal();
            const Eigen::SelfAdjointEigenSolver<Matrix7> solver(normalised);
            if (solver.info() != Eigen::Success || solver.eigenvalues()[0] < 1e-9)
                return spread;
            const Matrix7 inverse = solver.eigenvectors() * solver.eigenvalues().cwiseInverse().asDiagonal() *
                                    solver.eigenvectors().transpose();
            const Matrix7 covariance = scaling.asDiagonal() * inverse * scaling.asDiagonal();
            spread.rotation_deg =
                sigma_px * std::sqrt(covariance.topLeftCorner<3, 3>().trace()) * 180.0 / 3.14159265358979323846;
            spread.scale = sigma_px * std::sqrt(covariance(6, 6));
            return spread;
        }

        double median(std::vector<double> values) {
            if (values.empty())
                return 0.0;
            const size_t middle = values.size() / 2;
            std::nth_element(values.begin(), values.begin() + middle, values.end());
            return values[middle];
        }

    } // namespace

    Alignment alignClips(const std::span<const View> views_a, const std::span<const View> views_b,
                         const std::span<const Match> matches, const AlignOptions& options) {
        Alignment result;
        result.inliers.assign(matches.size(), 0);
        if (matches.size() < options.min_inliers)
            return result;
        const std::vector<Term> terms = makeTerms(matches);
        if (terms.size() < options.min_inliers) {
            result.status = ManualStatus::No3d;
            return result;
        }

        std::vector<uint32_t> both;
        for (uint32_t i = 0; i < matches.size(); ++i) {
            if (matches[i].point_a && matches[i].point_b)
                both.push_back(i);
        }
        const auto in_b = groupByView(matches, true);  // points of A seen by cameras of B
        const auto in_a = groupByView(matches, false); // points of B seen by cameras of A
        const auto usable = [](const std::vector<PnpGroup>& groups) {
            std::vector<size_t> out;
            for (size_t i = 0; i < groups.size(); ++i) {
                if (groups[i].matches.size() >= 3)
                    out.push_back(i);
            }
            return out;
        };
        const auto usable_b = usable(in_b);
        const auto usable_a = usable(in_a);

        std::mt19937_64 rng(options.seed);
        std::vector<Term> scored = terms;
        std::shuffle(scored.begin(), scored.end(), rng);
        scored.resize(std::min(scored.size(), kScoreTerms));

        const double limit = options.threshold_px * options.threshold_px;
        Sim3 best;
        double best_cost = std::numeric_limits<double>::infinity();
        int required = options.max_iterations;
        std::vector<Sim3> candidates;
        for (int iteration = 0; iteration < required; ++iteration) {
            candidates.clear();
            if (both.size() >= 3 && iteration % 4 == 0) {
                std::array<Eigen::Vector3d, 3> source, target;
                std::array<uint32_t, 3> pick{};
                for (int k = 0; k < 3; ++k) {
                    pick[k] = both[rng() % both.size()];
                    source[k] = *matches[pick[k]].point_b;
                    target[k] = *matches[pick[k]].point_a;
                }
                if (pick[0] != pick[1] && pick[1] != pick[2] && pick[0] != pick[2]) {
                    if (const auto S = engine::solveUmeyamaSim3(source, target);
                        S && S->s > kMinScale && S->s < kMaxScale)
                        candidates.push_back(*S);
                }
            } else if (!usable_a.empty() && (usable_b.empty() || iteration % 2 == 0)) {
                std::vector<Sim3> b_from_a;
                pnpHypotheses(views_a, matches, false, in_a, usable_a, rng, b_from_a);
                for (const Sim3& S : b_from_a)
                    candidates.push_back(S.inverse());
            } else {
                pnpHypotheses(views_b, matches, true, in_b, usable_b, rng, candidates);
                // pnpHypotheses maps the other clip (B) into the reference (A), which is what we want.
            }

            for (const Sim3& S : candidates) {
                const Sim3 inverse = S.inverse();
                double cost = 0.0;
                size_t agreeing = 0;
                for (const Term& term : scored) {
                    const double e2 =
                        residual(S, inverse, views_a, views_b, matches[term.match], term.into_b).squaredNorm();
                    cost += std::min(e2, limit);
                    agreeing += e2 < limit;
                    if (cost >= best_cost)
                        break;
                }
                if (cost < best_cost) {
                    best_cost = cost;
                    best = S;
                    const double ratio = double(agreeing) / double(scored.size());
                    const double clean = std::pow(ratio, 4.0); // chance that a sample of four is all inliers
                    if (clean > 0.999)
                        required = std::min(required, std::max(iteration + 1, 200));
                    else if (clean > 1e-6) {
                        const int needed = int(std::ceil(std::log(0.001) / std::log1p(-clean)));
                        required = std::clamp(needed, 200, options.max_iterations);
                    }
                }
            }
        }
        if (!std::isfinite(best_cost)) {
            result.status = ManualStatus::NoFit;
            return result;
        }

        Matrix7 H = Matrix7::Zero();
        std::vector<Term> used;
        for (const double threshold : {3.0 * options.threshold_px, options.threshold_px, options.threshold_px}) {
            const auto errors = termErrors(best, views_a, views_b, matches, terms);
            used.clear();
            for (size_t i = 0; i < terms.size(); ++i) {
                if (errors[i] < threshold)
                    used.push_back(terms[i]);
            }
            if (used.size() < 7)
                break;
            H = refine(best, views_a, views_b, matches, used);
        }

        const auto errors = termErrors(best, views_a, views_b, matches, terms);
        std::vector<double> inlier_errors;
        std::vector<uint32_t> seeing_views;
        for (size_t i = 0; i < terms.size(); ++i) {
            if (errors[i] >= options.threshold_px)
                continue;
            const Match& m = matches[terms[i].match];
            result.inliers[terms[i].match] = 1;
            inlier_errors.push_back(errors[i]);
            seeing_views.push_back(terms[i].into_b ? (0x80000000u | m.view_b) : m.view_a);
        }
        result.inlier_count = size_t(std::count(result.inliers.begin(), result.inliers.end(), uint8_t(1)));
        result.a_from_b = best;
        result.median_px = median(inlier_errors);
        std::sort(seeing_views.begin(), seeing_views.end());
        const size_t distinct_views = size_t(std::unique(seeing_views.begin(), seeing_views.end()) - seeing_views.begin());

        if (result.inlier_count < options.min_inliers || !best.finite() || best.s <= kMinScale || best.s >= kMaxScale) {
            result.status = ManualStatus::NoFit;
            return result;
        }
        const Spread spread = uncertainty(H, std::max(1.0, 1.48 * result.median_px));
        result.scale_uncertainty = spread.scale;
        result.rotation_uncertainty_deg = spread.rotation_deg;
        if (distinct_views < 2 || !(spread.scale <= options.max_scale_uncertainty) ||
            !(spread.rotation_deg <= options.max_rotation_uncertainty_deg))
            result.status = ManualStatus::NoScale;
        else if (result.inlier_count < 3 * options.min_inliers || spread.scale > 0.03 || spread.rotation_deg > 1.5)
            result.status = ManualStatus::Weak;
        else
            result.status = ManualStatus::Matched;
        return result;
    }

    Placement placeClips(const size_t clip_count, const std::span<const Link> links) {
        Placement placement;
        placement.world_from_clip.resize(clip_count);
        placement.link_median_px.assign(links.size(), 0.0);

        const auto valid = [&](const Link& link) {
            return link.clip_a < clip_count && link.clip_b < clip_count && link.clip_a != link.clip_b &&
                   !link.matches.empty();
        };

        // Largest linked group, by clips and then by matches.
        std::vector<uint32_t> parent(clip_count);
        std::iota(parent.begin(), parent.end(), 0u);
        const auto root = [&](uint32_t i) {
            while (parent[i] != i)
                i = parent[i] = parent[parent[i]];
            return i;
        };
        std::vector<size_t> weight(clip_count, 0);
        for (const Link& link : links) {
            if (!valid(link))
                continue;
            parent[root(link.clip_a)] = root(link.clip_b);
            weight[link.clip_a] += link.matches.size();
            weight[link.clip_b] += link.matches.size();
        }
        std::vector<size_t> group_clips(clip_count, 0), group_matches(clip_count, 0);
        for (uint32_t i = 0; i < clip_count; ++i) {
            if (weight[i] == 0)
                continue;
            ++group_clips[root(i)];
            group_matches[root(i)] += weight[i];
        }
        uint32_t anchor = std::numeric_limits<uint32_t>::max();
        for (uint32_t i = 0; i < clip_count; ++i) {
            if (weight[i] == 0)
                continue;
            if (anchor == std::numeric_limits<uint32_t>::max()) {
                anchor = i;
                continue;
            }
            const auto key = [&](const uint32_t c) {
                return std::array<size_t, 3>{group_clips[root(c)], group_matches[root(c)], weight[c]};
            };
            if (key(i) > key(anchor))
                anchor = i;
        }
        if (anchor == std::numeric_limits<uint32_t>::max())
            return placement;

        // Start from the strongest spanning tree.
        auto& world = placement.world_from_clip;
        world[anchor] = Sim3{};
        placement.order.push_back(anchor);
        while (true) {
            const Link* next = nullptr;
            for (const Link& link : links) {
                if (valid(link) && world[link.clip_a].has_value() != world[link.clip_b].has_value() &&
                    (!next || link.matches.size() > next->matches.size()))
                    next = &link;
            }
            if (!next)
                break;
            if (world[next->clip_a]) {
                world[next->clip_b] = *world[next->clip_a] * next->a_from_b;
                placement.order.push_back(next->clip_b);
            } else {
                world[next->clip_a] = *world[next->clip_b] * next->a_from_b.inverse();
                placement.order.push_back(next->clip_a);
            }
        }

        // Joint adjustment of every placed clip except the anchor.
        std::vector<int> column(clip_count, -1);
        int columns = 0;
        for (const uint32_t clip : placement.order) {
            if (clip != anchor) {
                column[clip] = columns;
                columns += 7;
            }
        }
        std::vector<std::vector<Term>> link_terms(links.size());
        for (size_t l = 0; l < links.size(); ++l) {
            if (valid(links[l]) && world[links[l].clip_a] && world[links[l].clip_b])
                link_terms[l] = makeTerms(links[l].matches);
        }

        const Kernel kernel{3.0, true};
        const auto relative = [](const Sim3& a, const Sim3& b) { return a.inverse() * b; }; // B into A
        const auto total_cost = [&](const std::vector<std::optional<Sim3>>& poses) {
            double cost = 0.0;
            for (size_t l = 0; l < links.size(); ++l) {
                if (link_terms[l].empty())
                    continue;
                const Link& link = links[l];
                const Sim3 S = relative(*poses[link.clip_a], *poses[link.clip_b]);
                for (const double e : termErrors(S, link.views_a, link.views_b, link.matches, link_terms[l]))
                    cost += kernel.cost(e);
            }
            return cost;
        };

        double lambda = 1e-4;
        double cost = columns > 0 ? total_cost(world) : 0.0;
        for (int iteration = 0; columns > 0 && iteration < 40; ++iteration) {
            Eigen::MatrixXd H = Eigen::MatrixXd::Zero(columns, columns);
            Eigen::VectorXd g = Eigen::VectorXd::Zero(columns);
            for (size_t l = 0; l < links.size(); ++l) {
                if (link_terms[l].empty())
                    continue;
                const Link& link = links[l];
                const Sim3 S = relative(*world[link.clip_a], *world[link.clip_b]);
                const Sim3 S_inverse = S.inverse();
                // Parameters 0-6 move clip A, 7-13 move clip B.
                std::array<Sim3, 14> plus, plus_inverse, minus, minus_inverse;
                for (int k = 0; k < 14; ++k) {
                    for (const double sign : {1.0, -1.0}) {
                        const Vector7 delta = unit(k % 7, sign * kStep);
                        const Sim3 moved =
                            k < 7 ? relative(perturb(*world[link.clip_a], delta), *world[link.clip_b])
                                  : relative(*world[link.clip_a], perturb(*world[link.clip_b], delta));
                        (sign > 0 ? plus : minus)[k] = moved;
                        (sign > 0 ? plus_inverse : minus_inverse)[k] = moved.inverse();
                    }
                }
                const std::array<int, 2> at{column[link.clip_a], column[link.clip_b]};
                for (const Term& term : link_terms[l]) {
                    const Match& m = link.matches[term.match];
                    const Eigen::Vector3d r =
                        residual(S, S_inverse, link.views_a, link.views_b, m, term.into_b);
                    Eigen::Matrix<double, 3, 14> J;
                    for (int k = 0; k < 14; ++k) {
                        J.col(k) =
                            (residual(plus[k], plus_inverse[k], link.views_a, link.views_b, m, term.into_b) -
                             residual(minus[k], minus_inverse[k], link.views_a, link.views_b, m, term.into_b)) /
                            (2.0 * kStep);
                    }
                    const double w = kernel.weight(r.norm());
                    for (int i = 0; i < 2; ++i) {
                        if (at[i] < 0)
                            continue;
                        g.segment<7>(at[i]).noalias() += w * J.middleCols<7>(7 * i).transpose() * r;
                        for (int j = 0; j < 2; ++j) {
                            if (at[j] >= 0)
                                H.block<7, 7>(at[i], at[j]).noalias() +=
                                    w * J.middleCols<7>(7 * i).transpose() * J.middleCols<7>(7 * j);
                        }
                    }
                }
            }
            Eigen::MatrixXd damped = H;
            damped.diagonal() += lambda * H.diagonal().cwiseMax(1e-6);
            const Eigen::VectorXd delta = damped.ldlt().solve(-g);
            if (!delta.allFinite())
                break;
            auto candidate = world;
            for (const uint32_t clip : placement.order) {
                if (column[clip] >= 0)
                    candidate[clip] = perturb(*world[clip], delta.segment<7>(column[clip]));
            }
            const double candidate_cost = total_cost(candidate);
            if (candidate_cost < cost) {
                const double gain = (cost - candidate_cost) / std::max(cost, 1e-12);
                world = std::move(candidate);
                cost = candidate_cost;
                lambda = std::max(lambda * 0.3, 1e-7);
                if (gain < 1e-7)
                    break;
            } else {
                lambda *= 8.0;
                if (lambda > 1e6)
                    break;
            }
        }

        for (size_t l = 0; l < links.size(); ++l) {
            if (link_terms[l].empty())
                continue;
            const Link& link = links[l];
            const Sim3 S = relative(*world[link.clip_a], *world[link.clip_b]);
            placement.link_median_px[l] =
                median(termErrors(S, link.views_a, link.views_b, link.matches, link_terms[l]));
        }
        return placement;
    }

} // namespace lfs::slam::manual
