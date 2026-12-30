/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "manual_session.hpp"

#include "sift_matcher.hpp"

#include <algorithm>
#include <cmath>
#include <core/image_io.hpp>
#include <core/logger.hpp>
#include <core/native_fs.hpp>
#include <format>
#include <map>
#include <slam/display_orientation.hpp>
#include <tuple>

namespace lfs::slam {

    namespace {

        // A connection matches every keyframe of one range against every keyframe of the other.
        constexpr size_t kMaxKeyframesPerRange = 32;
        constexpr size_t kMaxMatches = 6000;
        constexpr double kRangeSlackSeconds = 0.05;

        // The search for further matches between roughly placed clips.
        constexpr size_t kMaxKeyframesPerClip = 200;
        constexpr size_t kMaxProbeKeyframes = 80;
        constexpr size_t kViewsPerKeyframe = 3;
        constexpr size_t kMinSharedPoints = 20;
        constexpr size_t kMinFoundMatches = 12;

        std::vector<std::shared_ptr<engine::Keyframe>> spreadOver(std::vector<std::shared_ptr<engine::Keyframe>> found,
                                                                  const size_t limit) {
            if (found.size() <= limit)
                return found;
            std::vector<std::shared_ptr<engine::Keyframe>> spread;
            for (size_t i = 0; i < limit; ++i)
                spread.push_back(found[i * (found.size() - 1) / (limit - 1)]);
            return spread;
        }

        // Keyframes of a submap whose time within the clip lies in the range, in time order.
        std::vector<std::shared_ptr<engine::Keyframe>> keyframesIn(const engine::SlamMap& map, const double start,
                                                                   const double end) {
            std::vector<std::shared_ptr<engine::Keyframe>> found;
            {
                std::lock_guard lock(map.mutex);
                for (const uint32_t id : map.keyframe_order) {
                    const auto kf = map.getKeyframe(id);
                    if (kf && !kf->erased && !kf->observations.empty() &&
                        kf->descriptors.size() == kf->observations.size() * kRootSiftDim &&
                        kf->source_local_timestamp >= start - kRangeSlackSeconds &&
                        kf->source_local_timestamp <= end + kRangeSlackSeconds)
                        found.push_back(kf);
                }
            }
            std::sort(found.begin(), found.end(), [](const auto& a, const auto& b) {
                return a->source_local_timestamp < b->source_local_timestamp;
            });
            return found;
        }

        manual::View viewOf(const TrackedSubmap& submap, const engine::Keyframe& kf) {
            return {kf.pose_cw, submap.camera.monoCalibration(kf.mono_camera_index).fx};
        }

        // The 3D position of a keyframe feature, if its clip triangulated a trustworthy one.
        std::optional<Eigen::Vector3d> pointOf(const engine::SlamMap& map, const engine::Keyframe& kf,
                                               const size_t observation) {
            if (observation >= kf.landmark_ids.size() || kf.landmark_ids[observation] == 0)
                return std::nullopt;
            const auto landmark = map.getLandmark(kf.landmark_ids[observation]);
            if (!landmark || landmark->erased || !landmark->position.allFinite() ||
                (landmark->observations.size() < 2 && !landmark->mono_depth_seeded))
                return std::nullopt;
            return landmark->position;
        }

        using KeyframeList = std::vector<std::shared_ptr<engine::Keyframe>>;

        // Matches the listed keyframe pairs (index into `kfs_a`, index into `kfs_b`). A feature of
        // one keyframe often matches several on the other side; one match is kept per feature of B,
        // preferring a partner whose 3D position is known.
        std::vector<manual::Match> matchKeyframes(const TrackedSubmap& a, const TrackedSubmap& b,
                                                  const KeyframeList& kfs_a, const KeyframeList& kfs_b,
                                                  const std::vector<std::pair<uint32_t, uint32_t>>& wanted) {
            if (wanted.empty())
                return {};
            std::vector<DescriptorBatchItem> items;
            for (const auto* range : {&kfs_a, &kfs_b}) {
                for (const auto& kf : *range)
                    items.push_back({kf->descriptors, uint32_t(kf->observations.size())});
            }
            std::vector<DescriptorBatchPair> pairs;
            for (const auto& [i, j] : wanted)
                pairs.push_back({i, uint32_t(kfs_a.size()) + j});
            // Looser than automatic matching: the user has said these clips overlap, and the
            // geometry rejects what is wrong.
            SiftMatchConfig config;
            config.max_ratio = 0.85f;
            config.max_distance = 0.78f;
            config.cross_check = true;
            config.min_num_matches = 4;
            const auto matched = matchSiftGpuBatch(items, pairs, config);

            std::map<std::pair<uint32_t, uint32_t>, manual::Match> per_feature_b;
            std::scoped_lock lock(a.map->mutex, b.map->mutex);
            for (size_t p = 0; p < wanted.size() && p < matched.size(); ++p) {
                const auto [i, j] = wanted[p];
                const engine::Keyframe& ka = *kfs_a[i];
                const engine::Keyframe& kb = *kfs_b[j];
                for (const auto& [oa, ob] : matched[p]) {
                    if (oa < 0 || ob < 0 || size_t(oa) >= ka.observations.size() ||
                        size_t(ob) >= kb.observations.size())
                        continue;
                    manual::Match m;
                    m.view_a = i;
                    m.view_b = j;
                    m.ray_a = ka.observations[oa].bearing_sensor.normalized();
                    m.ray_b = kb.observations[ob].bearing_sensor.normalized();
                    m.point_a = pointOf(*a.map, ka, size_t(oa));
                    m.point_b = pointOf(*b.map, kb, size_t(ob));
                    m.observation_a = uint32_t(oa);
                    m.observation_b = uint32_t(ob);
                    const auto rank = [](const manual::Match& x) {
                        return int(x.point_a.has_value()) + int(x.point_b.has_value());
                    };
                    const auto [it, inserted] = per_feature_b.try_emplace({j, uint32_t(ob)}, m);
                    if (!inserted && rank(m) > rank(it->second))
                        it->second = m;
                }
            }
            std::vector<manual::Match> matches;
            for (const auto& [key, match] : per_feature_b)
                matches.push_back(match);
            return matches;
        }

        std::vector<manual::Match> thinned(std::vector<manual::Match> matches, const size_t limit) {
            if (matches.size() <= limit)
                return matches;
            std::vector<manual::Match> kept;
            for (size_t i = 0; i < limit; ++i)
                kept.push_back(matches[i * matches.size() / limit]);
            return kept;
        }

        // Keyframe pairs of two roughly placed clips that look at the same 3D points.
        std::vector<std::pair<uint32_t, uint32_t>> overlappingViews(const TrackedSubmap& a, const KeyframeList& kfs_a,
                                                                    const TrackedSubmap& b, const KeyframeList& kfs_b,
                                                                    const engine::Sim3& a_from_b) {
            std::vector<std::pair<uint32_t, uint32_t>> pairs;
            std::scoped_lock lock(a.map->mutex, b.map->mutex);
            for (uint32_t j = 0; j < kfs_b.size(); ++j) {
                const engine::Keyframe& kb = *kfs_b[j];
                std::vector<Eigen::Vector3d> points;
                for (size_t o = 0; o < kb.observations.size(); o += std::max<size_t>(1, kb.observations.size() / 300)) {
                    if (const auto point = pointOf(*b.map, kb, o))
                        points.push_back(a_from_b * *point);
                }
                if (points.size() < kMinSharedPoints)
                    continue;
                const Eigen::Vector3d facing_b = a_from_b.R * kb.pose_cw.R.row(2).transpose();
                std::vector<std::pair<size_t, uint32_t>> seen;
                for (uint32_t i = 0; i < kfs_a.size(); ++i) {
                    const engine::Keyframe& ka = *kfs_a[i];
                    if (facing_b.dot(ka.pose_cw.R.row(2).transpose()) < 0.5) // more than 60° apart
                        continue;
                    const auto& camera = a.camera.monoCalibration(ka.mono_camera_index);
                    const double half_x = 0.5 * camera.width / camera.fx, half_y = 0.5 * camera.height / camera.fy;
                    size_t count = 0;
                    for (const auto& point : points) {
                        const Eigen::Vector3d p = ka.pose_cw * point;
                        count += p.z() > 0.0 && std::abs(p.x()) < half_x * p.z() && std::abs(p.y()) < half_y * p.z();
                    }
                    if (count >= kMinSharedPoints)
                        seen.emplace_back(count, i);
                }
                const size_t keep = std::min(seen.size(), kViewsPerKeyframe);
                std::partial_sort(seen.begin(), seen.begin() + keep, seen.end(), std::greater<>());
                for (size_t k = 0; k < keep; ++k)
                    pairs.emplace_back(seen[k].second, j);
            }
            return pairs;
        }

        // Every usable keyframe of a submap, thinned evenly to at most `limit`.
        KeyframeList keyframesOf(const engine::SlamMap& map, const size_t limit) {
            return spreadOver(keyframesIn(map, -1e12, 1e12), limit);
        }

    } // namespace

    std::optional<Eigen::Vector3d> estimateSubmapDown(const TrackedSubmap& submap) {
        if (!submap.map || submap.camera.isRig())
            return std::nullopt;
        std::vector<manual::CameraAxes> cameras;
        std::vector<Eigen::Vector3d> points;
        {
            std::lock_guard lock(submap.map->mutex);
            for (const uint32_t id : submap.map->keyframe_order) {
                const auto kf = submap.map->getKeyframe(id);
                if (!kf || kf->erased)
                    continue;
                const auto down = DisplayOrientation(std::max(0, kf->display_rotation)).displayDownInCamera();
                const Eigen::Matrix3d world_from_camera = kf->pose_cw.R.transpose();
                cameras.push_back({world_from_camera * Eigen::Vector3d(down.y, -down.x, 0.0),
                                   world_from_camera * Eigen::Vector3d(down.x, down.y, down.z)});
            }
            for (const auto& [id, landmark] : submap.map->landmarks) {
                if (landmark && !landmark->erased && landmark->position.allFinite() &&
                    landmark->observations.size() >= 2)
                    points.push_back(landmark->position);
            }
        }
        const manual::UpEstimate estimate = manual::estimateDown(cameras, points);
        LOG_INFO("Manual clip matching: clip {} gravity ±{:.1f}°{}", submap.clip_id + 1, estimate.uncertainty_deg,
                 estimate.reliable() ? "" : " (too uncertain to hold level)");
        if (!estimate.reliable())
            return std::nullopt;
        return estimate.down;
    }

    SolvedConnection solveManualConnection(const ManualConnection& connection,
                                           const std::span<const TrackedSubmap> submaps,
                                           const std::span<const std::optional<Eigen::Vector3d>> down) {
        SolvedConnection solved;
        solved.result.connection = connection;
        solved.result.status = ManualStatus::NoKeyframes;
        solved.link.clip_a = connection.clip_a;
        solved.link.clip_b = connection.clip_b;
        if (connection.clip_a >= submaps.size() || connection.clip_b >= submaps.size() ||
            connection.clip_a == connection.clip_b)
            return solved;
        const TrackedSubmap& a = submaps[connection.clip_a];
        const TrackedSubmap& b = submaps[connection.clip_b];
        if (!a.map || !b.map || a.camera.isRig() || b.camera.isRig())
            return solved;

        const auto kfs_a =
            spreadOver(keyframesIn(*a.map, connection.a_start, connection.a_end), kMaxKeyframesPerRange);
        const auto kfs_b =
            spreadOver(keyframesIn(*b.map, connection.b_start, connection.b_end), kMaxKeyframesPerRange);
        if (kfs_a.empty() || kfs_b.empty())
            return solved;

        std::vector<std::pair<uint32_t, uint32_t>> pairs;
        for (uint32_t i = 0; i < kfs_a.size(); ++i) {
            for (uint32_t j = 0; j < kfs_b.size(); ++j)
                pairs.emplace_back(i, j);
        }
        const auto matches = thinned(matchKeyframes(a, b, kfs_a, kfs_b, pairs), kMaxMatches);

        std::vector<manual::View> views_a, views_b;
        for (const auto& kf : kfs_a) {
            views_a.push_back(viewOf(a, *kf));
            solved.keyframes_a.push_back(kf->id);
        }
        for (const auto& kf : kfs_b) {
            views_b.push_back(viewOf(b, *kf));
            solved.keyframes_b.push_back(kf->id);
        }

        manual::AlignOptions options;
        if (connection.clip_a < down.size() && connection.clip_b < down.size()) {
            options.down_a = down[connection.clip_a];
            options.down_b = down[connection.clip_b];
        }
        const manual::Alignment alignment = manual::alignClips(views_a, views_b, matches, options);
        solved.result.status = alignment.status;
        solved.result.matches = matches.size();
        solved.result.inliers = alignment.inlier_count;
        solved.result.median_px = alignment.median_px;
        solved.result.scale_uncertainty = alignment.scale_uncertainty;
        solved.result.rotation_uncertainty_deg = alignment.rotation_uncertainty_deg;
        solved.result.levelled = alignment.levelled;
        solved.result.tilt_deg = alignment.tilt_deg;
        solved.link.a_from_b = alignment.a_from_b;
        solved.link.views_a = std::move(views_a);
        solved.link.views_b = std::move(views_b);
        if (alignment.usable()) {
            for (size_t i = 0; i < matches.size(); ++i) {
                if (alignment.inliers[i])
                    solved.link.matches.push_back(matches[i]);
            }
        }
        LOG_INFO("Manual match {}: clip {} [{:.1f}-{:.1f}s] with clip {} [{:.1f}-{:.1f}s]: {} "
                 "({}x{} keyframes, {} matches, {} agreeing, {:.1f}px, scale ±{:.1f}%, rotation ±{:.2f}°, "
                 "{}, these frames alone tilt {:.1f}°)",
                 connection.id, connection.clip_a + 1, connection.a_start, connection.a_end, connection.clip_b + 1,
                 connection.b_start, connection.b_end, manualStatusName(alignment.status), kfs_a.size(),
                 kfs_b.size(), matches.size(), alignment.inlier_count, alignment.median_px,
                 100.0 * alignment.scale_uncertainty, alignment.rotation_uncertainty_deg,
                 alignment.levelled ? "held level" : "not held level", alignment.tilt_deg);
        return solved;
    }

    std::shared_ptr<const ManualPlan> planManualMerge(const std::span<const SolvedConnection> solved,
                                                      const std::span<const TrackedSubmap> submaps,
                                                      const std::span<const std::optional<Eigen::Vector3d>> down,
                                                      const std::stop_token stop) {
        std::vector<manual::Link> links;
        // Keyframe ids behind the views of each link.
        std::vector<std::pair<std::vector<uint32_t>, std::vector<uint32_t>>> ids;
        for (const SolvedConnection& connection : solved) {
            if (!connection.link.matches.empty()) {
                links.push_back(connection.link);
                ids.emplace_back(connection.keyframes_a, connection.keyframes_b);
            }
        }
        if (links.empty())
            return nullptr;
        manual::Placement placement = manual::placeClips(submaps.size(), links, down);
        if (placement.order.size() < 2)
            return nullptr;

        // Clips see more of each other than the marked stretches, for instance through a doorway.
        // Match everything that overlaps under the first placement.
        const size_t marked = links.size();
        std::vector<manual::Link> found;
        std::vector<KeyframeList> found_a, found_b;
        std::vector<uint32_t> placed = placement.order;
        std::sort(placed.begin(), placed.end());
        for (size_t x = 0; x < placed.size(); ++x) {
            for (size_t y = x + 1; y < placed.size() && !stop.stop_requested(); ++y) {
                const TrackedSubmap& a = submaps[placed[x]];
                const TrackedSubmap& b = submaps[placed[y]];
                const auto kfs_a = keyframesOf(*a.map, kMaxKeyframesPerClip);
                const auto kfs_b = keyframesOf(*b.map, kMaxProbeKeyframes);
                const engine::Sim3 a_from_b =
                    placement.world_from_clip[placed[x]]->inverse() * *placement.world_from_clip[placed[y]];
                manual::Link link;
                link.clip_a = placed[x];
                link.clip_b = placed[y];
                try {
                    link.matches = matchKeyframes(a, b, kfs_a, kfs_b,
                                                  overlappingViews(a, kfs_a, b, kfs_b, a_from_b));
                } catch (const std::exception& error) {
                    LOG_WARN("Manual clip matching: cannot search clips {} and {} for more matches: {}",
                             placed[x] + 1, placed[y] + 1, error.what());
                }
                if (link.matches.empty())
                    continue;
                for (const auto& kf : kfs_a)
                    link.views_a.push_back(viewOf(a, *kf));
                for (const auto& kf : kfs_b)
                    link.views_b.push_back(viewOf(b, *kf));
                found.push_back(std::move(link));
                found_a.push_back(kfs_a);
                found_b.push_back(kfs_b);
            }
        }

        const auto fitting = [&](const manual::Link& link, const double gate_px) {
            const engine::Sim3 a_from_b =
                placement.world_from_clip[link.clip_a]->inverse() * *placement.world_from_clip[link.clip_b];
            std::vector<manual::Match> kept;
            for (const manual::Match& m : link.matches) {
                if (manual::agrees(a_from_b, link.views_a[m.view_a], link.views_b[m.view_b], m, gate_px))
                    kept.push_back(m);
            }
            return kept;
        };
        // Solve again with them: first admitting what the initial placement may still have wrong,
        // then only what fits the improved one.
        for (const double gate_px : {40.0, 10.0}) {
            if (stop.stop_requested())
                break;
            links.resize(marked);
            ids.resize(marked);
            for (size_t f = 0; f < found.size(); ++f) {
                manual::Link link = found[f];
                link.matches = thinned(fitting(found[f], gate_px), kMaxMatches);
                if (link.matches.size() < kMinFoundMatches)
                    continue;
                links.push_back(std::move(link));
                auto& [views_a, views_b] = ids.emplace_back();
                for (const auto& kf : found_a[f])
                    views_a.push_back(kf->id);
                for (const auto& kf : found_b[f])
                    views_b.push_back(kf->id);
            }
            size_t added = 0;
            for (size_t l = marked; l < links.size(); ++l)
                added += links[l].matches.size();
            placement = manual::placeClips(submaps.size(), links, down);
            LOG_INFO("Manual clip matching: {} further matches within {:.0f}px", added, gate_px);
        }

        auto plan = std::make_shared<ManualPlan>();
        plan->world_from_submap = placement.world_from_clip;
        plan->order = placement.order;
        std::map<std::tuple<uint32_t, uint32_t, uint32_t, uint32_t>, ManualSeam> seams;
        for (size_t l = 0; l < links.size(); ++l) {
            const manual::Link& link = links[l];
            if (!plan->places(link.clip_a) || !plan->places(link.clip_b))
                continue;
            if (l < marked)
                LOG_INFO("Manual clip matching: clips {} and {} fit to {:.1f}px after placing all clips",
                         link.clip_a + 1, link.clip_b + 1, placement.link_median_px[l]);
            // Only points that really coincide become one.
            for (const manual::Match& m : fitting(link, 6.0)) {
                const uint32_t kf_a = ids[l].first[m.view_a];
                const uint32_t kf_b = ids[l].second[m.view_b];
                auto [it, inserted] = seams.try_emplace({link.clip_a, kf_a, link.clip_b, kf_b},
                                                        ManualSeam{link.clip_a, kf_a, link.clip_b, kf_b, {}});
                it->second.observations.emplace_back(int(m.observation_a), int(m.observation_b));
            }
        }
        for (auto& [key, seam] : seams)
            plan->seams.push_back(std::move(seam));
        return plan;
    }

    std::vector<ManualClip> describeClips(const std::span<const TrackedSubmap> submaps,
                                          const std::vector<std::string>& labels,
                                          const std::vector<ParallelSubmapResult::ImagePaths>& images,
                                          const std::vector<std::unordered_map<uint64_t, core::Tensor>>& thumbnails,
                                          const std::filesystem::path& thumbnail_directory) {
        std::vector<ManualClip> clips(submaps.size());
        for (size_t i = 0; i < submaps.size(); ++i) {
            ManualClip& clip = clips[i];
            clip.label = i < labels.size() ? labels[i] : std::format("Clip {}", i + 1);
            if (!submaps[i].map)
                continue;
            std::vector<std::shared_ptr<engine::Keyframe>> keyframes;
            {
                std::lock_guard lock(submaps[i].map->mutex);
                for (const uint32_t id : submaps[i].map->keyframe_order) {
                    if (const auto kf = submaps[i].map->getKeyframe(id); kf && !kf->erased)
                        keyframes.push_back(kf);
                }
            }
            for (const auto& kf : keyframes) {
                ManualKeyframe entry;
                entry.time = kf->source_local_timestamp;
                clip.display_rotation = kf->display_rotation;
                if (i < images.size()) {
                    if (const auto it = images[i].find(kf->frame_id); it != images[i].end())
                        entry.image = it->second;
                }
                if (entry.image.empty() && i < thumbnails.size()) {
                    if (const auto it = thumbnails[i].find(kf->frame_id); it != thumbnails[i].end()) {
                        const auto path =
                            thumbnail_directory / std::format("clip{:02}_{:012}.jpg", i, kf->frame_id);
                        try {
                            core::native_fs::create_directories(thumbnail_directory);
                            core::save_image_u8(path, it->second, 85);
                            entry.image = path;
                        } catch (const std::exception& error) {
                            LOG_WARN("Cannot write a manual matching thumbnail: {}", error.what());
                        }
                    }
                }
                clip.keyframes.push_back(std::move(entry));
                clip.duration = std::max(clip.duration, kf->source_local_timestamp);
            }
            std::sort(clip.keyframes.begin(), clip.keyframes.end(),
                      [](const ManualKeyframe& a, const ManualKeyframe& b) { return a.time < b.time; });
        }
        return clips;
    }

    std::shared_ptr<const ManualPlan> runManualMatching(
        const std::span<const TrackedSubmap> submaps, std::vector<ManualClip> clips, ManualMatchingMailbox& mailbox,
        const std::function<void(const ManualMatchingState&)>& publish, const std::stop_token stop) {
        ManualMatchingState state;
        state.waiting = true;
        state.clips = std::move(clips);
        std::vector<SolvedConnection> solved;
        const auto notify = [&] {
            ++state.revision;
            state.results.clear();
            for (const SolvedConnection& connection : solved)
                state.results.push_back(connection.result);
            publish(state);
        };
        notify();
        LOG_INFO("Manual clip matching: waiting for connections between {} clips", submaps.size());
        std::vector<std::optional<Eigen::Vector3d>> down;
        for (const TrackedSubmap& submap : submaps)
            down.push_back(estimateSubmapDown(submap));

        std::shared_ptr<const ManualPlan> plan;
        while (const auto request = mailbox.wait(stop)) {
            state.busy = true;
            notify();
            for (const ManualConnection& connection : request->connections) {
                if (stop.stop_requested())
                    break;
                const auto known = std::find_if(solved.begin(), solved.end(), [&](const SolvedConnection& s) {
                    return s.result.connection.id == connection.id;
                });
                if (known != solved.end() && known->result.connection == connection)
                    continue; // unchanged since it was tested
                SolvedConnection result;
                try {
                    result = solveManualConnection(connection, submaps, down);
                } catch (const std::exception& error) {
                    LOG_ERROR("Manual match {} failed: {}", connection.id, error.what());
                    result.result.connection = connection;
                    result.result.status = ManualStatus::NoMatches;
                }
                if (known != solved.end())
                    *known = std::move(result);
                else
                    solved.push_back(std::move(result));
                notify();
            }
            if (!request->finish) {
                state.busy = false;
                notify();
                continue;
            }
            // Only what the user still lists takes part.
            std::erase_if(solved, [&](const SolvedConnection& s) {
                return std::none_of(request->connections.begin(), request->connections.end(),
                                    [&](const ManualConnection& c) { return c.id == s.result.connection.id; });
            });
            plan = planManualMerge(solved, submaps, down, stop);
            LOG_INFO("Manual clip matching: merging with {} hand-placed clips", plan ? plan->order.size() : 0);
            break;
        }
        state.waiting = false;
        state.busy = false;
        notify();
        return plan;
    }

} // namespace lfs::slam
