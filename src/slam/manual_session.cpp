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
#include <tuple>

namespace lfs::slam {

    namespace {

        // Matching is every keyframe of one range against every keyframe of the other.
        constexpr size_t kMaxKeyframesPerRange = 32;
        constexpr size_t kMaxMatches = 6000;
        constexpr double kRangeSlackSeconds = 0.05;

        // Keyframes of a submap whose time within the clip lies in the range, spread over it.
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
            if (found.size() <= kMaxKeyframesPerRange)
                return found;
            std::vector<std::shared_ptr<engine::Keyframe>> spread;
            for (size_t i = 0; i < kMaxKeyframesPerRange; ++i)
                spread.push_back(found[i * (found.size() - 1) / (kMaxKeyframesPerRange - 1)]);
            return spread;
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

    } // namespace

    SolvedConnection solveManualConnection(const ManualConnection& connection,
                                           const std::span<const TrackedSubmap> submaps) {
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

        const auto kfs_a = keyframesIn(*a.map, connection.a_start, connection.a_end);
        const auto kfs_b = keyframesIn(*b.map, connection.b_start, connection.b_end);
        if (kfs_a.empty() || kfs_b.empty())
            return solved;

        std::vector<DescriptorBatchItem> items;
        for (const auto* range : {&kfs_a, &kfs_b}) {
            for (const auto& kf : *range)
                items.push_back({kf->descriptors, uint32_t(kf->observations.size())});
        }
        std::vector<DescriptorBatchPair> pairs;
        for (uint32_t i = 0; i < kfs_a.size(); ++i) {
            for (uint32_t j = 0; j < kfs_b.size(); ++j)
                pairs.push_back({i, uint32_t(kfs_a.size()) + j});
        }
        // Looser than automatic matching: the user has said these show the same place, and the
        // geometry below rejects what is wrong.
        SiftMatchConfig config;
        config.max_ratio = 0.85f;
        config.max_distance = 0.78f;
        config.cross_check = true;
        config.min_num_matches = 4;
        const auto matched = matchSiftGpuBatch(items, pairs, config);

        std::vector<manual::View> views_a, views_b;
        for (const auto& kf : kfs_a) {
            views_a.push_back(viewOf(a, *kf));
            solved.keyframes_a.push_back(kf->id);
        }
        for (const auto& kf : kfs_b) {
            views_b.push_back(viewOf(b, *kf));
            solved.keyframes_b.push_back(kf->id);
        }

        // A feature of one keyframe often matches several keyframes on the other side. Keep one
        // per feature, preferring a partner whose 3D position is known.
        std::map<std::pair<uint32_t, uint32_t>, manual::Match> per_feature_b;
        {
            std::scoped_lock lock(a.map->mutex, b.map->mutex);
            for (size_t p = 0; p < pairs.size() && p < matched.size(); ++p) {
                const uint32_t i = pairs[p].first;
                const uint32_t j = pairs[p].second - uint32_t(kfs_a.size());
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
        }
        std::vector<manual::Match> matches;
        const size_t stride = std::max<size_t>(1, per_feature_b.size() / kMaxMatches + 1);
        size_t index = 0;
        for (const auto& [key, match] : per_feature_b) {
            if (index++ % stride == 0)
                matches.push_back(match);
        }

        const manual::Alignment alignment = manual::alignClips(views_a, views_b, matches);
        solved.result.status = alignment.status;
        solved.result.matches = matches.size();
        solved.result.inliers = alignment.inlier_count;
        solved.result.median_px = alignment.median_px;
        solved.result.scale_uncertainty = alignment.scale_uncertainty;
        solved.result.rotation_uncertainty_deg = alignment.rotation_uncertainty_deg;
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
                 "({}x{} keyframes, {} matches, {} agreeing, {:.1f}px, scale ±{:.1f}%, rotation ±{:.2f}°)",
                 connection.id, connection.clip_a + 1, connection.a_start, connection.a_end, connection.clip_b + 1,
                 connection.b_start, connection.b_end, manualStatusName(alignment.status), kfs_a.size(),
                 kfs_b.size(), matches.size(), alignment.inlier_count, alignment.median_px,
                 100.0 * alignment.scale_uncertainty, alignment.rotation_uncertainty_deg);
        return solved;
    }

    std::shared_ptr<const ManualPlan> planManualMerge(const std::span<const SolvedConnection> solved,
                                                      const size_t submap_count, const bool auto_rest) {
        std::vector<manual::Link> links;
        std::vector<const SolvedConnection*> sources;
        for (const SolvedConnection& connection : solved) {
            if (!connection.link.matches.empty()) {
                links.push_back(connection.link);
                sources.push_back(&connection);
            }
        }
        if (links.empty())
            return nullptr;
        const manual::Placement placement = manual::placeClips(submap_count, links);
        if (placement.order.size() < 2)
            return nullptr;

        auto plan = std::make_shared<ManualPlan>();
        plan->world_from_submap = placement.world_from_clip;
        plan->order = placement.order;
        plan->auto_rest = auto_rest;
        for (size_t l = 0; l < links.size(); ++l) {
            const manual::Link& link = links[l];
            if (!plan->places(link.clip_a) || !plan->places(link.clip_b))
                continue;
            LOG_INFO("Manual match {}: {:.1f}px after placing all clips together",
                     sources[l]->result.connection.id, placement.link_median_px[l]);
            std::map<std::pair<uint32_t, uint32_t>, ManualSeam> seams;
            for (const manual::Match& m : link.matches) {
                const uint32_t kf_a = sources[l]->keyframes_a[m.view_a];
                const uint32_t kf_b = sources[l]->keyframes_b[m.view_b];
                auto [it, inserted] =
                    seams.try_emplace({kf_a, kf_b}, ManualSeam{link.clip_a, kf_a, link.clip_b, kf_b, {}});
                it->second.observations.emplace_back(int(m.observation_a), int(m.observation_b));
            }
            for (auto& [key, seam] : seams)
                plan->seams.push_back(std::move(seam));
        }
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
                    result = solveManualConnection(connection, submaps);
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
            state.busy = false;
            if (!request->finish) {
                notify();
                continue;
            }
            // Only what the user still lists takes part.
            std::erase_if(solved, [&](const SolvedConnection& s) {
                return std::none_of(request->connections.begin(), request->connections.end(),
                                    [&](const ManualConnection& c) { return c.id == s.result.connection.id; });
            });
            plan = planManualMerge(solved, submaps.size(), request->auto_rest);
            LOG_INFO("Manual clip matching: merging with {} hand-placed clips", plan ? plan->order.size() : 0);
            break;
        }
        state.waiting = false;
        state.busy = false;
        notify();
        return plan;
    }

} // namespace lfs::slam
