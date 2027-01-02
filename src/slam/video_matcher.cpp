/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include <slam/video_matcher.hpp>

#include "engine/frame_pairing.hpp"
#include "engine/place_db.hpp"
#include "gpu_service.hpp"
#include "sift_matcher.hpp"
#include "video.hpp"

#include <core/image_io.hpp>
#include <core/logger.hpp>
#include <core/native_fs.hpp>
#include <core/nn/models/da3_default.hpp>
#include <core/path_utils.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <format>
#include <map>
#include <memory>
#include <stdexcept>

namespace lfs::slam {
    namespace {
        constexpr double kSampleSeconds = 0.5;  // between compared frames
        constexpr double kRefineSeconds = 1.0 / 6.0;
        constexpr int kWidth = 1920;            // as tracked
        constexpr size_t kPlaces = 6;           // shortlisted for each pair of videos
        constexpr size_t kReported = 3;         // of those, reported
        constexpr double kPlacesApart = 2.0;    // seconds
        constexpr uint32_t kWeakInliers = 15;   // fewer is no match at all
        constexpr uint32_t kSupportInliers = 30;

        struct Features {
            double time = 0.0;
            std::vector<Eigen::Vector2d> points;
            DescriptorMatrix descriptors;
        };

        // The small preview of a frame, turned the way the phone was held.
        core::Tensor uprightPreview(const VideoFrame& frame) {
            core::Tensor image = (frame.preview_rgb.is_valid() ? frame.preview_rgb : frame.rgb).cpu().contiguous();
            const int turns = ((frame.display_rotation / 90) % 4 + 4) % 4;
            if (turns == 0)
                return image;
            const size_t height = image.shape()[0], width = image.shape()[1];
            const size_t out_height = turns % 2 ? width : height;
            const size_t out_width = turns % 2 ? height : width;
            auto turned = core::Tensor::empty({out_height, out_width, size_t(3)}, core::Device::CPU,
                                              core::DataType::UInt8);
            const uint8_t* source = image.ptr<uint8_t>();
            uint8_t* target = turned.ptr<uint8_t>();
            for (size_t y = 0; y < out_height; ++y) {
                for (size_t x = 0; x < out_width; ++x) {
                    const size_t from_x = turns == 1 ? y : turns == 2 ? width - 1 - x : width - 1 - y;
                    const size_t from_y = turns == 1 ? height - 1 - x : turns == 2 ? height - 1 - y : x;
                    std::memcpy(target + 3 * (y * out_width + x), source + 3 * (from_y * width + from_x), 3);
                }
            }
            return turned;
        }

        // The state of one run.
        class Matching {
        public:
            Matching(const std::stop_token stop) : stop_(stop) {
                options_.color = io::video::VideoColorOptions::autoMode(); // HDR footage, as in Capture
                weights_ = core::nn::models::defaultDa3WeightsPath();
                std::error_code error;
                if (!weights_.empty() && core::native_fs::is_regular_file(weights_, error))
                    depth_lease_ = gpu_.acquireDepthLease();
                else
                    LOG_WARN("Video matching: no DA3 weights, comparing frames by their SIFT features, which finds less");
            }

            void throwIfCancelled() const {
                if (stop_.stop_requested())
                    throw std::runtime_error("Matching cancelled");
            }

            // Decodes every kSampleSeconds of a video: a thumbnail and a descriptor of each.
            MatcherVideo sample(const std::filesystem::path& path, const size_t index,
                                const std::filesystem::path& directory) {
                Video video(path, kWidth, stop_, options_);
                MatcherVideo info{path, video.duration(), {}, {}};
                std::vector<std::vector<float>> rows;
                VideoFrame frame;
                double wanted = 0.0;
                while (video.next(frame, wanted)) {
                    throwIfCancelled();
                    wanted = frame.timestamp + kSampleSeconds - 0.001;
                    const core::Tensor upright = uprightPreview(frame);
                    const auto thumbnail = directory / std::format("{}_{:05}.jpg", index, info.times.size());
                    core::save_image_u8(thumbnail, upright, 80);
                    rows.push_back(describe(frame, upright));
                    info.times.push_back(frame.timestamp);
                    info.thumbnails.push_back(thumbnail);
                }
                throwIfCancelled();
                if (rows.empty())
                    throw std::runtime_error("No frames in " + core::path_to_utf8(path));
                Eigen::MatrixXf matrix(Eigen::Index(rows.size()), Eigen::Index(rows.front().size()));
                for (size_t i = 0; i < rows.size(); ++i)
                    matrix.row(Eigen::Index(i)) = Eigen::Map<const Eigen::RowVectorXf>(rows[i].data(), matrix.cols());
                descriptors_.push_back(std::move(matrix));
                paths_.push_back(path);
                videos_.emplace_back();
                features_.emplace_back();
                return info;
            }

            // The best places shared by videos a and b.
            std::vector<VideoMatch> match(const std::vector<MatcherVideo>& videos, const uint32_t a, const uint32_t b) {
                // Only the pair at hand stays open: decoder sessions and their memory are limited.
                for (uint32_t i = 0; i < videos_.size(); ++i) {
                    if (i != a && i != b)
                        videos_[i].reset();
                }
                std::vector<VideoMatch> found;
                for (const auto& pair : engine::shortlistFrames(descriptors_[a], videos[a].times, descriptors_[b],
                                                                videos[b].times, kPlaces, kPlacesApart)) {
                    VideoMatch match{a, b, videos[a].times[pair.first], videos[b].times[pair.second], 0, 0};
                    match.inliers = verify(a, match.first_time, b, match.second_time);
                    if (match.inliers >= kWeakInliers)
                        found.push_back(match);
                }
                std::sort(found.begin(), found.end(),
                          [](const VideoMatch& x, const VideoMatch& y) { return x.inliers > y.inliers; });
                std::vector<VideoMatch> result;
                for (VideoMatch& match : found) {
                    if (result.size() == kReported)
                        break;
                    refine(videos, match);
                    const bool repeated = std::any_of(result.begin(), result.end(), [&](const VideoMatch& other) {
                        return std::abs(other.first_time - match.first_time) < 1.0 &&
                               std::abs(other.second_time - match.second_time) < 1.0;
                    });
                    if (repeated)
                        continue;
                    match.support = support(videos, match);
                    result.push_back(match);
                }
                return result;
            }

        private:
            std::vector<float> describe(const VideoFrame& frame, const core::Tensor& upright) {
                std::vector<float> values;
                if (depth_lease_) {
                    const auto result = gpu_.extractPlaceDescriptor(
                        NeuralPlaceRequest{weights_, upright, 256, false, 0.0f, 0.0f, 0.0f, 0.0f, stop_});
                    values.assign(result.descriptor.begin(), result.descriptor.end());
                    if (!result.valid)
                        std::fill(values.begin(), values.end(), 0.0f);
                } else {
                    SiftExtractRequest request;
                    request.rgb = frame.rgb;
                    const auto signature = places_.computeSignature(gpu_.extractSift(std::move(request)).descriptors);
                    values.assign(signature.begin(), signature.end());
                }
                Eigen::Map<Eigen::VectorXf> vector(values.data(), Eigen::Index(values.size()));
                if (const float norm = vector.norm(); norm > 0.0f)
                    vector /= norm;
                return values;
            }

            const Features& features(const uint32_t index, const double time) {
                const auto key = std::llround(time * 1000.0);
                if (const auto known = features_[index].find(key); known != features_[index].end())
                    return known->second;
                throwIfCancelled();
                auto& video = videos_[index];
                if (!video)
                    video = std::make_unique<Video>(paths_[index], kWidth, stop_, options_);
                Features result;
                result.time = time;
                video->seek(std::max(0.0, time - 0.5)); // early: some streams lose pictures after a seek
                VideoFrame frame;
                if (video->next(frame, time - 0.005)) {
                    result.time = frame.timestamp;
                    SiftExtractRequest request;
                    request.rgb = frame.rgb;
                    auto sift = gpu_.extractSift(std::move(request));
                    for (const auto& keypoint : sift.keypoints)
                        result.points.emplace_back(keypoint.pt.x, keypoint.pt.y);
                    result.descriptors = std::move(sift.descriptors);
                    result.descriptors.compactToQuantized();
                }
                return features_[index].emplace(key, std::move(result)).first->second;
            }

            uint32_t verify(const uint32_t a, const double time_a, const uint32_t b, const double time_b) {
                // map nodes stay where they are, so the first reference survives the second call
                const Features& first = features(a, time_a);
                const Features& second = features(b, time_b);
                if (first.points.size() < kWeakInliers || second.points.size() < kWeakInliers)
                    return 0;
                const std::vector<DescriptorBatchItem> items{
                    {first.descriptors.uint8Bytes(), uint32_t(first.points.size())},
                    {second.descriptors.uint8Bytes(), uint32_t(second.points.size())}};
                const std::vector<DescriptorBatchPair> pairs{{0, 1}};
                SiftMatchConfig config;
                config.max_ratio = 0.80f;
                config.max_distance = 0.70f;
                config.cross_check = true;
                config.min_num_matches = kWeakInliers;
                const auto matches = matchSiftGpuBatch(items, pairs, config);
                std::vector<Eigen::Vector2d> from, to;
                for (const auto& [i, j] : matches.front()) {
                    from.push_back(first.points[i]);
                    to.push_back(second.points[j]);
                }
                return uint32_t(engine::countEpipolarInliers(from, to));
            }

            // Moves a match to the pair of nearby frames that agree best.
            void refine(const std::vector<MatcherVideo>& videos, VideoMatch& match) {
                const VideoMatch start = match;
                for (int i = -2; i <= 2; ++i) {
                    for (int j = -2; j <= 2; ++j) {
                        const double first = start.first_time + i * kRefineSeconds;
                        const double second = start.second_time + j * kRefineSeconds;
                        if (first < 0.0 || second < 0.0 || first >= videos[match.first].duration ||
                            second >= videos[match.second].duration)
                            continue;
                        const uint32_t inliers = verify(match.first, first, match.second, second);
                        if (inliers > match.inliers) {
                            match.inliers = inliers;
                            match.first_time = features(match.first, first).time;
                            match.second_time = features(match.second, second).time;
                        }
                    }
                }
            }

            // A real overlap lasts: the moments around it match the moments around the other.
            uint32_t support(const std::vector<MatcherVideo>& videos, const VideoMatch& match) {
                const auto& a = videos[match.first];
                const auto& b = videos[match.second];
                uint32_t count = match.inliers >= kSupportInliers ? 1 : 0;
                for (const double offset : {-1.0, -0.5, 0.5, 1.0}) {
                    const double time = match.first_time + offset;
                    if (time < 0.0 || time >= a.duration)
                        continue;
                    const size_t i = std::min<size_t>(
                        std::lower_bound(a.times.begin(), a.times.end(), time - kSampleSeconds / 2) - a.times.begin(),
                        a.times.size() - 1);
                    // The other camera may pass the other way, so look on both sides.
                    size_t best = b.times.size();
                    float similarity = -2.0f;
                    for (size_t j = 0; j < b.times.size(); ++j) {
                        if (std::abs(b.times[j] - match.second_time) > 1.5)
                            continue;
                        const float value = descriptors_[match.first].row(Eigen::Index(i)).dot(
                            descriptors_[match.second].row(Eigen::Index(j)));
                        if (value > similarity) {
                            similarity = value;
                            best = j;
                        }
                    }
                    if (best < b.times.size() &&
                        verify(match.first, a.times[i], match.second, b.times[best]) >= kSupportInliers)
                        ++count;
                }
                return count;
            }

            std::stop_token stop_;
            SlamGpuService& gpu_ = SlamGpuService::instance();
            SlamGpuService::SiftLease sift_lease_ = gpu_.acquireSiftLease();
            SlamGpuService::DepthModelLease depth_lease_;
            std::filesystem::path weights_;
            VideoOptions options_;
            engine::PlaceDatabase places_;
            std::vector<std::filesystem::path> paths_;
            std::vector<Eigen::MatrixXf> descriptors_;
            std::vector<std::unique_ptr<Video>> videos_;
            std::vector<std::map<long long, Features>> features_;
        };
    } // namespace

    VideoMatches VideoMatcher::run(const std::vector<std::filesystem::path>& videos,
                                   const std::filesystem::path& work_directory) {
        core::native_fs::create_directories(work_directory);
        VideoMatches result;
        {
            Matching matching(stop_.get_token());
            for (size_t i = 0; i < videos.size(); ++i) {
                report(0.6 * double(i) / double(videos.size()),
                       std::format("Reading video {} of {}", i + 1, videos.size()));
                result.videos.push_back(matching.sample(videos[i], i, work_directory));
            }
            const size_t total = videos.size() * (videos.size() - (videos.empty() ? 0 : 1)) / 2;
            size_t done = 0;
            for (uint32_t a = 0; a < videos.size(); ++a) {
                for (uint32_t b = a + 1; b < videos.size(); ++b) {
                    matching.throwIfCancelled();
                    report(0.6 + 0.4 * double(done++) / double(total),
                           std::format("Comparing videos {} and {}", a + 1, b + 1));
                    for (const VideoMatch& match : matching.match(result.videos, a, b)) {
                        LOG_INFO("Video {} at {:.1f}s matches video {} at {:.1f}s: {} inliers, support {}",
                                 a + 1, match.first_time, b + 1, match.second_time, match.inliers, match.support);
                        result.matches.push_back(match);
                    }
                }
            }
        }
        // Tracking and training need the memory.
        releaseSiftMatcherGpuCache();
        SlamGpuService::instance().releaseIdleResources();
        report(1.0, "Done");
        return result;
    }

} // namespace lfs::slam
