/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include <algorithm>
#include <utility>
#include <vector>

namespace lfs::slam::engine {

    // Reads the stretch [begin, end) of a video backwards. Videos only decode forwards, so it
    // decodes one short chunk at a time, last chunk first, and hands out each chunk in reverse.
    // `Source` needs seek(time) and next(frame, minimum_time), and `Frame` a `timestamp`.
    template <class Frame>
    class ReverseReader {
    public:
        ReverseReader(const double begin, const double end, const double step, const double chunk = 2.0)
            : begin_(begin), top_(end), step_(step), chunk_(chunk) {}

        template <class Source>
        bool read(Source& source, Frame& out) {
            while (held_.empty()) {
                if (top_ <= begin_ + kSlack)
                    return false;
                const double bottom = std::max(begin_, top_ - chunk_);
                // Seek early: some streams lose the first pictures after a seek.
                source.seek(std::max(0.0, bottom - 0.5));
                double wanted = bottom;
                Frame frame;
                while (source.next(frame, wanted) && frame.timestamp < top_ - kSlack) {
                    wanted = frame.timestamp + step_ - kSlack;
                    held_.push_back(std::move(frame));
                }
                top_ = bottom;
            }
            out = std::move(held_.back());
            held_.pop_back();
            return true;
        }

    private:
        static constexpr double kSlack = 0.001; // seconds
        double begin_, top_, step_, chunk_;
        std::vector<Frame> held_;
    };

} // namespace lfs::slam::engine
