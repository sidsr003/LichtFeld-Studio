/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "engine/join_gate.hpp"

#include <gtest/gtest.h>

using lfs::slam::engine::JoinGate;

namespace {
    // A camera `along` map units down a corridor, turned `degrees`, with surfaces 2 units away.
    JoinGate::Sighting sighting(const double time, const double along, const double degrees = 0.0) {
        return {time, {along, 0.0, 0.0},
                Eigen::AngleAxisd(degrees * std::numbers::pi / 180.0, Eigen::Vector3d::UnitY()).toRotationMatrix(), 2.0};
    }
} // namespace

TEST(SlamJoinGate, JoinsOnceThreeFramesFitOneWalk) {
    JoinGate gate;
    EXPECT_FALSE(gate.add(sighting(0.0, 0.0)));
    EXPECT_FALSE(gate.add(sighting(0.4, 0.3, 10.0)));
    EXPECT_TRUE(gate.add(sighting(0.8, 0.6, 20.0)));
}

TEST(SlamJoinGate, AsksForFramesThatAreApartInTime) {
    JoinGate gate;
    EXPECT_FALSE(gate.tooSoon(0.0));
    gate.add(sighting(0.0, 0.0));
    EXPECT_TRUE(gate.tooSoon(0.1));
    EXPECT_FALSE(gate.tooSoon(0.3));
}

TEST(SlamJoinGate, OneLookalikeDoesNotStopTheJoin) {
    JoinGate gate;
    EXPECT_FALSE(gate.add(sighting(0.0, 30.0))); // another room entirely
    EXPECT_FALSE(gate.add(sighting(0.3, 0.0)));
    EXPECT_FALSE(gate.add(sighting(0.6, 0.1)));
    EXPECT_TRUE(gate.add(sighting(0.9, 0.2)));
}

TEST(SlamJoinGate, TwoRivalPlacesNeverJoin) {
    JoinGate gate;
    for (int i = 0; i < 40; ++i)
        EXPECT_FALSE(gate.add(sighting(0.3 * i, i % 2 ? 30.0 : 0.0))) << i;
}

TEST(SlamJoinGate, ImpossibleMotionDoesNotAgree) {
    JoinGate gate;
    gate.add(sighting(0.0, 0.0));
    gate.add(sighting(0.3, 0.0, 120.0)); // no hand turns that fast
    EXPECT_FALSE(gate.add(sighting(0.6, 0.0, 240.0)));
    EXPECT_EQ(gate.agreeing(), 1u);
}

TEST(SlamJoinGate, ForgetsOldSightings) {
    JoinGate gate;
    gate.add(sighting(0.0, 0.0));
    gate.add(sighting(0.3, 0.0));
    EXPECT_FALSE(gate.add(sighting(10.0, 0.0)));
    EXPECT_EQ(gate.agreeing(), 1u);
}
