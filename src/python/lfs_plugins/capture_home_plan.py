# SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Capture Home, all videos at once: which video continues which, and the order to build them in.

The map starts with one video. Each other video is joined to one already in it at a moment both
show, and is then tracked in two parts from there: forwards to its end and backwards to its start.
"""

from dataclasses import dataclass, replace

MIN_INLIERS = 30      # matched points fitting one change of viewpoint
MIN_SUPPORT = 2       # of five neighbouring moments, how many must match too
SHORTEST_PART = 2.0   # seconds; shorter stretches are not tracked on their own


@dataclass
class Join:
    child: int
    parent: int
    parent_time: float
    child_time: float
    inliers: int = 0
    support: int = 0
    manual: bool = False
    included: bool = True

    @property
    def confident(self):
        return self.inliers >= MIN_INLIERS and self.support >= MIN_SUPPORT


def suggestions(matches, child):
    """Every way of joining `child` that was found, the most trustworthy first."""
    found = []
    for first, first_time, second, second_time, inliers, support in matches:
        if child == second:
            found.append(Join(child, first, first_time, second_time, inliers, support))
        elif child == first:
            found.append(Join(child, second, second_time, first_time, inliers, support))
    return sorted(found, key=lambda join: (join.confident, join.inliers), reverse=True)


def default_root(count, matches):
    """The video with the most solid matches to the others."""
    strength = [0] * count
    for first, _, second, _, inliers, support in matches:
        if inliers >= MIN_INLIERS and support >= MIN_SUPPORT:
            strength[first] += inliers
            strength[second] += inliers
    return max(range(count), key=strength.__getitem__)


def plan(count, matches, root):
    """One join for every video but `root`, spanning the strongest matches.

    A video with no solid match is left out, for the user to place.
    """
    joins, placed = {}, {root}
    while len(placed) < count:
        options = [join for child in range(count) if child not in placed
                   for join in suggestions(matches, child) if join.parent in placed and join.confident]
        if not options:
            break
        best = max(options, key=lambda join: join.inliers)
        joins[best.child] = best
        placed.add(best.child)
    for child in range(count):
        if child not in placed:
            weak = suggestions(matches, child)
            fallback = weak[0] if weak and weak[0].parent != child else Join(child, root, 0.0, 0.0)
            joins[child] = replace(fallback, included=False)
    return joins


def leads_to_root(joins, child, root):
    seen = set()
    while child != root:
        if child in seen or child not in joins or not joins[child].included:
            return False
        seen.add(child)
        child = joins[child].parent
    return True


def makes_loop(joins, child, parent):
    """Whether joining `child` to `parent` would make videos depend on each other in a circle."""
    seen = set()
    while parent != child and parent in joins and joins[parent].included and parent not in seen:
        seen.add(parent)
        parent = joins[parent].parent
    return parent == child


def reroot(count, matches, joins, root, new_root):
    """The same connections, with the map starting from `new_root`."""
    if new_root == root:
        return joins
    if not leads_to_root(joins, new_root, root):
        return plan(count, matches, new_root)
    result, child = dict(joins), new_root
    del result[new_root]
    while child != root:
        join = joins[child]
        result[join.parent] = replace(join, child=join.parent, parent=child,
                                      parent_time=join.child_time, child_time=join.parent_time)
        child = join.parent
    return result


@dataclass
class Part:
    """A stretch of an uploaded video, as one video of the house."""
    video: int
    begin: float = 0.0
    end: float = None  # the end of the video
    reverse: bool = False
    start: tuple = None  # (house video, seconds): where it starts


def build_steps(root, joins, matches, durations):
    """Yields the parts to add after the root video, one at a time.

    Send back the part's index among the house videos, or None if it did not connect. Returns the
    set of videos that are in the map.
    """
    parts = {root: [(0, Part(root))]}  # video: its connected parts and their house indices

    def holder(video, time):
        for index, part in parts[video]:
            if part.begin - 0.5 <= time <= (durations[video] if part.end is None else part.end) + 0.5:
                return index
        return parts[video][0][0]

    waiting = {child for child, join in joins.items() if join.included}
    while waiting:
        ready = sorted(child for child in waiting if joins[child].parent not in waiting)
        if not ready:
            break  # videos that only depend on each other
        for child in ready:
            waiting.remove(child)
            first = joins[child]
            # A join set by hand is not swapped for another behind the user's back.
            others = [] if first.manual else [
                join for join in suggestions(matches, child)
                if join.confident and (join.parent, join.parent_time) != (first.parent, first.parent_time)]
            for join in [first] + others:
                if join.parent not in parts:
                    continue
                start = (holder(join.parent, join.parent_time), join.parent_time)
                split = join.child_time
                if durations[child] - split >= SHORTEST_PART or split < SHORTEST_PART:
                    forward = Part(child, begin=split, start=start)
                    index = yield forward
                    if index is None:
                        continue
                    parts[child] = [(index, forward)]
                    if split >= SHORTEST_PART:
                        # From its own first frame, which is surer than matching the other video again.
                        backward = Part(child, end=split, reverse=True, start=(index, split))
                        back_index = yield backward
                        if back_index is None:
                            # The forward part may have been located too late to help: try the
                            # join itself.
                            backward = Part(child, end=split, reverse=True, start=start)
                            back_index = yield backward
                        if back_index is not None:
                            parts[child].append((back_index, backward))
                else:
                    backward = Part(child, end=split, reverse=True, start=start)
                    index = yield backward
                    if index is None:
                        continue
                    parts[child] = [(index, backward)]
                break
    return set(parts)
