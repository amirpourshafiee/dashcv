"""Matching photos that are turned relative to each other, with each photo described once.

A pair of photos can be matched directly at any rotation (`Matcher.match`), but that finds and describes both photos again for every pair. In a flight each
photo has one heading, and the rotation between two photos is the difference of their headings. So:

1. Take the headings from the compass, if the photos carry one and it agrees with a few of them. Otherwise follow pairs from photo to photo until every photo
   has a heading, comparing small copies of the photos, and the photos themselves where those do not settle it.
2. Describe every photo once at its heading, and match all other pairs from the stored descriptors.
3. Check. Headings do not add up for every camera path (circling an object, say), and one wrong rotation in step 1 would spoil a photo. A pair is matched
   directly after all if its matches show another rotation than its headings, or if it has few matches although both photos match a third one well and
   small copies of the two agree on another rotation.
"""
import collections
import pathlib
import re

import numpy as np

import dashcv

SURE, ENOUGH = 0.3, 50  # least share of votes, and least number of matches, for a direct match to pass on a heading
FEW = 50  # below this many matches a pair is looked at again
OFF = np.radians(12)  # largest difference between the rotation that the matches show and the one that the headings gave


SMALL, SCOUT = 800, 2048  # longer side and number of points of the small copies
LOOKS_RIGHT = 60  # least number of matches between small copies for their rotation to be believed
YAW = re.compile(rb"(GimbalYawDegree|Camera:Yaw|FlightYawDegree)(?:=\"|>)\s*([-+]?[0-9.]+)")


def from_photos(folder, names):
    """{name: heading in radians} from the directions that drones note (DJI, Autel, senseFly), or {} unless all photos have the same kind of note. A camera
    that looks far from straight down turns its picture differently from the compass; match_all finds out."""
    notes = []
    for n in names:
        with open(pathlib.Path(folder) / n, "rb") as f:
            notes.append(dict((k, float(v)) for k, v in reversed(YAW.findall(f.read(1 << 18)))))
    for kind in (b"GimbalYawDegree", b"Camera:Yaw", b"FlightYawDegree"):
        if notes and all(kind in x for x in notes) and len({x[kind] for x in notes}) > 1:
            return {n: -float(np.radians(x[kind])) for n, x in zip(names, notes)}
    return {}


def halved(a):
    """A quick smaller copy, at most SMALL pixels or a little more."""
    k = max(1, round(max(a.shape) / SMALL))
    h, w = a.shape[0] // k, a.shape[1] // k
    return a if k == 1 else (a[: h * k, : w * k].reshape(h, k, w, k).sum((1, 3), np.uint32) // (k * k)).astype(np.uint8)


def turned(a, b):
    """The rotation that takes the points a best to the points b, in radians."""
    a, b = a - a.mean(0), b - b.mean(0)
    return float(np.arctan2((a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum(), (a * b).sum()))


def apart(x, y):
    return abs(np.remainder(x - y + np.pi, 2 * np.pi) - np.pi)


def match_all(matcher, photos, names, pairs, step=lambda: None, known=None):
    """photos[name] -> gray photo. pairs: each pair of names once. known: headings to start from, see from_photos.

    -> ({name: Features}, {pair: m x 2 keypoint numbers}, counts). step is called once per pair."""
    place = {n: i for i, n in enumerate(names)}
    near = collections.defaultdict(list)
    for p in pairs:
        near[p[0]].append((p[1], p))
        near[p[1]].append((p[0], p))
    heading, feats, done, count = {}, {}, {}, collections.Counter()
    passed_on = set()  # pairs that gave a photo its heading
    wrong = set()  # pairs to be matched directly without a second glance

    scout, small, seen = dashcv.Matcher(max_keypoints=SCOUT), {}, {}

    def glance(p):
        """The rotation between small copies of two photos, or None if they do not settle it."""
        if p not in seen:
            for n in p:
                if n not in small:
                    small[n] = halved(photos[n])
            _, _, m, i = scout.match(small[p[0]], small[p[1]])
            count["glances"] += 1
            seen[p] = float(i["rotation"]) if i["support"] >= SURE and len(m) >= LOOKS_RIGHT else None
        return seen[p]

    def direct(p):
        _, _, m, i = matcher.match(photos[p[0]], photos[p[1]])
        count["direct"] += 1
        return m, i

    if known and _agrees(known, pairs, glance):
        heading = dict(known)
        feats = {n: matcher.extract(photos[n], heading[n]) for n in names}
        count["compass"] = 1

    for root in sorted(names, key=lambda n: (-len(near[n]), place[n])):
        if root in heading:
            continue
        heading[root], feats[root] = 0.0, matcher.extract(photos[root])
        count["groups"] += 1
        queue = collections.deque([root])
        while queue:
            a = queue.popleft()
            for b, p in sorted(near[a], key=lambda q: abs(place[q[0]] - place[a])):  # neighbours in name order overlap most often
                if b in heading or p in done:
                    continue
                r = glance(p)
                if r is not None:
                    heading[b] = heading[a] + (r if p[0] == a else -r)
                    feats[b] = matcher.extract(photos[b], heading[b])
                    queue.append(b)
                    passed_on.add(p)
                    continue
                m, i = direct(p)
                done[p] = m
                step()
                if i["support"] >= SURE and len(m) >= ENOUGH:
                    heading[b] = heading[a] + (i["rotation"] if p[0] == a else -i["rotation"])
                    feats[b] = matcher.extract(photos[b], heading[b])
                    queue.append(b)

    good, look = collections.defaultdict(set), []
    for p in done:
        if len(done[p]) >= FEW:
            good[p[0]].add(p[1]), good[p[1]].add(p[0])
    for p in pairs:
        if p in done:
            continue
        a, b = feats[p[0]], feats[p[1]]
        m, _ = matcher.match_features(a, b)
        done[p] = m
        if len(m) >= FEW:
            if apart(turned(a.xy[m[:, 0]], b.xy[m[:, 1]]), heading[p[1]] - heading[p[0]]) > OFF:
                look.append(p)
                wrong.add(p)
            good[p[0]].add(p[1]), good[p[1]].add(p[0])
        else:
            look.append(p)
            if p in passed_on:  # the small copies matched, the photos do not: the heading was wrong
                wrong.add(p)
        step()
    found = True
    while look and found:  # a pair put right can reveal the next one, when a wrong heading was passed on from photo to photo
        found, later = False, []
        for p in look:
            if not (p in wrong or good[p[0]] & good[p[1]] or not good[p[0]] or not good[p[1]]):
                later.append(p)
                continue
            if p not in wrong:
                r = glance(p)
                if r is None or apart(r, heading[p[1]] - heading[p[0]]) <= OFF:
                    continue  # few matches because little is shared, not because of the rotation
            m, _ = direct(p)
            count["again"] += 1
            if len(m) > len(done[p]):
                done[p] = m
            if len(m) >= FEW and p[1] not in good[p[0]]:
                good[p[0]].add(p[1]), good[p[1]].add(p[0])
                found = True
        look = later
    return feats, done, dict(count)


def _agrees(known, pairs, glance, tries=12):
    """Whether known headings fit what a few photos show."""
    clear = []
    for p in (pairs[i] for i in np.random.default_rng(0).permutation(len(pairs))[: 5 * tries]):
        r = glance(p)
        if r is not None:
            clear.append(apart(r, known[p[1]] - known[p[0]]) <= OFF)
        if len(clear) == tries:
            break
    return len(clear) >= 3 and np.mean(clear) >= 0.9
