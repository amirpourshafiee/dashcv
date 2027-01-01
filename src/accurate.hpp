// Match growing (grow), the C++ version of `extend` in engine/src/dashengine/grow.py; the reasons for every step and number are explained there.
// Tests compare the two.
#pragma once
#include <vector>
#include "dash.hpp"
namespace accurate {
// A match by place. a, b: keypoint numbers, -1 where the point is not a keypoint of that photo.
struct Match { float x0, y0, x1, y1, ratio; int a, b, origin; };  // origin: 0 matched, 2 grown
struct Photo { const uint8_t* px; int w, h; };

// Places the matches more exactly and appends up to `most` new ones per photo. E0 and E1 hold the pyramids of the photos.
void grow_matches(const dash::Extractor& E0, const dash::Extractor& E1, const Photo& p0, const Photo& p1, const dash::PairResult& r, int most, bool same, std::vector<Match>& m);
}  // namespace accurate
