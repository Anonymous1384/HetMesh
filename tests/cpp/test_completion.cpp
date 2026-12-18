#include "check.hpp"
#include "execution/completion.hpp"

using namespace hetmesh;

int main() {
    const RegionRequirement payload{1, 0, RegionKind::PAYLOAD};
    EXPECT_ERROR(std::invalid_argument, CompletionTracker({payload, payload}));
    EXPECT_ERROR(std::invalid_argument, CompletionTracker({{1, 0, RegionKind::MIRRORED_HBM, 1}}));
    CompletionTracker tracker({
        payload,
        {1, 1, RegionKind::PAYLOAD},
        {1, 0, RegionKind::COMPANION_SCALE},
        {1, 1, RegionKind::COMPANION_SCALE},
        {1, 1, RegionKind::MIRRORED_HBM, 2},
        {1, 1, RegionKind::MIRRORED_HBM, 3},
        {2, 0, RegionKind::PAYLOAD},
    });
    CHECK(!tracker.ready(1));
    EXPECT_ERROR(std::invalid_argument, tracker.ready(3));
    EXPECT_ERROR(std::logic_error, tracker.mark_visible({1, 2, 0}));
    CHECK(!tracker.mark_visible({1, 1, 3}));
    CHECK(tracker.mark_visible({2, 0, 0}));
    CHECK(tracker.ready(2) && !tracker.ready(1));
    CHECK(!tracker.mark_visible({1, 0, 0}));
    CHECK(!tracker.mark_visible({1, 1, 0}));
    CHECK(!tracker.mark_visible({1, 0, 1}));
    CHECK(!tracker.mark_visible({1, 1, 1}));
    EXPECT_ERROR(std::logic_error, tracker.mark_visible({1, 1, 1}));
    CHECK(!tracker.ready(1));
    CHECK(tracker.mark_visible({1, 1, 2}));
    CHECK(tracker.ready(1));
    EXPECT_ERROR(std::logic_error, tracker.mark_visible({1, 1, 2}));
}
