#include "execution/admission.hpp"
#include "check.hpp"

using namespace hetmesh;

static AdmissionController schedule(AdmissionConfig config) {
    AdmissionController c(config);
    c.register_edge(2, 1);
    c.register_edge(0, 7);
    c.register_edge(1, 0);
    c.register_edge(0, 6);
    EXPECT_ERROR(std::invalid_argument, c.register_edge(3, 6));
    EXPECT_ERROR(std::logic_error, c.complete_edge(1));
    return c;
}

int main() {
    EXPECT_ERROR(std::invalid_argument, AdmissionController({AdmissionPolicy::WINDOW, 0}));
    EXPECT_ERROR(std::invalid_argument, AdmissionController({AdmissionPolicy::PHASE_BARRIER, 1}));
    auto free = schedule({});
    CHECK(free.admit_ready() == std::vector<uint32_t>{6, 7, 0, 1});
    CHECK(free.admit_ready().empty());
    EXPECT_ERROR(std::logic_error, free.register_edge(3, 2));

    auto window = schedule({AdmissionPolicy::WINDOW, 2});
    CHECK(window.admit_ready() == std::vector<uint32_t>{6, 7});
    CHECK(window.admit_ready().empty());
    window.complete_edge(7);
    EXPECT_ERROR(std::logic_error, window.complete_edge(7));
    CHECK(window.admit_ready() == std::vector<uint32_t>{0});
    CHECK(window.active(6) && window.active(0));
    window.complete_edge(6);
    CHECK(window.admit_ready() == std::vector<uint32_t>{1});

    auto barrier = schedule({AdmissionPolicy::PHASE_BARRIER, 0});
    CHECK(barrier.admit_ready() == std::vector<uint32_t>{6, 7});
    barrier.complete_edge(6);
    CHECK(barrier.admit_ready().empty());
    barrier.complete_edge(7);
    CHECK(barrier.admit_ready() == std::vector<uint32_t>{0});
    barrier.complete_edge(0);
    CHECK(barrier.admit_ready() == std::vector<uint32_t>{1});
    barrier.complete_edge(1);
    CHECK(barrier.admit_ready().empty());
}
