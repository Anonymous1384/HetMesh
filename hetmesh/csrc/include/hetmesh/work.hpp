#ifndef HETMESH_WORK_HPP
#define HETMESH_WORK_HPP

#include <hetmesh/rendezvous.hpp>
#include <exception>
#include <future>
#include <stdexcept>

namespace hetmesh {

class Work {
    std::shared_future<void> future_;
    std::function<void(Deadline)> progress_;

    bool completed() const {
        return !future_.valid() ||
               future_.wait_for(std::chrono::seconds(0)) == std::future_status::ready;
    }

public:
    Work() = default;
    explicit Work(std::shared_future<void> future, std::function<void(Deadline)> progress = {})
        : future_(std::move(future)), progress_(std::move(progress)) {}

    bool is_completed() const {
        if (!completed() && progress_) progress_(std::chrono::steady_clock::now());
        return completed();
    }
    bool ready() const { return is_completed(); }
    std::exception_ptr exception() const {
        if (future_.valid() && is_completed()) {
            try {
                future_.get();
            } catch (...) {
                return std::current_exception();
            }
        }
        return {};
    }
    void wait(int timeout_ms = 30000) const {
        if (timeout_ms < 0) throw std::invalid_argument("negative work timeout");
        if (!future_.valid()) return;
        auto end = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
        while (!completed()) {
            if (std::chrono::steady_clock::now() >= end) throw std::runtime_error("work timeout");
            if (progress_)
                progress_(end);
            else
                future_.wait_until(end);
        }
        future_.get();
    }
};

} // namespace hetmesh
#endif
