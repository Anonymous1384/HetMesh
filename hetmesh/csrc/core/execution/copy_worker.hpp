#pragma once

#include <hetmesh/config.hpp>
#include <atomic>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <thread>

namespace hetmesh {

// Tickets live in the preallocated chunk array. The producer polls completion
// before touching the recorded device event or releasing the slot.
class CopyWorker {
public:
    struct Ticket {
        std::atomic<bool> busy{false};
        std::exception_ptr error;
        std::function<void()> run;
        Ticket* next = nullptr;
        bool ready() const {
            if (busy.load(std::memory_order_acquire)) return false;
            if (error) std::rethrow_exception(error);
            return true;
        }
    };

    bool started() const { return thread_.joinable(); }

    template <class F>
    void submit(Ticket& ticket, uint32_t async_paths, uint32_t path, size_t bytes, F fn) {
        if (bytes <= (64u << 10) || (async_paths & path)) {
            fn();
            return;
        }
        std::lock_guard<std::mutex> lock(mutex_);
        if (!started()) thread_ = std::thread(&CopyWorker::loop, this);
        ticket.run = std::move(fn);
        ticket.busy = true;
        *tail_ = &ticket;
        tail_ = &ticket.next;
        changed_.notify_one();
    }

    ~CopyWorker() {
        if (!started()) return;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stop_ = true;
        }
        changed_.notify_one();
        thread_.join();
    }

private:
    std::thread thread_;
    std::mutex mutex_;
    std::condition_variable changed_;
    Ticket* head_ = nullptr;
    Ticket** tail_ = &head_;
    bool stop_ = false;

    void loop() {
        std::unique_lock<std::mutex> lock(mutex_);
        for (;;) {
            changed_.wait(lock, [&] { return head_ || stop_; });
            if (!head_) return;
            auto* ticket = head_;
            head_ = head_->next;
            if (!head_) tail_ = &head_;
            ticket->next = nullptr;
            lock.unlock();
            try {
                ticket->run();
            } catch (...) {
                ticket->error = std::current_exception();
            }
            ticket->busy.store(false, std::memory_order_release);
            lock.lock();
        }
    }
};

} // namespace hetmesh
