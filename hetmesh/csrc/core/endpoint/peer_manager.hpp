#pragma once

#include "transport/control.hpp"
#include <condition_variable>
#include <thread>

namespace hetmesh {

class PeerManager {
    enum class Status { DIALING, ACCEPTING, READY, FAILED };
    struct Entry {
        EndpointDescriptor remote;
        Status status;
        PeerHandle handle{};
        std::exception_ptr error;
        std::optional<ControlChannel> control;
        Entry(EndpointDescriptor d, Status s) : remote(std::move(d)), status(s) {}
    };
    using Link = std::shared_ptr<Entry>;
    TransferEndpoint& owner_;
    EndpointDescriptor local_;
    ControlListener listener_;
    mutable std::mutex mutex_;
    std::condition_variable changed_;
    std::map<EndpointId, Link> links_;
    std::map<PeerHandle, Link> connected_;
    bool stopping_ = false;
    std::optional<ControlChannel> incoming_;
    std::thread worker_;

    void serve();
    void accept(ControlChannel&, Deadline);
    void install(const Link&, ControlChannel&, Deadline, uint64_t nonce, bool incoming);
    void fail(const Link&, Status);
    void validate(const EndpointDescriptor&) const;

public:
    PeerManager(TransferEndpoint&, EndpointDescriptor);
    ~PeerManager();
    void wake() { listener_.wake(); }
    const EndpointDescriptor& descriptor() const { return local_; }
    PeerHandle connect(const EndpointDescriptor&, Deadline);
    size_t count() const;
    ControlChannel control(PeerHandle) const;
    SessionOffer exchange(PeerHandle, SessionOffer, Deadline);
};

} // namespace hetmesh
