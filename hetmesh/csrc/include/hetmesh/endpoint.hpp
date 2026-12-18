#ifndef HETMESH_ENDPOINT_HPP
#define HETMESH_ENDPOINT_HPP

#include <hetmesh/config.hpp>
#include <hetmesh/rendezvous.hpp>

#include <initializer_list>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace hetmesh {

class BackendLibrary {
    std::shared_ptr<void> library_;
    const HmBackendV1* api_;

public:
    explicit BackendLibrary(const std::string& path);
    explicit BackendLibrary(const HmBackendV1* borrowed);
    const HmBackendV1* get() const { return api_; }
    const HmBackendV1* operator->() const { return api_; }

    // The context retains the module, including during its own destruction.
    std::shared_ptr<HmContextImpl> create_context(int32_t device_id) const;
};

using PeerHandle = uint32_t;

struct ChannelRoute {
    PeerHandle peer;
    uint16_t local_id;
    uint64_t local_epoch;
    uint16_t remote_id;
    uint64_t remote_epoch;
};

struct PeerKey {
    std::string remote_id;
    uint64_t incarnation;
    uint64_t compat_hash;

    bool operator==(const PeerKey& other) const {
        return remote_id == other.remote_id && incarnation == other.incarnation &&
               compat_hash == other.compat_hash;
    }
};

class Channel;
class CommGroup;
class PeerSession;
class PeerManager;
class GroupExecution;
class Progress;
class ControlChannel;
class PipelineEngine;
class RuntimeContext;

class MrCache;
class SharedStagingPool;
struct StagingPools;

class TransferEndpoint : public std::enable_shared_from_this<TransferEndpoint> {
public:
    static std::shared_ptr<TransferEndpoint> create(EndpointConfig config);
    static std::shared_ptr<TransferEndpoint> acquire();
    static std::shared_ptr<TransferEndpoint> acquire(EndpointConfig config);
    static std::shared_ptr<TransferEndpoint> acquire(RuntimeOptions options, EndpointConfig config,
                                                     std::string plugin_path = {},
                                                     std::string control_host = {});
    const EndpointDescriptor& local_descriptor();
    PeerHandle connect(const EndpointDescriptor& remote, Deadline deadline);
    size_t peer_connection_count() const;
    bool activated() const;
    bool has_staging() const;
    std::shared_ptr<PeerSession> open_session(PeerHandle peer, const std::string& key,
                                              Deadline deadline);
    std::shared_ptr<CommGroup> create_group(Rendezvous&, const GroupSpec&, Deadline,
                                            bool eager_connect = true);
    static std::shared_ptr<TransferEndpoint> get_or_create_default(EndpointConfig config);
    const EndpointConfig& config() const { return config_; }

    PeerHandle connect_peer(PeerKey key);
    const PeerKey& peer(PeerHandle handle) const;
    size_t peer_count() const;
    std::shared_ptr<CommGroup> create_group(std::vector<PeerHandle> ranks);

    std::shared_ptr<CommGroup> create_group(std::vector<ChannelRoute> routes);
    std::shared_ptr<CommGroup> create_group(std::initializer_list<PeerHandle> ranks) {
        return create_group(std::vector<PeerHandle>(ranks));
    }
    ChannelRoute channel_route(PeerHandle peer, uint64_t group_uid) const;

    PipelineEngine& pipeline() const;
    MrCache& mr_cache();
    SharedStagingPool& send_pool();
    SharedStagingPool& recv_pool();
    ~TransferEndpoint();

private:
    friend class CommGroup;
    friend class RuntimeContext;
    friend class PeerSession;
    friend class PeerManager;
    struct State;
    TransferEndpoint(EndpointConfig config, RuntimeOptions options, std::string host,
                     std::shared_ptr<BackendLibrary> library);
    static std::shared_ptr<TransferEndpoint> shared(EndpointConfig, RuntimeOptions, std::string,
                                                    std::shared_ptr<BackendLibrary>);
    friend class Progress;
    Progress& progress();
    ControlChannel control(PeerHandle);
    PeerManager& activate();
    StagingPools& storage();
    std::shared_ptr<Channel> negotiate(PeerHandle, GroupUid, const std::string&, Deadline);
    void retire(const std::vector<std::shared_ptr<Channel>>&, Deadline);
    std::shared_ptr<Channel> claim_channel(PeerHandle peer, uint64_t uid,
                                           const ChannelRoute* route);
    void release_channel(Channel& channel, std::shared_ptr<void> keep = {});

    const EndpointConfig config_;
    std::unique_ptr<State> state_;
    std::shared_ptr<GroupExecution> pipeline_;
};

class RuntimeContext {
    std::map<int32_t, std::shared_ptr<TransferEndpoint>> devices_;
    mutable std::mutex mutex_;

public:
    std::shared_ptr<TransferEndpoint> add_device(BackendLibrary backend, EndpointConfig config,
                                                 RuntimeOptions options = {});
    std::shared_ptr<TransferEndpoint> endpoint(int32_t device_id) const;
};

std::shared_ptr<CommGroup> create_group(Rendezvous&, const GroupSpec&, Deadline,
                                        bool eager_connect = true);

} // namespace hetmesh

#endif
