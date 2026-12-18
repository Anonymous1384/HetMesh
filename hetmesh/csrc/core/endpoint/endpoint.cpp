#include <hetmesh/comm_group.hpp>

#include "channel_table.hpp"
#include "memory/registration.hpp"
#include "execution/progress.hpp"
#include "memory/staging.hpp"
#include "peer_manager.hpp"

#include <cstring>
#include <deque>
#include <unordered_map>
#include <unistd.h>

namespace hetmesh {
namespace {

auto settings(const EndpointConfig& c) {
    return std::tie(c.device_id, c.staging_slot_bytes, c.send_pool_slots, c.recv_pool_slots,
                    c.max_slots_per_peer, c.qp_lanes_per_peer, c.gid_index, c.mtu,
                    c.inline_threshold, c.tile_bytes, c.wr_chunk_bytes, c.pipeline_depth);
}

auto settings(const RuntimeOptions& o) {
    return std::tie(o.hca, o.port, o.select_by_pci, o.staging_class);
}

struct Configuration {
    RuntimeOptions options;
    EndpointConfig config;
    std::string path, host;
    std::weak_ptr<TransferEndpoint> active;
    pid_t process = getpid();
    bool configured = false;
};
std::mutex config_mutex;
Configuration defaults;

} // namespace

struct TransferEndpoint::State {
    struct Hash {
        size_t operator()(const PeerKey& key) const;
    };
    struct PeerEntry {
        explicit PeerEntry(PeerKey identity) : key(std::move(identity)) {}
        const PeerKey key;
        ChannelTable channels;
        std::map<std::string, uint16_t> keys;
    };

    RuntimeOptions options;
    std::string host;
    std::shared_ptr<BackendLibrary> library;
    std::once_flag activation;
    std::atomic<bool> active{false};
    std::unique_ptr<PeerManager> manager;
    // Failed sessions may still have DMA in flight. Destroy QPs before these leases.
    std::vector<std::shared_ptr<void>> quarantined;
    MrCache cache;
    Progress progress;
    std::shared_ptr<StagingPools> pools;
    std::mutex mutex;
    std::unordered_map<PeerKey, PeerHandle, Hash> handles;
    std::deque<PeerEntry> peers;
};

TransferEndpoint::TransferEndpoint(EndpointConfig config, RuntimeOptions options, std::string host,
                                   std::shared_ptr<BackendLibrary> library)
    : config_(config), state_(std::make_unique<State>()) {
    config_.validate();
    state_->options = std::move(options);
    state_->host = std::move(host);
    state_->library = std::move(library);
}

TransferEndpoint::~TransferEndpoint() {
    state_->manager.reset();
}

void configure_endpoint(RuntimeOptions options, EndpointConfig config, std::string path,
                        std::string host) {
    config.validate();
    std::lock_guard<std::mutex> lock(config_mutex);
    if (defaults.process == getpid() && !defaults.active.expired()) {
        if (settings(config) != settings(defaults.config) ||
            settings(options) != settings(defaults.options) || path != defaults.path ||
            host != defaults.host)
            throw std::invalid_argument("cannot reconfigure an active endpoint");
        return;
    }
    defaults = {std::move(options), config, std::move(path), std::move(host), {}, getpid(), true};
}

static std::shared_ptr<TransferEndpoint> configured_endpoint() {
    if (defaults.process == getpid()) {
        if (auto ep = defaults.active.lock()) return ep;
    }
    defaults.process = getpid();
    auto ep =
        TransferEndpoint::acquire(defaults.options, defaults.config, defaults.path, defaults.host);
    defaults.active = ep;
    return ep;
}

std::shared_ptr<TransferEndpoint> TransferEndpoint::acquire() {
    std::lock_guard<std::mutex> lock(config_mutex);
    return configured_endpoint();
}

std::shared_ptr<TransferEndpoint> TransferEndpoint::acquire(EndpointConfig config) {
    std::lock_guard<std::mutex> lock(config_mutex);
    if (!defaults.configured) return acquire({}, config);
    if (settings(config) != settings(defaults.config))
        throw std::invalid_argument("incompatible configured endpoint");
    return configured_endpoint();
}

std::shared_ptr<TransferEndpoint> TransferEndpoint::acquire(RuntimeOptions options,
                                                            EndpointConfig config, std::string path,
                                                            std::string host) {
    std::shared_ptr<BackendLibrary> lib;
    if (!path.empty()) {
#ifdef HETMESH_HAS_RUNTIME
        lib = std::make_shared<BackendLibrary>(path);
#else
        throw std::logic_error("device plugins require the runtime library");
#endif
    }
    return shared(config, options, std::move(host), std::move(lib));
}

std::shared_ptr<TransferEndpoint> TransferEndpoint::shared(EndpointConfig config,
                                                           RuntimeOptions options, std::string host,
                                                           std::shared_ptr<BackendLibrary> lib) {
    static std::mutex mutex;
    static std::map<std::tuple<pid_t, std::string, int>, std::weak_ptr<TransferEndpoint>> endpoints;
    std::lock_guard<std::mutex> lock(mutex);
    auto& entry = endpoints[{getpid(), lib ? lib->get()->backend_name : "cpu", config.device_id}];
    auto ep = entry.lock();
    if (!ep) {
        ep.reset(new TransferEndpoint(config, options, std::move(host), std::move(lib)));
        entry = ep;
    } else if (settings(ep->config_) != settings(config) ||
               settings(ep->state_->options) != settings(options) || ep->state_->host != host) {
        throw std::invalid_argument("incompatible shared endpoint settings");
    }
    return ep;
}

PeerManager& TransferEndpoint::activate() {
    auto& s = *state_;
    std::call_once(s.activation, [&] {
        EndpointDescriptor d;
        const uint64_t id[] = {random_nonce(), random_nonce()};
        std::memcpy(d.endpoint_id.data(), id, sizeof(id));
        d.endpoint_id[6] = (d.endpoint_id[6] & 15) | 0x40;
        d.endpoint_id[8] = (d.endpoint_id[8] & 63) | 0x80;
        d.incarnation = random_nonce();
        d.device_id = config_.device_id;
        d.control_host = s.host.empty() ? "127.0.0.1" : s.host;
        d.backend_name = "cpu";
        // Only transport requirements must agree across heterogeneous devices.
        d.compat_hash = (uint64_t(1) << 32) | (uint64_t(bool(s.library)) << 24) |
                        (config_.qp_lanes_per_peer << 16) | config_.mtu;
#ifdef HETMESH_HAS_RUNTIME
        if (s.library) {
            auto api = s.library->get();
            d.backend_name = api->backend_name;
            auto engine = std::shared_ptr<PipelineEngine>(
                new PipelineEngine(*s.library, config_, s.options, s.progress));
            d.pci_bdf = engine->pci_bdf();
            pipeline_ = std::move(engine);
        }
#endif
        s.manager = std::make_unique<PeerManager>(*this, std::move(d));
        s.active = true;
    });
    return *s.manager;
}

const EndpointDescriptor& TransferEndpoint::local_descriptor() {
    return activate().descriptor();
}
bool TransferEndpoint::activated() const {
    return state_->active;
}
size_t TransferEndpoint::peer_connection_count() const {
    return activated() ? state_->manager->count() : 0;
}
PeerHandle TransferEndpoint::connect(const EndpointDescriptor& remote, Deadline end) {
    return activate().connect(remote, end);
}

bool TransferEndpoint::has_staging() const {
    if (state_->library) return activated() && pipeline_->staging();
    std::lock_guard<std::mutex> lock(state_->mutex);
    return bool(state_->pools);
}

StagingPools& TransferEndpoint::storage() {
    if (state_->library) {
        if (!activated()) throw std::logic_error("endpoint not activated");
        auto pools = pipeline_->staging();
        if (!pools) throw std::logic_error("staging has not been prepared");
        return *pools;
    }
    std::lock_guard<std::mutex> lock(state_->mutex);
    if (!state_->pools) state_->pools = std::make_shared<StagingPools>(config_);
    return *state_->pools;
}

Progress& TransferEndpoint::progress() {
    return state_->progress;
}

ControlChannel TransferEndpoint::control(PeerHandle peer) {
    if (pipeline_) return pipeline_->control(peer);
    if (!activated()) throw std::logic_error("endpoint has no peer transport");
    return state_->manager->control(peer);
}

MrCache& TransferEndpoint::mr_cache() {
    return state_->cache;
}

SharedStagingPool& TransferEndpoint::send_pool() {
    return storage().send;
}

SharedStagingPool& TransferEndpoint::recv_pool() {
    return storage().receive;
}

PipelineEngine& TransferEndpoint::pipeline() const {
#ifdef HETMESH_HAS_RUNTIME
    if (state_->library) {
        if (!activated()) const_cast<TransferEndpoint*>(this)->activate();
        return static_cast<PipelineEngine&>(*pipeline_);
    }
#endif
    throw std::logic_error("endpoint has no hardware runtime");
}

std::shared_ptr<TransferEndpoint> TransferEndpoint::create(EndpointConfig config) {
    return std::shared_ptr<TransferEndpoint>(new TransferEndpoint(config, {}, {}, {}));
}

std::shared_ptr<TransferEndpoint> TransferEndpoint::get_or_create_default(EndpointConfig config) {
    static std::mutex mutex;
    static std::map<pid_t, std::weak_ptr<TransferEndpoint>> process;
    std::lock_guard<std::mutex> lock(mutex);
    auto& current = process[getpid()];
    auto endpoint = current.lock();
    if (!endpoint) {
        endpoint = acquire(config);
        current = endpoint;
    } else if (settings(config) != settings(endpoint->config())) {
        throw std::invalid_argument("incompatible process-default endpoint configuration");
    }
    return endpoint;
}

size_t TransferEndpoint::State::Hash::operator()(const PeerKey& key) const {
    return std::hash<std::string>{}(key.remote_id) ^ (std::hash<uint64_t>{}(key.incarnation) << 1) ^
           (std::hash<uint64_t>{}(key.compat_hash) << 2);
}

PeerHandle TransferEndpoint::connect_peer(PeerKey key) {
    if (key.remote_id.empty()) throw std::invalid_argument("empty peer identity");
    std::lock_guard<std::mutex> lock(state_->mutex);
    auto [it, inserted] = state_->handles.emplace(key, state_->peers.size());
    if (inserted) state_->peers.emplace_back(std::move(key));
    return it->second;
}

const PeerKey& TransferEndpoint::peer(PeerHandle handle) const {
    std::lock_guard<std::mutex> lock(state_->mutex);
    if (handle >= state_->peers.size()) throw std::invalid_argument("unknown peer handle");
    return state_->peers[handle].key;
}

size_t TransferEndpoint::peer_count() const {
    std::lock_guard<std::mutex> lock(state_->mutex);
    return state_->peers.size();
}

std::shared_ptr<CommGroup> TransferEndpoint::create_group(std::vector<PeerHandle> ranks) {
    return std::make_shared<CommGroup>(shared_from_this(), std::move(ranks));
}

std::shared_ptr<CommGroup> TransferEndpoint::create_group(std::vector<ChannelRoute> routes) {
    return std::make_shared<CommGroup>(shared_from_this(), std::move(routes));
}

std::shared_ptr<Channel> TransferEndpoint::claim_channel(PeerHandle handle, uint64_t uid,
                                                         const ChannelRoute* route) {
    peer(handle);
    std::lock_guard<std::mutex> lock(state_->mutex);
    return state_->peers[handle].channels.claim(handle, uid, route);
}

ChannelRoute TransferEndpoint::channel_route(PeerHandle handle, uint64_t uid) const {
    std::lock_guard<std::mutex> lock(state_->mutex);
    return state_->peers.at(handle).channels.route(uid);
}

std::shared_ptr<Channel> TransferEndpoint::negotiate(PeerHandle handle, GroupUid uid,
                                                     const std::string& key, Deadline end) {
    auto& manager = activate();
    std::unique_lock<std::mutex> lock(state_->mutex);
    auto& entry = state_->peers.at(handle);
    if (entry.keys.count(key)) throw std::logic_error("session already open");
    auto [id, epoch] = entry.channels.reserve();
    entry.keys.emplace(key, id);
    lock.unlock();
    try {
        auto remote = manager.exchange(handle, {key, id, epoch, random_nonce(), 0}, end);
        lock.lock();
        return entry.channels.bind({handle, id, epoch, remote.slot, remote.epoch}, uid);
    } catch (...) {
        if (!lock.owns_lock()) lock.lock();
        entry.channels.cancel(id);
        entry.keys.erase(key);
        throw;
    }
}

void TransferEndpoint::retire(const std::vector<std::shared_ptr<Channel>>& channels, Deadline end) {
    if (activated() && pipeline_) {
        pipeline_->retire(channels, end);
        return;
    }
    // TCP-only leases have no QP lanes, but both epochs still need confirmation.
    for (auto& c : channels) {
        auto& r = c->route;
        c->begin_close();
        c->drain();
        c->begin_fencing();
        state_->manager->control(r.peer).send_frame({ControlMsgType::CHANNEL_CLOSE, r.remote_id,
                                                     r.remote_epoch, encode(c->close_message())},
                                                    remaining_ms(end));
    }
    for (auto& c : channels) {
        auto& r = c->route;
        auto f = state_->manager->control(r.peer).recv_group(r.local_id, remaining_ms(end));
        if (f.msg_type != ControlMsgType::CHANNEL_CLOSE || f.seq != r.local_epoch)
            throw std::runtime_error("unexpected channel close");
        c->observe_close(decode_close(f.payload));
        if (!c->retire()) throw std::logic_error("missing lane fence");
    }
}

void TransferEndpoint::release_channel(Channel& channel, std::shared_ptr<void> keep) {
    state_->progress.cancel(channel);
    std::lock_guard<std::mutex> lock(state_->mutex);
    auto& entry = state_->peers[channel.route.peer];
    entry.channels.release(channel);
    if (keep) state_->quarantined.push_back(std::move(keep));
    for (auto it = entry.keys.begin(); it != entry.keys.end(); ++it)
        if (it->second == channel.route.local_id) {
            entry.keys.erase(it);
            break;
        }
}

} // namespace hetmesh
