#include "wire.hpp"

#include <algorithm>
#include <climits>
#include <random>
#include <stdexcept>

namespace hetmesh {
namespace {

struct Writer {
    Bytes data;
    template <class T> void put(T x) {
        for (size_t i = 0; i < sizeof(T); ++i) {
            data.push_back(static_cast<uint8_t>(x));
            x >>= 8;
        }
    }
    void text(const std::string& s) {
        if (s.size() > UINT16_MAX) throw std::invalid_argument("descriptor field too long");
        put(uint16_t(s.size()));
        data.insert(data.end(), s.begin(), s.end());
    }
};

struct Reader {
    const Bytes& data;
    size_t pos = 0;
    template <class T> T get() {
        if (data.size() - pos < sizeof(T)) throw std::invalid_argument("truncated descriptor");
        T result = 0;
        for (size_t i = 0; i < sizeof(T); ++i)
            result |= T(data[pos++]) << (i * 8);
        return result;
    }
    std::string text() {
        auto n = get<uint16_t>();
        if (n > data.size() - pos) throw std::invalid_argument("truncated descriptor field");
        pos += n;
        return {data.begin() + pos - n, data.begin() + pos};
    }
    void finish() const {
        if (pos != data.size()) throw std::invalid_argument("trailing descriptor data");
    }
};

EndpointDescriptor endpoint(Reader& r) {
    EndpointDescriptor e;
    for (auto& byte : e.endpoint_id)
        byte = r.get<uint8_t>();
    e.incarnation = r.get<uint64_t>();
    e.control_host = r.text();
    e.control_port = r.get<uint16_t>();
    e.device_id = static_cast<int32_t>(r.get<uint32_t>());
    e.pci_bdf = r.text();
    e.backend_name = r.text();
    e.compat_hash = r.get<uint64_t>();
    if (e.endpoint_id == EndpointId{} || !e.incarnation || e.control_host.empty() ||
        !e.control_port || e.device_id < 0 || e.backend_name.empty() || !e.compat_hash)
        throw std::invalid_argument("invalid endpoint descriptor");
    return e;
}
} // namespace

uint64_t random_nonce() {
    std::random_device random;
    return std::uniform_int_distribution<uint64_t>(1, UINT64_MAX)(random);
}

int remaining_ms(Deadline end) {
    auto ms = std::chrono::ceil<std::chrono::milliseconds>(end - std::chrono::steady_clock::now())
                  .count();
    if (ms <= 0) throw std::runtime_error("bootstrap deadline expired");
    return static_cast<int>(std::min<int64_t>(ms, INT_MAX));
}

Payload encode(const EndpointDescriptor& e) {
    Writer w;
    w.data.insert(w.data.end(), e.endpoint_id.begin(), e.endpoint_id.end());
    w.put(e.incarnation);
    w.text(e.control_host);
    w.put(e.control_port);
    w.put(uint32_t(e.device_id));
    w.text(e.pci_bdf);
    w.text(e.backend_name);
    w.put(e.compat_hash);
    return w.data;
}

EndpointDescriptor decode_endpoint(const Payload& data) {
    Reader r{data};
    auto e = endpoint(r);
    r.finish();
    return e;
}

Payload encode(const GroupDescriptor& g) {
    Writer w{encode(g.endpoint)};
    w.put(g.group_rank);
    w.put(g.local_channel_id);
    w.put(g.local_epoch);
    w.put(g.nonce);
    return w.data;
}

GroupDescriptor decode_group(const Payload& data) {
    Reader r{data};
    GroupDescriptor g{endpoint(r), r.get<uint32_t>(), r.get<uint16_t>(), r.get<uint64_t>(),
                      r.get<uint64_t>()};
    r.finish();
    if (!g.nonce || !((g.local_channel_id < 64 && g.local_epoch) ||
                      (g.local_channel_id == endpoint_control && !g.local_epoch)))
        throw std::invalid_argument("invalid group descriptor");
    return g;
}

Payload encode(const SessionOffer& m) {
    Writer w;
    w.text(m.key);
    w.put(m.slot);
    w.put(m.epoch);
    w.put(m.nonce);
    w.put(m.reply_to);
    return w.data;
}

SessionOffer decode_offer(const Payload& data) {
    Reader r{data};
    SessionOffer m{r.text(), r.get<uint16_t>(), r.get<uint64_t>(), r.get<uint64_t>(),
                   r.get<uint64_t>()};
    r.finish();
    if (m.key.empty() || m.slot >= 64 || !m.epoch || !m.nonce)
        throw std::invalid_argument("invalid session offer");
    return m;
}
} // namespace hetmesh
