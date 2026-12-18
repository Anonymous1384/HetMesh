#pragma once

#include <hetmesh/rendezvous.hpp>
#include <torch/csrc/distributed/c10d/PrefixStore.hpp>

namespace hetmesh {

class StoreAdapter final : public BootstrapStore {
    c10::intrusive_ptr<c10d::Store> store_;

public:
    explicit StoreAdapter(c10::intrusive_ptr<c10d::Store> store) : store_(std::move(store)) {
        TORCH_CHECK(store_, "missing process group store");
        // c10d adds the device prefix last. The next layer identifies the group.
        if (auto* outer = dynamic_cast<c10d::PrefixStore*>(store_.get()))
            store_ = outer->getUnderlyingStore();
    }

    void set(const std::string& key, const Bytes& data) override { store_->set(key, data); }

    void wait(const std::vector<std::string>& keys, Deadline end) override {
        auto left =
            std::chrono::ceil<std::chrono::milliseconds>(end - std::chrono::steady_clock::now());
        TORCH_CHECK(left.count() > 0, "HetMesh rendezvous timed out");
        store_->wait(keys, left);
    }

    Bytes get(const std::string& key, Deadline) override {
        // StoreRendezvous waits for the entire batch before reading any key.
        return store_->get(key);
    }
};
} // namespace hetmesh
