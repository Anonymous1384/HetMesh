#pragma once

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace hetmesh {

struct CreditToken {
    uint16_t slot_id;
    uint64_t generation;
};

enum class SlotState { FREE, WRITING, IN_USE, RETURNING };

class SlotCreditTable {
    struct Slot {
        uint64_t generation = 0;
        SlotState state = SlotState::FREE;
        std::vector<bool> completed;
        uint32_t remaining = 0;
    };
    std::vector<Slot> slots_;

    Slot& get(uint16_t id) {
        if (id >= slots_.size()) throw std::invalid_argument("invalid credit slot");
        return slots_[id];
    }

    Slot& check(CreditToken token, SlotState expected) {
        auto& slot = get(token.slot_id);
        if (slot.generation != token.generation) throw std::logic_error("stale slot generation");
        if (slot.state != expected) throw std::logic_error("invalid credit transition");
        return slot;
    }

public:
    explicit SlotCreditTable(uint32_t count) {
        if (!count || count > 65536) throw std::invalid_argument("invalid slot count");
        slots_.resize(count);
    }

    SlotState state(uint16_t id) { return get(id).state; }

    CreditToken acquire_for_write(uint16_t id) {
        auto& slot = get(id);
        if (slot.state != SlotState::FREE) throw std::logic_error("slot still owned");
        slot.state = SlotState::WRITING;
        return {id, slot.generation};
    }

    void commit_write(CreditToken token, uint32_t expected_readers) {
        auto& slot = check(token, SlotState::WRITING);
        if (!expected_readers) throw std::invalid_argument("empty reader set");
        slot.completed.assign(expected_readers, false);
        slot.remaining = expected_readers;
        slot.state = SlotState::IN_USE;
    }

    bool complete_reader(CreditToken token, uint32_t reader_id) {
        auto& slot = check(token, SlotState::IN_USE);
        if (reader_id >= slot.completed.size()) throw std::invalid_argument("unknown reader");
        if (slot.completed[reader_id]) throw std::logic_error("duplicate reader completion");
        slot.completed[reader_id] = true;
        if (--slot.remaining) return false;
        slot.state = SlotState::RETURNING;
        return true;
    }

    // Ordered consumers can omit the reader index.
    bool complete_reader(CreditToken token) {
        auto& slot = check(token, SlotState::IN_USE);
        uint32_t id = 0;
        while (slot.completed[id]) ++id;
        return complete_reader(token, id);
    }

    void deliver_credit_return(CreditToken token) {
        auto& slot = check(token, SlotState::RETURNING);
        if (slot.generation == std::numeric_limits<uint64_t>::max()) {
            throw std::logic_error("exhausted slot generations");
        }
        ++slot.generation;
        slot.state = SlotState::FREE;
    }
};

}  // namespace hetmesh
