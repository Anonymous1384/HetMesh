#include "check.hpp"
#include "execution/credits.hpp"

using namespace hetmesh;

int main() {
    EXPECT_ERROR(std::invalid_argument, SlotCreditTable(0));
    SlotCreditTable table(2);
    EXPECT_ERROR(std::invalid_argument, table.acquire_for_write(2));
    const auto first = table.acquire_for_write(0);
    CHECK(first.slot_id == 0 && first.generation == 0);
    CHECK(table.state(0) == SlotState::WRITING);
    EXPECT_ERROR(std::logic_error, table.acquire_for_write(0));
    EXPECT_ERROR(std::logic_error, table.complete_reader(first));
    EXPECT_ERROR(std::invalid_argument, table.commit_write(first, 0));
    table.commit_write(first, 3);
    CHECK(table.state(0) == SlotState::IN_USE);
    EXPECT_ERROR(std::logic_error, table.commit_write(first, 1));
    EXPECT_ERROR(std::logic_error, table.deliver_credit_return(first));
    EXPECT_ERROR(std::invalid_argument, table.complete_reader(first, 3));
    CHECK(!table.complete_reader(first, 2));
    EXPECT_ERROR(std::logic_error, table.complete_reader(first, 2));
    CHECK(!table.complete_reader(first, 0));
    CHECK(table.complete_reader(first, 1));
    CHECK(table.state(0) == SlotState::RETURNING);
    EXPECT_ERROR(std::logic_error, table.complete_reader(first));
    EXPECT_ERROR(std::logic_error, table.acquire_for_write(0));

    const auto independent = table.acquire_for_write(1);
    table.commit_write(independent, 2);
    CHECK(!table.complete_reader(independent));
    CHECK(table.complete_reader(independent));
    table.deliver_credit_return(independent);
    table.deliver_credit_return(first);
    CHECK(table.state(0) == SlotState::FREE);
    EXPECT_ERROR(std::logic_error, table.deliver_credit_return(first));
    const auto second = table.acquire_for_write(0);
    CHECK(second.generation == first.generation + 1);
    EXPECT_ERROR(std::logic_error, table.commit_write(first, 1));
    table.commit_write(second, 1);
    EXPECT_ERROR(std::logic_error, table.complete_reader(first));
    CHECK(table.complete_reader(second));
    EXPECT_ERROR(std::logic_error, table.deliver_credit_return(first));
    table.deliver_credit_return(second);
}
