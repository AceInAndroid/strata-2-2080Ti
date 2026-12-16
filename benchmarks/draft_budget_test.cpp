#include <initializer_list>
#include "../engine/src/poly/draft_budget.hpp"
#include <cassert>

using strata::poly::DraftBudget;

static DraftBudget window(int slot, int successes) {
    DraftBudget d;
    for (int i = 0; i < 8; ++i) d.observe(1, 1, 90);
    for (int i = 0; i < 32; ++i) {
        const int n = 1 + (i < successes);
        assert(d.probe == -1);
        d.observe(slot ? 2 : n, slot ? n : 2, (2 + n) * 5.0);
    }
    return d;
}

int main() {
    for (int slot : {0, 1}) {
        assert(window(slot, 16).probe == -1);
        for (double cost : {4.5, 4.75, 5.5}) {
            auto d = window(slot, 15);
            assert(d.baseline == 5.0);
            for (int i = 0; i < 12; ++i) {
                assert(d.probe == slot);
                d.observe(slot ? 2 : 1, slot ? 1 : 2, 3 * cost);
            }
            if (cost < 4.75) {
                for (int i = 32; i > 0; --i) {
                    assert(d.left == i && d.probe == slot);
                    d.observe(1, 1, 10);
                }
            }
            assert(d.probe == -1 && d.warm == 8);
        }
        auto d = window(slot, 0);
        d.observe(1, 1, 101);
        assert(d.probe == -1 && d.warm == 8);
    }
}
