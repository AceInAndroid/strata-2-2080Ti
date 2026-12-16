#pragma once
#include <cstdio>
#include <cstdlib>

namespace strata::poly {
// Each dual-user episode calibrates against its own verified rows. Probe one
// slot at a time so the peer remains a control. Measure both clients' output.
struct DraftBudget {
    int warm = 8, samples = 0, extra = 0, probe = -1, left = 0;
    double elapsed = 0, baseline = 0;
    int emitted = 0;
    void observe(int a, int b, double ms) {
        if (warm > 0) { --warm; return; }
        if (left > 0) {
            if (--left == 0) *this = {};
            return;
        }
        if (!(ms > 0 && ms <= 100)) { *this = {}; return; }
        elapsed += ms;
        emitted += a + b;
        extra += a - b;
        if (++samples < (probe < 0 ? 32 : 12)) return;
        const double cost = elapsed / emitted;
        if (probe < 0) {
            // Probe the less successful slot only below 50% acceptance.
            const int weaker_accepted = (emitted - 64 - std::abs(extra)) / 2;
            if (weaker_accepted >= 16) { *this = {}; return; }
            probe = extra <= 0 ? 0 : 1;
            baseline = cost;
            samples = emitted = 0;
            elapsed = 0;
        } else {
            const bool keep_off = cost < baseline * 0.95;
            std::fprintf(stderr, "shale-mtp slot=%d full_ms=%.4f probe_ms=%.4f skip=%d\n",
                         probe, baseline, cost, keep_off ? 32 : 0);
            if (keep_off) left = 32;
            else *this = {};
        }
    }
};
} // namespace strata::poly
