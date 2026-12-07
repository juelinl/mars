// search/stages/reduce/bins.hpp: packed_score_bins::add_group, which appends a 16-lane scan group
// with one register compress and masked store per document range, against add() called lane by
// lane. Every bin must hold the same entries in the same order with the same chunk boundaries, and
// its chunks must follow its token's sizes: geometric (16, 32, 64, then 128 entries), fixed (64),
// or a mix of the two across tokens (plan_chunks). Groups of ascending document IDs span one, two
// or many ranges, keep random lanes, and cross many chunk boundaries, some groups splitting across
// one. Bins hold 16-, 32- and 64-token queries.
#include <fmt/format.h>
#include <algorithm>
#include <random>
#include <stdexcept>
#include <vector>
#include "core/print.hpp"
#include "search/stages/reduce/bins.hpp"
using namespace mars::search::detail;
using namespace fmt::literals;

namespace mars::test {

static void check(bool ok, const char* what) {
    if (!ok)
        throw std::runtime_error(what);
}

}  // namespace mars::test

int main() {
    using namespace mars::test;
    std::mt19937 random(19102026);
    size_t groups = 0, entries = 0;
    for (unsigned shift : {10u, 15u})
        for (int trial = 0; trial < 30; ++trial) {
            const size_t docs = (size_t(1) << shift) * 6 + 123;
            const size_t tokens = trial % 4 == 0 ? 64 : trial % 4 == 3 ? 16 : 32;
            packed_score_bins a, b;
            a.reset(docs, shift, tokens);
            b.reset(docs, shift, tokens);
            // (trial / 3) % 3: 0 geometric for every token (reset's default), 1 fixed 64-entry
            // chunks, 2 fixed for even tokens and geometric for odd ones (every spread below).
            const int scheme = (trial / 3) % 3;
            for (auto* bins : {&a, &b})
                for (size_t t = 0; t < tokens; ++t)
                    if (scheme == 1 || (scheme == 2 && t % 2 == 0))
                        bins->first[t] = 2, bins->last[t] = 2;
            for (int g = 0; g < 4000; ++g) {
                const size_t token = random() % tokens;
                unsigned spread = trial % 3 == 0   ? 8
                                  : trial % 3 == 1 ? (1u << shift) / 4
                                                   : (1u << shift) * 2;
                if (16 * size_t(spread) + 2 >= docs)
                    spread = unsigned((docs - 2) / 16);
                alignas(64) int ids[16];
                int doc = int(random() % (docs - 16 * spread - 1));
                for (int i = 0; i < 16; ++i) {
                    ids[i] = doc;
                    doc += int(random() % (spread + 1));
                }
                const __mmask16 keep = __mmask16(random() & 0xffff);
                alignas(64) uint32_t packed[16];
                for (int i = 0; i < 16; ++i)
                    packed[i] = uint32_t(ids[i] & ((1 << shift) - 1)) | uint32_t(random() % 65536)
                                                                            << 16;
                for (int i = 0; i < 16; ++i)
                    if (keep >> i & 1)
                        a.add(token, ids[i], uint16_t(packed[i] >> 16));
                b.add_group(token, keep, _mm512_load_si512(ids), _mm512_load_si512(packed));
                ++groups;
            }
            check(a.entries() == b.entries(), "entry count");
            entries += a.entries();
            for (size_t r = 0; r < a.ranges; ++r)
                for (size_t t = 0; t < tokens; ++t) {
                    std::vector<uint32_t> ea, eb;
                    std::vector<size_t> ca, cb;
                    a.for_each_chunk(r, t, [&](const uint32_t* p, size_t n) {
                        ea.insert(ea.end(), p, p + n), ca.push_back(n);
                    });
                    b.for_each_chunk(r, t, [&](const uint32_t* p, size_t n) {
                        eb.insert(eb.end(), p, p + n), cb.push_back(n);
                    });
                    check(ea == eb, "bin entries and order");
                    check(ca == cb, "chunk boundaries");
                    // From the first chunk (the walk's last) on, every chunk but the tail is full,
                    // at its token's next size.
                    uint32_t area = a.first[t];
                    for (size_t i = ca.size(); i-- > 0;) {
                        const size_t cap = packed_score_bins::cap_of(area);
                        check(i == 0 ? ca[i] >= 1 && ca[i] <= cap : ca[i] == cap, "chunk sizes");
                        area = std::min<uint32_t>(area + 1, a.last[t]);
                    }
                }
        }
    mars::print_line("add_group matches add() lane by lane ({groups} groups, {entries} entries)",
                     "groups"_a = groups,
                     "entries"_a = entries);
}
