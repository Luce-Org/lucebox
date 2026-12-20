// fast_reduce.h - a lean all-reduce for the decode path's tiny payloads.
//
// WHY THIS EXISTS. A decode step makes about a hundred reductions of a few
// kilobytes each, and a general-purpose collective pays a fixed cost per call
// that dwarfs what the wire needs for such a payload. So this replaces the
// collective for exactly the case it is bad at: a few
// kilobytes, latency-bound, on the critical path of every layer. Each rank
// writes its partial straight into every peer's pre-registered buffer and adds
// what arrives. There is no algorithm selection, no protocol negotiation and
// no proxy handshake -- one RDMA write per peer and a flag.
//
// WHAT IT ASSUMES. Two ranks, and pinned host memory that both the NIC and
// the GPU reach: the NIC writes the peer's row into it and the GPU reads it
// there, so no GPUDirect is needed. It also assumes the ranks run
// the same graph in lockstep, so that the n-th reduction on one rank is the
// n-th on all of them -- which is what the sequence numbers check rather than
// trust.
//
// WHAT IT IS NOT. Not a general collective: two ranks, sum of f32 (bf16 on
// the wire unless a row asks to be exact), small sizes, no groups. Anything
// outside that keeps using RCCL.
//
// Include convention: #include "cluster/fast_reduce.h"

#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>

namespace luce::cluster {

// Opaque so verbs headers stay out of every translation unit that reduces.
struct FastReduceImpl;

class FastReduce {
public:
    FastReduce();
    ~FastReduce();

    FastReduce(const FastReduce &) = delete;
    FastReduce & operator=(const FastReduce &) = delete;

    struct Config {
        int         rank = 0;
        int         size = 1;
        std::string hca;                 // e.g. "rocep197s0f3"
        int         ib_port = 1;
        int         gid_index = 1;       // RoCE v2
        std::string bootstrap_host;      // rank 0's address
        int         bootstrap_port = 9500;
        // Sized for a plain decode step (10240 floats is the largest it
        // reduces); DeepSeek V4 sizes both for its verify batch. The ring is
        // deep so the GPU can run a whole step ahead of the host. Prefill's
        // much larger reductions fall back to RCCL.
        int         max_elems = 16384;   // 64 KiB
        int         slots = 4096;        // a step has ~97
        uint32_t    timeout_ms = 30000;
    };

    // Brings the fabric up for exactly two ranks (any other size returns false
    // so the caller keeps RCCL): registers the buffers, exchanges endpoints over a
    // plain TCP mesh of its own, and connects one queue pair per peer. The
    // bootstrap is separate from the cluster control channel on purpose --
    // this has to be able to fail without taking the run with it.
    bool init(const Config & cfg, std::string * err);

    void shutdown();

    bool ok() const;

    // For a process about to exit: frees a GPU parked on a peer that is gone
    // now, not at the stall limit.
    static void release();

    // It stalled or lost its peer: it drains the GPU and exits soon, and
    // until then submits do nothing.
    bool failed() const;

    // Enqueue a sum-reduction of `n` floats at `data` on `stream`. `data` must
    // be device-visible and is updated in place. Returns false when the
    // payload is larger than the fabric was built for, so the caller can fall
    // back rather than corrupt the step. Rows cross as bf16; `exact` keeps
    // this payload in f32 on the wire and in the add, for values that must
    // arrive bit for bit. `send_only` neither waits for the peer's row nor adds
    // it: for a row of zeros, when the peer's next one waits for this one.
    bool submit(float * data, size_t n, void * stream, bool exact = false, bool send_only = false);

    // Broadcast from `root` as a sum: every other rank zeroes its copy on the
    // stream first, so the sum is the root's data everywhere (with `exact`,
    // the root's data itself: x + 0 is x). `send_only` is the root's.
    bool submit_from_root(float * data, size_t n, void * stream, int root, bool exact = false,
                          bool send_only = false);

    // An exact exchange that starts and ends in host memory, for a rank with
    // no device work in it: `own` goes out (null: zeros), and unless `peer` is
    // null the call returns with the peer's row in it. Same wire as submit.
    // `give_up` is polled during the wait; false when it or the fabric ended it.
    bool exchange_host(const float * own, float * peer, size_t n, const std::function<bool()> & give_up);

    // Hybrid exchange (LUCE_CLUSTER_HYBRID_EXCHANGE=1): a rank whose partial is
    // split between a dGPU (hot experts plus shared expert, exported as one
    // partial) and the iGPU that owns its cold experts. The dGPU exports its
    // partial to pinned memory while it waits anyway; the iGPU adds its part to
    // it in the order the dGPU used to, packs and publishes the rank's row,
    // and adds the peer's when it lands; the dGPU imports the finished sum.
    // The iGPU's partial never crosses the dGPU's PCIe link, and the dGPU
    // crosses it once each way. `k` is the exchange's index in issue order;
    // its export, combine and import may be enqueued in any host order.
    bool hyb_available() const;
    bool hyb_export(const float * data, size_t n, void * stream, uint64_t k);
    bool hyb_combine(const float * data, size_t n, void * stream, uint64_t k);
    bool hyb_import(float * data, size_t n, void * stream, uint64_t k);


private:
    std::unique_ptr<FastReduceImpl> p_;
};

}  // namespace luce::cluster
