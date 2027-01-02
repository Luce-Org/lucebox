#pragma once

#include <cstdint>

// Private, host-only launch policy. No HIP headers or public tuning controls.
namespace ggml_cuda_gdn_decode {

struct Facts {
    bool hip = false;
    bool target_rdna = false;
    bool grouped = false;
    int wave_size = 0;
    int64_t state_width = 0;
    int64_t heads = 0;
    int64_t tokens = 0;
    int64_t sequences = 0;
    bool kda = false;
    bool tree = false;
    bool write_intermediate = false;
    bool persistent_checkpoint = false;
    bool replay_log = false;
    bool state_destination = false;
    bool consistent_gate_pair = false;
};

// Experimental geometry, awaiting AMD qualification. The sequence bound is a
// validation-scope fence, not a measured performance crossover.
constexpr int waves_per_block(const Facts & f) {
    return f.hip && f.target_rdna && f.grouped && f.wave_size == 32 &&
           f.state_width == 128 && f.heads > 0 && f.tokens == 1 &&
           f.sequences >= 1 && f.sequences <= 10 &&
           !f.kda && !f.tree && !f.write_intermediate &&
           !f.persistent_checkpoint && !f.replay_log &&
           f.state_destination && f.consistent_gate_pair ? 4 : 8;
}

} // namespace ggml_cuda_gdn_decode
