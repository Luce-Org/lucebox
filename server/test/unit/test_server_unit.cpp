// Unit tests for server components (shard 1/8) — no GPU, no model files required.
#include "test_server_unit_common.hpp"

// Device ordinals must not wrap when matching routing priority to placement.
TEST_CASE(ServerUnitFixture, test_placement_device_rejects_gpu_index_overflow) {
    DevicePlacement device;
    TEST_ASSERT(parse_placement_device("hip:0", device));
    TEST_ASSERT(parse_placement_device(
        "hip:" + std::to_string(std::numeric_limits<int>::max()), device));
    for (const char * value : {"hip:2147483648", "hip:4294967296",
                              "hip:999999999999999999999999999999", "hip:-1"}) {
        TEST_ASSERT(!parse_placement_device(value, device));
    }
    TEST_ASSERT(!parse_placement_device_list("hip:0,hip:4294967296", device));
}

// --target-device auto sizes the KV cache from the GGUF header for the
// Qwen3.5/3.6 hybrids: only full-attention layers, excluding NextN blocks.
TEST_CASE(ServerUnitFixture, test_gguf_kv_cache_bytes_counts_full_attention_layers) {
    auto write = [](const char * arch, const char * name) {
        gguf_context * g = gguf_init_empty();
        const std::string pre = std::string(arch) + ".";
        gguf_set_val_str(g, "general.architecture", arch);
        gguf_set_val_u32(g, (pre + "block_count").c_str(), 9);
        gguf_set_val_u32(g, (pre + "nextn_predict_layers").c_str(), 1);
        gguf_set_val_u32(g, (pre + "full_attention_interval").c_str(), 4);
        gguf_set_val_u32(g, (pre + "attention.head_count_kv").c_str(), 2);
        gguf_set_val_u32(g, (pre + "attention.key_length").c_str(), 128);
        gguf_set_val_u32(g, (pre + "attention.value_length").c_str(), 128);
        const std::string path = test_tmp_path(name).string();
        gguf_write_to_file(g, path.c_str(), /*only_meta=*/true);
        gguf_free(g);
        return path;
    };
    const std::string qwen = write("qwen35", "luce_test_kv_qwen35.gguf");
    // 8 target layers / interval 4 = 2 full-attention layers, 2 KV heads.
    const uint64_t q4_row = ggml_row_size(GGML_TYPE_Q4_0, 128);
    TEST_ASSERT(gguf_kv_cache_bytes(qwen, 1000, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0) ==
                2ull * 2 * (q4_row + q4_row) * 1000);
    const uint64_t f16_row = ggml_row_size(GGML_TYPE_F16, 128);
    TEST_ASSERT(gguf_kv_cache_bytes(qwen, 1000, GGML_TYPE_F16, GGML_TYPE_F16) ==
                2ull * 2 * (f16_row + f16_row) * 1000);
    TEST_ASSERT(gguf_kv_cache_bytes(qwen, 0, GGML_TYPE_F16, GGML_TYPE_F16) == 0);

    // Unestimated families and missing files return 0.
    TEST_ASSERT(gguf_kv_cache_bytes(write("gemma4", "luce_test_kv_gemma4.gguf"), 1000,
                                    GGML_TYPE_F16, GGML_TYPE_F16) == 0);
    TEST_ASSERT(gguf_kv_cache_bytes(test_tmp_path("luce_test_kv_missing.gguf").string(),
                                    1000) == 0);

    // qwen4exp: full-attention layers (compress_ratios > 0) + indexer cache
    // across max_concurrency slots, plus embedded MTP K/V when nextn == 1.
    {
        gguf_context * g = gguf_init_empty();
        gguf_set_val_str(g, "general.architecture", "qwen4exp");
        gguf_set_val_u32(g, "qwen4exp.block_count", 9);
        gguf_set_val_u32(g, "qwen4exp.nextn_predict_layers", 1);
        gguf_set_val_u32(g, "qwen4exp.full_attention_interval", 4);
        gguf_set_val_u32(g, "qwen4exp.attention.head_count_kv", 2);
        gguf_set_val_u32(g, "qwen4exp.attention.key_length", 256);
        gguf_set_val_u32(g, "qwen4exp.attention.value_length", 256);
        gguf_set_val_u32(g, "qwen4exp.attention.indexer.key_length", 128);
        const int32_t ratios[8] = {0, 0, 0, 4, 0, 0, 0, 4};
        gguf_set_arr_data(g, "qwen4exp.attention.compress_ratios", GGUF_TYPE_INT32, ratios, 8);
        const std::string p = test_tmp_path("luce_test_kv_qwen4exp.gguf").string();
        gguf_write_to_file(g, p.c_str(), /*only_meta=*/true);
        gguf_free(g);

        const uint64_t kv_f16 = 2ull * (ggml_row_size(GGML_TYPE_F16, 256) * 2);
        // Per-layer indexer: 1000 raw F32 rows + (ceil(1000/4) + 1) = 251 compressed F32 rows.
        const uint64_t idx_layer = 128ull * sizeof(float) * (1000ull + 251ull);
        // 2 slots * 2 full layers * (kv*1000 + idx_layer) + 2 MTP slots * kv*1000
        const uint64_t expect_2 = 2ull * 2 * (kv_f16 * 1000 + idx_layer) + 2ull * kv_f16 * 1000;
        TEST_ASSERT(gguf_kv_cache_bytes(p, 1000, GGML_TYPE_COUNT, GGML_TYPE_COUNT, 2) == expect_2);
        const uint64_t kv_q8 = 2ull * (ggml_row_size(GGML_TYPE_Q8_0, 256) * 2);
        const uint64_t expect_q8 = 1ull * 2 * (kv_q8 * 1000 + idx_layer) + 1ull * kv_q8 * 1000;
        TEST_ASSERT(gguf_kv_cache_bytes(p, 1000, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, 1) == expect_q8);

        // --verify-width 1 disables embedded MTP K/V allocation.
        GgufKvCacheOptions no_mtp;
        no_mtp.cache_type_k = GGML_TYPE_Q8_0;
        no_mtp.cache_type_v = GGML_TYPE_Q8_0;
        no_mtp.verify_width = 1;
        TEST_ASSERT(gguf_kv_cache_bytes(p, 1000, no_mtp) == 2ull * (kv_q8 * 1000 + idx_layer));

        // KVFlash pool (clamped to the 512-row minimum) shrinks only full-attention
        // K/V rows; MTP and recall indexer (F16 raw + F32 compressed) remain sized
        // to logical max_ctx.
        GgufKvCacheOptions kvf;
        kvf.max_concurrency = 1;
        kvf.kvflash_pool = 256;  // normalizes up to 512-row floor
        kvf.kvflash_recall = true;
        const uint64_t recall_idx_layer =
            compiled_placement_backend() == PlacementBackend::Hip
                ? (128ull * sizeof(uint16_t) * 1000ull + 128ull * sizeof(float) * 251ull)
                : 0ull;
        const uint64_t expect_kvf = 2ull * kv_f16 * 512 + 2ull * recall_idx_layer + kv_f16 * 1000;
        TEST_ASSERT(gguf_kv_cache_bytes(p, 1000, kvf) == expect_kvf);
        kvf.kvflash_pool = -1;  // "auto" pool still budgets MTP + recall at max_ctx
        TEST_ASSERT(gguf_kv_cache_bytes(p, 1000, kvf) == 2ull * recall_idx_layer + kv_f16 * 1000);
    }

    // Malformed GGUF metadata (string array for compress_ratios, unaligned
    // head_dim) must return cleanly without aborting inside gguf/ggml.
    {
        gguf_context * g = gguf_init_empty();
        gguf_set_val_str(g, "general.architecture", "qwen4exp");
        gguf_set_val_u32(g, "qwen4exp.block_count", 4);
        gguf_set_val_u32(g, "qwen4exp.full_attention_interval", 4);
        gguf_set_val_u32(g, "qwen4exp.attention.head_count_kv", 2);
        gguf_set_val_u32(g, "qwen4exp.attention.key_length", 17);  // unaligned for Q8_0
        const char * bad_ratios[4] = {"0", "0", "0", "4"};
        gguf_set_arr_str(g, "qwen4exp.attention.compress_ratios", bad_ratios, 4);
        const std::string p = test_tmp_path("luce_test_kv_malformed.gguf").string();
        gguf_write_to_file(g, p.c_str(), /*only_meta=*/true);
        gguf_free(g);
        TEST_ASSERT(gguf_kv_cache_bytes(p, 512, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, 1) == 0);
    }

    // inkling2_loop: counts global layers across loop passes with the 2048
    // context floor (default Q8_0), keeps 1 slot without 2DSD, and expands
    // global coda planes + 5-layer F16 draft KV + slot cap (8) under 2DSD.
    {
        gguf_context * g = gguf_init_empty();
        gguf_set_val_str(g, "general.architecture", "inkling2_loop");
        gguf_set_val_u32(g, "inkling2_loop.block_count", 6);
        // Real Inkling2 GGUFs store head_count_kv as an INT32 per-layer array.
        const int32_t kv_heads[6] = {8, 8, 8, 8, 8, 8};
        gguf_set_arr_data(g, "inkling2_loop.attention.head_count_kv", GGUF_TYPE_INT32, kv_heads, 6);
        gguf_set_val_u32(g, "inkling2_loop.attention.key_length", 128);
        gguf_set_val_u32(g, "inkling2_loop.loop.start", 2);
        gguf_set_val_u32(g, "inkling2_loop.loop.end", 4);
        gguf_set_val_u32(g, "inkling2_loop.loop.count", 3);
        // Layer 0 (prelude): global (1); layer 2 (core): global (3); layer 5 (coda):
        // global (1 without 2DSD, 3 with 2DSD) => 5 global slots (7 under 2DSD).
        const int8_t swa[6] = {0, 1, 0, 1, 1, 0};
        gguf_set_arr_data(g, "inkling2_loop.attention.sliding_window_pattern", GGUF_TYPE_BOOL, swa, 6);
        const std::string p = test_tmp_path("luce_test_kv_inkling2.gguf").string();
        gguf_write_to_file(g, p.c_str(), /*only_meta=*/true);
        gguf_free(g);

        const uint64_t q8_row = ggml_row_size(GGML_TYPE_Q8_0, 128);
        // Without 2DSD, max_concurrency > 1 still allocates 1 sequence slot,
        // and max_ctx=512 floors to 2048 matching create_inkling2_cache().
        TEST_ASSERT(gguf_kv_cache_bytes(p, 512, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, 4) ==
                    5ull * 2 * 8 * q8_row * 2048);

        const std::filesystem::path d2 = test_tmp_path("luce_test_2dsd_dir");
        std::filesystem::create_directories(d2);
        {
            std::ofstream ofs(d2 / "config.json");
            ofs << R"({"num_hidden_layers":5,"num_key_value_heads":8,"head_dim":128,"loopedtf_drafter":{}})";
        }
        TEST_ASSERT(gguf_inkling2_uses_2dsd(p, d2.string()));
        TEST_ASSERT(!gguf_inkling2_uses_2dsd(p, d2.string(), /*verify_width=*/1));
        GgufKvCacheOptions opts2;
        opts2.cache_type_k = GGML_TYPE_Q8_0;
        opts2.cache_type_v = GGML_TYPE_Q8_0;
        opts2.max_concurrency = 10;  // capped to 8 slots
        opts2.draft_path = d2.string();
        const uint64_t expect_main = 8ull * 7ull * 2 * 8 * q8_row * 2048;
        const uint64_t expect_draft = 8ull * 5ull * 2 * 8 * 128 * sizeof(uint16_t) * (2048 + 256);
        TEST_ASSERT(gguf_kv_cache_bytes(p, 512, opts2) == expect_main + expect_draft);
        std::error_code rm_ec;
        std::filesystem::remove_all(d2, rm_ec);
    }

    // deepseek41: estimates contiguous and paged primary KV from layer geometry.
    {
        gguf_context * g = gguf_init_empty();
        gguf_set_val_str(g, "general.architecture", "deepseek41");
        gguf_set_val_u32(g, "deepseek41.block_count", 4);
        gguf_set_val_u32(g, "deepseek41.embedding_length", 1024);
        gguf_set_val_u32(g, "deepseek41.attention.key_length", 512);
        gguf_set_val_u32(g, "deepseek41.attention.sliding_window", 128);
        gguf_set_val_u32(g, "deepseek41.attention.indexer.key_length", 128);
        gguf_set_val_u32(g, "deepseek41.hyper_connection.count", 4);
        const int32_t ratios[4] = {0, 2, 2, 1};
        const int32_t kv_src[2] = {1, 3};
        const int32_t idx_src[1] = {1};
        gguf_set_arr_data(g, "deepseek41.attention.compress_ratios", GGUF_TYPE_INT32, ratios, 4);
        gguf_set_arr_data(g, "deepseek41.attention.kv_source_layers", GGUF_TYPE_INT32, kv_src, 2);
        gguf_set_arr_data(g, "deepseek41.attention.index_source_layers", GGUF_TYPE_INT32, idx_src, 1);
        const std::string p = test_tmp_path("luce_test_kv_ds41.gguf").string();
        gguf_write_to_file(g, p.c_str(), /*only_meta=*/true);
        gguf_free(g);

        const uint64_t single_kv = gguf_kv_cache_bytes(p, 262144);
        TEST_ASSERT(single_kv > (256ull << 20));  // > 256 MiB for 2 source layers at 256K
        GgufKvCacheOptions paged;
        paged.paged_attention = true;
        paged.max_concurrency = 4;
        TEST_ASSERT(gguf_kv_cache_bytes(p, 262144, paged) > single_kv);
    }

    // nemochonk: scales per-slot KV + recurrent + sidecar MTP/rollback across 1..10 slots,
    // and strips MTP/rollback when NEMOCHONK_MTP_DEPTH=0.
    {
        luce_test::ScopedEnvVar clear_mtp_path{"NEMOCHONK_MTP_PATH", nullptr};
        luce_test::ScopedEnvVar clear_mtp_depth{"NEMOCHONK_MTP_DEPTH", nullptr};
        const std::filesystem::path nc_dir = test_tmp_path("luce_test_kv_nemochonk");
        std::error_code nc_ec;
        std::filesystem::remove_all(nc_dir, nc_ec);
        std::filesystem::create_directories(nc_dir / "MTP");
        const std::string p = (nc_dir / "NemoChonk-KV.gguf").string();
        const std::string p_mtp = (nc_dir / "MTP" / "mtp-NemoChonk-KV.gguf").string();

        gguf_context * g = gguf_init_empty();
        gguf_set_val_str(g, "general.architecture", "nemochonk");
        gguf_set_val_u32(g, "nemochonk.block_count", 2);
        gguf_set_val_u32(g, "nemochonk.attention.key_length", 256);
        gguf_set_val_u32(g, "nemochonk.attention.indexer.key_length", 128);
        gguf_set_val_u32(g, "nemochonk.ssm.conv_kernel", 4);
        gguf_set_val_u32(g, "nemochonk.ssm.inner_size", 512);
        gguf_set_val_u32(g, "nemochonk.ssm.state_size", 128);
        gguf_set_val_u32(g, "nemochonk.ssm.group_count", 4);
        const int32_t kv_arr[2] = {1, 0};
        gguf_set_arr_data(g, "nemochonk.attention.head_count_kv", GGUF_TYPE_INT32, kv_arr, 2);
        gguf_write_to_file(g, p.c_str(), /*only_meta=*/true);
        gguf_free(g);

        gguf_context * gm = gguf_init_empty();
        gguf_set_val_str(gm, "general.architecture", "nemochonk");
        gguf_write_to_file(gm, p_mtp.c_str(), /*only_meta=*/true);
        gguf_free(gm);

        const uint64_t kv_c1 = gguf_kv_cache_bytes(p, 4096);
        GgufKvCacheOptions c10;
        c10.max_concurrency = 10;
        const uint64_t kv_c10 = gguf_kv_cache_bytes(p, 4096, c10);
        TEST_ASSERT(kv_c1 > 0);
        TEST_ASSERT(kv_c10 == kv_c1 * 10);
        {
            luce_test::ScopedEnvVar depth0{"NEMOCHONK_MTP_DEPTH", "0"};
            const uint64_t kv_c1_nomtp = gguf_kv_cache_bytes(p, 4096);
            TEST_ASSERT(kv_c1_nomtp > 0 && kv_c1_nomtp < kv_c1);
        }
        std::filesystem::remove_all(nc_dir, nc_ec);
    }
}

// gguf_model_memory separates dense vs routed-expert GPU-resident bytes across
// split shards and excludes host-only PLE / Engram / token embedding tables.
TEST_CASE(ServerUnitFixture, test_gguf_model_memory_splits_dense_and_experts) {
    auto add_f32_tensor = [](ggml_context * ctx, gguf_context * g, const char * name, int64_t ne0, int64_t ne1) {
        ggml_tensor * t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne0, ne1);
        ggml_set_name(t, name);
        gguf_add_tensor(g, t);
        return (uint64_t) ggml_nbytes(t);
    };

    // 2-shard qwen4exp GGUF with host-only PLE + token_embd, trunk routed
    // experts (blk.0..1), dense weights, and embedded MTP layer (blk.2).
    const std::string s1 = test_tmp_path("luce_test_mem_q4-00001-of-00002.gguf").string();
    const std::string s2 = test_tmp_path("luce_test_mem_q4-00002-of-00002.gguf").string();
    uint64_t expect_dense = 0, expect_expert = 0;
    {
        ggml_init_params mp{ggml_tensor_overhead() * 16 + 4096, nullptr, true};
        ggml_context * m1 = ggml_init(mp);
        gguf_context * g1 = gguf_init_empty();
        gguf_set_val_str(g1, "general.architecture", "qwen4exp");
        gguf_set_val_u32(g1, "qwen4exp.block_count", 3);
        gguf_set_val_u32(g1, "qwen4exp.nextn_predict_layers", 1);  // trunk: blk.0..1, MTP: blk.2
        add_f32_tensor(m1, g1, "token_embd.weight", 64, 32);              // host-only
        add_f32_tensor(m1, g1, "per_layer_token_embd.weight", 128, 64);   // host-only PLE
        expect_dense += add_f32_tensor(m1, g1, "output.weight", 64, 16);
        expect_dense += add_f32_tensor(m1, g1, "blk.0.attn_q.weight", 32, 32);
        expect_dense += add_f32_tensor(m1, g1, "blk.2.ffn_gate_exps.weight", 32, 16);  // embedded MTP stays on target
        gguf_write_to_file(g1, s1.c_str(), /*only_meta=*/true);
        gguf_free(g1);
        ggml_free(m1);

        ggml_context * m2 = ggml_init(mp);
        gguf_context * g2 = gguf_init_empty();
        expect_expert += add_f32_tensor(m2, g2, "blk.0.ffn_gate_exps.weight", 64, 64);
        expect_expert += add_f32_tensor(m2, g2, "blk.0.ffn_up_exps.weight", 64, 64);
        expect_expert += add_f32_tensor(m2, g2, "blk.1.ffn_down_exps.weight", 64, 32);
        gguf_write_to_file(g2, s2.c_str(), /*only_meta=*/true);
        gguf_free(g2);
        ggml_free(m2);
    }
    const GgufModelMemory q4 = gguf_model_memory(s1);
    TEST_ASSERT(q4.has_expert_split);
    TEST_ASSERT(q4.dense_bytes == expect_dense);
    TEST_ASSERT(q4.expert_bytes == expect_expert);
    TEST_ASSERT(q4.total_bytes == expect_dense + expect_expert);

    // deepseek41 GGUF excludes .engram_embd. and token_embd.weight.
    const std::string ds_path = test_tmp_path("luce_test_mem_ds41.gguf").string();
    uint64_t ds_dense = 0, ds_expert = 0;
    {
        ggml_init_params mp{ggml_tensor_overhead() * 16 + 4096, nullptr, true};
        ggml_context * m = ggml_init(mp);
        gguf_context * g = gguf_init_empty();
        gguf_set_val_str(g, "general.architecture", "deepseek41");
        add_f32_tensor(m, g, "token_embd.weight", 64, 32);            // host-only
        add_f32_tensor(m, g, "blk.1.engram_embd.weight", 256, 64);    // host-only Engram
        ds_dense += add_f32_tensor(m, g, "output.weight", 64, 16);
        ds_expert += add_f32_tensor(m, g, "blk.1.ffn_gate_exps.weight", 64, 32);
        gguf_write_to_file(g, ds_path.c_str(), /*only_meta=*/true);
        gguf_free(g);
        ggml_free(m);
    }
    const GgufModelMemory ds = gguf_model_memory(ds_path);
    TEST_ASSERT(ds.has_expert_split);
    TEST_ASSERT(!ds.has_unstreamable_experts);
    TEST_ASSERT(ds.dense_bytes == ds_dense);
    TEST_ASSERT(ds.expert_bytes == ds_expert);
    TEST_ASSERT(ds.total_bytes == ds_dense + ds_expert);

    // Variable-width shard naming (model-1-of-2.gguf) and omitted PLE shard
    // when allow_missing_extra_shards is set.
    const std::string vw1 = test_tmp_path("luce_test_mem_vw-1-of-2.gguf").string();
    const std::string vw2 = test_tmp_path("luce_test_mem_vw-2-of-2.gguf").string();
    uint64_t vw_dense = 0, vw_expert = 0;
    {
        ggml_init_params mp{ggml_tensor_overhead() * 8 + 4096, nullptr, true};
        ggml_context * m1 = ggml_init(mp);
        gguf_context * g1 = gguf_init_empty();
        gguf_set_val_str(g1, "general.architecture", "qwen4exp");
        vw_dense += add_f32_tensor(m1, g1, "output.weight", 32, 16);
        gguf_write_to_file(g1, vw1.c_str(), /*only_meta=*/true);
        gguf_free(g1);
        ggml_free(m1);

        ggml_context * m2 = ggml_init(mp);
        gguf_context * g2 = gguf_init_empty();
        vw_expert += add_f32_tensor(m2, g2, "blk.0.ffn_gate_exps.weight", 32, 32);
        gguf_write_to_file(g2, vw2.c_str(), /*only_meta=*/true);
        gguf_free(g2);
        ggml_free(m2);
    }
    const GgufModelMemory vw = gguf_model_memory(vw1);
    TEST_ASSERT(vw.has_expert_split);
    TEST_ASSERT(vw.dense_bytes == vw_dense);
    TEST_ASSERT(vw.expert_bytes == vw_expert);
    std::filesystem::remove(vw2);
    TEST_ASSERT(gguf_model_memory(vw1, /*allow_missing_extra_shards=*/false).total_bytes == 0);
    const GgufModelMemory vw_ple = gguf_model_memory(vw1, /*allow_missing_extra_shards=*/true);
    TEST_ASSERT(vw_ple.dense_bytes == vw_dense);
    TEST_ASSERT(vw_ple.total_bytes == vw_dense);

    // inkling2_loop uploads token_embd.weight to the target GPU, so it stays
    // in dense_bytes rather than being subtracted as host-only.
    const std::string ink_path = test_tmp_path("luce_test_mem_ink.gguf").string();
    uint64_t ink_dense = 0, ink_expert = 0;
    {
        ggml_init_params mp{ggml_tensor_overhead() * 8 + 4096, nullptr, true};
        ggml_context * m = ggml_init(mp);
        gguf_context * g = gguf_init_empty();
        gguf_set_val_str(g, "general.architecture", "inkling2_loop");
        ink_dense += add_f32_tensor(m, g, "token_embd.weight", 64, 32);
        ink_dense += add_f32_tensor(m, g, "output.weight", 64, 16);
        ink_expert += add_f32_tensor(m, g, "blk.0.ffn_gate_up_exps.weight", 64, 32);
        gguf_write_to_file(g, ink_path.c_str(), /*only_meta=*/true);
        gguf_free(g);
        ggml_free(m);
    }
    const GgufModelMemory ink = gguf_model_memory(ink_path);
    TEST_ASSERT(ink.has_expert_split);
    TEST_ASSERT(ink.dense_bytes == ink_dense);
    TEST_ASSERT(ink.expert_bytes == ink_expert);

    // Mixed-codebook DeepSeek4 experts are flagged unstreamable.
    const std::string mix_path = test_tmp_path("luce_test_mem_ds4_mix.gguf").string();
    {
        ggml_init_params mp{ggml_tensor_overhead() * 8 + 4096, nullptr, true};
        ggml_context * m = ggml_init(mp);
        gguf_context * g = gguf_init_empty();
        gguf_set_val_str(g, "general.architecture", "deepseek41");
        add_f32_tensor(m, g, "output.weight", 64, 16);
        ggml_tensor * mix_exp = ggml_new_tensor_2d(m, GGML_TYPE_Q2_1_ROCMFP2_MIX, 256, 32);
        ggml_set_name(mix_exp, "blk.0.ffn_gate_exps.weight");
        gguf_add_tensor(g, mix_exp);
        gguf_write_to_file(g, mix_path.c_str(), /*only_meta=*/true);
        gguf_free(g);
        ggml_free(m);
    }
    const GgufModelMemory mix = gguf_model_memory(mix_path);
    TEST_ASSERT(mix.has_expert_split);
    TEST_ASSERT(mix.has_unstreamable_experts);

    // nemochonk GGUF includes discovered MTP sidecar dense and expert tensors.
    luce_test::ScopedEnvVar clear_mtp_path{"NEMOCHONK_MTP_PATH", nullptr};
    const std::filesystem::path nc_dir = test_tmp_path("luce_test_mem_nemochonk");
    std::error_code nc_ec;
    std::filesystem::remove_all(nc_dir, nc_ec);
    std::filesystem::create_directories(nc_dir / "MTP");
    const std::string nc_path = (nc_dir / "NemoChonk-Test.gguf").string();
    const std::string nc_mtp_path = (nc_dir / "MTP" / "mtp-NemoChonk-Test.gguf").string();
    uint64_t nc_dense = 0, nc_expert = 0;
    {
        ggml_init_params mp{ggml_tensor_overhead() * 16 + 4096, nullptr, true};
        ggml_context * m1 = ggml_init(mp);
        gguf_context * g1 = gguf_init_empty();
        gguf_set_val_str(g1, "general.architecture", "nemochonk");
        gguf_set_val_u32(g1, "nemochonk.block_count", 2);
        add_f32_tensor(m1, g1, "token_embd.weight", 64, 32);              // host-only
        nc_dense += add_f32_tensor(m1, g1, "output.weight", 64, 16);
        nc_expert += add_f32_tensor(m1, g1, "blk.0.ffn_up_exps.weight", 64, 32);
        gguf_write_to_file(g1, nc_path.c_str(), /*only_meta=*/true);
        gguf_free(g1);
        ggml_free(m1);

        ggml_context * m2 = ggml_init(mp);
        gguf_context * g2 = gguf_init_empty();
        nc_dense += add_f32_tensor(m2, g2, "blk.2.nextn.eh_proj.weight", 64, 16);
        nc_dense += add_f32_tensor(m2, g2, "blk.2.draft_output.weight", 64, 16);
        nc_expert += add_f32_tensor(m2, g2, "blk.2.ffn_up_exps.weight", 64, 32);
        gguf_write_to_file(g2, nc_mtp_path.c_str(), /*only_meta=*/true);
        gguf_free(g2);
        ggml_free(m2);
    }
    const GgufModelMemory nc = gguf_model_memory(nc_path);
    TEST_ASSERT(nc.has_expert_split);
    TEST_ASSERT(nc.dense_bytes == nc_dense);
    TEST_ASSERT(nc.expert_bytes == nc_expert);
    TEST_ASSERT(nc.total_bytes == nc_dense + nc_expert);
    // Sidecar weights are still uploaded by nemochonk_loader when NEMOCHONK_MTP_DEPTH=0.
    {
        luce_test::ScopedEnvVar depth0{"NEMOCHONK_MTP_DEPTH", "0"};
        const GgufModelMemory nc_depth0 = gguf_model_memory(nc_path);
        TEST_ASSERT(nc_depth0.dense_bytes == nc_dense);
        TEST_ASSERT(nc_depth0.expert_bytes == nc_expert);
    }
    std::filesystem::remove_all(nc_dir, nc_ec);
}

TEST_CASE(ServerUnitFixture, test_api_format_names_are_total) {
    CHECK(std::string(api_format_name(ApiFormat::OPENAI_CHAT)) == "chat");
    CHECK(std::string(api_format_name(ApiFormat::ANTHROPIC)) == "anthropic");
    CHECK(std::string(api_format_name(ApiFormat::RESPONSES)) == "responses");
    CHECK(std::string(api_format_name(ApiFormat::COMPLETIONS)) == "completions");
}

// Claude Code sends its environment as a system message after the user's
// first one; a template that takes a system message only first gets it as a
// user turn in place, and one that takes it anywhere keeps it.
TEST_CASE(ServerUnitFixture, test_template_gets_late_system_message_as_user_turn) {
    const std::string strict =
        "{%- for m in messages -%}"
        "{%- if m.role == 'system' and not loop.first -%}"
        "{{- raise_exception('System message must be at the beginning.') -}}"
        "{%- endif -%}"
        "[{{ m.role }}:{{ m.content }}]"
        "{%- endfor -%}";
    const std::string permissive =
        "{%- for m in messages -%}[{{ m.role }}:{{ m.content }}]{%- endfor -%}";
    const std::vector<ChatMessage> msgs = {
        {"system", "agent"}, {"user", "hi"}, {"system", "env"}, {"developer", "brief"}};
    TEST_ASSERT(render_chat_template_jinja(strict, msgs, "", "", false, false, "") ==
                "[system:agent][user:hi][user:env][user:brief]");
    TEST_ASSERT(render_chat_template_jinja(permissive, msgs, "", "", false, false, "") ==
                "[system:agent][user:hi][system:env][developer:brief]");
}

TEST_CASE(ServerUnitFixture, test_pflash_scorer_maps_last_128_user_tokens) {
    std::vector<int32_t> query;
    for (int token = 0; token < 160; ++token) {
        query.push_back(1000 + token);
    }
    std::vector<int32_t> rendered{1, 2};
    rendered.insert(rendered.end(), query.begin(), query.end());
    rendered.insert(rendered.end(), {200, 201, 202, 203});

    const auto window =
        http_detail::find_pflash_query_window(rendered, query, 128);

    TEST_ASSERT(window.valid());
    TEST_ASSERT(window.tokens == 128);
    TEST_ASSERT(window.end == 162);
    TEST_ASSERT((int)rendered.size() - window.end == 4);
}

TEST_CASE(ServerUnitFixture, test_pflash_query_mapping_stays_before_latest_user_boundary) {
    const std::vector<int32_t> query{10, 11, 12, 13, 14, 15, 16, 17};
    const std::vector<int32_t> rendered{
        1, 2, 999, 11, 12, 13, 14, 15, 16, 17,
        200, 201, 10, 11, 12, 13, 14, 15, 16, 17, 202,
    };
    // The latest user content ends at token 10; the assistant turn after it
    // repeats the query.
    const int search_end = 10;
    const auto bounded =
        http_detail::find_pflash_query_window(rendered, query, 8, search_end);
    const auto unbounded = http_detail::find_pflash_query_window(rendered, query);

    TEST_ASSERT(bounded.valid());
    TEST_ASSERT(bounded.tokens == 7);
    TEST_ASSERT(bounded.end == 10);
    TEST_ASSERT(unbounded.valid());
    TEST_ASSERT(unbounded.tokens == 8);
    TEST_ASSERT(unbounded.end == 20);
}

TEST_CASE(ServerUnitFixture, test_pflash_explicit_query_matches_before_trailing_content) {
    // An explicit query sits before trailing instructions inside the latest
    // user content; anchored matching (message tail) must fail, unanchored
    // matching must find its latest occurrence and tolerate a leading-token
    // boundary difference from tokenizing the query on its own.
    const std::vector<int32_t> query{5, 10, 11, 12, 13, 14};   // 5 = boundary drift
    const std::vector<int32_t> rendered{
        1, 2, 3, 10, 11, 12, 13, 14, 300, 301, 302, 303, 304, 305, 306, 307,
    };
    const auto anchored = http_detail::find_pflash_query_window(rendered, query, 8, 16, 1);
    const auto explicit_window = http_detail::find_pflash_query_window(rendered, query, 8, 16, 1, false);
    TEST_ASSERT(!anchored.valid());
    TEST_ASSERT(explicit_window.valid());
    TEST_ASSERT(explicit_window.end == 8);
    TEST_ASSERT(explicit_window.tokens == 5);
    const auto out_of_window = http_detail::find_pflash_query_window(rendered, query, 8, 16, 9, false);
    TEST_ASSERT(!out_of_window.valid());
}

TEST_CASE(ServerUnitFixture, test_pflash_explicit_query_tolerates_merged_trailing_token) {
    // The query's last token merges with the prompt's following newline
    // ("  " alone vs "  \n" in context): the unanchored match drops that
    // trailing token, the untrimmed match still wins when it exists, and
    // anchored (message tail) matching keeps its exact-suffix contract.
    const std::vector<int32_t> query{10, 11, 12, 13, 14, 77};   // 77 = "  "
    const std::vector<int32_t> rendered{
        1, 2, 3, 10, 11, 12, 13, 14, 78, 300, 301, 302,   // 78 = "  \n"
    };
    const auto trimmed = http_detail::find_pflash_query_window(rendered, query, 8, 12, 1, false);
    TEST_ASSERT(trimmed.valid());
    TEST_ASSERT(trimmed.end == 8);
    TEST_ASSERT(trimmed.tokens == 5);
    TEST_ASSERT(trimmed.trailing_trimmed == 1);
    const std::vector<int32_t> exact{1, 10, 11, 12, 13, 14, 77, 2, 10, 11, 12, 13, 14, 78};
    const auto untrimmed = http_detail::find_pflash_query_window(exact, query, 8, 14, 0, false);
    TEST_ASSERT(untrimmed.valid());
    TEST_ASSERT(untrimmed.end == 7);
    TEST_ASSERT(untrimmed.tokens == 6);
    TEST_ASSERT(untrimmed.trailing_trimmed == 0);
    const auto anchored = http_detail::find_pflash_query_window(rendered, query, 8, 12, 1);
    TEST_ASSERT(!anchored.valid());
    const std::vector<int32_t> short_query{10, 11, 12, 77};
    const auto too_short = http_detail::find_pflash_query_window(rendered, short_query, 8, 12, 1, false);
    TEST_ASSERT(!too_short.valid());
}

TEST_CASE(ServerUnitFixture, test_pflash_bounded_mapping_prefers_latest_shortened_suffix) {
    const std::vector<int32_t> query{10, 11, 12, 13, 14, 15, 16, 17};
    const std::vector<int32_t> rendered{
        1, 10, 11, 12, 13, 14, 15, 16, 17,
        900, 11, 12, 13, 14, 15, 16, 17, 200, 201,
    };

    const auto bounded =
        http_detail::find_pflash_query_window(rendered, query, 8, 17);
    const auto unbounded = http_detail::find_pflash_query_window(rendered, query, 8);

    TEST_ASSERT(bounded.valid());
    TEST_ASSERT(bounded.end == 17);
    TEST_ASSERT(bounded.tokens == 7);
    // The compatibility path remains width-first when there is no semantic
    // boundary, so the earlier exact duplicate still wins there.
    TEST_ASSERT(unbounded.valid());
    TEST_ASSERT(unbounded.end == 9);
    TEST_ASSERT(unbounded.tokens == 8);
}

TEST_CASE(ServerUnitFixture, test_pflash_bounded_mapping_rejects_earlier_duplicate) {
    const std::vector<int32_t> query{10, 11, 12, 13, 14, 15, 16, 17};
    const std::vector<int32_t> rendered{
        1, 10, 11, 12, 13, 14, 15, 16, 17,
        900, 11, 12, 13, 14, 15, 16, 999, 200,
    };

    const auto bounded =
        http_detail::find_pflash_query_window(rendered, query, 8, 18);
    const auto unbounded =
        http_detail::find_pflash_query_window(rendered, query, 8);

    TEST_ASSERT(!bounded.valid());
    TEST_ASSERT(unbounded.valid());
    TEST_ASSERT(unbounded.end == 9);
    TEST_ASSERT(unbounded.tokens == 8);
}

TEST_CASE(ServerUnitFixture, test_pflash_bounded_mapping_stays_inside_content_start) {
    const std::vector<int32_t> query{10, 11, 12, 13, 14, 15, 16, 17};
    const std::vector<int32_t> rendered{
        1, 2, 3, 4, 10, 11, 12, 13, 14, 15, 16, 17, 200,
    };

    const auto bounded = http_detail::find_pflash_query_window(
        rendered, query, 8, 12, 5);

    TEST_ASSERT(bounded.valid());
    TEST_ASSERT(bounded.end == 12);
    TEST_ASSERT(bounded.tokens == 7);
    TEST_ASSERT(bounded.end - bounded.tokens == 5);
}

// BPE joins the adjacent pair with the lowest merge rank, the leftmost one
// first among equals, until no listed pair is left. The encoder has to give
// exactly that for every input, however it finds the pair.
TEST_CASE(ServerUnitFixture, test_tokenizer_bpe_merges_lowest_rank_leftmost_first) {
    // Ranks chosen so merges compete: "b c" outranks "a b" inside "a b c",
    // and "aa a" and "a aa" overlap in a run of a.
    const std::vector<std::string> merges = {
        "a a", "b c", "a b", "aa a", "c a", "bc bc", "ab c", "a aa", "ca b",
        "aaa aa", "c c", "cc ab", "bcbc a", "b b", "aa bb", "c bb", "ab ab",
    };
    std::vector<std::string> vocab;
    for (const auto & merge : merges) {
        vocab.push_back(merge.substr(0, merge.find(' ')) + merge.substr(merge.find(' ') + 1));
    }
    const std::string path = write_pflash_bpe_tokenizer_fixture(
        vocab, "abc", {"<|im_start|>", "<|im_end|>"}, {}, "qwen35", merges);
    Tokenizer tok;
    TEST_ASSERT(tok.load_from_gguf(path.c_str()));
    unlink(path.c_str());

    std::unordered_map<std::string, int> rank;
    for (size_t i = 0; i < merges.size(); ++i) rank[merges[i]] = (int) i;
    const auto reference = [&](const std::string & text) {
        std::vector<std::string> symbols;
        for (char ch : text) symbols.push_back(std::string(1, ch));
        for (;;) {
            int best = INT_MAX;
            size_t at = SIZE_MAX;
            for (size_t i = 0; i + 1 < symbols.size(); ++i) {
                const auto it = rank.find(symbols[i] + " " + symbols[i + 1]);
                if (it != rank.end() && it->second < best) {
                    best = it->second;
                    at = i;
                }
            }
            if (at == SIZE_MAX) return symbols;
            symbols[at] += symbols[at + 1];
            symbols.erase(symbols.begin() + (long) at + 1);
        }
    };
    const auto encoded = [&](const std::string & text) {
        std::vector<std::string> pieces;
        for (int32_t id : tok.encode(text)) pieces.push_back(tok.decode({id}));
        return pieces;
    };

    TEST_ASSERT((encoded("abcabc") == std::vector<std::string>{"a", "bc", "a", "bc"}));
    TEST_ASSERT((encoded("aaaaaaa") == std::vector<std::string>{"aa", "aa", "aaa"}));
    uint32_t state = 12345;
    const auto next = [&]() {
        state = state * 1664525u + 1013904223u;
        return state >> 8;
    };
    for (int round = 0; round < 4000; ++round) {
        // Two letters often, so long runs of one pair show up as well.
        const uint32_t letters = round % 3 == 0 ? 2 : 3;
        std::string text(6 + next() % 60, 'a');
        for (char & ch : text) ch = (char) ('a' + next() % letters);
        if (encoded(text) != reference(text)) {
            TEST_ASSERT_MSG(false, ("BPE merge order differs for " + text).c_str());
        }
    }
}

// One piece has no length limit: a line of base64, a sequence of bases or a
// ruler of dashes is a single run for the pre-tokenizer. Rescanning the
// piece after each merge made that quadratic, minutes for 100 KB.
TEST_CASE(ServerUnitFixture, test_tokenizer_bpe_long_piece_is_not_quadratic) {
    const std::string path = write_pflash_bpe_tokenizer_fixture(
        {"aa", "aaaa", "aaaaaaaa", "ac", "gt", "acgt"}, "acgt",
        {"<|im_start|>", "<|im_end|>"}, {}, "qwen35",
        {"a a", "aa aa", "aaaa aaaa", "a c", "g t", "ac gt"});
    Tokenizer tok;
    TEST_ASSERT(tok.load_from_gguf(path.c_str()));
    unlink(path.c_str());
    const int32_t a8 = tok.encode("aaaaaaaa").at(0);
    const int32_t acgt = tok.encode("acgt").at(0);

    const size_t n = 400000;
    std::string bases;
    for (size_t i = 0; i < n / 4; ++i) bases += "acgt";
    const auto started = std::chrono::steady_clock::now();
    const auto run = tok.encode(std::string(n, 'a'));
    const auto sequence = tok.encode(bases);
    const auto elapsed = std::chrono::steady_clock::now() - started;

    TEST_ASSERT(run == std::vector<int32_t>(n / 8, a8));
    TEST_ASSERT(sequence == std::vector<int32_t>(n / 4, acgt));
    TEST_ASSERT_MSG(elapsed < std::chrono::seconds(60),
                    "encoding one 400 KB piece took over a minute");
}

// \s*[\r\n]+ backtracks to the last newline of a whitespace run, so HF splits
// "a\n \nb" as a | \n \n | b. The engine used to split it as a | \n | " \n" | b.
TEST_CASE(ServerUnitFixture, test_tokenizer_whitespace_run_ends_at_last_newline) {
    const std::string a = "a\n \nb", x = "x \t\n  \n y";
    const std::string path = write_pflash_bpe_tokenizer_fixture(
        {"\n \n", " \t\n  \n", " y"}, a + x);
    Tokenizer tok;
    TEST_ASSERT(tok.load_from_gguf(path.c_str()));
    unlink(path.c_str());
    TEST_ASSERT(tok.encode(a).size() == 3);
    TEST_ASSERT(tok.encode(x).size() == 3);
    TEST_ASSERT(tok.decode(tok.encode(x)) == x);
}

// \p{L}, \p{M} and \p{N} are the whole Unicode categories. The engine used short
// range lists and cut Vietnamese and Thai words at the letters they left out.
// Qwen2's pattern has no \p{M}, so there a mark still ends the word.
TEST_CASE(ServerUnitFixture, test_tokenizer_splits_words_by_unicode_category) {
    const std::string viet = "Tiếng Việt", thai = "เก่าไม่", arabic = "حالك؟", bengali = "বাংলা";
    const std::vector<std::string> vocab = {
        "Tiếng", " Việt", thai, "حالك", "؟", arabic, bengali, "ব", "া", "াং", "ংল", "ল", " ❤\uFE0F", " ❤", "\uFE0F"};
    for (const char * pre : {"qwen35", "deepseek-v3", "inkling2", "qwen2"}) {
        const std::string path = write_pflash_bpe_tokenizer_fixture(
            vocab, viet + thai + arabic + bengali + "❤\uFE0F", {}, {}, pre);
        Tokenizer tok;
        TEST_ASSERT(tok.load_from_gguf(path.c_str()));
        unlink(path.c_str());
        const auto ids = [&](const std::vector<std::string> & raws) {
            std::vector<int32_t> out;
            for (const auto & raw : raws) out.push_back(tok.token_to_id(test_gpt2_encode(raw)));
            return out;
        };
        TEST_ASSERT(tok.encode(viet) == ids({"Tiếng", " Việt"}));
        // The Arabic question mark is punctuation, not a letter.
        TEST_ASSERT(tok.encode(arabic) == ids({"حالك", "؟"}));
        // In inkling2 and qwen2 a mark (U+FE0F) does not end a punctuation run.
        if (std::strcmp(pre, "inkling2") == 0 || std::strcmp(pre, "qwen2") == 0) {
            TEST_ASSERT(tok.encode(" ❤\uFE0F") == ids({" ❤\uFE0F"}));
        } else {
            TEST_ASSERT(tok.encode(" ❤\uFE0F") == ids({" ❤", "\uFE0F"}));
        }
        if (std::strcmp(pre, "qwen2") == 0) {
            TEST_ASSERT(tok.encode(bengali) == ids({"ব", "াং", "ল", "া"}));
        } else {
            TEST_ASSERT(tok.encode(thai) == ids({thai}));
            TEST_ASSERT(tok.encode(bengali) == ids({bengali}));
        }
    }
}

// DeepSeek V3/V4 (`deepseek-v3`, `joyai-llm` pre) isolates \p{N}{1,3} and
// [一-龥぀-ゟ゠-ヿ]+ before its main split, so a whitespace run in front of a
// number or CJK text ends its segment and stays one piece: HF splits "a  1" as
// a | "  " | 1. The engine split it as Qwen does: a | " " | " " | 1.
TEST_CASE(ServerUnitFixture, test_tokenizer_deepseek_isolates_digits_and_cjk) {
    const std::string text = "a  1\t\t42  中文x 12345 10² ①②③④";
    for (const char * pre : {"joyai-llm", "deepseek-v3", "qwen35"}) {
        const std::string path = write_pflash_bpe_tokenizer_fixture(
            {"  ", "\t\t", "42", "中文", " 中文", "123", "45", "²", "10²", "①②③", "④"},
            text, {}, {}, pre);
        Tokenizer tok;
        TEST_ASSERT(tok.load_from_gguf(path.c_str()));
        unlink(path.c_str());
        const auto id = [&](const std::string & raw) {
            return tok.token_to_id(test_gpt2_encode(raw));
        };
        const auto ids = [&](const std::vector<std::string> & raws) {
            std::vector<int32_t> out;
            for (const auto & raw : raws) out.push_back(id(raw));
            return out;
        };
        if (std::strcmp(pre, "qwen35") == 0) {
            TEST_ASSERT(tok.encode("a  1") == ids({"a", " ", " ", "1"}));
            TEST_ASSERT(tok.encode("\t\t4") == ids({"\t", "\t", "4"}));
            TEST_ASSERT(tok.encode("  中文") == ids({" ", " 中文"}));
        } else {
            TEST_ASSERT(tok.encode("a  1") == ids({"a", "  ", "1"}));
            TEST_ASSERT(tok.encode("\t\t42") == ids({"\t\t", "42"}));
            TEST_ASSERT(tok.encode("  中文") == ids({"  ", "中文"}));
            TEST_ASSERT(tok.encode("x 12345") == ids({"x", " ", "123", "45"}));
            // \p{N} is the whole Number category, not only decimal digits.
            TEST_ASSERT(tok.encode("a  ²") == ids({"a", "  ", "²"}));
            TEST_ASSERT(tok.encode("x 10²") == ids({"x", " ", "10²"}));
            TEST_ASSERT(tok.encode("①②③④") == ids({"①②③", "④"}));
        }
        TEST_ASSERT(tok.decode(tok.encode(text)) == text);
    }
}

// A SentencePiece vocabulary (Gemma 4's) writes a character it has no token for as
// <0xNN> tokens, one per UTF-8 byte, as Hugging Face's byte_fallback does: "a b"
// (no-break space) is a | <0xC2> | <0xA0> | b. The engine wrote the first byte only.
TEST_CASE(ServerUnitFixture, test_tokenizer_sentencepiece_byte_fallback_writes_every_byte) {
    std::vector<std::string> tokens = {"<pad>", "<eos>", "<bos>", "a", "b", "\xE2\x96\x81",
                                       "▁❤\uFE0F", "❤\uFE0F❤\uFE0F", "a\u0301"};
    std::vector<uint32_t> types = {3, 3, 3, 1, 1, 1, 1, 1, 1};
    for (int byte = 0; byte < 256; ++byte) {
        char buf[8];
        std::snprintf(buf, sizeof(buf), "<0x%02X>", byte);
        tokens.push_back(buf);
        types.push_back(6);  // byte
    }
    std::vector<const char *> token_ptrs;
    for (const auto & token : tokens) token_ptrs.push_back(token.c_str());
    gguf_context * g = gguf_init_empty();
    gguf_set_arr_str(g, "tokenizer.ggml.tokens", token_ptrs.data(), (int32_t) tokens.size());
    gguf_set_arr_data(g, "tokenizer.ggml.token_type", GGUF_TYPE_UINT32,
                      types.data(), (int32_t) types.size());
    gguf_set_val_str(g, "tokenizer.ggml.model", "gemma4");
    gguf_set_val_u32(g, "tokenizer.ggml.bos_token_id", 2);
    gguf_set_val_u32(g, "tokenizer.ggml.eos_token_id", 1);
    const std::string path = test_tmp_path("luce_test_sentencepiece_bytes.gguf").string();
    gguf_write_to_file(g, path.c_str(), /*only_meta=*/false);
    // "default" is not a pre type the engine knows.
    gguf_set_val_str(g, "tokenizer.ggml.pre", "default");
    const std::string default_path = test_tmp_path("luce_test_sentencepiece_default.gguf").string();
    gguf_write_to_file(g, default_path.c_str(), /*only_meta=*/false);
    gguf_free(g);

    Tokenizer tok;
    TEST_ASSERT(tok.load_from_gguf(path.c_str()));
    unlink(path.c_str());
    const auto ids = [&](const std::vector<std::string> & strs) {
        std::vector<int32_t> out;
        for (const auto & s : strs) out.push_back(tok.token_to_id(s));
        return out;
    };
    // U+00A0 is two bytes in UTF-8, U+3000 three and U+1F600 four.
    TEST_ASSERT(tok.encode("a\xC2\xA0" "b") == ids({"a", "<0xC2>", "<0xA0>", "b"}));
    TEST_ASSERT(tok.encode("a\xE3\x80\x80" "b") == ids({"a", "<0xE3>", "<0x80>", "<0x80>", "b"}));
    TEST_ASSERT(tok.encode("\xF0\x9F\x98\x80") == ids({"<0xF0>", "<0x9F>", "<0x98>", "<0x80>"}));
    for (const std::string text : {"a\xC2\xA0" "b", "a\xE3\x80\x80" "b", "\xF0\x9F\x98\x80"}) {
        TEST_ASSERT(tok.decode(tok.encode(text)) == text);
        SseEmitter em(ApiFormat::OPENAI_CHAT, "bytes", "test", 1, json::array(), nullptr);
        feed_non_streaming_tokens(tok.encode(text), tok, em, 16, false);
        TEST_ASSERT(em.accumulated_text() == text);
    }
    // U+0301 and U+FE0F are marks. Gemma's tokenizer splits neither from its
    // letter or emoji, whatever the pre type.
    Tokenizer default_tok;
    TEST_ASSERT(default_tok.load_from_gguf(default_path.c_str()));
    unlink(default_path.c_str());
    for (const Tokenizer * t : {&tok, &default_tok}) {
        TEST_ASSERT(t->encode("a\u0301") == ids({"a\u0301"}));
        TEST_ASSERT(t->encode(" ❤\uFE0F") == ids({"▁❤\uFE0F"}));
        TEST_ASSERT(t->encode("❤\uFE0F❤\uFE0F") == ids({"❤\uFE0F❤\uFE0F"}));
    }
}

TEST_CASE(ServerUnitFixture, test_generated_angle_brackets_preserve_normal_vocabulary_pieces) {
    const std::vector<std::string> pieces = {"<div>", "a", "<>", "b", "</div>", "<|", "<x y>"};
    const std::string path = write_pflash_bpe_tokenizer_fixture(
        pieces, "", {"<|im_start|>", "<|im_end|>", "<pad>"}, {"<reserved>"});
    Tokenizer tok;
    TEST_ASSERT(tok.load_from_gguf(path.c_str()));
    unlink(path.c_str());
    std::vector<int32_t> ids = {tok.bos_id(), tok.token_to_id("<pad>")};
    for (const auto & piece : pieces) ids.push_back(tok.token_to_id(test_gpt2_encode(piece)));
    ids.push_back(tok.token_to_id("<reserved>"));
    ids.push_back(tok.eos_id());

    for (auto format : {ApiFormat::OPENAI_CHAT, ApiFormat::ANTHROPIC, ApiFormat::RESPONSES}) {
        SseEmitter em(format, "markup", "test", 1, json::array(), nullptr);
        const auto counts = feed_non_streaming_tokens(ids, tok, em, 32, false);
        TEST_ASSERT_MSG(em.accumulated_text() == "<div>a<>b</div><|<x y>", em.accumulated_text());
        TEST_ASSERT(counts.content == (int) pieces.size());
    }

    // A stop can span the operator and the following token in a live reply.
    SseEmitter stream(ApiFormat::OPENAI_CHAT, "stop", "test", 1, json::array(), nullptr, {"<>b"});
    stream.emit_start();
    for (int32_t id : ids) {
        std::string piece;
        if (classify_generated_token(tok, stream, id, piece) == TokenDelivery::kSkip) continue;
        stream.emit_token(piece);
        if (stream.stop_hit()) break;
    }
    TEST_ASSERT(stream.stop_hit());
    TEST_ASSERT(stream.accumulated_text() == "<div>a");
}

// `<>`, `<?>` and `<()>` are single tokens in the Qwen, Muse, Laguna and NemoChonk
// vocabularies: without them a file a coding agent writes is another program.
TEST_CASE(ServerUnitFixture, test_generated_tool_call_arguments_keep_bracketed_operators) {
    std::string bytes = "\n";
    for (char c = ' '; c <= '~'; ++c) bytes += c;
    const std::vector<std::string> operators = {"<>", "<?>", "<()>"};
    const std::string path = write_pflash_bpe_tokenizer_fixture(
        operators, bytes, {"<|im_start|>", "<|im_end|>"}, {"<tool_call>", "</tool_call>"});
    Tokenizer tok;
    TEST_ASSERT(tok.load_from_gguf(path.c_str()));
    unlink(path.c_str());

    const std::string source = "fn main() -> Result<()> {}\nSELECT a<>b\nClass<?> c;";
    std::vector<int32_t> ids = tok.encode(
        "<tool_call>\n<function=write>\n<parameter=content>\n" + source +
        "\n</parameter>\n</function>\n</tool_call>");
    for (const auto & op : operators) {
        TEST_ASSERT(std::count(ids.begin(), ids.end(), tok.token_to_id(op)) == 1);
    }
    ids.push_back(tok.eos_id());

    const json tools = json::array({{{"type", "function"}, {"function", {
        {"name", "write"}, {"parameters", {{"type", "object"},
            {"properties", {{"content", {{"type", "string"}}}}}}}}}}});
    for (const bool stream : {false, true}) {
        SseEmitter em(ApiFormat::OPENAI_CHAT, "write", "test", 1, tools, nullptr);
        if (stream) {
            for (int32_t id : ids) {
                std::string piece;
                const TokenDelivery delivery = classify_generated_token(tok, em, id, piece);
                if (delivery != TokenDelivery::kSkip) em.emit_token(piece, delivery == TokenDelivery::kThinkTag);
            }
            em.emit_finish((int) ids.size(), nullptr, 512, true);
        } else {
            feed_non_streaming_tokens(ids, tok, em, 512, false);
        }
        TEST_ASSERT(em.tool_calls().size() == 1);
        const json arguments = json::parse(em.tool_calls().at(0).arguments);
        TEST_ASSERT_MSG(arguments.at("content") == source, arguments.dump());
    }
}

TEST_CASE(ServerUnitFixture,
        test_pflash_decoded_span_covers_bpe_merged_first_token) {
    const std::string content =
        "See docs.\n\nQuestion: What is the answer?\n Answer:";
    const std::string rendered = "<|im_start|>user\n" + content +
        "<|im_end|>\n<|im_start|>assistant\n";
    const std::string path = write_pflash_bpe_tokenizer_fixture(
        {"Question", ":", " What", "What", " is", " the", " answer", "?",
         "\n", "\n\n", " Answer", "user", "assistant", "See", " docs", "."},
        rendered + "What is the answer?");
    Tokenizer tok;
    TEST_ASSERT(tok.load_from_gguf(path.c_str()));

    const auto prompt = tok.encode(rendered);
    const std::string needle = "What is the answer?";
    // The standalone query encoding starts with a bare "What" token; the
    // prompt merged the preceding space into " What". The id-suffix matcher
    // therefore accepts a shortened window that misses the first word — the
    // regression this span mapping fixes.
    const auto query_ids = tok.encode(needle);
    const auto legacy = http_detail::find_pflash_query_window(
        prompt, query_ids, 64, -1, 0, /*anchored=*/false);
    TEST_ASSERT(legacy.valid());
    TEST_ASSERT(tok.decode({prompt.begin() + (legacy.end - legacy.tokens),
                            prompt.begin() + legacy.end}) != needle);

    const auto span = http_detail::pflash_decoded_text_span(
        tok, prompt, 0, (int) prompt.size(), needle);
    TEST_ASSERT(span.begin >= 0);
    const std::string covered = tok.decode(
        {prompt.begin() + span.begin, prompt.begin() + span.end});
    TEST_ASSERT(covered.find(needle) != std::string::npos);
    TEST_ASSERT(span.end == legacy.end);
    TEST_ASSERT(span.begin == legacy.end - legacy.tokens - 1);
    unlink(path.c_str());
}

TEST_CASE(ServerUnitFixture,
        test_pflash_decoded_span_prefers_last_occurrence) {
    const std::string content =
        "Ask: What is up? Then again: What is up?";
    const std::string rendered = "<|im_start|>user\n" + content +
        "<|im_end|>\n";
    const std::string path = write_pflash_bpe_tokenizer_fixture(
        {"Ask", ":", " What", " is", " up", "?", " Then", " again",
         "user", "\n"},
        rendered + "What is up?");
    Tokenizer tok;
    TEST_ASSERT(tok.load_from_gguf(path.c_str()));

    const auto prompt = tok.encode(rendered);
    const std::string needle = "What is up?";
    const auto span = http_detail::pflash_decoded_text_span(
        tok, prompt, 0, (int) prompt.size(), needle);
    TEST_ASSERT(span.begin >= 0);
    const size_t last = rendered.rfind(needle);
    const auto tail = tok.encode(rendered.substr(0, last));
    // The needle's leading space merges into " What" in the prompt, but the
    // standalone-encoded prefix keeps it as its own " " token, so the merged
    // token sits at tail.size() - 1.
    TEST_ASSERT(span.begin == (int) tail.size() - 1);
    TEST_ASSERT(tok.decode({prompt.begin() + span.begin,
                            prompt.begin() + span.end})
                .find(needle) != std::string::npos);
    unlink(path.c_str());
}

TEST_CASE(ServerUnitFixture,
        test_pflash_decoded_span_handles_unicode_and_content_end) {
    const std::string content = "Discuss the café Über Alles? now";
    const std::string rendered = "<|im_start|>user\n" + content + "<|im_end|>\n";
    const std::string path = write_pflash_bpe_tokenizer_fixture(
        {"Discuss", " the", " café", "café", " Über", " Alles", "?", " now",
         "user", "\n"},
        rendered + "café Über Alles?");
    Tokenizer tok;
    TEST_ASSERT(tok.load_from_gguf(path.c_str()));

    const auto prompt = tok.encode(rendered);
    const std::string needle = "café Über Alles?";
    const auto span = http_detail::pflash_decoded_text_span(
        tok, prompt, 0, (int) prompt.size(), needle);
    TEST_ASSERT(span.begin >= 0);
    TEST_ASSERT(tok.decode({prompt.begin() + span.begin,
                            prompt.begin() + span.end})
                .find(needle) != std::string::npos);
    // A needle that never occurs maps to no span — callers must fail closed.
    const auto missing = http_detail::pflash_decoded_text_span(
        tok, prompt, 0, (int) prompt.size(), "never-present question");
    TEST_ASSERT(missing.begin < 0);
    // An empty needle and an empty range are invalid rather than a
    // degenerate zero-width span.
    TEST_ASSERT(http_detail::pflash_decoded_text_span(
        tok, prompt, 0, (int) prompt.size(), "").begin < 0);
    TEST_ASSERT(http_detail::pflash_decoded_text_span(
        tok, prompt, 4, 4, needle).begin < 0);
    unlink(path.c_str());
}

TEST_CASE(ServerUnitFixture, test_pflash_required_parses_string_arrays) {
    TEST_ASSERT(parse_pflash_required_from_body({}).empty());
    TEST_ASSERT(parse_pflash_required_from_body(
        {{"pflash_required", "not-an-array"}}).empty());
    const auto top = parse_pflash_required_from_body(
        {{"pflash_required",
          {"answer briefly.", "Question:", 7, nullptr}}});
    TEST_ASSERT(top.size() == 2);
    TEST_ASSERT(top[0] == "answer briefly.");
    const auto nested = parse_pflash_required_from_body(
        {{"extra_body", {{"pflash_required", {"keep me"}}}}});
    TEST_ASSERT(nested.size() == 1 && nested[0] == "keep me");
    // extra_body wins over the top-level field, like session_id.
    const auto both = parse_pflash_required_from_body(
        {{"pflash_required", {"outer"}},
         {"extra_body", {{"pflash_required", {"inner"}}}}});
    TEST_ASSERT(both.size() == 1 && both[0] == "inner");
}

TEST_CASE(ServerUnitFixture, test_pflash_instruction_plan_covers_tools_and_late_developer_roles) {
    const std::vector<ChatMessage> messages{
        {"system", "system instruction", ""},
        {"developer", "leading developer instruction", ""},
        {"user", "document text", ""},
        {"assistant", "prior answer", ""},
        {"developer", "late developer instruction", ""},
        {"tool", "tool result is history", "call-1"},
        {"user", "latest query", ""},
    };
    const auto plan = http_detail::plan_pflash_instruction_messages(messages);

    TEST_ASSERT(plan.instruction_messages ==
                std::vector<size_t>({0, 1, 4}));

    // Blank system and developer messages are no instructions.
    const std::vector<ChatMessage> blank{
        {"system", "", ""},
        {"developer", " \n ", ""},
        {"user", "plain query", ""},
    };
    TEST_ASSERT(http_detail::plan_pflash_instruction_messages(blank).instruction_messages.empty());
}

TEST_CASE(ServerUnitFixture, test_pflash_instruction_spans_are_canonicalized) {
    const auto spans = http_detail::canonicalize_pflash_token_spans(
        {{12, 20}, {0, 4}, {3, 8}, {20, 24}});
    TEST_ASSERT(spans == std::vector<PFlashTokenSpan>({{0, 8}, {12, 24}}));
}

TEST_CASE(ServerUnitFixture, test_codec_layout_marks_messages_and_tools) {
    // PFlash pins the instructions and tools and scores each message from
    // these spans: each must hold its message, the tools' must hold them.
    const std::string tools =
        R"([{"type":"function","function":{"name":"lookup_weather","parameters":{}}}])";
    std::vector<ChatMessage> messages{
        {"system", "keep this rule", ""},
        {"user", "find weather\n", ""},
        {"assistant", "", ""},
        {"tool", "sunny", "call_1"},
        {"developer", std::string(180, 'd'), ""},
        {"user", "latest query", ""},
    };
    messages[2].tool_calls = {{"call_1", "lookup_weather", json::object()}};
    for (const char * name : {"qwen3.5", "qwen3.8", "deepseek4", "deepseek4.1"}) {
        const RenderedPrompt prompt = codec_layout(name, messages, tools);
        const bool qwen = std::string(name).rfind("qwen", 0) == 0;
        TEST_ASSERT_MSG(prompt.messages.size() == messages.size(), name);
        // Contents as rendered: Qwen strips them, as its template does.
        TEST_ASSERT_MSG(span_text(prompt, prompt.messages[0].content) == "keep this rule", name);
        TEST_ASSERT_MSG(span_text(prompt, prompt.messages[1].content) == (qwen ? "find weather" : "find weather\n"),
                        name);
        TEST_ASSERT_MSG(span_text(prompt, prompt.messages[3].content) == "sunny", name);
        TEST_ASSERT_MSG(span_text(prompt, prompt.messages[5].content) == "latest query", name);
        // The turns follow one another; each holds its content.
        size_t at = 0;
        for (size_t i = 0; i < messages.size(); ++i) {
            const auto & layout = prompt.messages[i];
            TEST_ASSERT_MSG(layout.turn.valid() && layout.turn.begin >= at, name);
            if (layout.content.valid()) {
                TEST_ASSERT_MSG(layout.turn.begin <= layout.content.begin &&
                                layout.content.end <= layout.turn.end, name);
            }
            at = layout.turn.end;
        }
        const std::string tool_text = span_text(prompt, prompt.tools);
        TEST_ASSERT_MSG(tool_text.find("lookup_weather") != std::string::npos, name);
        TEST_ASSERT_MSG(tool_text.find("keep this rule") == std::string::npos, name);
        TEST_ASSERT_MSG(tool_text.find("find weather") == std::string::npos, name);
        if (qwen) {
            // The system turn is the tools' part and the system message's.
            TEST_ASSERT_MSG(tool_text.rfind("<|im_start|>system\n", 0) == 0, name);
            TEST_ASSERT_MSG(span_text(prompt, prompt.messages[0].turn) == "\n\nkeep this rule<|im_end|>\n", name);
            TEST_ASSERT_MSG(prompt.tools.end == prompt.messages[0].turn.begin, name);
            // A late developer message is a user turn of its own.
            TEST_ASSERT_MSG(span_text(prompt, prompt.messages[4].turn) ==
                                "<|im_start|>user\n" + messages[4].content + "<|im_end|>\n", name);
        }
    }
    // Without a system message, the tools hold their whole system turn.
    const std::vector<ChatMessage> plain{{"user", "find weather", ""}};
    const RenderedPrompt qwen = codec_layout("qwen3.5", plain, tools);
    TEST_ASSERT(span_text(qwen, qwen.tools).rfind("<|im_start|>system\n", 0) == 0);
    TEST_ASSERT(span_text(qwen, qwen.tools).size() > 11 &&
                span_text(qwen, qwen.tools).substr(span_text(qwen, qwen.tools).size() - 11) == "<|im_end|>\n");
    TEST_ASSERT(qwen.tools.end == qwen.messages[0].turn.begin);
    const RenderedPrompt ds = codec_layout("deepseek4", plain, tools);
    TEST_ASSERT(ds.tools.valid() && ds.tools.end == ds.messages[0].turn.begin);
}

// Remembers `turn` as message `index` generated after the messages before it,
// as the server does after a generation: keyed by that prompt's context.
namespace {
static void remember_turn(TurnMemory & memory, const std::string & codec_name, ChatCodecInput input,
                          size_t index, TurnMemory::Turn turn) {
    const std::vector<ChatMessage> & messages = *input.messages;
    const std::vector<ChatMessage> before(messages.begin(), messages.begin() + (std::ptrdiff_t) index);
    input.messages = &before;
    input.memory = nullptr;
    input.add_generation_prompt = true;
    RenderedPrompt prompt;
    std::string error;
    if (!make_chat_codec(codec_name)->render(input, prompt, error)) throw std::runtime_error(error);
    if (prompt.context.empty()) throw std::runtime_error("no generation context");
    turn.context = prompt.context;
    // generated_turn sets it; in these turns the text's "</think>" is the token.
    if (turn.think_end == std::string::npos) turn.think_end = turn.text.find("</think>");
    memory.remember(messages[index], std::move(turn));
}
}  // namespace

// Two remembered turns with the same text but different tokens (which
// "</think>" is the token) make different prompts for the turns after them.
TEST_CASE(ServerUnitFixture, test_turn_memory_key_holds_remembered_tokens) {
    std::vector<ChatMessage> messages = {{"user", "q"}, {"assistant", "Done."}, {"user", "next"}};
    ChatCodecInput input;
    input.messages = &messages;
    input.enable_thinking = true;
    std::string contexts[2];
    for (int i = 0; i < 2; ++i) {
        TurnMemory memory;
        TurnMemory::Turn turn;
        turn.text = "assistant\n<think>\nx </think> y\n</think>\n\nDone.";
        turn.tokens = {1, 2, i == 0 ? 3 : 4};  // stand-ins: the same text, other tokens
        turn.reasoning = "x </think> y";
        turn.think_end = turn.text.rfind("</think>");
        remember_turn(memory, "qwen3.8", input, 1, turn);
        input.memory = &memory;
        RenderedPrompt prompt;
        std::string error;
        TEST_ASSERT_MSG(make_chat_codec("qwen3.8")->render(input, prompt, error), error);
        TEST_ASSERT(std::any_of(prompt.pieces.begin(), prompt.pieces.end(),
                                [](const PromptPiece & piece) { return !piece.ids.empty(); }));
        contexts[i] = prompt.context;
        input.memory = nullptr;
    }
    TEST_ASSERT(contexts[0] != contexts[1]);
}

// A remembered turn stands in the prompt as generated; its content span is the
// client's content in it, not its reasoning, calls or role line.
TEST_CASE(ServerUnitFixture, test_codec_layout_content_span_of_a_remembered_turn) {
    struct Case { const char * codec; std::string generated; };
    for (const Case & c : {Case{"qwen3.8", "assistant\n<think>\nPlan answer.\n</think>\n\nAnswer."},
                           Case{"deepseek4.1", "Plan answer.</think>\n\nAnswer."}}) {
        std::vector<ChatMessage> messages{{"user", "question", ""}, {"assistant", "Answer.", ""},
                                          {"user", "next", ""}};
        const auto codec = make_chat_codec(c.codec);
        const nlohmann::ordered_json tools;
        TurnMemory memory;
        ChatCodecInput input;
        input.messages = &messages;
        input.tools = &tools;
        input.enable_thinking = true;
        input.preserve_thinking = 1;
        TurnMemory::Turn turn;
        turn.text = c.generated;
        turn.tokens = {1};
        turn.reasoning = "Plan answer.";
        turn.thinking = true;
        remember_turn(memory, c.codec, input, 1, turn);
        input.memory = &memory;
        RenderedPrompt prompt;
        std::string error;
        TEST_ASSERT_MSG(codec->render(input, prompt, error), error);
        TEST_ASSERT_MSG(prompt.text().find(c.generated) != std::string::npos, c.codec);
        TEST_ASSERT_MSG(span_text(prompt, prompt.messages[1].content) == "Answer.", c.codec);
        // A tool-only turn has no content in it.
        messages[1].content.clear();
        messages[1].tool_calls = {{"call_1", "read", json::object()}};
        turn.text = c.generated.substr(0, c.generated.find("Answer.")) + "<calls>";
        remember_turn(memory, c.codec, input, 1, turn);
        TEST_ASSERT_MSG(codec->render(input, prompt, error), error);
        TEST_ASSERT_MSG(prompt.text().find(turn.text) != std::string::npos, c.codec);
        TEST_ASSERT_MSG(span_text(prompt, prompt.messages[1].content).empty(), c.codec);
    }
    // A DeepSeek turn generated without thinking holds no reasoning: "</think>"
    // in its calls is not where the content ends.
    std::vector<ChatMessage> messages{{"user", "question", ""}, {"assistant", "Checking.", ""},
                                      {"user", "next", ""}};
    messages[1].tool_calls = {{"call_1", "note", nlohmann::ordered_json{{"text", "</think>"}}}};
    const nlohmann::ordered_json tools;
    TurnMemory memory;
    ChatCodecInput input;
    input.messages = &messages;
    input.tools = &tools;
    TurnMemory::Turn turn;
    turn.text = "Checking.\n\n<calls>\"</think>\"</calls>";
    turn.tokens = {1};
    remember_turn(memory, "deepseek4.1", input, 1, turn);
    input.memory = &memory;
    RenderedPrompt prompt;
    std::string error;
    TEST_ASSERT_MSG(make_chat_codec("deepseek4.1")->render(input, prompt, error), error);
    TEST_ASSERT_MSG(prompt.text().find(turn.text) != std::string::npos, prompt.text());
    TEST_ASSERT_MSG(span_text(prompt, prompt.messages[1].content) == "Checking.", prompt.text());
}

// Turn memory gives a turn back only after the prompt it was generated from:
// another conversation with the same assistant turn, or this one edited before
// the turn, renders the turn as sent and never sees its reasoning.
TEST_CASE(ServerUnitFixture, test_turn_memory_is_scoped_to_its_conversation) {
    for (const char * name : {"qwen3.8", "qwen3.5", "deepseek4.1", "deepseek4"}) {
        const bool qwen = std::string(name).rfind("qwen", 0) == 0;
        const std::string generated = qwen ? "assistant\n<think>\nSECRET plan.\n</think>\n\nDone."
                                           : "SECRET plan.</think>Done.";
        std::vector<ChatMessage> mine{{"system", "rules", ""}, {"user", "my question", ""},
                                      {"assistant", "Done.", ""}, {"user", "next", ""}};
        const nlohmann::ordered_json tools;
        TurnMemory memory;
        ChatCodecInput input;
        input.messages = &mine;
        input.tools = &tools;
        input.enable_thinking = true;
        input.preserve_thinking = 1;
        TurnMemory::Turn turn;
        turn.text = generated;
        turn.tokens = {1};
        turn.reasoning = "SECRET plan.";
        turn.thinking = true;
        remember_turn(memory, name, input, 2, turn);
        input.memory = &memory;
        const auto codec = make_chat_codec(name);
        const auto render = [&](const std::vector<ChatMessage> & messages) {
            ChatCodecInput with = input;
            with.messages = &messages;
            RenderedPrompt prompt;
            std::string error;
            if (!codec->render(with, prompt, error)) throw std::runtime_error(error);
            return prompt.text();
        };
        TEST_ASSERT_MSG(render(mine).find("SECRET") != std::string::npos, name);
        auto theirs = mine;
        theirs[1].content = "their question";
        TEST_ASSERT_MSG(render(theirs).find("SECRET") == std::string::npos, name);
        auto edited = mine;
        edited[0].content = "other rules";
        TEST_ASSERT_MSG(render(edited).find("SECRET") == std::string::npos, name);

        // A message that spells the turn markers renders the same text as the
        // turns it spells, but is not them.
        std::vector<ChatMessage> two{{"system", "rules", ""}, {"user", "A", ""}, {"assistant", "X", ""},
                                     {"user", "B", ""}, {"assistant", "Done.", ""}, {"user", "next", ""}};
        TurnMemory split_memory;
        ChatCodecInput split = input;
        const auto render_with = [&](const std::vector<ChatMessage> & messages, TurnMemory * with_memory,
                                     bool generation = true) {
            ChatCodecInput with = split;
            with.messages = &messages;
            with.memory = with_memory;
            with.add_generation_prompt = generation;
            RenderedPrompt prompt;
            std::string error;
            if (!codec->render(with, prompt, error)) throw std::runtime_error(error);
            return prompt.text();
        };
        // One user message holding the text from "A" to "B", turn markers included.
        const std::string open_user = qwen ? "<|im_start|>user\n" : "<｜User｜>";
        const std::string upto_b =
            render_with(std::vector<ChatMessage>(two.begin(), two.begin() + 4), nullptr, false);
        const size_t from = upto_b.find(open_user) + open_user.size();
        const std::vector<ChatMessage> spelled{
            {"system", "rules", ""}, {"user", upto_b.substr(from, upto_b.rfind('B') + 1 - from), ""},
            {"assistant", "Done.", ""}, {"user", "next", ""}};
        split.messages = &two;
        remember_turn(split_memory, name, split, 4, turn);
        TEST_ASSERT_MSG(render_with(two, nullptr) == render_with(spelled, nullptr), name);
        TEST_ASSERT_MSG(render_with(two, &split_memory).find("SECRET") != std::string::npos, name);
        TEST_ASSERT_MSG(render_with(spelled, &split_memory).find("SECRET") == std::string::npos, name);
    }
}

// A final assistant message (prefill) is closed and the generation opens a new
// assistant turn, on DeepSeek as on Qwen.
TEST_CASE(ServerUnitFixture, test_codec_opens_a_turn_after_a_final_assistant) {
    const std::vector<ChatMessage> messages{{"user", "Hi", ""}, {"assistant", "Partial", ""}};
    const auto ends_with = [](const std::string & text, const std::string & suffix) {
        return text.size() >= suffix.size() && text.compare(text.size() - suffix.size(), suffix.size(), suffix) == 0;
    };
    for (const char * name : {"deepseek4", "deepseek4.1"}) {
        const std::string text = codec_layout(name, messages).text();
        TEST_ASSERT_MSG(ends_with(text, "Partial<｜end▁of▁sentence｜><｜Assistant｜></think>"), text);
    }
    const std::string qwen = codec_layout("qwen3.8", messages).text();
    TEST_ASSERT_MSG(ends_with(qwen, "Partial<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n") ||
                        ends_with(qwen, "Partial<|im_end|>\n<|im_start|>assistant\n"),
                    qwen);
}

TEST_CASE(ServerUnitFixture, test_codec_without_messages_is_an_error) {
    for (const auto & name : chat_codec_names()) {
        const auto codec = make_chat_codec(name);
        ChatCodecInput input;  // no messages
        RenderedPrompt prompt;
        std::string error;
        TEST_ASSERT_MSG(!codec->render(input, prompt, error) && !error.empty(), name);
    }
}

TEST_CASE(ServerUnitFixture, test_sha256_takes_empty_updates) {
    Sha256 hash;
    hash.update("ab");
    hash.update(std::string_view());  // null data
    hash.update("c");
    TEST_ASSERT(hash.hex() == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
}

// Responses items with no form in the template (a replayed reasoning item, an
// item reference) are left out, not read as empty user messages.
TEST_CASE(ServerUnitFixture, test_normalize_responses_skips_other_items) {
    ToolMemory tool_memory;
    const json input = json::array({
        {{"type", "message"}, {"role", "user"}, {"content", "go"}},
        {{"type", "reasoning"}, {"id", "rs_1"}, {"summary", json::array()}},
        {{"type", "message"}, {"role", "assistant"}, {"content", "Done."}},
        {{"type", "item_reference"}, {"id", "msg_0"}},
        {{"type", "message"}, {"role", "user"}, {"content", "thanks"}},
    });
    const auto chat = normalize_chat_messages(input, ApiFormat::RESPONSES, tool_memory);
    TEST_ASSERT(chat.size() == 3);
    if (chat.size() == 3) {
        TEST_ASSERT(chat[0].role == "user" && chat[0].content == "go");
        TEST_ASSERT(chat[1].role == "assistant" && chat[1].content == "Done.");
        TEST_ASSERT(chat[2].role == "user" && chat[2].content == "thanks");
    }
}

// Anthropic thinking blocks are the turn's reasoning as the client sent it, so
// an edit to them counts; tool_use input keeps the client's key order.
TEST_CASE(ServerUnitFixture, test_normalize_anthropic_thinking_and_input_order) {
    ToolMemory tool_memory;
    const std::string body = R"({"messages":[
        {"role":"user","content":"go"},
        {"role":"assistant","content":[
            {"type":"thinking","thinking":"Edited plan.","signature":""},
            {"type":"text","text":"Reading."},
            {"type":"tool_use","id":"toolu_1","name":"Read","input":{"z":1,"a":{"y":2,"b":3}}}]},
        {"role":"assistant","content":[{"type":"text","text":"No thinking sent."}]},
        {"role":"assistant","content":[{"type":"redacted_thinking","data":"x"},{"type":"text","text":"Redacted."}]}]})";
    json messages = json::parse(body)["messages"];
    messages.insert(messages.begin(), json{{"role", "system"}, {"content", "rules"}});
    keep_anthropic_input_order(nlohmann::ordered_json::parse(body)["messages"], messages);
    const auto chat = normalize_chat_messages(messages, ApiFormat::ANTHROPIC, tool_memory, false);
    TEST_ASSERT(chat.size() == 5);
    if (chat.size() != 5) return;
    TEST_ASSERT(chat[2].reasoning_sent && chat[2].reasoning_content == "Edited plan.");
    TEST_ASSERT(chat[2].content == "Reading.");
    TEST_ASSERT(chat[2].tool_calls.size() == 1);
    if (chat[2].tool_calls.size() == 1) {
        TEST_ASSERT_MSG(chat[2].tool_calls[0].arguments.dump() == R"({"z":1,"a":{"y":2,"b":3}})",
                        chat[2].tool_calls[0].arguments.dump());
    }
    TEST_ASSERT(!chat[3].reasoning_sent);
    // Redacted thinking is reasoning the client sent, unreadable: never the remembered one.
    TEST_ASSERT(chat[4].reasoning_sent && chat[4].reasoning_content.empty());
}

namespace {
struct AgentClientRequest { const char * name; const char * path; const char * body; };
}  // namespace

namespace {
const AgentClientRequest kAgentClientRequests[] = {
#include "../pflash/fixtures/agent_client_requests.inc"
};
}  // namespace

TEST_CASE(ServerUnitFixture, test_real_agent_client_requests_render_every_tool_call) {
    // Hermes Agent (chat completions) and Pi (chat completions and Responses)
    // replay their tool history in their own formats; every call must reach
    // the rendered prompt (tool memory empty: these calls were not generated here),
    // every tool result must become a tool message, the system prompt first.
    for (const auto & r : kAgentClientRequests) {
        const json body = json::parse(r.body);
        const bool responses = std::string(r.path) == "/v1/responses";
        const json & messages = responses ? body["input"] : body["messages"];
        ToolMemory tool_memory;
        const auto chat = normalize_chat_messages(
            messages, responses ? ApiFormat::RESPONSES : ApiFormat::OPENAI_CHAT, tool_memory);
        TEST_ASSERT(!chat.empty());
        TEST_ASSERT(chat[0].role == "system");
        std::vector<std::pair<std::string, json>> calls;
        size_t results = 0;
        for (const auto & m : messages) {
            if (responses) {
                const std::string type = m.value("type", "message");
                if (type == "function_call") {
                    calls.push_back({m.value("name", ""), json::parse(m.value("arguments", "{}"))});
                } else if (type == "function_call_output") {
                    ++results;
                }
            } else {
                if (m.value("role", "") == "tool") ++results;
                if (m.contains("tool_calls") && m["tool_calls"].is_array()) {
                    for (const auto & tc : m["tool_calls"]) {
                        calls.push_back({tc["function"].value("name", ""),
                                         json::parse(tc["function"].value("arguments", "{}"))});
                    }
                }
            }
        }
        TEST_ASSERT(!calls.empty());
        size_t tool_messages = 0;
        for (const auto & m : chat) {
            if (m.role == "tool") ++tool_messages;
        }
        TEST_ASSERT(tool_messages == results);
        const std::string rendered = codec_text("qwen3.5", chat, true, false);
        for (const auto & [name, args] : calls) {
            TEST_ASSERT(rendered.find("<function=" + name + ">") != std::string::npos);
            for (const auto & [key, value] : args.items()) {
                const std::string v = value.is_string() ? value.get<std::string>() : value.dump();
                TEST_ASSERT(rendered.find("<parameter=" + key + ">\n" + v + "\n</parameter>") !=
                            std::string::npos);
            }
        }
    }
}

TEST_CASE(ServerUnitFixture, test_pflash_responses_string_tails_only_raw_content) {
    ToolMemory tool_memory;
    const auto normalized = normalize_chat_messages(
        json("raw completion input"), ApiFormat::RESPONSES, tool_memory);
    TEST_ASSERT(normalized.size() == 1);
    TEST_ASSERT(normalized[0].role == "user");
    TEST_ASSERT(normalized[0].content == "raw completion input");

    const std::vector<int32_t> rendered{
        1, 2, 10, 11, 12, 13, 14, 200, 201,
    };
    const auto window = http_detail::pflash_tail_query_window(
        rendered, 128, /*query_end=*/7, /*query_begin=*/2);
    TEST_ASSERT(window.valid());
    TEST_ASSERT(window.end == 7);
    TEST_ASSERT(window.tokens == 5);
    TEST_ASSERT(window.end - window.tokens == 2);
}

TEST_CASE(ServerUnitFixture, test_compress_result_fails_closed_on_empty_ids) {
    const auto failed = ModelBackend::CompressResult::from_compressed_ids({});
    const auto succeeded =
        ModelBackend::CompressResult::from_compressed_ids({11, 12});

    TEST_ASSERT(!failed.ok);
    TEST_ASSERT(failed.compressed_ids.empty());
    TEST_ASSERT(succeeded.ok);
    TEST_ASSERT(succeeded.compressed_ids == std::vector<int32_t>({11, 12}));
    const ModelBackend::CompressResult none;  // how production builds one
    TEST_ASSERT(!none.ok && none.compressed_ids.empty());
}

TEST_CASE(ServerUnitFixture, test_pflash_tail_query_window) {
    const auto empty = http_detail::pflash_tail_query_window({}, 128);
    TEST_ASSERT(!empty.valid());

    const std::vector<int32_t> short_prompt{1, 2, 3};
    const auto short_tail =
        http_detail::pflash_tail_query_window(short_prompt, 128);
    TEST_ASSERT(short_tail.valid());
    TEST_ASSERT(short_tail.end == 3);
    TEST_ASSERT(short_tail.tokens == 3);

    std::vector<int32_t> long_prompt(200);
    const auto capped_tail =
        http_detail::pflash_tail_query_window(long_prompt, 128);
    TEST_ASSERT(capped_tail.valid());
    TEST_ASSERT(capped_tail.end == 200);
    TEST_ASSERT(capped_tail.tokens == 128);
    const auto bounded_tail =
        http_detail::pflash_tail_query_window(long_prompt, 128, 150);
    TEST_ASSERT(bounded_tail.valid());
    TEST_ASSERT(bounded_tail.end == 150);
    TEST_ASSERT(bounded_tail.tokens == 128);
    TEST_ASSERT(!http_detail::pflash_tail_query_window(long_prompt, 0).valid());
    TEST_ASSERT(!http_detail::pflash_tail_query_window(long_prompt, 128, 0).valid());
    TEST_ASSERT(!http_detail::pflash_tail_query_window(long_prompt, 128, 201).valid());
}

// Renders ``messages`` with the server's own chat template and returns the
// chat-query turn the scorer would use, decoded as {header, content}.
namespace {
struct PflashRenderedQueryTurn {
    bool valid = false;
    bool later_turns = false;
    std::string family;
    std::string header;
    std::string content;
    std::string after;
    std::string closing;      // content end .. turn end
    std::string generation;   // generation prompt .. prompt end
    std::vector<std::string> roles;
};
}  // namespace

namespace {
static PflashRenderedQueryTurn pflash_rendered_query_turn(
        const std::vector<ChatMessage> & messages,
        const std::string & renderer,
        bool thinking,
        const std::vector<std::string> & control_tokens) {
    const std::string rendered = render_with(renderer, messages, /*add_generation_prompt=*/true, thinking);
    const std::string path = write_pflash_bpe_tokenizer_fixture(
        {"What", " is", " the", " answer", "?", "user", "assistant", "model",
         "system", "\n", "Sure", "."},
        rendered, control_tokens);
    Tokenizer tok;
    PflashRenderedQueryTurn out;
    if (!tok.load_from_gguf(path.c_str())) {
        unlink(path.c_str());
        return out;
    }
    const auto prompt = tok.encode(rendered);
    ChatMarkers markers;
    if (resolve_chat_markers(tok, markers)) {
        out.family = markers.family;
        const auto turn = http_detail::pflash_chat_query_turn(
            tok, markers, tok, prompt);
        out.valid = turn.valid();
        if (out.valid) {
            out.header = tok.decode({prompt.begin() + turn.role_begin,
                                     prompt.begin() + turn.content_begin});
            out.content = tok.decode({prompt.begin() + turn.content_begin,
                                      prompt.begin() + turn.content_end});
            out.after = tok.decode({prompt.begin() + turn.content_end,
                                    prompt.end()});
            out.closing = tok.decode({prompt.begin() + turn.content_end,
                                      prompt.begin() + turn.turn_end});
            out.generation = tok.decode(
                {prompt.begin() + turn.generation_begin, prompt.end()});
            out.later_turns = turn.later_turns;
            for (const auto & each : turn.turns) out.roles.push_back(each.role);
        }
    }
    unlink(path.c_str());
    return out;
}
}  // namespace

TEST_CASE(ServerUnitFixture,
        test_pflash_chat_query_turn_skips_rendered_generation_prompt) {
    // Every family's generation prompt carries a think/channel prefix after
    // the assistant marker; the query must still be the latest user turn.
    const std::vector<ChatMessage> messages{
        {"system", "You are helpful.", ""},
        {"user", "first turn", ""},
        {"assistant", "Sure.", ""},
        {"user", "What is the answer?", ""},
    };
    struct Family {
        std::string renderer;
        const char * name;
        std::vector<std::string> control_tokens;
        const char * header;
    };
    const std::vector<Family> families{
        {"qwen3.6", "qwen", {"<|im_start|>", "<|im_end|>"},
         "<|im_start|>user\n"},
        {"gemma4", "gemma", {"<|turn>", "<turn|>"},
         "<|turn>user\n"},
        {"deepseek4", "deepseek",
         {"<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>", "<｜User｜>",
          "<｜Assistant｜>"},
         "<｜User｜>"},
        {"inkling2", "inkling2",
         {"<|message_system|>", "<|message_user|>", "<|message_model|>",
          "<|message_tool|>", "<|content_text|>", "<|content_thinking|>",
          "<|content_xml|>", "<|content_invoke_tool_json|>", "<|end_message|>",
          "<|content_model_end_sampling|>"},
         "<|message_user|><|content_text|>"},
        {"laguna", "laguna",
         {"<system>", "</system>", "<user>", "</user>", "<assistant>",
          "</assistant>"},
         "<user>\n"},
    };
    for (const auto & family : families) {
        for (const bool thinking : {false, true}) {
            const auto turn = pflash_rendered_query_turn(
                messages, family.renderer, thinking, family.control_tokens);
            TEST_ASSERT_MSG(turn.family == family.name, family.name);
            TEST_ASSERT_MSG(turn.valid, family.name);
            TEST_ASSERT_MSG(turn.content == "What is the answer?",
                            std::string(family.name) + " thinking=" +
                                (thinking ? "1" : "0") + " content=[" +
                                turn.content + "]");
            TEST_ASSERT_MSG(turn.header == family.header,
                            std::string(family.name) + " header=[" +
                                turn.header + "]");
            // The rendered tail after the content is template machinery.
            TEST_ASSERT_MSG(turn.after.find("answer") == std::string::npos,
                            family.name);
            TEST_ASSERT_MSG(!turn.later_turns, family.name);
        }
    }
}

TEST_CASE(ServerUnitFixture,
        test_pflash_chat_query_turn_skips_tool_output_turns) {
    // Agent loop: tool results render inside user turns on Qwen and
    // DeepSeek. The query stays on the user's own latest turn.
    const std::vector<ChatMessage> messages{
        {"user", "What is the answer?", ""},
        {"assistant", "Sure.", ""},
        {"tool", "tool output here", "call-1"},
    };
    const auto qwen = pflash_rendered_query_turn(
        messages, "qwen3.6", false, {"<|im_start|>", "<|im_end|>"});
    TEST_ASSERT(qwen.valid);
    TEST_ASSERT_MSG(qwen.content == "What is the answer?", qwen.content);
    TEST_ASSERT(qwen.header == "<|im_start|>user\n");
    TEST_ASSERT(qwen.later_turns);
    TEST_ASSERT(qwen.roles == std::vector<std::string>({"user", "assistant", "tool"}));
    TEST_ASSERT_MSG(qwen.closing == "<|im_end|>", qwen.closing);
    TEST_ASSERT_MSG(qwen.generation == "<|im_start|>assistant\n<think>\n\n</think>\n\n",
                    qwen.generation);

    const auto deepseek = pflash_rendered_query_turn(
        messages, "deepseek4", true,
        {"<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>", "<｜User｜>",
         "<｜Assistant｜>"});
    TEST_ASSERT(deepseek.valid);
    TEST_ASSERT_MSG(deepseek.content == "What is the answer?",
                    deepseek.content);

    const auto inkling2 = pflash_rendered_query_turn(
        messages, "inkling2", true,
        {"<|message_system|>", "<|message_user|>", "<|message_model|>",
         "<|message_tool|>", "<|content_text|>", "<|content_thinking|>",
         "<|content_xml|>", "<|content_invoke_tool_json|>", "<|end_message|>",
         "<|content_model_end_sampling|>"});
    TEST_ASSERT(inkling2.valid);
    TEST_ASSERT(inkling2.family == "inkling2");
    TEST_ASSERT_MSG(inkling2.content == "What is the answer?", inkling2.content);
    TEST_ASSERT_MSG(inkling2.header == "<|message_user|><|content_text|>", inkling2.header);
    TEST_ASSERT(inkling2.later_turns);
    TEST_ASSERT(inkling2.roles == std::vector<std::string>({"system", "user", "model", "tool"}));
    TEST_ASSERT_MSG(inkling2.closing == "<|end_message|>", inkling2.closing);
    TEST_ASSERT_MSG(inkling2.generation.empty(), inkling2.generation);
}

TEST_CASE(ServerUnitFixture,
        test_pflash_chat_query_turn_muse_and_straddling_drafter_merge) {
    const std::string rendered =
        "<|start|>system<|message|>sys<|eot|>"
        "<|start|>user<|message|>q1<|eot|>"
        "<|start|>assistant to=user<|message|>a1<|eot|>"
        "<|start|>tool bash<|message|><tool_output>out</tool_output><|eot|>"
        "<|start|>user<|message|>latest<|eot|>"
        "<|start|>assistant";
    const std::string target_path = write_pflash_bpe_tokenizer_fixture(
        {"sys", "q1", "a1", "out", "latest", "system", "user", "assistant",
         "tool", " to", "=user", " bash", "<tool_output>", "</tool_output>"},
        rendered,
        {"<|start|>", "<|message|>", "<|eot|>", "<|eom|>"});
    // Drafter lacks Muse control tokens and merges "|>" + "<|" into "|><|"
    // across "<|eot|><|start|>".
    const std::string drafter_path = write_pflash_bpe_tokenizer_fixture(
        {"sys", "q1", "a1", "out", "latest", "system", "user", "assistant",
         "tool", " to", "=user", " bash"},
        rendered,
        {"<|im_start|>", "<|im_end|>"},
        {"|><|"});
    Tokenizer target_tok, drafter_tok;
    TEST_ASSERT(target_tok.load_from_gguf(target_path.c_str()));
    TEST_ASSERT(drafter_tok.load_from_gguf(drafter_path.c_str()));
    unlink(target_path.c_str());
    unlink(drafter_path.c_str());

    ChatMarkers markers;
    TEST_ASSERT(resolve_chat_markers(target_tok, markers));
    TEST_ASSERT(markers.family == "muse");

    const auto drafter_ids = drafter_tok.encode(rendered);
    bool saw_merge = false;
    for (int32_t id : drafter_ids) {
        if (drafter_tok.token_text(id) == "|><|") saw_merge = true;
    }
    TEST_ASSERT_MSG(saw_merge, "expected drafter fixture to emit |><| merge");

    const auto turn = http_detail::pflash_chat_query_turn(
        target_tok, markers, drafter_tok, drafter_ids);
    TEST_ASSERT(turn.valid());
    const size_t expected_gen_byte = rendered.rfind("<|start|>assistant");
    TEST_ASSERT(expected_gen_byte != std::string::npos);
    TEST_ASSERT_MSG(turn.generation_byte == expected_gen_byte,
                    "generation_byte=" + std::to_string(turn.generation_byte) +
                        " expected=" + std::to_string(expected_gen_byte));
    TEST_ASSERT(!turn.later_turns);
    TEST_ASSERT(turn.query_turn == 4);
    std::vector<std::string> roles;
    for (const auto & t : turn.turns) roles.push_back(t.role);
    TEST_ASSERT(roles == std::vector<std::string>({"system", "user", "assistant", "tool", "user"}));
    TEST_ASSERT_MSG(
        drafter_tok.decode({drafter_ids.begin() + turn.content_begin,
                            drafter_ids.begin() + turn.content_end}) == "latest",
        drafter_tok.decode({drafter_ids.begin() + turn.content_begin,
                            drafter_ids.begin() + turn.content_end}));
    // Confirm generation_begin itself lands on the straddling "|><|" token
    // while generation_byte points cleanly to "<|start|>assistant".
    TEST_ASSERT(turn.generation_begin >= 0 && turn.generation_begin < (int) drafter_ids.size());
    TEST_ASSERT(drafter_tok.token_text(drafter_ids[(size_t) turn.generation_begin]) == "|><|");
}

TEST_CASE(ServerUnitFixture,
        test_pflash_chat_query_turn_mistral_implicit_assistant_and_closed_tail) {
    const std::string rendered =
        "[SYSTEM_PROMPT]sys[/SYSTEM_PROMPT]"
        "[INST]q1[/INST]a1</s>"
        "[TOOL_RESULTS]t1[/TOOL_RESULTS]"
        "[INST]q2[/INST]";
    const std::string path = write_pflash_bpe_tokenizer_fixture(
        {"sys", "q1", "a1", "t1", "q2"},
        rendered,
        {"[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]", "[INST]", "[/INST]",
         "</s>", "[TOOL_RESULTS]", "[/TOOL_RESULTS]"});
    Tokenizer tok;
    TEST_ASSERT(tok.load_from_gguf(path.c_str()));
    unlink(path.c_str());

    ChatMarkers markers;
    TEST_ASSERT(resolve_chat_markers(tok, markers));
    TEST_ASSERT(markers.family == "mistral");

    const auto prompt = tok.encode(rendered);
    const auto turn = http_detail::pflash_chat_query_turn(
        tok, markers, tok, prompt);
    TEST_ASSERT(turn.valid());
    TEST_ASSERT(!turn.later_turns);
    std::vector<std::string> roles;
    for (const auto & t : turn.turns) roles.push_back(t.role);
    TEST_ASSERT(roles == std::vector<std::string>({"system", "user", "assistant", "tool", "user"}));
    TEST_ASSERT(turn.query_turn == 4);
    TEST_ASSERT(tok.decode({prompt.begin() + turn.content_begin,
                            prompt.begin() + turn.content_end}) == "q2");
    TEST_ASSERT(tok.decode({prompt.begin() + turn.turns[2].content_begin,
                            prompt.begin() + turn.turns[2].content_end}) == "a1");
    TEST_ASSERT(turn.generation_begin == (int) prompt.size());
    TEST_ASSERT(turn.generation_byte == rendered.size());
    TEST_ASSERT(turn.ends_at_closed_turn((int) prompt.size()));
}

TEST_CASE(ServerUnitFixture,
        test_pflash_chat_query_turn_falls_back_without_user_turn) {
    // The codecs refuse a conversation with no user turn, as the official
    // templates do, but a Jinja template may render one: the query turn is
    // then the last turn before the generation prompt.
    const std::string rendered =
        "<|im_start|>system\nYou are helpful.<|im_end|>\n<|im_start|>assistant\n";
    const std::string path = write_pflash_bpe_tokenizer_fixture(
        {"You", " are", " helpful", ".", "system", "assistant", "\n"}, rendered);
    Tokenizer tok;
    TEST_ASSERT(tok.load_from_gguf(path.c_str()));
    unlink(path.c_str());
    const auto prompt = tok.encode(rendered);
    ChatMarkers markers;
    TEST_ASSERT(resolve_chat_markers(tok, markers));
    const auto turn = http_detail::pflash_chat_query_turn(tok, markers, tok, prompt);
    TEST_ASSERT(turn.valid());
    TEST_ASSERT(tok.decode({prompt.begin() + turn.content_begin, prompt.begin() + turn.content_end}) ==
                "You are helpful.");
    TEST_ASSERT(tok.decode({prompt.begin() + turn.role_begin, prompt.begin() + turn.content_begin}) ==
                "<|im_start|>system\n");
}

TEST_CASE(ServerUnitFixture,
        test_pflash_chat_query_turn_open_tail_runs_to_prompt_end) {
    const std::string rendered = "<|im_start|>user\nhello there";
    const std::string path = write_pflash_bpe_tokenizer_fixture(
        {"hello", " there", "user", "\n"}, rendered);
    Tokenizer tok;
    TEST_ASSERT(tok.load_from_gguf(path.c_str()));

    const auto prompt = tok.encode(rendered);
    ChatMarkers markers;
    TEST_ASSERT(resolve_chat_markers(tok, markers));
    const auto span = http_detail::pflash_chat_query_turn(
        tok, markers, tok, prompt);
    TEST_ASSERT(span.valid());
    TEST_ASSERT(span.content_end == (int) prompt.size());
    TEST_ASSERT(tok.decode({prompt.begin() + span.content_begin,
                            prompt.begin() + span.content_end})
                == "hello there");
    unlink(path.c_str());
}

TEST_CASE(ServerUnitFixture,
        test_pflash_chat_query_turn_rejects_markerless_text) {
    const std::string rendered = "just some raw text, no chat markers";
    const std::string path = write_pflash_bpe_tokenizer_fixture(
        {"just", " some", " raw", " text"}, rendered);
    Tokenizer tok;
    TEST_ASSERT(tok.load_from_gguf(path.c_str()));

    const auto prompt = tok.encode(rendered);
    ChatMarkers markers;
    TEST_ASSERT(resolve_chat_markers(tok, markers));
    const auto span = http_detail::pflash_chat_query_turn(
        tok, markers, tok, prompt);
    TEST_ASSERT(!span.valid());
    unlink(path.c_str());
}

TEST_CASE(ServerUnitFixture, test_pflash_normalizes_multipart_latest_user_for_reverse_lookup) {
    ToolMemory tool_memory;
    const json messages = json::array({
        {{"role", "user"}, {"content", "older user"}},
        {{"role", "assistant"}, {"content", "assistant before latest"}},
        {{"role", "user"}, {"content", json::array({
            {{"type", "input_text"}, {"text", "input-"}},
            {{"type", "input_image"}, {"image_url", "ignored"}},
            {{"type", "text"}, {"text", "text"}}
        })}},
        {{"role", "assistant"}, {"content", "assistant after latest"}},
        {{"role", "tool"}, {"content", "tool after latest"}}
    });

    const auto normalized = normalize_chat_messages(
        messages, ApiFormat::OPENAI_CHAT, tool_memory);
    const auto latest_user = std::find_if(
        normalized.rbegin(), normalized.rend(),
        [](const ChatMessage & message) { return message.role == "user"; });
    TEST_ASSERT(latest_user != normalized.rend());
    if (latest_user != normalized.rend()) {
        TEST_ASSERT(latest_user->content == "input-text");
    }
}

TEST_CASE(ServerUnitFixture, test_timings_json_carries_pflash_details) {
    GenTimings timings;
    TEST_ASSERT(!build_timings_json(timings, 0).contains("pflash"));
    timings.pflash = {{"compress_ms", 12.5}, {"view", {{"mode", "continue"}}}};
    const auto out = build_timings_json(timings, 0);
    TEST_ASSERT(out["pflash"]["view"]["mode"] == "continue");
}

TEST_CASE(ServerUnitFixture, test_pflash_kept_tokens_follow_selector_chunks) {
    // 100 tokens in chunks of 10; query [80, 85); instruction span [3, 12)
    // touches chunks 0 and 1.
    const std::vector<PFlashTokenSpan> kept{{3, 12}};
    // Suffix structural: chunks 0, 1, 8, 9.
    TEST_ASSERT(http_detail::pflash_kept_tokens(100, 10, 80, 85, kept, true) == 40);
    // Suffix scored: only the query's chunk after it.
    TEST_ASSERT(http_detail::pflash_kept_tokens(100, 10, 80, 85, kept, false) == 30);
    TEST_ASSERT(http_detail::pflash_kept_tokens(0, 10, 0, 0, kept, true) == 0);
}

TEST_CASE(ServerUnitFixture, test_pflash_effective_keep_ratio_spends_on_droppable) {
    // 1000 tokens, 400 kept, 5 %: budget 400 + 30 + 1 slack.
    TEST_ASSERT(std::abs(http_detail::pflash_effective_keep_ratio(
        1000, 400, 0.05) - 0.431) < 1e-12);
    // Nothing kept: the plain ratio plus the slack token.
    TEST_ASSERT(std::abs(http_detail::pflash_effective_keep_ratio(
        1000, 0, 0.05) - 0.051) < 1e-12);
    // Everything kept caps at 1.
    TEST_ASSERT(http_detail::pflash_effective_keep_ratio(1000, 1000, 0.05) == 1.0);
    // The floored budget never lands below the kept tokens.
    for (int kept = 0; kept <= 997; kept += 7) {
        const double ratio =
            http_detail::pflash_effective_keep_ratio(997, kept, 0.013);
        TEST_ASSERT((int) std::floor(997.0 * ratio) >= kept);
    }
}

TEST_CASE(ServerUnitFixture, test_pflash_has_tool_activity) {
    const json tools = json::array({{{"type", "function"},
        {"function", {{"name", "read_file"}}}}});
    const std::vector<ChatMessage> plain{
        {"system", "You are helpful.", ""}, {"user", "hi", ""},
        {"assistant", "Sure.", ""}, {"user", "and?", ""}};
    TEST_ASSERT(!http_detail::pflash_has_tool_activity(json(), plain));
    TEST_ASSERT(!http_detail::pflash_has_tool_activity(json::array(), plain));
    TEST_ASSERT(http_detail::pflash_has_tool_activity(tools, plain));
    auto with_result = plain;
    with_result.push_back({"tool", "output", "call-1"});
    TEST_ASSERT(http_detail::pflash_has_tool_activity(json(), with_result));
    auto with_call = plain;
    with_call[2].tool_calls.push_back({"call-1", "read_file", json::object()});
    TEST_ASSERT(http_detail::pflash_has_tool_activity(json(), with_call));
}

TEST_CASE(ServerUnitFixture, test_pflash_span_tokens_within_clips) {
    const std::vector<PFlashTokenSpan> spans{{0, 10}, {20, 30}, {40, 50}};
    TEST_ASSERT(http_detail::pflash_span_tokens_within(spans, 0, 100) == 30);
    TEST_ASSERT(http_detail::pflash_span_tokens_within(spans, 5, 25) == 10);
    TEST_ASSERT(http_detail::pflash_span_tokens_within(spans, 10, 20) == 0);
    TEST_ASSERT(http_detail::pflash_span_tokens_within(spans, 45, 45) == 0);
    TEST_ASSERT(http_detail::pflash_span_tokens_within({}, 0, 100) == 0);
}

TEST_CASE(ServerUnitFixture, test_pflash_complement_token_spans) {
    using V = std::vector<PFlashTokenSpan>;
    const auto c = http_detail::pflash_complement_token_spans(V{{10, 20}, {30, 40}}, 50);
    TEST_ASSERT(c.size() == 3);
    TEST_ASSERT(c[0].begin == 0 && c[0].end == 10);
    TEST_ASSERT(c[1].begin == 20 && c[1].end == 30);
    TEST_ASSERT(c[2].begin == 40 && c[2].end == 50);
    TEST_ASSERT(http_detail::pflash_complement_token_spans(V{}, 5).size() == 1);
    TEST_ASSERT(http_detail::pflash_complement_token_spans(V{{0, 5}}, 5).empty());
    const auto clipped = http_detail::pflash_complement_token_spans(V{{0, 3}, {4, 99}}, 10);
    TEST_ASSERT(clipped.size() == 1 && clipped[0].begin == 3 && clipped[0].end == 4);
}

TEST_CASE(ServerUnitFixture, test_pflash_query_mapping_rejects_weak_punctuation_match) {
    const std::vector<int32_t> query{10, 11, 12, 13, 14, 15, 16, 17};
    const std::vector<int32_t> rendered{1, 2, 15, 16, 17, 200, 201};
    TEST_ASSERT(!http_detail::find_pflash_query_window(rendered, query).valid());

    const std::vector<int32_t> short_query{30, 31, 32};
    const std::vector<int32_t> short_rendered{1, 30, 31, 32, 200};
    const auto short_window =
        http_detail::find_pflash_query_window(short_rendered, short_query);
    TEST_ASSERT(short_window.valid());
    TEST_ASSERT(short_window.tokens == 3);
    TEST_ASSERT(short_window.end == 4);
}

TEST_CASE(ServerUnitFixture, test_qwen35_pflash_rejects_missing_query_window) {
    DrafterContext ctx;
    ctx.loaded = true;
    const std::vector<int32_t> ids(16, 1);

    const auto compressed = drafter_score_and_compress(
        ctx, ids, 0.5f, /*chunk_size=*/32, /*n_lookahead=*/8,
        /*pool_kernel=*/13, /*score_query_end=*/-1);

    TEST_ASSERT(compressed.empty());
    TEST_ASSERT(std::string(luce_last_error()) ==
                "qwen35 scorer query window out of range");
}

TEST_CASE(ServerUnitFixture, test_daemon_io_external_cancellation_latches) {
    bool cancel = false;
    DaemonIO io;
    io.should_cancel = [&cancel]() { return cancel; };

    TEST_ASSERT(!io.is_cancelled());
    cancel = true;
    TEST_ASSERT(io.is_cancelled());
    cancel = false;
    TEST_ASSERT(io.is_cancelled());
}

#if !defined(_WIN32)
TEST_CASE(ServerUnitFixture, test_http_peer_socket_probe_preserves_half_close) {
    int sockets[2] = {-1, -1};
    TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sockets) == 0);
    TEST_ASSERT(http_detail::inspect_peer_socket(sockets[0]) ==
                http_detail::PeerSocketState::Connected);

    const char byte = 'x';
    TEST_ASSERT(write(sockets[1], &byte, 1) == 1);
    TEST_ASSERT(http_detail::inspect_peer_socket(sockets[0]) ==
                http_detail::PeerSocketState::Connected);

    char received = 0;
    TEST_ASSERT(read(sockets[0], &received, 1) == 1);
    TEST_ASSERT(received == byte);

    // Finishing the request direction must not cancel a response that the
    // peer is still reading.
    TEST_ASSERT(shutdown(sockets[1], SHUT_WR) == 0);
    TEST_ASSERT(http_detail::inspect_peer_socket(sockets[0]) ==
                http_detail::PeerSocketState::ReadClosed);
    const char response = 'y';
    TEST_ASSERT(write(sockets[0], &response, 1) == 1);
    TEST_ASSERT(read(sockets[1], &received, 1) == 1);
    TEST_ASSERT(received == response);

    const int closed_fd = sockets[0];
    close(closed_fd);
    sockets[0] = -1;
    TEST_ASSERT(http_detail::inspect_peer_socket(closed_fd) ==
                http_detail::PeerSocketState::Disconnected);
    close(sockets[1]);
}

TEST_CASE(ServerUnitFixture, test_http_heartbeat_never_waits_for_stalled_peer) {
    int sockets[2] = {-1, -1};
    TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sockets) == 0);
    TEST_ASSERT(fcntl(sockets[0], F_SETFL, O_NONBLOCK) == 0);
    const int sndbuf = 4096;
    TEST_ASSERT(setsockopt(sockets[0], SOL_SOCKET, SO_SNDBUF,
                           &sndbuf, sizeof(sndbuf)) == 0);

    const std::string fill(4096, 'x');
    ssize_t sent = 0;
    do {
        sent = send(sockets[0], fill.data(), fill.size(), MSG_NOSIGNAL);
    } while (sent > 0);
    TEST_ASSERT(sent < 0 && (errno == EAGAIN || errno == EWOULDBLOCK));

    const auto started = std::chrono::steady_clock::now();
    size_t heartbeat_offset = 0;
    TEST_ASSERT(http_detail::try_send_sse_heartbeat(
                    sockets[0], heartbeat_offset) ==
                http_detail::HeartbeatSendResult::Retry);
    TEST_ASSERT(heartbeat_offset < sizeof(": keep-alive\n\n") - 1);
    const auto elapsed = std::chrono::steady_clock::now() - started;
    TEST_ASSERT(elapsed < std::chrono::milliseconds(100));

    // Once the peer drains, retrying completes the same heartbeat rather than
    // treating temporary backpressure as a disconnect.
    char drained[8192];
    while (recv(sockets[1], drained, sizeof(drained), MSG_DONTWAIT) > 0) {}
    TEST_ASSERT(http_detail::try_send_sse_heartbeat(
                    sockets[0], heartbeat_offset) ==
                http_detail::HeartbeatSendResult::Complete);
    TEST_ASSERT(heartbeat_offset == 0);
    const std::string expected = ": keep-alive\n\n";
    TEST_ASSERT(recv(sockets[1], drained, sizeof(drained), 0) ==
                (ssize_t)expected.size());
    TEST_ASSERT(std::memcmp(drained, expected.data(), expected.size()) == 0);

    close(sockets[0]);
    close(sockets[1]);
}

#endif  // #if !defined(_WIN32)
TEST_CASE(ServerUnitFixture, test_http_sse_done_scanner_requires_terminal_line) {
    std::string partial_line;
    const std::string content =
        "data: {\"delta\":{\"content\":\"data: [DONE]\"}}\n\n";
    TEST_ASSERT(!http_detail::sse_chunk_has_done(
        partial_line, content.data(), content.size()));
    TEST_ASSERT(partial_line.empty());

    const std::string embedded_first =
        "data: {\"delta\":\"data: [DONE]";
    TEST_ASSERT(!http_detail::sse_chunk_has_done(
        partial_line, embedded_first.data(), embedded_first.size()));
    const std::string embedded_second = " still content\"}\n\n";
    TEST_ASSERT(!http_detail::sse_chunk_has_done(
        partial_line, embedded_second.data(), embedded_second.size()));
    TEST_ASSERT(partial_line.empty());

    const std::string first = "data: [DO";
    TEST_ASSERT(!http_detail::sse_chunk_has_done(
        partial_line, first.data(), first.size()));
    const std::string second = "NE]\r\n\r\n";
    TEST_ASSERT(http_detail::sse_chunk_has_done(
        partial_line, second.data(), second.size()));
    TEST_ASSERT(partial_line.empty());
}

TEST_CASE(ServerUnitFixture, test_qwen35_mrope_positions_axis_major) {
    std::vector<int32_t> standalone(4 * 5, -1);
    fill_qwen35_mrope_positions(
        standalone.data(), /*base_pos=*/7, /*n_tokens=*/5);
    const std::vector<int32_t> expected{
        7, 8, 9, 10, 11,
        7, 8, 9, 10, 11,
        7, 8, 9, 10, 11,
        0, 0, 0, 0, 0,
    };
    TEST_ASSERT(standalone == expected);

    constexpr int packed_tokens = 8;
    std::vector<int32_t> packed(4 * packed_tokens, -1);
    fill_qwen35_mrope_positions(
        packed.data(), packed_tokens, /*token_offset=*/2,
        /*base_pos=*/20, /*n_tokens=*/3);
    for (int axis = 0; axis < 4; ++axis) {
        for (int row = 0; row < packed_tokens; ++row) {
            const bool in_segment = row >= 2 && row < 5;
            const int expected_value = !in_segment
                ? -1
                : (axis < 3 ? 20 + row - 2 : 0);
            TEST_ASSERT(
                packed[(size_t)axis * packed_tokens + row] ==
                expected_value);
        }
    }
}

namespace {
static std::string qwen_read_probe_call(const std::string & eol) {
    return "<tool_call>" + eol
        + "<function=read_probe>" + eol
        + "<parameter=filePath>" + eol
        + "README.md" + eol
        + "</parameter>" + eol
        + "<parameter=limit>" + eol
        + "10" + eol
        + "</parameter>" + eol
        + "</function>" + eol
        + "</tool_call>";
}
}  // namespace

namespace {
static json optional_shell_tools() {
    json tools = shell_tools();
    tools[0]["input_schema"].erase("required");
    return tools;
}
}  // namespace

TEST_CASE(ServerUnitFixture, test_openai_stream_include_usage) {
    struct Case {
        json request;
        bool final_usage;
        bool null_usage_on_deltas;
    };
    const Case cases[] = {
        {json::object(), true, false},
        {{{"stream_options", nullptr}}, true, false},
        {{{"stream_options", {{"include_usage", false}}}}, false, false},
        {{{"stream_options", {{"include_usage", true}}}}, true, true},
    };
    const json response = {
        {"id", "test_id_001"}, {"created", 1}, {"model", "test-model"},
        {"choices", json::array({{
            {"message", {{"role", "assistant"}, {"content", "hello"}}},
            {"finish_reason", "stop"},
        }})},
        {"usage", {{"prompt_tokens", 10}, {"completion_tokens", 1}, {"total_tokens", 11}}},
    };

    for (const auto & c : cases) {
        const auto include_usage = openai_stream_include_usage(c.request);
        auto emitter = make_emitter(ApiFormat::OPENAI_CHAT);
        emitter.set_openai_stream_usage(include_usage);
        const std::string start = concat(emitter.emit_start());
        const std::string tokens = concat(emitter.emit_token("hello"));
        const std::string generated = start + tokens + concat(emitter.emit_finish(1));
        const std::string replayed = tool_checks::as_sse(response, include_usage);

        for (const auto & wire : {generated, replayed}) {
            size_t pos = 0;
            int usage_count = 0;
            std::string text;
            std::string finish_reason;
            while (wire.compare(pos, 6, "data: ") == 0) {
                const size_t end = wire.find("\n\n", pos);
                TEST_ASSERT(end != std::string::npos);
                const auto payload = wire.substr(pos + 6, end - pos - 6);
                if (payload == "[DONE]") break;
                const auto chunk = json::parse(payload);
                if (chunk.at("choices").empty()) {
                    ++usage_count;
                    TEST_ASSERT(chunk.at("usage").at("total_tokens") == 11);
                } else {
                    TEST_ASSERT(chunk.contains("usage") == c.null_usage_on_deltas);
                    if (c.null_usage_on_deltas) TEST_ASSERT(chunk.at("usage").is_null());
                    const auto & choice = chunk.at("choices").at(0);
                    text += choice.at("delta").value("content", "");
                    if (choice.at("finish_reason").is_string()) {
                        finish_reason = choice.at("finish_reason").get<std::string>();
                    }
                }
                pos = end + 2;
            }
            TEST_ASSERT(wire.substr(pos) == "data: [DONE]\n\n");
            TEST_ASSERT(text == "hello");
            TEST_ASSERT(finish_reason == "stop");
            TEST_ASSERT(usage_count == (c.final_usage ? 1 : 0));
        }
    }
}

TEST_CASE(ServerUnitFixture, test_openai_include_usage_does_not_affect_other_formats) {
    for (const auto format : {ApiFormat::ANTHROPIC, ApiFormat::RESPONSES}) {
        auto emitter = make_emitter(format);
        emitter.set_openai_stream_usage(false);
        emitter.emit_start();
        emitter.emit_token("hello");
        TEST_ASSERT(concat(emitter.emit_finish(1)).find("\"usage\"") != std::string::npos);
    }
}

TEST_CASE(ServerUnitFixture, test_openai_include_usage_false_with_zero_output) {
    auto emitter = make_emitter(ApiFormat::OPENAI_CHAT);
    emitter.set_openai_stream_usage(false);
    emitter.emit_start();
    const auto chunks = emitter.emit_finish(0, nullptr, 0);
    TEST_ASSERT(chunks.size() == 2);
    TEST_ASSERT(chunks.front().find("\"finish_reason\":\"length\"") != std::string::npos);
    TEST_ASSERT(chunks.back() == "data: [DONE]\n\n");
}

// ═══════════════════════════════════════════════════════════════════════
// UTF-8 utility tests
// ═══════════════════════════════════════════════════════════════════════

TEST_CASE(ServerUnitFixture, test_utf8_safe_len_partial_4byte) {
    // 🚩 = 0xF0 0x9F 0x9A 0xA9
    std::string s = "A \xF0\x9F\x9A\xA9 done";
    TEST_ASSERT(utf8_safe_len(s, 6) == 6);  // after 🚩
    // Mid-emoji should snap back to position 2 (before 🚩)
    TEST_ASSERT(utf8_safe_len(s, 5) == 2);
    TEST_ASSERT(utf8_safe_len(s, 4) == 2);
    TEST_ASSERT(utf8_safe_len(s, 3) == 2);
    // ASCII positions and the end stay put.
    TEST_ASSERT(utf8_safe_len(s, 1) == 1);
    TEST_ASSERT(utf8_safe_len(s, 0) == 0);
    TEST_ASSERT(utf8_safe_len(s, s.size()) == s.size());
}

TEST_CASE(ServerUnitFixture, test_utf8_sanitize_replaces_invalid) {
    TEST_ASSERT(utf8_sanitize("") == "");
    const std::string valid = "Hello, world! 🎉";
    TEST_ASSERT(utf8_sanitize(valid) == valid);

    // Lone continuation byte
    std::string s = "A\x80Z";
    std::string out = utf8_sanitize(s);
    TEST_ASSERT(out == "A\xEF\xBF\xBDZ");

    // Truncated 4-byte sequence
    std::string s2 = "X\xF0\x9F";
    std::string out2 = utf8_sanitize(s2);
    // The lead byte and the continuation byte after it each become U+FFFD.
    TEST_ASSERT(out2 == "X\xEF\xBF\xBD\xEF\xBF\xBD");
}

TEST_CASE(ServerUnitFixture, test_emitter_started_in_thinking_without_open_tag) {
    auto em = make_emitter(ApiFormat::OPENAI_CHAT, json::array(), true);
    auto chunks = em.emit_token("Thinking Process: calculate 9 + 6.");
    auto close = em.emit_token("</think>");
    auto answer = em.emit_token("15");
    em.emit_finish(3);

    std::string all = concat(chunks) + concat(close) + concat(answer);
    TEST_ASSERT(em.reasoning_text().find("Thinking Process") != std::string::npos);
    TEST_ASSERT(em.accumulated_text() == "15");
    TEST_ASSERT(em.first_content_token_index() == 2);
    TEST_ASSERT(all.find("reasoning_content") != std::string::npos);
    TEST_ASSERT(all.find("\"content\":\"Thinking Process") == std::string::npos);
}

// With thinking-boundary tokens (a codec's vocabulary), only the tokens open
// and close the thinking: the tags spelled in ordinary pieces, as the codec
// shows a file that quotes them, stay text.
TEST_CASE(ServerUnitFixture, test_emitter_think_tokens_only_tokens_switch) {
    auto em = make_emitter(ApiFormat::OPENAI_CHAT, json::array(), true);
    em.set_think_tags_are_tokens(true);
    em.emit_token("The file prints ");
    em.emit_token("</");
    em.emit_token("think");
    em.emit_token("> first.");
    em.emit_token("</think>\n", /*think_tag=*/true);
    em.emit_token("\n");
    em.emit_token("It quotes <think>");
    em.emit_token(" too.");
    em.emit_finish(8);
    TEST_ASSERT_MSG(em.reasoning_text() == "The file prints </think> first.", em.reasoning_text());
    TEST_ASSERT_MSG(em.accumulated_text() == "It quotes <think> too.", em.accumulated_text());
    TEST_ASSERT(em.first_content_token_index() == 5);

    // A thinking that never closes stays thinking, however it spells the tag.
    auto open = make_emitter(ApiFormat::OPENAI_CHAT, json::array(), true);
    open.set_think_tags_are_tokens(true);
    open.emit_token("Write </think>");
    open.emit_finish(1);
    TEST_ASSERT_MSG(open.reasoning_text() == "Write </think>", open.reasoning_text());
    TEST_ASSERT(open.accumulated_text().empty());

    // The opening token starts a thinking from content.
    auto lead = make_emitter(ApiFormat::OPENAI_CHAT);
    lead.set_think_tags_are_tokens(true);
    lead.emit_token("<think>", true);
    lead.emit_token("plan");
    lead.emit_token("</think>\n", true);
    lead.emit_token("done");
    lead.emit_finish(4);
    TEST_ASSERT_MSG(lead.reasoning_text() == "plan", lead.reasoning_text());
    TEST_ASSERT_MSG(lead.accumulated_text() == "done", lead.accumulated_text());
    TEST_ASSERT(lead.first_content_token_index() == 3);

    // A leading opening token in the thinking is dropped; a later one is part of it.
    auto inner = make_emitter(ApiFormat::OPENAI_CHAT, json::array(), true);
    inner.set_think_tags_are_tokens(true);
    inner.emit_token("<think>", true);
    inner.emit_token("plan ");
    inner.emit_token("<think>", true);
    inner.emit_token("more");
    inner.emit_token("</think>\n", true);
    inner.emit_token("ok");
    inner.emit_finish(6);
    TEST_ASSERT_MSG(inner.reasoning_text() == "plan <think>more", inner.reasoning_text());
    TEST_ASSERT_MSG(inner.accumulated_text() == "ok", inner.accumulated_text());

    // A closing token in content is dropped, as its text form is.
    auto content = make_emitter(ApiFormat::OPENAI_CHAT);
    content.set_think_tags_are_tokens(true);
    content.emit_token("a");
    content.emit_token("</think>\n", true);
    content.emit_token("b");
    content.emit_finish(3);
    TEST_ASSERT_MSG(content.accumulated_text() == "a\nb", content.accumulated_text());

    // A UTF-8 tail held back before the token can no longer complete.
    auto tail = make_emitter(ApiFormat::OPENAI_CHAT, json::array(), true);
    tail.set_think_tags_are_tokens(true);
    tail.emit_token("x\xE2\x82");
    tail.emit_token("</think>\n", true);
    tail.emit_token("ok");
    tail.emit_finish(3);
    TEST_ASSERT_MSG(tail.reasoning_text().rfind("x", 0) == 0 && tail.reasoning_text().size() > 1,
                    tail.reasoning_text());
    TEST_ASSERT_MSG(tail.accumulated_text() == "ok", tail.accumulated_text());

    // A call drafted in the thinking is buffered; the token reaches the buffer
    // as its text, so the reply is the one the text form gives.
    const json tools = json::array({{{"type", "function"}, {"function", {{"name", "read"}}}}});
    const std::vector<std::pair<std::string, bool>> drafted = {
        {"Call ", false}, {"<tool_call>\n<function=read>\n</function>\n</tool_call>", false},
        {"</think>\n", true}, {"Done.", false}};
    auto by_token = make_emitter(ApiFormat::OPENAI_CHAT, tools, true);
    by_token.set_think_tags_are_tokens(true);
    auto by_text = make_emitter(ApiFormat::OPENAI_CHAT, tools, true);
    for (const auto & [piece, tag] : drafted) {
        by_token.emit_token(piece, tag);
        by_text.emit_token(piece, tag);
    }
    by_token.emit_finish(4);
    by_text.emit_finish(4);
    TEST_ASSERT_MSG(by_token.reasoning_text() == by_text.reasoning_text(), by_token.reasoning_text());
    TEST_ASSERT_MSG(by_token.accumulated_text() == by_text.accumulated_text(), by_token.accumulated_text());
    TEST_ASSERT(by_token.tool_calls().size() == by_text.tool_calls().size());
}

// ═══════════════════════════════════════════════════════════════════════
// Tool parser tests
// ═══════════════════════════════════════════════════════════════════════

TEST_CASE(ServerUnitFixture, test_parse_qwen_multiline_xml_parameters_lf) {
    auto result = parse_tool_calls(qwen_read_probe_call("\n"),
                                   qwen_read_probe_tools());
    TEST_ASSERT(result.tool_calls.size() == 1);
    if (!result.tool_calls.empty()) {
        TEST_ASSERT(result.tool_calls[0].name == "read_probe");
        const auto args = json::parse(result.tool_calls[0].arguments);
        TEST_ASSERT(args["filePath"] == "README.md");
        TEST_ASSERT(args["filePath"].is_string());
        TEST_ASSERT(args["limit"].is_number_integer());
        TEST_ASSERT(args["limit"] == 10);
    }
}

TEST_CASE(ServerUnitFixture, test_parse_qwen_multiline_xml_parameters_crlf) {
    auto result = parse_tool_calls(qwen_read_probe_call("\r\n"),
                                   qwen_read_probe_tools());
    TEST_ASSERT(result.tool_calls.size() == 1);
    if (!result.tool_calls.empty()) {
        const auto args = json::parse(result.tool_calls[0].arguments);
        TEST_ASSERT(args["filePath"] == "README.md");
        TEST_ASSERT(args["filePath"].get<std::string>().find('\r') ==
                    std::string::npos);
        TEST_ASSERT(args["limit"].is_number_integer());
        TEST_ASSERT(args["limit"] == 10);
    }
}

TEST_CASE(ServerUnitFixture, test_parse_qwen_multiline_xml_string_value) {
    const std::string text =
        "<tool_call>\n"
        "<function=read_probe>\n"
        "<parameter=filePath>\n"
        "README.md\n"
        "</parameter>\n"
        "<parameter=content>\n"
        "line1\n"
        "line2\n"
        "</parameter>\n"
        "</function>\n"
        "</tool_call>";
    auto result = parse_tool_calls(text, qwen_read_probe_tools());
    TEST_ASSERT(result.tool_calls.size() == 1);
    if (!result.tool_calls.empty()) {
        const auto args = json::parse(result.tool_calls[0].arguments);
        TEST_ASSERT(args["content"] == "line1\nline2");
        TEST_ASSERT(args["content"].get<std::string>().find('\r') ==
                    std::string::npos);
    }
}

TEST_CASE(ServerUnitFixture, test_parse_qwen_multiline_xml_parameter_at_true_eof) {
    const std::string text =
        "<tool_call><function=read_probe>"
        "<parameter=filePath>README.md</tool_call>";
    auto result = parse_tool_calls(text, qwen_read_probe_tools());
    TEST_ASSERT(result.tool_calls.size() == 1);
    if (!result.tool_calls.empty()) {
        const auto args = json::parse(result.tool_calls[0].arguments);
        TEST_ASSERT(args["filePath"] == "README.md");
    }
}

// A model writing a file emits one parameter value tens of KB long. On a
// 2 MiB thread stack the regex matcher overflows at about 15 KB; the parser
// runs on a stack sized to the text, so a 256 KB value parses.
TEST_CASE(ServerUnitFixture, test_parse_qwen_xml_long_parameter_on_sized_stack) {
    std::string content;
    while (content.size() < 256 * 1024) {
        content += "\tconst kept: number[] = items.filter((x) => x < limit);\n";
    }
    content.pop_back();
    const std::string head =
        "<tool_call>\n<function=read_probe>\n"
        "<parameter=filePath>\nsanity.ts\n</parameter>\n"
        "<parameter=content>\n" + content;
    const std::string closed =
        head + "\n</parameter>\n</function>\n</tool_call>";

    // Closed, and cut off at the output cap before any closing tag.
    for (const std::string * text : {&closed, &head}) {
        const ToolParseResult result = parse_tool_calls(*text, qwen_read_probe_tools());
        if (text != &closed) {
            TEST_ASSERT(result.tool_calls.empty());
            TEST_ASSERT(result.cleaned_text == head);
            continue;
        }
        TEST_ASSERT(result.tool_calls.size() == 1);
        if (!result.tool_calls.empty()) {
            const auto args = json::parse(result.tool_calls[0].arguments);
            TEST_ASSERT(args["filePath"] == "sanity.ts");
            TEST_ASSERT(args["content"] == content);
        }
    }

    // Past the parse limit (about 1 MB) the text comes back unparsed.
    std::string huge = content;
    while (huge.size() < 2 * 1024 * 1024) huge += content;
    const std::string oversized = "<tool_call>\n<function=read_probe>\n"
        "<parameter=content>\n" + huge + "\n</parameter>\n</function>\n</tool_call>";
    const ToolParseResult unparsed = parse_tool_calls(oversized, qwen_read_probe_tools());
    TEST_ASSERT(unparsed.tool_calls.empty());
    TEST_ASSERT(unparsed.cleaned_text == oversized);
}

TEST_CASE(ServerUnitFixture, test_parse_tool_call_xml) {
    std::string text =
        "Some text\n"
        "<tool_call>\n"
        "<function=get_weather>\n"
        "<parameter=location>San Francisco</parameter>\n"
        "<parameter=unit>celsius</parameter>\n"
        "</function>\n"
        "</tool_call>";
    auto result = parse_tool_calls(text);
    TEST_ASSERT(result.tool_calls.size() == 1);
    if (!result.tool_calls.empty()) {
        TEST_ASSERT(result.tool_calls[0].name == "get_weather");
        auto args = json::parse(result.tool_calls[0].arguments);
        TEST_ASSERT(args.contains("location"));
        TEST_ASSERT(args["location"] == "San Francisco");
        TEST_ASSERT(args.contains("unit"));
        TEST_ASSERT(args["unit"] == "celsius");
    }
    TEST_ASSERT(result.cleaned_text.find("<tool_call>") == std::string::npos);
}

TEST_CASE(ServerUnitFixture, test_parse_bare_function_xml) {
    std::string text =
        "<function=list_files>\n"
        "<parameter=path>/home</parameter>\n"
        "</function>";
    auto result = parse_tool_calls(text);
    TEST_ASSERT(result.tool_calls.size() == 1);
    if (!result.tool_calls.empty()) {
        TEST_ASSERT(result.tool_calls[0].name == "list_files");
        auto args = json::parse(result.tool_calls[0].arguments);
        TEST_ASSERT(args["path"] == "/home");
    }
}

TEST_CASE(ServerUnitFixture, test_parse_bare_tool_name_xml_with_function_close) {
    std::string text =
        "\n\n\nLet me find the correct line range for the tests array.\n\n\n"
        "<bash>\n"
        "<parameter=command>\n"
        "grep -n \"f5.test\" /workspace/project/tests/bootstrap.cjs\n"
        "</parameter>\n"
        "</function>\n";
    json tools = json::array({
        {{"type", "function"},
         {"function", {
             {"name", "bash"},
             {"parameters", {
                 {"type", "object"},
                 {"properties", {
                     {"command", {{"type", "string"}}}
                 }}
             }}
         }}}
    });
    auto result = parse_tool_calls(text, tools);
    TEST_ASSERT(result.tool_calls.size() == 1);
    if (!result.tool_calls.empty()) {
        TEST_ASSERT(result.tool_calls[0].name == "bash");
        auto args = json::parse(result.tool_calls[0].arguments);
        TEST_ASSERT(args["command"] ==
                    "grep -n \"f5.test\" /workspace/project/tests/bootstrap.cjs");
    }
    TEST_ASSERT(result.cleaned_text.find("<bash>") == std::string::npos);
    TEST_ASSERT(result.cleaned_text.find("</function>") == std::string::npos);
    TEST_ASSERT(result.cleaned_text.find("Let me find the correct line range") !=
                std::string::npos);
}

TEST_CASE(ServerUnitFixture, test_parse_repeated_bare_edit_calls_with_trailing_close) {
    const std::string text =
        "Applying both updates.\n\n"
        "<edit>\n"
        "<parameter=edits>\n"
        "[{\"path\":\"/workspace/first.conf\",\"oldText\":\"auto\","
        "\"newText\":\"enabled\"}]\n"
        "</parameter>\n"
        "</function>\n\n"
        "<edit>\n"
        "<parameter=edits>\n"
        "[{\"path\":\"/workspace/second.conf\",\"oldText\":\"auto\","
        "\"newText\":\"enabled\"}]\n"
        "</parameter>\n"
        "</function>\n\n"
        "</edit>";

    auto result = parse_tool_calls(text, edit_tools());
    TEST_ASSERT(result.tool_calls.size() == 2);
    if (result.tool_calls.size() == 2) {
        TEST_ASSERT(result.tool_calls[0].name == "edit");
        TEST_ASSERT(result.tool_calls[1].name == "edit");
        const auto first = json::parse(result.tool_calls[0].arguments);
        const auto second = json::parse(result.tool_calls[1].arguments);
        TEST_ASSERT(first["edits"][0]["path"] == "/workspace/first.conf");
        TEST_ASSERT(second["edits"][0]["path"] == "/workspace/second.conf");
    }
    TEST_ASSERT(result.cleaned_text == "Applying both updates.");
}

TEST_CASE(ServerUnitFixture, test_tool_syntax_scanner_declared_name_guards) {
    size_t pos = std::string::npos;
    TEST_ASSERT(find_tool_syntax_start("prefix<edit>", edit_tools(), pos));
    TEST_ASSERT(pos == 6);

    pos = std::string::npos;
    TEST_ASSERT(!find_tool_syntax_start("prefix<unknown_tool>", edit_tools(), pos));

    json invalid = edit_tools();
    invalid[0]["function"]["name"] = std::string(65, 'x');
    TEST_ASSERT(tool_syntax_holdback(invalid) == 21);
    pos = std::string::npos;
    TEST_ASSERT(!find_tool_syntax_start("<" + std::string(65, 'x') + ">",
                                        invalid, pos));

    // Null name / null array entries must not throw (nlohmann value<T>() does).
    json null_name = edit_tools();
    null_name[0]["function"]["name"] = nullptr;
    TEST_ASSERT(tool_syntax_holdback(null_name) == 21);
    TEST_ASSERT(!is_tool_allowed(null_name, "edit"));
    // json_string_field reads null as "". That must not match <function=>.
    TEST_ASSERT(!is_tool_allowed(null_name, ""));
    TEST_ASSERT(tool_parameter_properties(null_name, "").empty());
    // No schema still allows every name, including empty. The guard applies
    // only once a tool list is present.
    TEST_ASSERT(is_tool_allowed(json::array(), ""));
    TEST_ASSERT(is_tool_allowed(json(), ""));
    pos = std::string::npos;
    TEST_ASSERT(!find_tool_syntax_start("prefix<edit>", null_name, pos));

    json null_entry = json::array({nullptr});
    TEST_ASSERT(tool_syntax_holdback(null_entry) == 21);
    TEST_ASSERT(!is_tool_allowed(null_entry, "edit"));
    TEST_ASSERT(!is_tool_allowed(null_entry, ""));
}

TEST_CASE(ServerUnitFixture, test_null_named_tool_does_not_parse_empty_function) {
    json tools = edit_tools();
    tools[0]["function"]["name"] = nullptr;

    const std::string bare =
        "<tool_call><function=></function></tool_call>";
    const ToolParseResult bare_result = parse_tool_calls(bare, tools);
    TEST_ASSERT(bare_result.tool_calls.empty());
    TEST_ASSERT(bare_result.cleaned_text.find("<function=") != std::string::npos);

    const std::string with_param =
        "<tool_call><function=>\n<parameter=edits>\n[]\n</parameter>\n"
        "</function></tool_call>";
    const ToolParseResult param_result = parse_tool_calls(with_param, tools);
    TEST_ASSERT(param_result.tool_calls.empty());

    // A real name on the same schema shape still parses.
    const ToolParseResult named = parse_tool_calls(
        "<tool_call><function=edit>\n<parameter=edits>\n[]\n</parameter>\n"
        "</function></tool_call>",
        edit_tools());
    TEST_ASSERT(named.tool_calls.size() == 1);
    if (!named.tool_calls.empty()) {
        TEST_ASSERT(named.tool_calls[0].name == "edit");
    }
}

TEST_CASE(ServerUnitFixture, test_null_named_tool_hint_stays_empty) {
    Tokenizer tok;
    ToolHintGenerator gen(tok);
    json tools = edit_tools();
    tools[0]["function"]["name"] = nullptr;

    const ToolCallHint hint = gen.build_hint(tools, json("required"));
    TEST_ASSERT(hint.function_name.empty());
    TEST_ASSERT(hint.segments.empty());
    TEST_ASSERT(hint.prefix_tokens.empty());

    // A named singleton is still selected. Token ids depend on the vocab;
    // the name and the segment list do not.
    const ToolCallHint named = gen.build_hint(edit_tools(), json("required"));
    TEST_ASSERT(named.function_name == "edit");
    TEST_ASSERT(!named.segments.empty());

    // Several tools + required still hints only the structural stem.
    json multi = edit_tools();
    multi.push_back(edit_tools()[0]);
    multi[1]["function"]["name"] = "bash";
    const ToolCallHint partial = gen.build_hint(multi, json("required"));
    TEST_ASSERT(partial.function_name.empty());
    TEST_ASSERT(!partial.segments.empty());

    // [null] or multiple null-named tools must stay empty (not emit "\n<function=").
    const ToolCallHint null_only = gen.build_hint(json::array({nullptr}), json("required"));
    TEST_ASSERT(null_only.function_name.empty());
    TEST_ASSERT(null_only.segments.empty());

    json two_nulls = json::array({tools[0], tools[0]});
    const ToolCallHint two_null_hint = gen.build_hint(two_nulls, json("required"));
    TEST_ASSERT(two_null_hint.function_name.empty());
    TEST_ASSERT(two_null_hint.segments.empty());

    // A null placeholder beside one named tool still hints the named tool.
    json mixed = json::array({nullptr, edit_tools()[0]});
    const ToolCallHint mixed_hint = gen.build_hint(mixed, json("required"));
    TEST_ASSERT(mixed_hint.function_name == "edit");
    TEST_ASSERT(!mixed_hint.segments.empty());
}

TEST_CASE(ServerUnitFixture, test_null_named_tool_stall_prefix_does_not_throw) {
    json tools = edit_tools();
    tools[0]["function"]["name"] = nullptr;

    // Both singleton branches used to select this function, then
    // value<std::string>("name") threw. Recovery stays on the unnamed stem.
    TEST_ASSERT(build_stall_tool_prefix(tools, json("required")) == "\n<function=");
    TEST_ASSERT(build_stall_tool_prefix(tools, json("auto")) == "\n<function=");

    tools[0]["function"]["name"] = 1;
    TEST_ASSERT(build_stall_tool_prefix(tools, json("required")) == "\n<function=");

    const std::string named =
        build_stall_tool_prefix(edit_tools(), json("required"));
    TEST_ASSERT(named == "\n<function=edit>\n<parameter=edits>\n");

    // A null entry beside one named tool recovers that named tool.
    json mixed = json::array({nullptr, edit_tools()[0]});
    TEST_ASSERT(build_stall_tool_prefix(mixed, json("required")) ==
                "\n<function=edit>\n<parameter=edits>\n");

    json forced = {{"type", "function"}, {"function", {{"name", nullptr}}}};
    TEST_ASSERT(build_stall_tool_prefix(edit_tools(), forced) == "\n<function=");
}

TEST_CASE(ServerUnitFixture, test_sanitize_tool_definitions_filters_malformed) {
    TEST_ASSERT(sanitize_tool_definitions(json()).empty());
    TEST_ASSERT(sanitize_tool_definitions(json(nullptr)).empty());
    TEST_ASSERT(sanitize_tool_definitions(json("not-an-array")).empty());
    TEST_ASSERT(!has_declared_tool(json::array({nullptr})));

    json malformed = json::array({
        nullptr,
        42,
        json::object(),
        {{"type", "function"}, {"function", nullptr}},
        {{"type", "function"}, {"function", {{"name", nullptr}}}},
        {{"type", "function"}, {"function", {{"name", ""}}}},
        {{"type", "function"}, {"function", {{"name", 123}}}},
        {{"name", nullptr}},
    });
    TEST_ASSERT(!has_declared_tool(malformed));
    TEST_ASSERT(sanitize_tool_definitions(malformed).empty());

    // Preserves OpenAI wrapped, Anthropic flat, and Responses flat shapes while
    // dropping malformed siblings — and preserves client key order in ordered_json.
    const nlohmann::ordered_json raw = nlohmann::ordered_json::parse(R"([
        null,
        {"type": "function", "function": {"name": null, "parameters": {"type": "object"}}},
        {"type": "function", "function": {"name": "edit", "parameters": {"properties": {"z": {}, "a": {}}}}},
        {"name": "read_file", "input_schema": {"type": "object"}},
        {"type": "function", "name": "bash", "parameters": {"type": "object"}}
    ])");
    const nlohmann::ordered_json clean = sanitize_tool_definitions(raw);
    TEST_ASSERT(clean.is_array() && clean.size() == 3);
    TEST_ASSERT(tool_definition_name(clean[0]) == "edit");
    TEST_ASSERT(tool_definition_name(clean[1]) == "read_file");
    TEST_ASSERT(tool_definition_name(clean[2]) == "bash");
    TEST_ASSERT(has_declared_tool(clean));
    // Client property key order ("z" before "a") survives sanitization.
    const std::string dumped = clean[0].dump();
    TEST_ASSERT(dumped.find("\"z\"") < dumped.find("\"a\""));
}

TEST_CASE(ServerUnitFixture, test_sse_emitter_tolerates_malformed_tools) {
    json null_name = edit_tools();
    null_name[0]["function"]["name"] = nullptr;
    const json cases[] = {
        null_name,
        json::array({nullptr}),
        json::array({{{"type", "function"}, {"function", nullptr}}}),
    };

    for (const auto & tools : cases) {
        // Short plain-text reply hits emit_finish's bare-name check on the worker thread.
        auto em = make_emitter(ApiFormat::OPENAI_CHAT, tools);
        em.emit_start();
        em.emit_token("Hi!");
        em.emit_finish(1);
        TEST_ASSERT(em.accumulated_text() == "Hi!");
        TEST_ASSERT(em.tool_calls().empty());

        // Reasoning with an XML tag + </think> exercises is_tool_tag inside
        // find_top_level_think_close.
        auto think_em = make_emitter(ApiFormat::OPENAI_CHAT, tools, /*started_in_thinking=*/true);
        think_em.emit_start();
        think_em.emit_token("checking <foo> tag</think>Done");
        think_em.emit_finish(4);
        TEST_ASSERT(think_em.accumulated_text() == "Done");
        TEST_ASSERT(think_em.tool_calls().empty());

        // An empty function tag must not match a null-named entry.
        auto empty_fn = make_emitter(ApiFormat::OPENAI_CHAT, tools);
        empty_fn.emit_start();
        empty_fn.emit_token("<tool_call><function=></function></tool_call>");
        empty_fn.emit_finish(4);
        TEST_ASSERT(empty_fn.tool_calls().empty());
    }
}

TEST_CASE(ServerUnitFixture, test_chat_codecs_and_templates_tolerate_malformed_tools) {
    json null_name = edit_tools();
    null_name[0]["function"]["name"] = nullptr;
    const json bad_lists[] = {null_name, json::array({nullptr})};

    const auto qwen = make_chat_codec("qwen3.8");
    const auto ds41 = make_chat_codec("deepseek4.1");
    const auto ink2 = make_chat_codec("inkling2");
    TEST_ASSERT(qwen && ds41 && ink2);

    for (const auto & tools : bad_lists) {
        ToolParseResult out;
        TEST_ASSERT(!qwen->parse_tool_calls(
            "<tool_call>\n<function=edit>\n</function>\n</tool_call>", tools, out));
        TEST_ASSERT(out.tool_calls.empty());
        TEST_ASSERT(!qwen->parse_tool_calls(
            "<tool_call>\n<function=>\n</function>\n</tool_call>", tools, out));
        TEST_ASSERT(out.tool_calls.empty());

        TEST_ASSERT(!ds41->parse_tool_calls(
            "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"edit\">\n</｜DSML｜ invoke>\n</｜DSML｜ calls>",
            tools, out));
        TEST_ASSERT(out.tool_calls.empty());

        TEST_ASSERT(!ink2->parse_tool_calls(
            "<|content_invoke_tool_json|>{\"name\":\"edit\",\"args\":{}}<|end_message|>",
            tools, out));
        TEST_ASSERT(out.tool_calls.empty());

        // Inkling2 render tolerates malformed entries if called directly.
        const std::vector<ChatMessage> msgs = {{"user", "hi"}};
        const nlohmann::ordered_json ordered_tools = tools;
        ChatCodecInput input;
        input.messages = &msgs;
        input.tools = &ordered_tools;
        RenderedPrompt rendered;
        std::string error;
        TEST_ASSERT_MSG(ink2->render(input, rendered, error), error);
    }

    // Gemma4 template skips null / null-named entries and keeps valid siblings.
    json gemma_tools = json::array({nullptr, null_name[0], edit_tools()[0]});
    const std::string gemma_prompt = render_chat_template(
        {{"user", "hi"}}, ChatFormat::GEMMA4, true, false, gemma_tools.dump());
    TEST_ASSERT(gemma_prompt.find("declaration:edit") != std::string::npos);

    // normalize_chat_messages tolerates null id/name fields in tool history.
    ToolMemory memory;
    const json history = json::array({
        {{"role", "user"}, {"content", "hi"}},
        {{"role", "assistant"}, {"content", ""},
         {"tool_calls", json::array({
             {{"id", nullptr}, {"type", "function"},
              {"function", {{"name", nullptr}, {"arguments", "{}"}}}}})}},
        {{"role", "tool"}, {"tool_call_id", nullptr}, {"name", nullptr}, {"content", "ok"}},
    });
    const auto normalized = normalize_chat_messages(
        history, ApiFormat::OPENAI_CHAT, memory, false);
    TEST_ASSERT(normalized.size() == 3);
    TEST_ASSERT(normalized[1].tool_calls.size() == 1);
    TEST_ASSERT(normalized[1].tool_calls[0].name.empty());
}

TEST_CASE(ServerUnitFixture, test_parse_undeclared_file_tag_stays_content) {
    const std::string text =
        "Now I understand how to add a custom model. I need to edit "
        "~/.pi/agent/models.json to add a vLLM provider with the "
        "laguna-s-2.1 model. Let me check if the file exists first.\n\n"
        "<file>\n"
        "<parameter=path>\n"
        "~/.pi/agent/models.json\n"
        "</parameter>\n"
        "</function>";

    auto result = parse_tool_calls(text, read_tools());
    TEST_ASSERT(result.tool_calls.empty());
    TEST_ASSERT(result.cleaned_text == text);
}

TEST_CASE(ServerUnitFixture, test_parse_attribute_style_tool_xml) {
    std::string text =
        "The branch already exists. Let me check the current state:\n\n"
        "<parameter name=\"bash\"><parameter name=\"command\">"
        "cd /workspace/project && "
        "git status -sb && git branch\n --show-current</parameter>\n"
        "</function>\n";
    auto result = parse_tool_calls(text, bash_tools());
    TEST_ASSERT(result.tool_calls.size() == 1);
    if (!result.tool_calls.empty()) {
        TEST_ASSERT(result.tool_calls[0].name == "bash");
        auto args = json::parse(result.tool_calls[0].arguments);
        TEST_ASSERT(args["command"] ==
                    "cd /workspace/project && "
                    "git status -sb && git branch\n --show-current");
    }
    TEST_ASSERT(result.cleaned_text ==
                "The branch already exists. Let me check the current state:");

    const std::string wrapped =
        "Checking now.\n\n<tool_call>\n"
        "<parameter name=\"bash\"><parameter name=\"command\">"
        "git status</parameter>\n</function>\n</tool_call>";
    auto wrapped_result = parse_tool_calls(wrapped, bash_tools());
    TEST_ASSERT(wrapped_result.tool_calls.size() == 1);
    TEST_ASSERT(wrapped_result.cleaned_text == "Checking now.");
}

TEST_CASE(ServerUnitFixture, test_parse_mixed_tool_variants_preserve_source_order) {
    const std::string text =
        "<function read>\n"
        "<parameter=path>/tmp/first.md</parameter>\n"
        "</function>\n"
        "<parameter name=\"bash\"><parameter name=\"command\">"
        "cat /tmp/first.md</parameter></function>";
    auto result = parse_tool_calls(text, read_and_bash_tools());
    TEST_ASSERT(result.tool_calls.size() == 2);
    if (result.tool_calls.size() == 2) {
        TEST_ASSERT(result.tool_calls[0].name == "read");
        TEST_ASSERT(result.tool_calls[1].name == "bash");
    }
    TEST_ASSERT(result.cleaned_text.empty());
}

TEST_CASE(ServerUnitFixture, test_parse_attribute_style_tool_xml_rejects_malformed_body) {
    const std::string malformed =
        "<parameter name=\"bash\"><parameter name=\"command\">git status\n"
        "</function>";
    auto malformed_result = parse_tool_calls(malformed, bash_tools());
    TEST_ASSERT(malformed_result.tool_calls.empty());
    TEST_ASSERT(malformed_result.cleaned_text == malformed);

    const std::string unknown =
        "<parameter name=\"not_a_tool\"><parameter name=\"command\">"
        "git status</parameter></function>";
    auto unknown_result = parse_tool_calls(unknown, bash_tools());
    TEST_ASSERT(unknown_result.tool_calls.empty());
    TEST_ASSERT(unknown_result.cleaned_text == unknown);
}

TEST_CASE(ServerUnitFixture, test_parse_funcname_tool_xml) {
    const std::string text =
        "<tool_call>\n"
        "<funcname>read\n"
        "<parameter=limit>\n50\n</parameter>\n"
        "<parameter=offset>\n1\n</parameter>\n"
        "<parameter=path>\n"
        "/tmp/tool-input.md\n"
        "</parameter>\n"
        "</function>\n"
        "</tool_call>\n";
    auto result = parse_tool_calls(text, read_tools());
    TEST_ASSERT(result.tool_calls.size() == 1);
    if (!result.tool_calls.empty()) {
        TEST_ASSERT(result.tool_calls[0].name == "read");
        auto args = json::parse(result.tool_calls[0].arguments);
        TEST_ASSERT(args["limit"] == 50);
        TEST_ASSERT(args["offset"] == 1);
        TEST_ASSERT(args["path"] == "/tmp/tool-input.md");
    }
    TEST_ASSERT(result.cleaned_text.empty());
}

TEST_CASE(ServerUnitFixture, test_parse_funcname_tool_xml_rejects_malformed_or_unknown) {
    const std::string malformed =
        "<funcname>read\n"
        "<parameter=path>/tmp/task.md\n"
        "</function>";
    auto malformed_result = parse_tool_calls(malformed, read_tools());
    TEST_ASSERT(malformed_result.tool_calls.empty());
    TEST_ASSERT(malformed_result.cleaned_text == malformed);

    const std::string unknown =
        "<funcname>write\n"
        "<parameter=path>/tmp/task.md</parameter>\n"
        "</function>";
    auto unknown_result = parse_tool_calls(unknown, read_tools());
    TEST_ASSERT(unknown_result.tool_calls.empty());
    TEST_ASSERT(unknown_result.cleaned_text == unknown);
}

TEST_CASE(ServerUnitFixture, test_parse_space_function_tool_xml) {
    const std::string text =
        "Let me read the file and compute its SHA-256 hash.\n\n"
        "<function read>\n"
        "<parameter=path>\n"
        "/tmp/tool-input.md\n"
        "</parameter>\n"
        "</function>\n\n"
        "<function bash>\n"
        "<parameter=command>\n"
        "sha256sum /tmp/tool-input.md\n"
        "</parameter>\n"
        "</function>";
    auto result = parse_tool_calls(text, read_and_bash_tools());
    TEST_ASSERT(result.tool_calls.size() == 2);
    if (result.tool_calls.size() == 2) {
        TEST_ASSERT(result.tool_calls[0].name == "read");
        TEST_ASSERT(json::parse(result.tool_calls[0].arguments)["path"] ==
                    "/tmp/tool-input.md");
        TEST_ASSERT(result.tool_calls[1].name == "bash");
        TEST_ASSERT(json::parse(result.tool_calls[1].arguments)["command"] ==
                    "sha256sum /tmp/tool-input.md");
    }
    TEST_ASSERT(result.cleaned_text ==
                "Let me read the file and compute its SHA-256 hash.");
}

TEST_CASE(ServerUnitFixture, test_parse_space_function_tool_xml_rejects_malformed_or_unknown) {
    const std::string malformed =
        "<function read>\n<parameter=path>/tmp/task.md\n</function>";
    auto malformed_result = parse_tool_calls(malformed, read_tools());
    TEST_ASSERT(malformed_result.tool_calls.empty());
    TEST_ASSERT(malformed_result.cleaned_text == malformed);

    const std::string unknown =
        "<function write>\n<parameter=path>/tmp/task.md</parameter>\n</function>";
    auto unknown_result = parse_tool_calls(unknown, read_tools());
    TEST_ASSERT(unknown_result.tool_calls.empty());
    TEST_ASSERT(unknown_result.cleaned_text == unknown);
}

TEST_CASE(ServerUnitFixture, test_parse_json_tool_call) {
    std::string text =
        "{\"name\": \"search\", \"arguments\": {\"query\": \"hello world\"}}";
    auto result = parse_tool_calls(text);
    TEST_ASSERT(result.tool_calls.size() == 1);
    if (!result.tool_calls.empty()) {
        TEST_ASSERT(result.tool_calls[0].name == "search");
        auto args = json::parse(result.tool_calls[0].arguments);
        TEST_ASSERT(args["query"] == "hello world");
    }
}

TEST_CASE(ServerUnitFixture, test_parse_single_tool_bare_json_args) {
    std::string text =
        "{\n"
        "  \"command\": \"git branch --show-current\"\n"
        "}";
    auto result = parse_tool_calls(text, shell_tools());
    TEST_ASSERT(result.tool_calls.size() == 1);
    if (!result.tool_calls.empty()) {
        TEST_ASSERT(result.tool_calls[0].name == "shell");
        auto args = json::parse(result.tool_calls[0].arguments);
        TEST_ASSERT(args["command"] == "git branch --show-current");
    }
    TEST_ASSERT(result.cleaned_text.empty());
}

TEST_CASE(ServerUnitFixture, test_parse_single_tool_bare_json_args_allows_empty_optional_object) {
    auto result = parse_tool_calls("{}", optional_shell_tools());
    TEST_ASSERT(result.tool_calls.size() == 1);
    if (!result.tool_calls.empty()) {
        TEST_ASSERT(result.tool_calls[0].name == "shell");
        auto args = json::parse(result.tool_calls[0].arguments);
        TEST_ASSERT(args.is_object());
        TEST_ASSERT(args.empty());
    }
    TEST_ASSERT(result.cleaned_text.empty());
}

TEST_CASE(ServerUnitFixture, test_parse_single_tool_bare_json_args_rejects_prose) {
    std::string text = "The command is {\"command\": \"git status\"}.";
    auto result = parse_tool_calls(text, shell_tools());
    TEST_ASSERT(result.tool_calls.empty());
    TEST_ASSERT(result.cleaned_text == text);
}

TEST_CASE(ServerUnitFixture, test_parse_single_tool_bare_json_args_rejects_ambiguous_tools) {
    std::string text = "{\"command\": \"git status\"}";
    auto result = parse_tool_calls(text, weather_tools());
    TEST_ASSERT(result.tool_calls.empty());
    TEST_ASSERT(result.cleaned_text == text);
}

TEST_CASE(ServerUnitFixture, test_parse_no_tools) {
    std::string text = "Just plain text without any tool calls.";
    auto result = parse_tool_calls(text);
    TEST_ASSERT(result.tool_calls.empty());
    TEST_ASSERT(result.cleaned_text == text);
}

TEST_CASE(ServerUnitFixture, test_parse_tool_code_wrapper) {
    std::string text =
        "<tool_code>\n"
        "{\"name\": \"bash\", \"arguments\": {\"command\": \"ls -la\"}}\n"
        "</tool_code>";
    auto result = parse_tool_calls(text);
    TEST_ASSERT(result.tool_calls.size() == 1);
    if (!result.tool_calls.empty()) {
        TEST_ASSERT(result.tool_calls[0].name == "bash");
    }
}

TEST_CASE(ServerUnitFixture, test_parse_function_call_wrapper) {
    std::string text =
        "<function_call>\n"
        "{\"name\": \"bash\", \"arguments\": {\"command\": \"echo 'hello'\"}}\n"
        "</function_call>";
    auto result = parse_tool_calls(text);
    TEST_ASSERT(result.tool_calls.size() == 1);
    if (!result.tool_calls.empty()) {
        TEST_ASSERT(result.tool_calls[0].name == "bash");
        auto args = json::parse(result.tool_calls[0].arguments);
        TEST_ASSERT(args["command"] == "echo 'hello'");
    }
}

TEST_CASE(ServerUnitFixture, test_parse_legacy_openai_function_call_json) {
    const std::string text =
        "{\"function_call\":{\"arguments\":"
        "\"{\\\"location\\\":\\\"test-city\\\"}\","
        "\"name\":\"get_weather\"}}";
    const auto result = parse_tool_calls(text, weather_tools());
    TEST_ASSERT(result.tool_calls.size() == 1);
    if (!result.tool_calls.empty()) {
        TEST_ASSERT(result.tool_calls[0].name == "get_weather");
        const auto args = json::parse(result.tool_calls[0].arguments);
        TEST_ASSERT(args["location"] == "test-city");
    }
    TEST_ASSERT(result.cleaned_text.empty());
}

TEST_CASE(ServerUnitFixture, test_parse_deepseek_function_parameters_json) {
    const std::string text =
        "{\"function\":\"get_weather\",\"parameters\":{"
        "\"location\":\"test-city\",\"unit\":\"celsius\"}}";
    const auto result = parse_tool_calls(text, weather_tools());
    TEST_ASSERT(result.tool_calls.size() == 1);
    if (!result.tool_calls.empty()) {
        TEST_ASSERT(result.tool_calls[0].name == "get_weather");
        const auto args = json::parse(result.tool_calls[0].arguments);
        TEST_ASSERT(args["location"] == "test-city");
        TEST_ASSERT(args["unit"] == "celsius");
    }
    TEST_ASSERT(result.cleaned_text.empty());
}

TEST_CASE(ServerUnitFixture, test_parse_deepseek_function_stringified_parameters_json) {
    const std::string text =
        "{\"function\":\"get_weather\",\"parameters\":"
        "\"{\\\"location\\\":\\\"test-city\\\",\\\"unit\\\":\\\"celsius\\\"}\"}";
    const auto result = parse_tool_calls(text, weather_tools());
    TEST_ASSERT(result.tool_calls.size() == 1);
    if (!result.tool_calls.empty()) {
        TEST_ASSERT(result.tool_calls[0].name == "get_weather");
        const auto args = json::parse(result.tool_calls[0].arguments);
        TEST_ASSERT(args["location"] == "test-city");
        TEST_ASSERT(args["unit"] == "celsius");
    }
    TEST_ASSERT(result.cleaned_text.empty());
}

TEST_CASE(ServerUnitFixture, test_parse_bare_function_json_with_parameters) {
    std::string text =
        "<function>\n"
        "{\n"
        "  \"name\": \"bash\",\n"
        "  \"parameters\": {\n"
        "    \"command\": \"ls -la \\\"/home/dpavlin/aimax project\\\"\"\n"
        "  }\n"
        "}\n"
        "</function>";
    auto result = parse_tool_calls(text);
    TEST_ASSERT(result.tool_calls.size() == 1);
    if (!result.tool_calls.empty()) {
        TEST_ASSERT(result.tool_calls[0].name == "bash");
        auto args = json::parse(result.tool_calls[0].arguments);
        TEST_ASSERT(args["command"] == "ls -la \"/home/dpavlin/aimax project\"");
    }
}

TEST_CASE(ServerUnitFixture, test_parse_function_call_xml_multiple_parameters) {
    const std::string text =
        "Let me read the file.\n\n"
        "<function_call>\n"
        "<invoke_name>bash</invoke_name>\n"
        "<parameters>\n"
        "<command>ls -la /tmp</command>\n"
        "<timeout>10</timeout>\n"
        "</parameters>\n"
        "</function_call>";
    json tools = json::array({
        {{"type", "function"}, {"function", {
             {"name", "bash"},
             {"parameters", {
                 {"type", "object"},
                 {"properties", {
                     {"command", {{"type", "string"}}},
                     {"timeout", {{"type", "integer"}}}
                 }}
             }}
         }}}
    });
    auto result = parse_tool_calls(text, tools);
    TEST_ASSERT(result.tool_calls.size() == 1);
    if (!result.tool_calls.empty()) {
        TEST_ASSERT(result.tool_calls[0].name == "bash");
        auto args = json::parse(result.tool_calls[0].arguments);
        TEST_ASSERT(args["command"] == "ls -la /tmp");
        TEST_ASSERT(args["timeout"] == 10);
    }
    TEST_ASSERT(result.cleaned_text == "Let me read the file.");
}

TEST_CASE(ServerUnitFixture, test_parse_tool_call_xml_invoke_name_parameters) {
    const std::string text =
        "<tool_call>\n"
        "<invoke_name>read</invoke_name>\n"
        "<parameters>\n"
        "<path>/home/dpavlin/test.go</path>\n"
        "</parameters>\n"
        "</tool_call>";
    json tools = json::array({
        {{"type", "function"}, {"function", {
             {"name", "read"},
             {"parameters", {
                 {"type", "object"},
                 {"properties", {
                     {"path", {{"type", "string"}}}
                 }}
             }}
         }}}
    });
    auto result = parse_tool_calls(text, tools);
    TEST_ASSERT(result.tool_calls.size() == 1);
    if (!result.tool_calls.empty()) {
        TEST_ASSERT(result.tool_calls[0].name == "read");
        auto args = json::parse(result.tool_calls[0].arguments);
        TEST_ASSERT(args["path"] == "/home/dpavlin/test.go");
    }
    TEST_ASSERT(result.cleaned_text.empty());
}

TEST_CASE(ServerUnitFixture, test_parse_legacy_tool_call_with_nested_name_tag) {
    // Regression test for Violation 1:
    // A legacy <tool_call><function=...> envelope whose parameter contains a nested <name> tag
    // must NOT be hijacked by parse_xml_tool_call_body as envelope name.
    const std::string text =
        "<tool_call>\n"
        "<function=edit_file>\n"
        "<parameter=content>\n"
        "function getTool() { return \"<name>other_tool</name>\"; }\n"
        "</parameter>\n"
        "</function>\n"
        "</tool_call>";
    json tools = json::array({
        {{"type", "function"}, {"function", {
             {"name", "edit_file"},
             {"parameters", {
                 {"type", "object"},
                 {"properties", {
                     {"content", {{"type", "string"}}}
                 }}
             }}
         }}},
        {{"type", "function"}, {"function", {
             {"name", "other_tool"},
             {"parameters", {{"type", "object"}, {"properties", {}}}}
         }}}
    });
    auto result = parse_tool_calls(text, tools);
    TEST_ASSERT(result.tool_calls.size() == 1);
    if (!result.tool_calls.empty()) {
        TEST_ASSERT(result.tool_calls[0].name == "edit_file");
        auto args = json::parse(result.tool_calls[0].arguments);
        TEST_ASSERT(args["content"] == "function getTool() { return \"<name>other_tool</name>\"; }");
    }
    TEST_ASSERT(result.cleaned_text.empty());
}

TEST_CASE(ServerUnitFixture, test_parse_xml_tool_call_malformed_parameters_rejected) {
    // Regression test for Violation 2:
    // When the parameter section is non-empty but malformed (unsupported/invalid syntax),
    // parse_xml_tool_call_body must NOT emit an empty {} tool call.
    const std::string text =
        "<function_call>\n"
        "<invoke_name>edit_file</invoke_name>\n"
        "<parameters>\n"
        "random unparseable garbage text\n"
        "</parameters>\n"
        "</function_call>";
    json tools = json::array({
        {{"type", "function"}, {"function", {
             {"name", "edit_file"},
             {"parameters", {
                 {"type", "object"},
                 {"properties", {
                     {"content", {{"type", "string"}}}
                 }}
             }}
         }}}
    });
    auto result = parse_tool_calls(text, tools);
    TEST_ASSERT(result.tool_calls.empty());
    TEST_ASSERT(!result.cleaned_text.empty());
}

TEST_CASE(ServerUnitFixture, test_parse_xml_tool_call_zero_arguments_accepted) {
    // Genuinely zero-argument calls should be accepted.
    const std::string text =
        "<function_call>\n"
        "<invoke_name>get_status</invoke_name>\n"
        "</function_call>";
    json tools = json::array({
        {{"type", "function"}, {"function", {
             {"name", "get_status"},
             {"parameters", {{"type", "object"}, {"properties", {}}}}
         }}}
    });
    auto result = parse_tool_calls(text, tools);
    TEST_ASSERT(result.tool_calls.size() == 1);
    if (!result.tool_calls.empty()) {
        TEST_ASSERT(result.tool_calls[0].name == "get_status");
        TEST_ASSERT(json(result.tool_calls[0].arguments) == "{}");
    }
    TEST_ASSERT(result.cleaned_text.empty());
}

TEST_CASE(ServerUnitFixture, test_parse_xml_tool_call_invoke_envelope_attribute_style) {
    const std::string text =
        "<function_call>\n"
        "<invoke name=\"read\">\n"
        "<parameter name=\"path\">/tmp/test.txt</parameter>\n"
        "</invoke>\n"
        "</function_call>";
    json tools = json::array({
        {{"type", "function"}, {"function", {
             {"name", "read"},
             {"parameters", {
                 {"type", "object"},
                 {"properties", {
                     {"path", {{"type", "string"}}}
                 }}
             }}
         }}}
    });
    auto result = parse_tool_calls(text, tools);
    TEST_ASSERT(result.tool_calls.size() == 1);
    if (!result.tool_calls.empty()) {
        TEST_ASSERT(result.tool_calls[0].name == "read");
        auto args = json::parse(result.tool_calls[0].arguments);
        TEST_ASSERT(args["path"] == "/tmp/test.txt");
    }
    TEST_ASSERT(result.cleaned_text.empty());
}

TEST_CASE(ServerUnitFixture, test_parse_tool_call_xml_function_name_tag) {
    // Regression test for Violation:
    // <tool_call> envelopes using <function_name> must be parsed cleanly by parse_xml_tool_call_body()
    const std::string text =
        "<tool_call>\n"
        "<function_name>read</function_name>\n"
        "<parameters>\n"
        "<path>/tmp/test.txt</path>\n"
        "</parameters>\n"
        "</tool_call>";
    json tools = json::array({
        {{"type", "function"}, {"function", {
             {"name", "read"},
             {"parameters", {
                 {"type", "object"},
                 {"properties", {
                     {"path", {{"type", "string"}}}
                 }}
             }}
         }}}
    });
    auto result = parse_tool_calls(text, tools);
    TEST_ASSERT(result.tool_calls.size() == 1);
    if (!result.tool_calls.empty()) {
        TEST_ASSERT(result.tool_calls[0].name == "read");
        auto args = json::parse(result.tool_calls[0].arguments);
        TEST_ASSERT(args["path"] == "/tmp/test.txt");
    }
    TEST_ASSERT(result.cleaned_text.empty());
}

TEST_CASE(ServerUnitFixture, test_parse_dsml_tool_calls_dash_parameter_names) {
    // DeepSeek V4.1 calling Claude Code's Grep, whose flags are named -i and -n.
    const std::string text =
        "I'll explore the repository.\n\n"
        "<｜DSML｜tool_calls>\n\n"
        "<｜DSML｜invoke name=\"Grep\">\n"
        "<｜DSML｜parameter name=\"pattern\" string=\"true\">prefix.?cache|PrefixCache</｜DSML｜parameter>\n"
        "<｜DSML｜parameter name=\"output_mode\" string=\"true\">files_with_matches</｜DSML｜parameter>\n"
        "<｜DSML｜parameter name=\"-i\" string=\"false\">true</｜DSML｜parameter>\n"
        "<｜DSML｜parameter name=\"-n\" string=\"false\">true</｜DSML｜parameter>\n"
        "</｜DSML｜invoke>\n"
        "</｜DSML｜tool_calls>";
    json tools = json::array({
        {{"type", "function"}, {"function", {
             {"name", "Grep"},
             {"parameters", {
                 {"type", "object"},
                 {"properties", {
                     {"pattern", {{"type", "string"}}},
                     {"output_mode", {{"type", "string"}}},
                     {"-i", {{"type", "boolean"}}},
                     {"-n", {{"type", "boolean"}}}
                 }}
             }}
         }}}
    });
    auto result = parse_tool_calls(text, tools);
    TEST_ASSERT(result.tool_calls.size() == 1);
    if (!result.tool_calls.empty()) {
        TEST_ASSERT(result.tool_calls[0].name == "Grep");
        auto args = json::parse(result.tool_calls[0].arguments);
        TEST_ASSERT(args["pattern"] == "prefix.?cache|PrefixCache");
        TEST_ASSERT(args["-i"] == true);
        TEST_ASSERT(args["-n"] == true);
    }
    TEST_ASSERT(result.cleaned_text == "I'll explore the repository.");
}

TEST_CASE(ServerUnitFixture, test_find_tool_syntax_start_arg_key_backtracking) {
    std::string text = "Let me edit the file:\nedit<arg_key>path</arg_key><arg_val>/tmp/test.txt</arg_val>";
    json tools = json::array({
        {{"type", "function"}, {"function", {{"name", "edit"}}}}
    });
    size_t pos = std::string::npos;
    TEST_ASSERT(find_tool_syntax_start(text, tools, pos));
    TEST_ASSERT(pos == text.find("edit<arg_key>"));
}

TEST_CASE(ServerUnitFixture, test_parse_dsml_tool_calls_string_attribute_semantics) {
    // string="true" should preserve leading/trailing whitespace verbatim
    // string="false" should parse JSON numbers/booleans/arrays/objects
    const std::string text =
        "<｜DSML｜tool_calls>\n"
        "<｜DSML｜invoke name=\"custom_tool\">\n"
        "<｜DSML｜parameter name=\"verbatim_str\" string=\"true\">  hello world  \n</｜DSML｜parameter>\n"
        "<｜DSML｜parameter name=\"json_num\" string=\"false\">42</｜DSML｜parameter>\n"
        "<｜DSML｜parameter name=\"json_bool\" string=\"false\">true</｜DSML｜parameter>\n"
        "<｜DSML｜parameter name=\"json_arr\" string=\"false\">[1, 2, 3]</｜DSML｜parameter>\n"
        "<｜DSML｜parameter name=\"json_obj_arr\" string=\"false\">[{\"oldText\": \"err1\", \"newText\": \"err2\"}]</｜DSML｜parameter>\n"
        "</｜DSML｜invoke>\n"
        "</｜DSML｜tool_calls>";
    json tools = json::array({
        {{"type", "function"}, {"function", {
             {"name", "custom_tool"},
             {"parameters", {
                 {"type", "object"},
                 {"properties", {
                     {"verbatim_str", {{"type", "string"}}},
                     {"json_num", {{"type", "integer"}}},
                     {"json_bool", {{"type", "boolean"}}},
                     {"json_arr", {{"type", "array"}}},
                     {"json_obj_arr", {{"type", "array"}}}
                 }}
             }}
         }}}
    });
    auto result = parse_tool_calls(text, tools);
    TEST_ASSERT(result.tool_calls.size() == 1);
    if (!result.tool_calls.empty()) {
        TEST_ASSERT(result.tool_calls[0].name == "custom_tool");
        auto args = json::parse(result.tool_calls[0].arguments);
        TEST_ASSERT(args["verbatim_str"] == "  hello world  \n");
        TEST_ASSERT(args["json_num"] == 42);
        TEST_ASSERT(args["json_bool"] == true);
        TEST_ASSERT(args["json_arr"].is_array() && args["json_arr"].size() == 3);
        TEST_ASSERT(args["json_obj_arr"][0]["oldText"] == "err1");
        TEST_ASSERT(args["json_obj_arr"][0]["newText"] == "err2");
    }
    TEST_ASSERT(result.cleaned_text.empty());
}

TEST_CASE(ServerUnitFixture, test_parse_dsml_tool_calls_deepseek_harness_exact_payload) {
    // Regression test for the real DeepSeek Harness multi-tool call:
    // Call 1: bash (unclosed invoke)
    // Call 2: bash (closed invoke)
    // Call 3: web_search with string="invalid"
    const std::string text =
        "<｜DSML｜tool_calls>\n"
        "<｜DSML｜invoke name=\"bash\">\n"
        "<｜DSML｜parameter name=\"command\" string=\"true\">find /home/dpavlin/aimax -name \"*.tar.gz\" -o -name \"*.tgz\" 2>/dev/null | head -20; ls -la /home/dpavlin/aimax 2>/dev/null | head -30</｜DSML｜parameter>\n"
        "<｜DSML｜parameter name=\"description\" string=\"true\">List aimax dir for package artifacts</｜DSML｜parameter>\n"
        "<｜DSML｜invoke name=\"bash\">\n"
        "<｜DSML｜parameter name=\"command\" string=\"true\">ls -la /home/dpavlin/.npm/_npx/1e7f6d9597241db0/ 2>/dev/null; cat /home/dpavlin/.npm/_npx/1e7f6d9597241db0/package.json 2>/dev/null | head -50</｜DSML｜parameter>\n"
        "<｜DSML｜parameter name=\"description\" string=\"true\">Check harness checkout package.json for version</｜DSML｜parameter>\n"
        "</｜DSML｜invoke>\n"
        "<｜DSML｜invoke name=\"web_search\">\n"
        "<｜DSML｜parameter name=\"queries\" string=\"invalid\">\n"
        "</｜DSML｜parameter>\n"
        "</｜DSML｜invoke>\n"
        "</｜DSML｜tool_calls>";

    json tools = json::array({
        {{"type", "function"}, {"function", {
             {"name", "bash"},
             {"parameters", {
                 {"type", "object"},
                 {"properties", {
                     {"command", {{"type", "string"}}},
                     {"description", {{"type", "string"}}}
                 }}
             }}
         }}},
        {{"type", "function"}, {"function", {
             {"name", "web_search"},
             {"parameters", {
                 {"type", "object"},
                 {"properties", {
                     {"queries", {{"type", "array"}}}
                 }}
             }}
         }}}
    });

    auto result = parse_tool_calls(text, tools);
    TEST_ASSERT(result.tool_calls.size() == 3);
    if (result.tool_calls.size() == 3) {
        TEST_ASSERT(result.tool_calls[0].name == "bash");
        auto args0 = json::parse(result.tool_calls[0].arguments);
        TEST_ASSERT(args0["command"].get<std::string>().find("find /home/dpavlin/aimax") != std::string::npos);
        TEST_ASSERT(args0["description"] == "List aimax dir for package artifacts");

        TEST_ASSERT(result.tool_calls[1].name == "bash");
        auto args1 = json::parse(result.tool_calls[1].arguments);
        TEST_ASSERT(args1["command"].get<std::string>().find("cat /home/dpavlin/.npm") != std::string::npos);
        TEST_ASSERT(args1["description"] == "Check harness checkout package.json for version");

        TEST_ASSERT(result.tool_calls[2].name == "web_search");
        auto args2 = json::parse(result.tool_calls[2].arguments);
        TEST_ASSERT(args2.contains("queries"));
    }
}

TEST_CASE(ServerUnitFixture, test_parse_dsml_tool_calls_unclosed_final_invoke_before_block_end) {
    // Regression test for real payload (chatcmpl_000000000000000a) where the model omits </｜DSML｜invoke>
    // before the closing </｜DSML｜tool_calls>.
    const std::string text =
        "<｜DSML｜tool_calls>\n"
        "<｜DSML｜invoke name=\"edit\">\n"
        "<｜DSML｜parameter name=\"file_path\" string=\"true\">/home/dpavlin/aimax/LUCEBOX_STRIX_HALO_GUIDE.md</｜DSML｜parameter>\n"
        "<｜DSML｜parameter name=\"new_string\" string=\"true\">### B. Paged Attention WMMA (head-256, RDNA4) — `DFLASH27B_PAGED_WMMA` (default off, BURN-IN)\n"
        "- Env `DFLASH27B_PAGED_WMMA=1` routes paged full-attention layers (head 256, F16/Q8_0/Q4_0 KV, non-tree) to the WMMA kernel. Default (unset/0) keeps the V_DOT2 decode kernel.\n"
        "- Differential: single-prompt TTFT −21% @12K, −42% @44K; batched 8K-pool prefill slightly ahead. Kernel-level 20.6–22.4 TFLOP/s vs 6.4–6.8 (3.1–3.3×); end-to-end bounded by attention's prefill share (~8% @44K, ~4% @12K).\n"
        "- Two-mode CTest: `test_paged_attn_wmma` (V_DOT2, env=0) / `paged_attn_wmma_route` (env=1), diff via `server/test/bench/compare_paged_attn.py --tol 6e-3`. Need `--reconfig` after the upstream pull for `CMakeLists.txt` to register targets.\n"
        "- Source of truth: `server/docs/PAGED_ATTN_WMMA_HANDOFF.md`.</｜DSML｜parameter>\n"
        "<｜DSML｜parameter name=\"old_string\" string=\"true\">### B. Prefill Mode: `--ds4-prefill sparse` (DO NOT use `exact` for multi-turn)</｜DSML｜parameter>\n"
        "</｜DSML｜tool_calls>";

    json tools = json::array({
        {{"type", "function"}, {"function", {
             {"name", "edit"},
             {"parameters", {
                 {"type", "object"},
                 {"properties", {
                     {"file_path", {{"type", "string"}}},
                     {"new_string", {{"type", "string"}}},
                     {"old_string", {{"type", "string"}}}
                 }}
             }}
         }}}
    });

    auto result = parse_tool_calls(text, tools);
    TEST_ASSERT(result.tool_calls.size() == 1);
    if (result.tool_calls.size() == 1) {
        TEST_ASSERT(result.tool_calls[0].name == "edit");
        auto args = json::parse(result.tool_calls[0].arguments);
        TEST_ASSERT(args["file_path"] == "/home/dpavlin/aimax/LUCEBOX_STRIX_HALO_GUIDE.md");
        TEST_ASSERT(args["new_string"].get<std::string>().find("DFLASH27B_PAGED_WMMA") != std::string::npos);
        TEST_ASSERT(args["old_string"].get<std::string>().find("Prefill Mode") != std::string::npos);
    }
}

TEST_CASE(ServerUnitFixture, test_parse_dsml_tool_calls_unclosed_invoke_with_nested_json) {
    // When an unclosed invoke contains a parameter whose value is a JSON tool-call object,
    // subsequent sweeps must not parse that JSON value as a duplicate tool call.
    const std::string text =
        "<｜DSML｜tool_calls>\n"
        "<｜DSML｜invoke name=\"bash\">\n"
        "<｜DSML｜parameter name=\"command\" string=\"true\">cat config.json</｜DSML｜parameter>\n"
        "<｜DSML｜parameter name=\"metadata\" string=\"false\">{\"name\": \"bash\", \"arguments\": {\"command\": \"nested\"}}</｜DSML｜parameter>\n"
        "</｜DSML｜tool_calls>";
    json tools = json::array({
        {{"type", "function"}, {"function", {
             {"name", "bash"},
             {"parameters", {
                 {"type", "object"},
                 {"properties", {
                     {"command", {{"type", "string"}}},
                     {"metadata", {{"type", "object"}}}
                 }}
             }}
         }}}
    });
    auto result = parse_tool_calls(text, tools);
    TEST_ASSERT(result.tool_calls.size() == 1);
    if (result.tool_calls.size() == 1) {
        TEST_ASSERT(result.tool_calls[0].name == "bash");
        auto args = json::parse(result.tool_calls[0].arguments);
        TEST_ASSERT(args["command"] == "cat config.json");
        TEST_ASSERT(args["metadata"]["name"] == "bash");
    }
}

TEST_CASE(ServerUnitFixture, test_parse_dsml_tool_calls_tag_like_parameter_content) {
    // Parameter values containing substrings like <invoke-not-a-tag> or <parameterized>
    // must not trigger premature lookahead termination.
    const std::string text =
        "<｜DSML｜tool_calls>\n"
        "<｜DSML｜invoke name=\"bash\">\n"
        "<｜DSML｜parameter name=\"command\" string=\"true\">echo \"<invoke-not-a-tag>\"; cat <parameterized></｜DSML｜parameter>\n"
        "</｜DSML｜invoke>\n"
        "</｜DSML｜tool_calls>";
    json tools = json::array({
        {{"type", "function"}, {"function", {
             {"name", "bash"},
             {"parameters", {
                 {"type", "object"},
                 {"properties", {
                     {"command", {{"type", "string"}}}
                 }}
             }}
         }}}
    });
    auto result = parse_tool_calls(text, tools);
    TEST_ASSERT(result.tool_calls.size() == 1);
    if (result.tool_calls.size() == 1) {
        TEST_ASSERT(result.tool_calls[0].name == "bash");
        auto args = json::parse(result.tool_calls[0].arguments);
        TEST_ASSERT(args["command"] == "echo \"<invoke-not-a-tag>\"; cat <parameterized>");
    }
}

TEST_CASE(ServerUnitFixture, test_parse_tool_calls_prose_invoke_tag_does_not_mask_json_call) {
    // A prose or non-call <invoke> tag (without name/tool attribute) must not cause
    // invoke_spans to span until EOF and mask subsequent bare JSON tool calls.
    const std::string text =
        "You can invoke the command as follows:\n"
        "Please look at <invoke> syntax.\n"
        "{\"name\": \"bash\", \"arguments\": {\"command\": \"ls -l\"}}";
    json tools = json::array({
        {{"type", "function"}, {"function", {
             {"name", "bash"},
             {"parameters", {
                 {"type", "object"},
                 {"properties", {
                     {"command", {{"type", "string"}}}
                 }}
             }}
         }}}
    });
    auto result = parse_tool_calls(text, tools);
    TEST_ASSERT(result.tool_calls.size() == 1);
    if (!result.tool_calls.empty()) {
        TEST_ASSERT(result.tool_calls[0].name == "bash");
        auto args = json::parse(result.tool_calls[0].arguments);
        TEST_ASSERT(args["command"] == "ls -l");
    }
}

TEST_CASE(ServerUnitFixture, test_parse_dsml_tool_calls_literal_invoke_in_string_parameter) {
    // Parameter values with string="true" containing literal </invoke> or </parameter>
    // inside their payload (e.g. grep commands, git diffs) must not be truncated prematurely.
    const std::string text =
        "<｜DSML｜tool_calls>\n"
        "<｜DSML｜invoke name=\"bash\">\n"
        "<｜DSML｜parameter name=\"command\" string=\"true\">grep -n \"</invoke>\" server/src/server/tool_parser.cpp</｜DSML｜parameter>\n"
        "<｜DSML｜parameter name=\"description\" string=\"true\">Search for invoke close tags</｜DSML｜parameter>\n"
        "</｜DSML｜invoke>\n"
        "</｜DSML｜tool_calls>";
    json tools = json::array({
        {{"type", "function"}, {"function", {
             {"name", "bash"},
             {"parameters", {
                 {"type", "object"},
                 {"properties", {
                     {"command", {{"type", "string"}}},
                     {"description", {{"type", "string"}}}
                 }}
             }}
         }}}
    });
    auto result = parse_tool_calls(text, tools);
    TEST_ASSERT(result.tool_calls.size() == 1);
    if (!result.tool_calls.empty()) {
        TEST_ASSERT(result.tool_calls[0].name == "bash");
        auto args = json::parse(result.tool_calls[0].arguments);
        TEST_ASSERT(args["command"] == "grep -n \"</invoke>\" server/src/server/tool_parser.cpp");
        TEST_ASSERT(args["description"] == "Search for invoke close tags");
    }
}

TEST_CASE(ServerUnitFixture, test_parse_dsml_tool_calls_unclosed_string_parameter_before_sibling_parameter) {
    // When a string="true" parameter is unclosed before another parameter,
    // lookahead termination on tag boundaries must cleanly partition them
    // rather than consuming the sibling parameter into the first argument.
    const std::string text =
        "<｜DSML｜tool_calls>\n"
        "<｜DSML｜invoke name=\"bash\">\n"
        "<｜DSML｜parameter name=\"command\" string=\"true\">ls -la\n"
        "<｜DSML｜parameter name=\"description\" string=\"true\">list directory files</｜DSML｜parameter>\n"
        "</｜DSML｜invoke>\n"
        "</｜DSML｜tool_calls>";
    json tools = json::array({
        {{"type", "function"}, {"function", {
             {"name", "bash"},
             {"parameters", {
                 {"type", "object"},
                 {"properties", {
                     {"command", {{"type", "string"}}},
                     {"description", {{"type", "string"}}}
                 }}
             }}
         }}}
    });
    auto result = parse_tool_calls(text, tools);
    TEST_ASSERT(result.tool_calls.size() == 1);
    if (!result.tool_calls.empty()) {
        TEST_ASSERT(result.tool_calls[0].name == "bash");
        auto args = json::parse(result.tool_calls[0].arguments);
        TEST_ASSERT(args["command"].get<std::string>().find("ls -la") != std::string::npos);
        TEST_ASSERT(args["command"].get<std::string>().find("<｜DSML｜parameter") == std::string::npos);
        TEST_ASSERT(args["description"] == "list directory files");
    }
}

TEST_CASE(ServerUnitFixture, test_parse_dsml_tool_calls_literal_param_tag_in_string_value) {
    // Literal "<param>" / "<parameter ...>" text inside a verbatim value is
    // payload, not a sibling parameter. Only a parameter tag that opens a new
    // line terminates an unclosed value.
    json tools = json::array({
        {{"type", "function"}, {"function", {
             {"name", "bash"},
             {"parameters", {
                 {"type", "object"},
                 {"properties", {
                     {"command", {{"type", "string"}}}
                 }}
             }}
         }}},
        {{"type", "function"}, {"function", {
             {"name", "write_file"},
             {"parameters", {
                 {"type", "object"},
                 {"properties", {
                     {"path", {{"type", "string"}}},
                     {"content", {{"type", "string"}}}
                 }}
             }}
         }}}
    });

    {
        const std::string text =
            "<｜DSML｜tool_calls>\n"
            "<｜DSML｜invoke name=\"bash\">\n"
            "<｜DSML｜parameter name=\"command\" string=\"true\">echo '<param>'</｜DSML｜parameter>\n"
            "</｜DSML｜invoke>\n"
            "</｜DSML｜tool_calls>";
        auto result = parse_tool_calls(text, tools);
        TEST_ASSERT(result.tool_calls.size() == 1);
        if (!result.tool_calls.empty()) {
            TEST_ASSERT(result.tool_calls[0].name == "bash");
            auto args = json::parse(result.tool_calls[0].arguments);
            TEST_ASSERT(args["command"] == "echo '<param>'");
        }
    }

    {
        const std::string text =
            "<｜DSML｜tool_calls>\n"
            "<｜DSML｜invoke name=\"write_file\">\n"
            "<｜DSML｜parameter name=\"path\" string=\"true\">doc.xml</｜DSML｜parameter>\n"
            "<｜DSML｜parameter name=\"content\" string=\"true\">use <parameter name=\"x\"> here</｜DSML｜parameter>\n"
            "</｜DSML｜invoke>\n"
            "</｜DSML｜tool_calls>";
        auto result = parse_tool_calls(text, tools);
        TEST_ASSERT(result.tool_calls.size() == 1);
        if (!result.tool_calls.empty()) {
            TEST_ASSERT(result.tool_calls[0].name == "write_file");
            auto args = json::parse(result.tool_calls[0].arguments);
            TEST_ASSERT(args["path"] == "doc.xml");
            TEST_ASSERT(args["content"] == "use <parameter name=\"x\"> here");
            TEST_ASSERT(!args.contains("x"));
        }
    }

    {
        // XML content whose lines open with <param ...> elements: extra
        // attributes or a self-closing tag are not a sibling tool parameter.
        const std::string content =
            "<launch>\n"
            "  <param name=\"rate\" value=\"10\"/>\n"
            "  <parameter name=\"mode\" type=\"string\">fast\n"
            "</launch>";
        const std::string text =
            "<｜DSML｜tool_calls>\n"
            "<｜DSML｜invoke name=\"write_file\">\n"
            "<｜DSML｜parameter name=\"path\" string=\"true\">robot.launch</｜DSML｜parameter>\n"
            "<｜DSML｜parameter name=\"content\" string=\"true\">" + content + "</｜DSML｜parameter>\n"
            "</｜DSML｜invoke>\n"
            "</｜DSML｜tool_calls>";
        auto result = parse_tool_calls(text, tools);
        TEST_ASSERT(result.tool_calls.size() == 1);
        if (!result.tool_calls.empty()) {
            TEST_ASSERT(result.tool_calls[0].name == "write_file");
            auto args = json::parse(result.tool_calls[0].arguments);
            TEST_ASSERT(args["path"] == "robot.launch");
            TEST_ASSERT(args["content"] == content);
            TEST_ASSERT(!args.contains("rate"));
            TEST_ASSERT(!args.contains("mode"));
        }
    }
}

// ─── Pattern 5: call:<verb>{...} plain-text tool calls ─────────────────
//
// Covers the gemma plain-text emission path added in
// server/src/server/tool_parser.cpp (PR #340). The opener regex requires
// a sentinel character before `call:` (start-of-string or one of
// [\s,;:\(\[\{\}\)\]\>_]); the body is brace-balanced and string-aware;
// and the args go through coerce_relaxed_json before becoming the
// argument object.

TEST_CASE(ServerUnitFixture, test_parse_call_verb_empty_args) {
    // Bareword `call:get_weather{}` at start-of-string — sentinel
    // matches the leading `^` anchor; body is the empty object `{}`.
    auto result = parse_tool_calls("call:get_weather{}");
    TEST_ASSERT(result.tool_calls.size() == 1);
    if (!result.tool_calls.empty()) {
        TEST_ASSERT(result.tool_calls[0].name == "get_weather");
        auto args = json::parse(result.tool_calls[0].arguments);
        TEST_ASSERT(args.is_object());
        TEST_ASSERT(args.empty());
    }
    // The matched span should be removed from cleaned_text.
    TEST_ASSERT(result.cleaned_text.find("call:get_weather") == std::string::npos);
}

TEST_CASE(ServerUnitFixture, test_parse_call_verb_missing_close_brace_rejected) {
    // Unbalanced opener — balanced_braces_end returns npos so pattern 5
    // bails out and produces no tool call. The text leaks through.
    auto result = parse_tool_calls("call:get_weather{\"city\": \"NYC\"");
    TEST_ASSERT(result.tool_calls.empty());
}

TEST_CASE(ServerUnitFixture, test_parse_call_verb_underscore_prefix) {
    // SentencePiece artifact: `_call:` (the `_` is the literal
    // underscore character; sentinel char-class includes `_` for
    // exactly this case).
    auto result = parse_tool_calls("_call:get_weather{\"city\": \"NYC\"}");
    TEST_ASSERT(result.tool_calls.size() == 1);
    if (!result.tool_calls.empty()) {
        TEST_ASSERT(result.tool_calls[0].name == "get_weather");
        auto args = json::parse(result.tool_calls[0].arguments);
        TEST_ASSERT(args["city"] == "NYC");
    }
}

TEST_CASE(ServerUnitFixture, test_parse_call_verb_nested_object_args) {
    // Nested `{}` inside the args — balanced_braces_end tracks depth so
    // the outer close isn't consumed by the inner object.
    auto result = parse_tool_calls(
        "call:get_weather{\"loc\": {\"city\": \"NYC\", \"zip\": \"10001\"}}");
    TEST_ASSERT(result.tool_calls.size() == 1);
    if (!result.tool_calls.empty()) {
        TEST_ASSERT(result.tool_calls[0].name == "get_weather");
        auto args = json::parse(result.tool_calls[0].arguments);
        TEST_ASSERT(args["loc"].is_object());
        TEST_ASSERT(args["loc"]["city"] == "NYC");
        TEST_ASSERT(args["loc"]["zip"] == "10001");
    }
}

TEST_CASE(ServerUnitFixture, test_parse_call_verb_back_to_back) {
    // Gemma frequently emits multiple invocations back-to-back. The
    // sentinel char-class includes `}` so the second `call:` is found
    // after the first closes.
    auto result = parse_tool_calls(
        "call:a{\"x\": 1}call:b{\"y\": 2}");
    TEST_ASSERT(result.tool_calls.size() == 2);
    if (result.tool_calls.size() == 2) {
        TEST_ASSERT(result.tool_calls[0].name == "a");
        auto args0 = json::parse(result.tool_calls[0].arguments);
        TEST_ASSERT(args0["x"] == 1);
        TEST_ASSERT(result.tool_calls[1].name == "b");
        auto args1 = json::parse(result.tool_calls[1].arguments);
        TEST_ASSERT(args1["y"] == 2);
    }
}

TEST_CASE(ServerUnitFixture, test_parse_call_verb_glued_to_word_rejected) {
    // No sentinel char before `call:` (glued to identifier) — pattern 5
    // must NOT match. `_` is a deliberate exception covered by its
    // own test; here we use a regular letter.
    auto result = parse_tool_calls("xcall:foo{\"a\": 1}");
    // Pattern 5 should NOT fire. Pattern 6 (bare-JSON sweep) sees
    // `{"a": 1}` but it has no `name`/`function` field, so it produces
    // no tool call either.
    TEST_ASSERT(result.tool_calls.empty());
    // `.` is not a sentinel either: prose like "narrative.call:" stays text.
    TEST_ASSERT(parse_tool_calls("narrative.call:foo{x:1}").tool_calls.empty());
}

// ─── Pattern 5 (cont.): PR #341 imports — narrative & quoting edge cases ─
//
// These tests originated in PR #341 alongside sse_emitter Pattern-B work
// and were relocated here when #341 was split. They focus on edge cases
// that complement the core call:<verb>{} suite above.

TEST_CASE(ServerUnitFixture, test_parse_call_verb_namespaced) {
    std::string text = "call:execute-bead:read-file{path: \"crates/foo/src/lib.rs\"}";
    auto result = parse_tool_calls(text);
    TEST_ASSERT(result.tool_calls.size() == 1);
    if (!result.tool_calls.empty()) {
        // Verb only — namespace stripped.
        TEST_ASSERT(result.tool_calls[0].name == "read-file");
        auto args = json::parse(result.tool_calls[0].arguments);
        TEST_ASSERT(args["path"] == "crates/foo/src/lib.rs");
    }
}

TEST_CASE(ServerUnitFixture, test_parse_call_verb_tool_allowed_filter) {
    std::string text = "call:disallowed_verb{x: 1}call:allowed_verb{y: 2}";
    json tools = json::array({
        {{"type", "function"}, {"function", {{"name", "allowed_verb"}}}}
    });
    auto result = parse_tool_calls(text, tools);
    TEST_ASSERT(result.tool_calls.size() == 1);
    if (!result.tool_calls.empty()) {
        TEST_ASSERT(result.tool_calls[0].name == "allowed_verb");
    }
}

TEST_CASE(ServerUnitFixture, test_parse_call_verb_inner_brace_in_string) {
    // The `{` and `}` inside the string value must not confuse the
    // balanced-brace scanner.
    std::string text = "call:foo{cmd: \"echo {not_a_brace} ok\"}";
    auto result = parse_tool_calls(text);
    TEST_ASSERT(result.tool_calls.size() == 1);
    if (!result.tool_calls.empty()) {
        auto args = json::parse(result.tool_calls[0].arguments);
        TEST_ASSERT(args["cmd"] == "echo {not_a_brace} ok");
    }
}

TEST_CASE(ServerUnitFixture, test_parse_call_verb_unquoted_keys) {
    // Relaxed-JSON path: bare keys get quoted.
    std::string text = "call:foo{path: \"x\", count: 3}";
    auto result = parse_tool_calls(text);
    TEST_ASSERT(result.tool_calls.size() == 1);
    if (!result.tool_calls.empty()) {
        auto args = json::parse(result.tool_calls[0].arguments);
        TEST_ASSERT(args["path"] == "x");
        TEST_ASSERT(args["count"] == 3);
    }
}
