// Unit tests for server components (shard 5/8) — no GPU, no model files required.
#include "test_server_unit_common.hpp"

// One model's shutdown drain, with no time left, cancels its own queued
// writes only: another model sharing the directory keeps its queue.
TEST_CASE(ServerUnitFixture, test_disk_drain_scoped_to_its_model) {
    MockBackendWithAdopt backend, backend_b;
    const std::string dir = test_tmp_path("luce_test_disk_scoped_drain").string();
    rm_rf(dir);
    DiskCacheConfig cfg; cfg.cache_dir = dir; cfg.min_tokens = 1;
    {
        std::array<uint8_t, 16> salt_a{}, salt_b{};
        salt_a[0] = 0x0A;
        salt_b[0] = 0x0B;
        DiskPrefixCache a(cfg, backend);
        DiskPrefixCache b(cfg, backend_b);
        a.set_identity_salt(salt_a);
        b.set_identity_salt(salt_b);
        TEST_ASSERT(a.init() && b.init());
        a.learn_layout(Checkpoint::of_cache_slot(0));
        b.learn_layout(Checkpoint::of_cache_slot(0));
        for (int i = 0; i < 8; ++i) {
            TEST_ASSERT(b.save(Checkpoint::of_cache_slot(0), disk_test_key(40, 2000 + 100 * i)));
        }
        a.drain(0.0);
        b.drain();
        TEST_ASSERT(b.entry_count() == 8);
        TEST_ASSERT(b.stats().write_cancelled == 0 && b.stats().writes == 8);
    }
    rm_rf(dir);
}

TEST_CASE(ServerUnitFixture, test_disk_cache_ttl_expiry) {
    MockBackendWithAdopt backend;
    const std::string dir = test_tmp_path("luce_test_disk_ttl").string();
    rm_rf(dir);
    uint64_t clock = 1000;
    DiskCacheConfig cfg; cfg.cache_dir = dir; cfg.min_tokens = 1;
    cfg.ttl_seconds = 100;
    const auto a = disk_test_key(40, 1);
    const auto b = disk_test_key(40, 500);
    const auto c = disk_test_key(40, 900);
    {
        DiskPrefixCache cache(cfg, backend);
        cache.set_clock([&]() { return clock; });
        TEST_ASSERT(cache.init());
        cache.learn_layout(Checkpoint::of_cache_slot(0));
        TEST_ASSERT(cache.save(Checkpoint::of_cache_slot(0), a));
        clock = 1090;
        TEST_ASSERT(cache.lookup(a, Checkpoint::of_cache_slot(1)));          // used at 1090
        clock = 1180;
        TEST_ASSERT(cache.lookup(a, Checkpoint::of_cache_slot(1)));          // 90 s idle: still alive
        clock = 1281;
        TEST_ASSERT(!cache.lookup(a, Checkpoint::of_cache_slot(1)));         // 101 s idle: expired + deleted
        TEST_ASSERT(cache.entry_count() == 0);
        TEST_ASSERT(dkv_files(dir).empty());

        // Insertion sweep: saving b deletes an expired c.
        TEST_ASSERT(cache.save(Checkpoint::of_cache_slot(0), c));
        clock = 1400;
        TEST_ASSERT(cache.save(Checkpoint::of_cache_slot(0), b));
        TEST_ASSERT(cache.entry_count() == 1);
        TEST_ASSERT(!cache.lookup(c, Checkpoint::of_cache_slot(1)));
    }
    {
        // Startup sweep: b expires while the server is down.
        clock = 1600;
        DiskPrefixCache cache(cfg, backend);
        cache.set_clock([&]() { return clock; });
        TEST_ASSERT(cache.init());
        TEST_ASSERT(cache.entry_count() == 0);
        TEST_ASSERT(dkv_files(dir).empty());
    }
    {
        // ttl 0 = never expire.
        DiskCacheConfig never = cfg; never.ttl_seconds = 0;
        DiskPrefixCache cache(never, backend);
        cache.set_clock([&]() { return clock; });
        TEST_ASSERT(cache.init());
        cache.learn_layout(Checkpoint::of_cache_slot(0));
        TEST_ASSERT(cache.save(Checkpoint::of_cache_slot(0), a));
        clock += 10ull * 365 * 24 * 3600;
        TEST_ASSERT(cache.lookup(a, Checkpoint::of_cache_slot(1)));
    }
    rm_rf(dir);
}

TEST_CASE(ServerUnitFixture, test_disk_cache_budget_lru_survives_restart) {
    MockBackendWithAdopt backend;
    const std::string dir = test_tmp_path("luce_test_disk_lru").string();
    const uint64_t one = one_file_size(backend, dir, 40);
    TEST_ASSERT(one > 0);
    uint64_t clock = 1;
    DiskCacheConfig cfg; cfg.cache_dir = dir; cfg.min_tokens = 1;
    cfg.ttl_seconds = 0;
    cfg.budget_bytes = (size_t)(one * 2 + one / 2);  // room for two files
    const auto a = disk_test_key(40, 1);
    const auto b = disk_test_key(40, 500);
    const auto c = disk_test_key(40, 900);
    const auto d = disk_test_key(40, 1300);
    {
        DiskPrefixCache cache(cfg, backend);
        cache.set_clock([&]() { return clock; });
        TEST_ASSERT(cache.init());
        cache.learn_layout(Checkpoint::of_cache_slot(0));
        clock = 1; TEST_ASSERT(cache.save(Checkpoint::of_cache_slot(0), a));
        clock = 2; TEST_ASSERT(cache.save(Checkpoint::of_cache_slot(0), b));
        clock = 3; TEST_ASSERT(cache.lookup(a, Checkpoint::of_cache_slot(1)));  // a is now newer than b
    }
    {
        // last_used came from the file: b (2) is the LRU, not a (created 1).
        DiskPrefixCache cache(cfg, backend);
        cache.set_clock([&]() { return clock; });
        TEST_ASSERT(cache.init());
        TEST_ASSERT(cache.entry_count() == 2);
        cache.learn_layout(Checkpoint::of_cache_slot(0));
        clock = 4; TEST_ASSERT(cache.save(Checkpoint::of_cache_slot(0), c));
        TEST_ASSERT(cache.total_bytes() <= cfg.budget_bytes);
        TEST_ASSERT(cache.entry_count() == 2);
        TEST_ASSERT(!cache.lookup(b, Checkpoint::of_cache_slot(1)));
        clock = 5; TEST_ASSERT(cache.lookup(a, Checkpoint::of_cache_slot(1)));
        clock = 6; TEST_ASSERT(cache.save(Checkpoint::of_cache_slot(0), d));   // evicts c (4)
        TEST_ASSERT(cache.total_bytes() <= cfg.budget_bytes);
        TEST_ASSERT(!cache.lookup(c, Checkpoint::of_cache_slot(1)));
        TEST_ASSERT(cache.lookup(a, Checkpoint::of_cache_slot(1)));
        TEST_ASSERT(cache.lookup(d, Checkpoint::of_cache_slot(1)));
    }
    {
        // A smaller budget is enforced at startup, before any request.
        DiskCacheConfig small = cfg; small.budget_bytes = (size_t)(one + one / 2);
        DiskPrefixCache cache(small, backend);
        cache.set_clock([&]() { return clock; });
        TEST_ASSERT(cache.init());
        TEST_ASSERT(cache.entry_count() == 1);
        TEST_ASSERT(cache.total_bytes() <= small.budget_bytes);
    }
    {
        // A snapshot larger than the whole budget is never written.
        DiskCacheConfig tiny = cfg; tiny.budget_bytes = (size_t)(one / 2);
        DiskPrefixCache t(tiny, backend);
        TEST_ASSERT(t.init());
        t.learn_layout(Checkpoint::of_cache_slot(0));
        TEST_ASSERT(!t.disabled());
        TEST_ASSERT(!t.save(Checkpoint::of_cache_slot(0), disk_test_key(40, 7000)));
        TEST_ASSERT(t.total_bytes() <= tiny.budget_bytes);
    }
    rm_rf(dir);
}

TEST_CASE(ServerUnitFixture, test_disk_cache_duplicate_save_refreshes_ttl_after_restart) {
    MockBackendWithAdopt backend;
    const std::string dir = test_tmp_path("luce_test_disk_duplicate_touch").string();
    const auto key = disk_test_key(40);
    for (bool async : {false, true}) {
        rm_rf(dir);
        uint64_t now = 100000;
        DiskCacheConfig cfg; cfg.cache_dir = dir; cfg.min_tokens = 1; cfg.ttl_seconds = 100;
        {
            DiskPrefixCache cache(cfg, backend);
            cache.set_clock([&] { return now; });
            TEST_ASSERT(cache.init());
            TEST_ASSERT(cache.save(Checkpoint::of_cache_slot(0), key));
            cache.drain();
            now += 90;
            const auto ref = backend.snapshot_ref(0);
            TEST_ASSERT(async ? cache.save_async(OwnedSnapshot::clone_to_host(
                ref.ctx, ref.cur_pos, ref.last_tok), key) : cache.save(Checkpoint::of_cache_slot(0), key));
            TEST_ASSERT(cache.stats().writes == 1);
        }
        now += 60;  // expired from creation, alive from the duplicate save
        {
            DiskPrefixCache cache(cfg, backend);
            cache.set_clock([&] { return now; });
            TEST_ASSERT(cache.init());
            TEST_ASSERT(cache.entry_count() == 1);
            TEST_ASSERT(cache.lookup(key, Checkpoint::of_cache_slot(1)));
        }
    }
    rm_rf(dir);
}

TEST_CASE(ServerUnitFixture, test_disk_cache_restart_restores_and_rejects_other_identity) {
    MockBackendWithAdopt backend;
    const std::string dir = test_tmp_path("luce_test_disk_restart").string();
    rm_rf(dir);
    DiskCacheConfig cfg; cfg.cache_dir = dir; cfg.min_tokens = 1;
    std::array<uint8_t, 16> q4{}; q4[0] = 4;
    std::array<uint8_t, 16> q8{}; q8[0] = 8;
    const auto key = disk_test_key(40);
    {
        DiskPrefixCache cache(cfg, backend);
        cache.set_identity_salt(q4);
        TEST_ASSERT(cache.init());
        cache.learn_layout(Checkpoint::of_cache_slot(0));
        TEST_ASSERT(cache.save(Checkpoint::of_cache_slot(0), key, "replay-text"));
    }
    {
        // Same identity after a restart: the index is rebuilt from disk and
        // the first lookup hits before any live snapshot exists.
        DiskPrefixCache cache(cfg, backend);
        cache.set_identity_salt(q4);
        TEST_ASSERT(cache.init());
        TEST_ASSERT(cache.entry_count() == 1);
        std::vector<std::string> aux;
        cache.for_each_aux([&](const std::string & blob) { aux.push_back(blob); });
        TEST_ASSERT(aux.size() == 1 && aux[0] == "replay-text");
        TEST_ASSERT(cache.longest_prefix(key).len == 40);
        backend.adopted_cur_pos_ = 0;
        TEST_ASSERT(cache.lookup(key, Checkpoint::of_cache_slot(1)));
        TEST_ASSERT(backend.adopted_cur_pos_ == MockBackendWithLayout::kMaxPos);
    }
    {
        // Another KV type/model identity: never restored, still indexed so
        // the budget and the TTL cover it.
        DiskPrefixCache cache(cfg, backend);
        cache.set_identity_salt(q8);
        TEST_ASSERT(cache.init());
        TEST_ASSERT(cache.entry_count() == 1);
        size_t other_aux = 0;
        cache.for_each_aux([&](const std::string &) { ++other_aux; });
        TEST_ASSERT(other_aux == 0);
        TEST_ASSERT(cache.longest_prefix(key).len == 0);
        TEST_ASSERT(!cache.lookup(key, Checkpoint::of_cache_slot(1)));
        cache.learn_layout(Checkpoint::of_cache_slot(0));
        TEST_ASSERT(cache.longest_prefix(key).len == 0);
        TEST_ASSERT(!cache.lookup(key, Checkpoint::of_cache_slot(1)));
        TEST_ASSERT(dkv_files(dir).size() == 1);
    }
    rm_rf(dir);
}

TEST_CASE(ServerUnitFixture, test_disk_cache_init_deletes_corrupt_files) {
    MockBackendWithAdopt backend;
    const std::string dir = test_tmp_path("luce_test_disk_corrupt").string();
    rm_rf(dir);
    DiskCacheConfig cfg; cfg.cache_dir = dir; cfg.min_tokens = 1;
    const auto good = disk_test_key(40, 1);
    const auto cut = disk_test_key(40, 300);
    const auto old = disk_test_key(40, 600);
    std::string layout_dir;
    {
        DiskPrefixCache cache(cfg, backend);
        TEST_ASSERT(cache.init());
        cache.learn_layout(Checkpoint::of_cache_slot(0));
        TEST_ASSERT(cache.save(Checkpoint::of_cache_slot(0), good));
        TEST_ASSERT(cache.save(Checkpoint::of_cache_slot(0), cut));
        TEST_ASSERT(cache.save(Checkpoint::of_cache_slot(0), old));
    }
    auto files = dkv_files(dir);
    TEST_ASSERT(files.size() == 3);
    layout_dir = fs::path(files[0]).parent_path().string();
    auto path_of = [&](const std::vector<int32_t> & k) {
        const PrefixHash h = hash_prefix(k.data(), (int)k.size());
        static const char * hx = "0123456789abcdef";
        std::string name;
        for (uint8_t byte : h) { name += hx[byte >> 4]; name += hx[byte & 15]; }
        return layout_dir + "/" + name + ".dkv";
    };
    // Truncated (crash or full disk mid-write).
    fs::resize_file(path_of(cut), fs::file_size(path_of(cut)) - 7);
    // Older format version.
    if (FILE * f = std::fopen(path_of(old).c_str(), "r+b")) {
        const uint32_t v3 = 3;
        std::fseek(f, 4, SEEK_SET);
        std::fwrite(&v3, 4, 1, f);
        std::fclose(f);
    }
    // Garbage and a temp file left by an interrupted write.
    { FILE * f = std::fopen((layout_dir + "/" + std::string(32, 'a') + ".dkv").c_str(), "wb");
      std::fputs("not a snapshot", f); std::fclose(f); }
    { FILE * f = std::fopen((layout_dir + "/" + std::string(32, 'b') + ".dkv.tmp").c_str(), "wb");
      std::fputs("partial", f); std::fclose(f); }
    {
        DiskPrefixCache cache(cfg, backend);
        TEST_ASSERT(cache.init());
        TEST_ASSERT(cache.entry_count() == 1);
        files = dkv_files(dir);
        TEST_ASSERT(files.size() == 1 && files[0] == path_of(good));
        TEST_ASSERT(cache.lookup(good, Checkpoint::of_cache_slot(1)));
    }
    rm_rf(dir);
}

#if !defined(_WIN32)
// A second server: a child process forked before this one opens the
// directory, so its store is its own. `script` runs there, one step per
// byte the parent sends; each step's result comes back as one byte.
namespace {
struct OtherServer {
    pid_t pid = -1;
    int to_child = -1, from_child = -1;
    explicit OtherServer(const std::function<bool(int)> & script) {
        int down[2], up[2];
        if (::pipe(down) != 0 || ::pipe(up) != 0) return;
        std::fflush(nullptr);
        pid = ::fork();
        if (pid == 0) {
            ::close(down[1]);
            ::close(up[0]);
            char step = 0;
            while (::read(down[0], &step, 1) == 1) {
                const char ok = script(step) ? 1 : 0;
                if (::write(up[1], &ok, 1) != 1) break;
            }
            ::_exit(0);
        }
        ::close(down[0]);
        ::close(up[1]);
        to_child = down[1];
        from_child = up[0];
    }
    bool run(int step) {
        const char c = (char)step;
        char ok = 0;
        return pid > 0 && ::write(to_child, &c, 1) == 1 && ::read(from_child, &ok, 1) == 1 && ok == 1;
    }
    ~OtherServer() {
        if (to_child >= 0) ::close(to_child);
        if (from_child >= 0) ::close(from_child);
        int status = 0;
        if (pid > 0) ::waitpid(pid, &status, 0);
    }
};
}  // namespace

namespace {
uint64_t dkv_bytes(const std::string & dir) {
    uint64_t total = 0;
    for (const auto & path : dkv_files(dir)) total += (uint64_t)fs::file_size(path);
    return total;
}
}  // namespace

// Two servers on one directory: both keep a disk cache, the directory keeps
// one budget across both (the least recently used file of either goes when
// one of them publishes), one identity is served by one server only, and an
// older server's exclusive lock stays refused while they run.
TEST_CASE(ServerUnitFixture, test_disk_store_shared_by_two_servers) {
    MockBackendWithAdopt backend;
    std::array<uint8_t, 16> salt_a{}, salt_b{};
    salt_a[0] = 0x0A;
    salt_b[0] = 0x0B;
    const std::string dir = test_tmp_path("luce_test_disk_two_servers").string();
    const uint64_t one = one_file_size(backend, dir, 40);
    TEST_ASSERT(one > 0);
    DiskCacheConfig cfg; cfg.cache_dir = dir; cfg.min_tokens = 1; cfg.ttl_seconds = 0;
    cfg.budget_bytes = (size_t)(one * 3 + one / 2);  // room for three files
    const auto a1 = disk_test_key(40, 1), a2 = disk_test_key(40, 100);
    const auto b1 = disk_test_key(40, 500), b2 = disk_test_key(40, 600);
    std::unique_ptr<DiskPrefixCache> b;
    uint64_t clock_b = 0;
    OtherServer other([&](int step) {
        if (step == 1) {
            // Server B starts beside A, writes two files, and cannot serve A's identity.
            b = std::make_unique<DiskPrefixCache>(cfg, backend);
            b->set_identity_salt(salt_b);
            b->set_clock([&] { return clock_b; });
            if (!b->init() || b->disabled()) return false;
            b->learn_layout(Checkpoint::of_cache_slot(0));
            clock_b = 10; if (!b->save(Checkpoint::of_cache_slot(0), b1)) return false;
            clock_b = 11; if (!b->save(Checkpoint::of_cache_slot(0), b2)) return false;
            b->drain();
            DiskPrefixCache same_as_a(cfg, backend);
            same_as_a.set_identity_salt(salt_a);
            return same_as_a.init() && same_as_a.disabled() && dkv_files(dir).size() == 3;
        }
        // Server B lost b1 to A's publish and keeps b2. Its index still lists
        // b1, and saving b1 again writes it again.
        clock_b = 30;
        if (!b->lookup(b2, Checkpoint::of_cache_slot(1))) return false;
        clock_b = 31;
        if (!b->save(Checkpoint::of_cache_slot(0), b1)) return false;
        b->drain();
        return b->lookup(b1, Checkpoint::of_cache_slot(1));
    });
    TEST_ASSERT(other.pid > 0);
    {
        uint64_t clock_a = 12;
        DiskPrefixCache a(cfg, backend);
        a.set_identity_salt(salt_a);
        a.set_clock([&] { return clock_a; });
        TEST_ASSERT(a.init() && !a.disabled());
        a.learn_layout(Checkpoint::of_cache_slot(0));
        TEST_ASSERT(a.save(Checkpoint::of_cache_slot(0), a1));
        a.drain();
        // An older server, which takes the directory exclusively, is refused.
        const int fd = ::open((dir + "/.lock").c_str(), O_RDWR | O_CLOEXEC);
        TEST_ASSERT(fd >= 0 && ::flock(fd, LOCK_EX | LOCK_NB) != 0);
        if (fd >= 0) ::close(fd);
        TEST_ASSERT(other.run(1));
        // A's next file needs room: the directory's LRU file is B's b1 (10),
        // not A's own a1 (12), and the directory stays within the budget.
        clock_a = 20;
        TEST_ASSERT(a.save(Checkpoint::of_cache_slot(0), a2));
        a.drain();
        const auto files = dkv_files(dir);
        TEST_ASSERT(files.size() == 3);
        TEST_ASSERT(dkv_bytes(dir) <= cfg.budget_bytes);
        TEST_ASSERT(a.lookup(a1, Checkpoint::of_cache_slot(1)));
        TEST_ASSERT(a.lookup(a2, Checkpoint::of_cache_slot(1)));
        TEST_ASSERT(other.run(2));
    }
    rm_rf(dir);
}

// A server that holds the directory's index lock for good (stopped, or stuck
// on a slow disk) costs this one the write, not a hung drain or shutdown.
TEST_CASE(ServerUnitFixture, test_disk_store_index_lock_held_by_a_stuck_server) {
    MockBackendWithAdopt backend;
    const std::string dir = test_tmp_path("luce_test_disk_stuck_index").string();
    rm_rf(dir);
    DiskCacheConfig cfg; cfg.cache_dir = dir; cfg.min_tokens = 1; cfg.ttl_seconds = 0;
    {
        DiskPrefixCache cache(cfg, backend);
        TEST_ASSERT(cache.init() && !cache.disabled());
        cache.learn_layout(Checkpoint::of_cache_slot(0));
        const int stuck = ::open((dir + "/.index.lock").c_str(), O_RDWR | O_CLOEXEC);
        TEST_ASSERT(stuck >= 0 && ::flock(stuck, LOCK_EX | LOCK_NB) == 0);
        const auto key = disk_test_key(40, 1);
        TEST_ASSERT(cache.save(Checkpoint::of_cache_slot(0), key));
        const auto t0 = std::chrono::steady_clock::now();
        cache.drain(0.5);
        TEST_ASSERT(std::chrono::steady_clock::now() - t0 < std::chrono::seconds(5));
        TEST_ASSERT(!cache.lookup(key, Checkpoint::of_cache_slot(1)));
        // Once the lock is free, the next write lands.
        ::close(stuck);
        TEST_ASSERT(cache.save(Checkpoint::of_cache_slot(0), key));
        cache.drain();
        TEST_ASSERT(cache.lookup(key, Checkpoint::of_cache_slot(1)));
    }
    rm_rf(dir);
}

// A temporary file a writer holds survives another server's start-up; one
// nobody holds (an interrupted write) is removed.
TEST_CASE(ServerUnitFixture, test_disk_store_keeps_temporaries_being_written) {
    MockBackendWithAdopt backend;
    const std::string dir = test_tmp_path("luce_test_disk_live_temp").string();
    rm_rf(dir);
    const std::string layout_dir = dir + "/" + std::string(32, 'c');
    fs::create_directories(layout_dir);
    const std::string live = layout_dir + "/" + std::string(32, 'd') + ".dkv.tmp";
    const std::string stale = layout_dir + "/" + std::string(32, 'e') + ".dkv.tmp";
    const int live_fd = ::open(live.c_str(), O_WRONLY | O_CREAT | O_CLOEXEC, 0644);
    TEST_ASSERT(live_fd >= 0 && ::flock(live_fd, LOCK_EX | LOCK_NB) == 0);
    { FILE * f = std::fopen(stale.c_str(), "wb"); std::fputs("partial", f); std::fclose(f); }
    {
        // Started in another process, as another server would.
        OtherServer other([&](int) {
            DiskCacheConfig cfg; cfg.cache_dir = dir; cfg.min_tokens = 1;
            DiskPrefixCache cache(cfg, backend);
            return cache.init() && !cache.disabled();
        });
        TEST_ASSERT(other.run(1));
    }
    TEST_ASSERT(fs::exists(live));
    TEST_ASSERT(!fs::exists(stale));
    ::close(live_fd);
    rm_rf(dir);
}

#endif  // #if !defined(_WIN32)
TEST_CASE(ServerUnitFixture, test_disk_cache_verifies_stored_tokens) {
    MockBackendWithAdopt backend;
    const std::string dir = test_tmp_path("luce_test_disk_tokens").string();
    rm_rf(dir);
    DiskCacheConfig cfg; cfg.cache_dir = dir; cfg.min_tokens = 1;
    const auto key = disk_test_key(40);
    DiskPrefixCache cache(cfg, backend);
    TEST_ASSERT(cache.init());
    cache.learn_layout(Checkpoint::of_cache_slot(0));
    TEST_ASSERT(cache.save(Checkpoint::of_cache_slot(0), key));
    cache.drain();
    const auto files = dkv_files(dir);
    TEST_ASSERT(files.size() == 1);
    // The stored key sits right before the (empty) aux blob, the payload
    // and the 8-byte checksum.
    uint64_t payload = 0;
    FILE * f = std::fopen(files[0].c_str(), "r+b");
    TEST_ASSERT(f != nullptr);
    std::fseek(f, 52, SEEK_SET);
    TEST_ASSERT(std::fread(&payload, 8, 1, f) == 1);
    const long tokens_at = (long)(fs::file_size(files[0]) - payload - 8 - 4 - 4 * key.size());
    const int32_t other = 999999;
    std::fseek(f, tokens_at + 4 * 10, SEEK_SET);
    std::fwrite(&other, 4, 1, f);
    std::fclose(f);
    // Same hash in the index, different stored tokens: rejected and deleted.
    TEST_ASSERT(!cache.lookup(key, Checkpoint::of_cache_slot(1)));
    TEST_ASSERT(dkv_files(dir).empty());
    rm_rf(dir);
}

TEST_CASE(ServerUnitFixture, test_disk_cache_longest_prefix_and_prune_ancestors) {
    MockBackendWithAdopt backend;
    const std::string dir = test_tmp_path("luce_test_disk_prefix_probe").string();
    rm_rf(dir);
    DiskCacheConfig cfg; cfg.cache_dir = dir; cfg.min_tokens = 1;
    DiskPrefixCache cache(cfg, backend);
    TEST_ASSERT(cache.init());
    cache.learn_layout(Checkpoint::of_cache_slot(0));
    const auto turn3 = disk_test_key(60);
    const std::vector<int32_t> turn1(turn3.begin(), turn3.begin() + 40);
    const std::vector<int32_t> turn2(turn3.begin(), turn3.begin() + 48);
    TEST_ASSERT(cache.save(Checkpoint::of_cache_slot(0), turn1));
    TEST_ASSERT(cache.save(Checkpoint::of_cache_slot(0), turn2));

    // Deepest restorable prefix, without reading any file.
    auto probe = cache.longest_prefix(turn3);
    TEST_ASSERT(probe.len == 48 && probe.cur_pos == MockBackendWithLayout::kMaxPos);
    auto diverged = turn3; diverged[45] = -7;
    TEST_ASSERT(cache.longest_prefix(diverged).len == 40);
    TEST_ASSERT(cache.longest_prefix(disk_test_key(60, 5000)).len == 0);
    TEST_ASSERT(cache.longest_prefix(turn1).len == 40);

    // A deeper state of the session supersedes turn2, but the shared head
    // (<= keep_max) stays for other sessions.
    TEST_ASSERT(cache.save(Checkpoint::of_cache_slot(0), turn3));
    TEST_ASSERT(cache.prune_ancestors(turn3, 40) == 1);
    TEST_ASSERT(cache.entry_count() == 2);
    TEST_ASSERT(cache.longest_prefix(diverged).len == 40);
    // Without a head at or below keep_max, the shallowest ancestor stays
    // in its place (a long system/tools head).
    TEST_ASSERT(cache.prune_ancestors(turn3, 0) == 0);
    TEST_ASSERT(cache.entry_count() == 2);
    TEST_ASSERT(cache.longest_prefix(diverged).len == 40);
    TEST_ASSERT(cache.longest_prefix(turn3).len == 60);
    const auto turn4 = disk_test_key(70);
    TEST_ASSERT(cache.save(Checkpoint::of_cache_slot(0), turn4));
    TEST_ASSERT(cache.prune_ancestors(turn4, 0) == 1);  // turn3; turn1 stays
    TEST_ASSERT(cache.longest_prefix(diverged).len == 40);
    rm_rf(dir);
}

TEST_CASE(ServerUnitFixture, test_disk_cache_write_failure_is_not_fatal) {
    MockBackendWithAdopt backend;
    const std::string dir = test_tmp_path("luce_test_disk_write_fail").string();
    rm_rf(dir);
    DiskCacheConfig cfg; cfg.cache_dir = dir; cfg.min_tokens = 1;
    DiskPrefixCache cache(cfg, backend);
    TEST_ASSERT(cache.init());
    cache.learn_layout(Checkpoint::of_cache_slot(0));
    TEST_ASSERT(cache.save(Checkpoint::of_cache_slot(0), disk_test_key(40)));
    cache.drain();
    const std::string layout_dir = fs::path(dkv_files(dir)[0]).parent_path().string();
    // Block the directory with a file: a deterministic write failure on
    // Windows and POSIX, including runs as root. Restore the original file.
    const std::string backup_dir = layout_dir + ".backup";
    fs::rename(layout_dir, backup_dir);
    FILE * blocker = std::fopen(layout_dir.c_str(), "wb");
    TEST_ASSERT(blocker != nullptr);
    std::fclose(blocker);
    const bool queued = cache.save(Checkpoint::of_cache_slot(0), disk_test_key(40, 800));
    cache.drain();
    fs::remove(layout_dir);
    fs::rename(backup_dir, layout_dir);
    TEST_ASSERT(queued);
    TEST_ASSERT(cache.stats().write_failures == 1);
    TEST_ASSERT(cache.entry_count() == 1);
    TEST_ASSERT(dkv_files(dir).size() == 1);
    TEST_ASSERT(!cache.lookup(disk_test_key(40, 800), Checkpoint::of_cache_slot(1)));
    rm_rf(dir);
}

// Commit `prompt` as an inline snapshot at its end, the way a request does.
namespace {
int commit_turn(HttpServer & server, DiskPayloadBackend & backend,
                const std::vector<int32_t> & prompt, int restore_slot = -1,
                bool compressed = false) {
    PrefixCache & cache = SchedulerTestHarness::prefix_cache(server);
    auto reservation = cache.reserve_inline_snap(
        prompt, restore_slot >= 0 ? backend.snapshot_cur_pos(restore_slot) : 0,
        /*prefer_tools_boundary=*/false, /*forced_cut=*/(int)prompt.size(),
        restore_slot, [&](int tokens) { return backend.snapshot_bytes_estimate(tokens); });
    if (!reservation.active()) return -1;
    const int slot = reservation.slot();
    SchedulerTestHarness::clear_for_capture(server, reservation);
    backend.put(slot, (int)prompt.size());
    SchedulerTestHarness::finalize_inline_snapshot(
        server, prompt, std::move(reservation), slot, (int)prompt.size(),
        restore_slot, compressed);
    return slot;
}
}  // namespace

TEST_CASE(ServerUnitFixture,
        test_engine_private_restorable_prefix_tokens_skips_full_unrestorable_and_disk) {
    struct PrivateCheckpointEngine final : BatchEngine {
        bool full_restorable = true;
        bool short_restorable = true;

        int slot_count() const override { return 1; }
        int max_context() const override { return 64; }
        bool supports_prefix_store() const override { return true; }
        bool prefix_store_in_backend_snapshots() const override { return false; }
        bool prefix_checkpoint_restorable(PrefixStoreRef ref) const override {
            if (ref.id == 1 && ref.tokens == 4) return full_restorable;
            if (ref.id == 3 && ref.tokens == 2) return short_restorable;
            return false;
        }
        bool token_is_eos(int32_t token) const override { return token == 2; }
        StepPlanLimits step_plan_limits(int) const override { return {1, 1, 1, 1}; }
        AdmitResult admit(uint64_t, const std::vector<int32_t> &, const SamplerCfg &) override {
            return {};
        }
        StepResult step(const StepPlan &) override { return {}; }
        void retire(int) override {}
    };

    const std::string path = write_deepseek_marker_tokenizer_fixture();
    Tokenizer tokenizer;
    TEST_ASSERT(tokenizer.load_from_gguf(path.c_str()));
    const std::string dir = test_tmp_path("luce_test_private_prefix_disk").string();
    rm_rf(dir);

    auto owner = std::make_unique<DiskPayloadBackend>();
    auto & backend = *owner;
    LuceEngine engine(std::move(owner));
    ServerConfig config = disk_session_config(dir);
    HttpServer server(engine, tokenizer, config);
    const std::vector<int32_t> prompt = {1, 100, 3, 101};

    // Seed a full-prompt disk cache entry first; an engine-private BatchEngine
    // must skip probing it in restorable_prefix_tokens().
    TEST_ASSERT(commit_turn(server, backend, prompt) >= 0);
    SchedulerTestHarness::flush_sessions(server);
    TEST_ASSERT(SchedulerTestHarness::disk_cache(server).longest_prefix(prompt).len == 4);

    PrefixCache & cache = SchedulerTestHarness::prefix_cache(server);
    cache.confirm_inline_snap(/*slot=*/0, /*target_cut=*/4, prompt);  // full prompt (restorable): must still be skipped
    cache.confirm_inline_snap(/*slot=*/1, /*target_cut=*/3, prompt);  // unrestorable: must be skipped
    cache.confirm_inline_snap(/*slot=*/2, /*target_cut=*/2, prompt);  // strictly shorter & restorable

    PrivateCheckpointEngine priv;
    SchedulerTestHarness::attach_engine_checkpoints(server, priv);

    // Even with slot 0 (full prompt) marked restorable, probe must skip it and
    // skip unrestorable slot 1 to return slot 2 (len 2).
    TEST_ASSERT(SchedulerTestHarness::ram_restorable_prefix_tokens(server, prompt) == 2);

    DiskPrefixCachePolicy full_policy;
    full_policy.mode = DiskPrefixCacheMode::Full;
    const auto restorable =
        SchedulerTestHarness::restorable_prefix_tokens(server, prompt, full_policy);
    TEST_ASSERT(restorable.tokens == 2);
    TEST_ASSERT(std::strcmp(restorable.source, "ram") == 0);

    // Without the shorter restorable entry, full-prompt RAM and disk must both be skipped.
    priv.short_restorable = false;
    const auto none =
        SchedulerTestHarness::restorable_prefix_tokens(server, prompt, full_policy);
    TEST_ASSERT(none.tokens == 0);
    TEST_ASSERT(std::strcmp(none.source, "none") == 0);

    rm_rf(dir);
    unlink(path.c_str());
}

#if !defined(_WIN32)  // socketpair()
// The single-request engine: generates `reply` for every request and keeps the
// snapshots that go to the disk cache.
namespace {
struct ScriptedDiskBackend : DiskPayloadBackend {
    std::vector<int32_t> reply;

    GenerateResult generate_impl(const GenerateRequest & req, const DaemonIO & io) override {
        if (req.snap_slot >= 0 && req.snap_pos > 0) put(req.snap_slot, req.snap_pos);
        GenerateResult result;
        result.succeed();
        for (const int32_t token : reply) {
            result.tokens.push_back(token);
            if (io.on_token && !io.on_token(token)) break;
        }
        live_position = (int) (req.prompt.size() + result.tokens.size()) - 1;
        return result;
    }
    GenerateResult restore_and_generate_impl(int, const GenerateRequest & req,
                                             const DaemonIO & io) override {
        return generate_impl(req, io);
    }
};
}  // namespace

// A model can leave a character unfinished: most emoji are three tokens in
// Qwen's vocabulary, each of them sampled. The client gets U+FFFD in its place.
// What the server keeps of the turn holds the bytes as generated, and an
// exception over them on the serving thread ends the server for every client.
TEST_CASE(ServerUnitFixture, test_unfinished_character_in_a_tool_call) {
    struct Model {
        const char * arch, * codec;
        std::vector<std::string> control, user_defined;
        std::string before, after;  // the call around its argument
        std::vector<std::string> words = {};
    };
    const std::string qwen_open = "</think>\n\n<tool_call>\n<function=bash>\n<parameter=command>\n",
                      qwen_close = "\n</parameter>\n</function>\n</tool_call>";
    const Model models[] = {
        {"qwen35", "qwen3.5", kQwenControlTokens, kQwenUserDefinedTokens, qwen_open, qwen_close},
        {"qwen35", "qwen3.8", kQwenControlTokens, kQwenUserDefinedTokens, qwen_open, qwen_close},
        {"deepseek41", "deepseek4.1", {"<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>"},
         {"<｜User｜>", "<｜Assistant｜>", "<think>", "</think>", "｜DSML｜"},
         "</think>\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"bash\">\n"
         "<｜DSML｜ parameter name=\"command\" string=\"true\">",
         "</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>"},
        {"muse_glimmer", "muse-glimmer",
         {"<|begin_of_text|>", "<|eot|>", "<|eom|>", "<|start|>", "<|message|>"}, {},
         " to=bash<|message|><atem:function_calls>\n<atem:invoke name=\"bash\">\n"
         "<atem:parameter name=\"command\">",
         "</atem:parameter>\n</atem:invoke>\n</atem:function_calls>", {" to", "assistant"}},
        {"laguna", "", {"<pad>", "</assistant>", "<assistant>", "<user>", "</user>", "<system>", "</system>"},
         {"<think>", "</think>", "<tool_call>", "</tool_call>", "<arg_key>", "</arg_key>",
          "<arg_value>", "</arg_value>"},
         "</think>\n<tool_call>bash\n<arg_key>command</arg_key>\n<arg_value>",
         "</arg_value>\n</tool_call>"},
    };
    const json parameters = {{"type", "object"}, {"properties", {{"command", {{"type", "string"}}}}}};
    const std::string dir = test_tmp_path("luce_test_unfinished_character").string();
    std::string bytes;
    for (int b = 0; b < 256; ++b) bytes.push_back((char) b);

    for (const Model & m : models) {
        const std::string path = write_pflash_bpe_tokenizer_fixture(m.words, bytes, m.control, m.user_defined);
        Tokenizer tokenizer;
        TEST_ASSERT(tokenizer.load_from_gguf(path.c_str()));
        unlink(path.c_str());
        const auto turn = [&](const std::string & text) {
            std::vector<int32_t> ids = tokenizer.encode(text);
            TEST_ASSERT(tokenizer.decode(ids) == text);
            ids.push_back(tokenizer.eos_id());
            return ids;
        };
        for (int variant = 0; variant < 4; ++variant) {
            const bool concurrent = variant & 1, stream = variant & 2;
            const std::string name = std::string(m.arch) + " " + m.codec +
                (concurrent ? ", concurrent" : "") + (stream ? ", stream" : "");
            rm_rf(dir);
            auto single = std::make_unique<ScriptedDiskBackend>();
            auto batch = std::make_unique<ScriptedReplySeqBackend>();
            batch->engine.eos = tokenizer.eos_id();
            std::vector<int32_t> & reply = concurrent ? batch->engine.reply : single->reply;
            std::unique_ptr<ModelBackend> backend;
            if (concurrent) backend = std::move(batch);
            else backend = std::move(single);
            LuceEngine engine(std::move(backend));
            ServerConfig config = disk_session_config(dir);
            config.arch = m.arch;
            config.chat_codec = m.codec;
            config.max_ctx = 4096;
            config.admission_coalesce_ms = 0;
            HttpServer server(engine, tokenizer, config);
            if (const auto format = chat_format_for_arch(m.arch)) server.set_chat_format(*format);
            TEST_ASSERT(SchedulerTestHarness::start_worker(server));

            json messages = json::array({{{"role", "user"}, {"content", "Say ok."}}});
            const auto send = [&](const std::string & generated) {
                reply = turn(generated);
                int sockets[2] = {-1, -1};
                TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sockets) == 0);
                TEST_ASSERT(SchedulerTestHarness::route(server, sockets[0], "/v1/chat/completions", {
                    {"model", "test"}, {"max_tokens", 512}, {"stream", stream}, {"tool_checks", false},
                    {"messages", messages},
                    {"tools", json::array({{{"type", "function"},
                                            {"function", {{"name", "bash"}, {"parameters", parameters}}}}})}}));
                close(sockets[0]);
                std::string wire;
                char buf[4096];
                for (ssize_t n; (n = read(sockets[1], buf, sizeof(buf))) > 0;) wire.append(buf, (size_t) n);
                close(sockets[1]);
                return wire;
            };
            const std::string called = send(m.before + "echo \xF0\x9F ok" + m.after);
            const size_t id_at = called.find("\"call_") + 1;
            TEST_ASSERT_MSG(id_at != 0 && called.find("\xEF\xBF\xBD") != std::string::npos, name + ": " + called);

            // The client sends the call back as it got it, with its result.
            const std::string id = called.substr(id_at, called.find('"', id_at) - id_at);
            messages.push_back({{"role", "assistant"}, {"content", ""}, {"tool_calls", json::array({
                {{"id", id}, {"type", "function"},
                 {"function", {{"name", "bash"},
                               {"arguments", "{\"command\": \"echo \xEF\xBF\xBD\xEF\xBF\xBD ok\"}"}}}}})}});
            messages.push_back({{"role", "tool"}, {"tool_call_id", id}, {"content", "ok"}});
            const std::string answered = send("Done.");
            TEST_ASSERT_MSG(answered.find("Done.") != std::string::npos, name + ": " + answered);
        }
    }
    rm_rf(dir);
}

#endif  // #if !defined(_WIN32)  // socketpair()
TEST_CASE(ServerUnitFixture, test_disk_session_compressed_snapshot_keeps_ram_reuse_without_disk_key) {
    const std::string path = write_deepseek_marker_tokenizer_fixture();
    Tokenizer tokenizer;
    TEST_ASSERT(tokenizer.load_from_gguf(path.c_str()));
    const std::string dir = test_tmp_path("luce_test_session_compressed").string();
    rm_rf(dir);
    {
        auto owner = std::make_unique<DiskPayloadBackend>();
        auto & backend = *owner;
        LuceEngine engine(std::move(owner));
        ServerConfig config = disk_session_config(dir);
        config.prefix_cache_cap = 1;
        HttpServer server(engine, tokenizer, config);
        const std::vector<int32_t> view = {1, 100, 3, 101, 4};
        const int slot = commit_turn(server, backend, view, -1, true);
        TEST_ASSERT(slot >= 0);
        TEST_ASSERT(SchedulerTestHarness::prefix_cache(server).lookup_candidate(view, 5).second == 5);
        SchedulerTestHarness::flush_sessions(server);
        auto & disk = SchedulerTestHarness::disk_cache(server);
        TEST_ASSERT(disk.stats().writes == 0);
        // Evict the compressed state: raw sessions still persist normally.
        const std::vector<int32_t> raw = {1, 200, 3, 201, 4};
        TEST_ASSERT(commit_turn(server, backend, raw) >= 0);
        disk.drain();
        TEST_ASSERT(disk.stats().writes == 0);
        SchedulerTestHarness::flush_sessions(server);
        TEST_ASSERT(disk.stats().writes == 1);
        TEST_ASSERT(disk.longest_prefix(view).len == 0);
        TEST_ASSERT(disk.longest_prefix(raw).len == 5);
    }
    rm_rf(dir);
    unlink(path.c_str());
}

// Disk prefix cache identity must include the standalone --ple table so restarting
// with a different shape-compatible PLE file never restores stale KV/recurrent state.
TEST_CASE(ServerUnitFixture, test_disk_session_ple_path_changes_identity) {
    const std::string tok_path = write_deepseek_marker_tokenizer_fixture();
    Tokenizer tokenizer;
    TEST_ASSERT(tokenizer.load_from_gguf(tok_path.c_str()));
    const std::string dir = test_tmp_path("luce_test_session_ple_salt").string();
    const std::string model_file = test_tmp_path("luce_test_ple_model.gguf").string();
    const std::string ple_a = test_tmp_path("luce_test_ple_a.gguf").string();
    const std::string ple_b = test_tmp_path("luce_test_ple_b.gguf").string();
    rm_rf(dir);
    {
        std::ofstream(model_file, std::ios::binary) << "MODEL_BYTES_V1";
        std::ofstream(ple_a, std::ios::binary) << "PLE_TABLE_A_CONTENT";
        std::ofstream(ple_b, std::ios::binary) << "PLE_TABLE_B_CONTENT";
    }
    const std::vector<int32_t> prompt = {1, 100, 3, 101, 4};
    {
        auto owner = std::make_unique<DiskPayloadBackend>();
        auto & backend = *owner;
        LuceEngine engine(std::move(owner));
        ServerConfig config = disk_session_config(dir);
        config.model_path = model_file;
        config.ple_path = ple_a;
        HttpServer server(engine, tokenizer, config);
        TEST_ASSERT(commit_turn(server, backend, prompt) >= 0);
        SchedulerTestHarness::flush_sessions(server);
        TEST_ASSERT(SchedulerTestHarness::disk_cache(server).longest_prefix(prompt).len == 5);
    }
    {
        // Same trunk + same PLE file -> disk cache hit.
        auto owner = std::make_unique<DiskPayloadBackend>();
        LuceEngine engine(std::move(owner));
        ServerConfig config = disk_session_config(dir);
        config.model_path = model_file;
        config.ple_path = ple_a;
        HttpServer server(engine, tokenizer, config);
        TEST_ASSERT(SchedulerTestHarness::disk_cache(server).longest_prefix(prompt).len == 5);
    }
    {
        // Same trunk + different PLE file -> disk cache miss.
        auto owner = std::make_unique<DiskPayloadBackend>();
        LuceEngine engine(std::move(owner));
        ServerConfig config = disk_session_config(dir);
        config.model_path = model_file;
        config.ple_path = ple_b;
        HttpServer server(engine, tokenizer, config);
        TEST_ASSERT(SchedulerTestHarness::disk_cache(server).longest_prefix(prompt).len == 0);
    }
    rm_rf(dir);
    unlink(model_file.c_str());
    unlink(ple_a.c_str());
    unlink(ple_b.c_str());
    unlink(tok_path.c_str());
}

// Disk prefix cache identity must include effective --ds4-router-bias and
// --ds4-protected-experts paths and contents so enabling or modifying routing
// adjustments never reuses KV/logit/spec snapshots computed under native routing.
TEST_CASE(ServerUnitFixture, test_disk_session_ds4_routing_changes_identity) {
    const std::string tok_path = write_deepseek_marker_tokenizer_fixture();
    Tokenizer tokenizer;
    TEST_ASSERT(tokenizer.load_from_gguf(tok_path.c_str()));
    const std::string dir = test_tmp_path("luce_test_session_ds4_routing_salt").string();
    const std::string model_file = test_tmp_path("luce_test_ds4_route_model.gguf").string();
    const std::string bias_a = test_tmp_path("luce_test_ds4_bias_a.bin").string();
    const std::string bias_b = test_tmp_path("luce_test_ds4_bias_b.bin").string();
    const std::string prot_a = test_tmp_path("luce_test_ds4_prot_a.json").string();
    const std::string prot_b = test_tmp_path("luce_test_ds4_prot_b.json").string();
    rm_rf(dir);
    {
        std::ofstream(model_file, std::ios::binary) << "MODEL_BYTES_V1";
        std::ofstream(bias_a, std::ios::binary) << "ROUTER_BIAS_A_BYTES";
        std::ofstream(bias_b, std::ios::binary) << "ROUTER_BIAS_B_BYTES";
        std::ofstream(prot_a, std::ios::binary) << "{\"0\": [1]}";
        std::ofstream(prot_b, std::ios::binary) << "{\"0\": [2]}";
    }
    const std::vector<int32_t> prompt = {1, 100, 3, 101, 4};
    // 1. Save under native routing (no router bias, no protected experts).
    {
        auto owner = std::make_unique<DiskPayloadBackend>();
        auto & backend = *owner;
        LuceEngine engine(std::move(owner));
        ServerConfig config = disk_session_config(dir);
        config.model_path = model_file;
        HttpServer server(engine, tokenizer, config);
        TEST_ASSERT(commit_turn(server, backend, prompt) >= 0);
        SchedulerTestHarness::flush_sessions(server);
        TEST_ASSERT(SchedulerTestHarness::disk_cache(server).longest_prefix(prompt).len == 5);
    }
    // 2. Enabling router bias + protected experts must invalidate native snapshot.
    {
        auto owner = std::make_unique<DiskPayloadBackend>();
        auto & backend = *owner;
        LuceEngine engine(std::move(owner));
        ServerConfig config = disk_session_config(dir);
        config.model_path = model_file;
        config.ds4_router_bias_path = bias_a;
        config.ds4_protected_experts_path = prot_a;
        HttpServer server(engine, tokenizer, config);
        TEST_ASSERT(SchedulerTestHarness::disk_cache(server).longest_prefix(prompt).len == 0);
        TEST_ASSERT(commit_turn(server, backend, prompt) >= 0);
        SchedulerTestHarness::flush_sessions(server);
        TEST_ASSERT(SchedulerTestHarness::disk_cache(server).longest_prefix(prompt).len == 5);
    }
    // 3. Same router bias + protected experts -> disk cache hit.
    {
        auto owner = std::make_unique<DiskPayloadBackend>();
        LuceEngine engine(std::move(owner));
        ServerConfig config = disk_session_config(dir);
        config.model_path = model_file;
        config.ds4_router_bias_path = bias_a;
        config.ds4_protected_experts_path = prot_a;
        HttpServer server(engine, tokenizer, config);
        TEST_ASSERT(SchedulerTestHarness::disk_cache(server).longest_prefix(prompt).len == 5);
    }
    // 4. Different router bias -> disk cache miss.
    {
        auto owner = std::make_unique<DiskPayloadBackend>();
        LuceEngine engine(std::move(owner));
        ServerConfig config = disk_session_config(dir);
        config.model_path = model_file;
        config.ds4_router_bias_path = bias_b;
        config.ds4_protected_experts_path = prot_a;
        HttpServer server(engine, tokenizer, config);
        TEST_ASSERT(SchedulerTestHarness::disk_cache(server).longest_prefix(prompt).len == 0);
    }
    // 5. Different protected experts -> disk cache miss.
    {
        auto owner = std::make_unique<DiskPayloadBackend>();
        LuceEngine engine(std::move(owner));
        ServerConfig config = disk_session_config(dir);
        config.model_path = model_file;
        config.ds4_router_bias_path = bias_a;
        config.ds4_protected_experts_path = prot_b;
        HttpServer server(engine, tokenizer, config);
        TEST_ASSERT(SchedulerTestHarness::disk_cache(server).longest_prefix(prompt).len == 0);
    }
    // 6. Same-path in-place content mutation (same file size) -> disk cache miss.
    {
        std::ofstream(bias_a, std::ios::binary | std::ios::trunc) << "ROUTER_BIAS_X_BYTES";
        auto owner = std::make_unique<DiskPayloadBackend>();
        LuceEngine engine(std::move(owner));
        ServerConfig config = disk_session_config(dir);
        config.model_path = model_file;
        config.ds4_router_bias_path = bias_a;
        config.ds4_protected_experts_path = prot_a;
        HttpServer server(engine, tokenizer, config);
        TEST_ASSERT(SchedulerTestHarness::disk_cache(server).longest_prefix(prompt).len == 0);
    }
    // 7. >2 MiB padded protected-experts file with a middle-byte mutation (same size) -> miss.
    const std::string big_prot = test_tmp_path("luce_test_ds4_prot_big.json").string();
    {
        std::string payload(size_t(3) << 20, ' ');
        const std::string head = "{\"0\": [";
        const std::string tail = "]}";
        payload.replace(0, head.size(), head);
        payload.replace(size_t(3) << 19, 1, "1");
        payload.replace(payload.size() - tail.size(), tail.size(), tail);
        std::ofstream(big_prot, std::ios::binary | std::ios::trunc) << payload;
        {
            auto owner = std::make_unique<DiskPayloadBackend>();
            auto & backend = *owner;
            LuceEngine engine(std::move(owner));
            ServerConfig config = disk_session_config(dir);
            config.model_path = model_file;
            config.ds4_router_bias_path = bias_a;
            config.ds4_protected_experts_path = big_prot;
            HttpServer server(engine, tokenizer, config);
            TEST_ASSERT(commit_turn(server, backend, prompt) >= 0);
            SchedulerTestHarness::flush_sessions(server);
            TEST_ASSERT(SchedulerTestHarness::disk_cache(server).longest_prefix(prompt).len == 5);
        }
        payload.replace(size_t(3) << 19, 1, "2");
        std::ofstream(big_prot, std::ios::binary | std::ios::trunc) << payload;
        {
            auto owner = std::make_unique<DiskPayloadBackend>();
            LuceEngine engine(std::move(owner));
            ServerConfig config = disk_session_config(dir);
            config.model_path = model_file;
            config.ds4_router_bias_path = bias_a;
            config.ds4_protected_experts_path = big_prot;
            HttpServer server(engine, tokenizer, config);
            TEST_ASSERT(SchedulerTestHarness::disk_cache(server).longest_prefix(prompt).len == 0);
        }
    }
    // 8. Backend-pinned ds4_routing_digest isolates cache across routing changes
    //    and stays stable even if files on disk change after load.
    {
        std::array<uint8_t, 20> dig_a{}, dig_b{};
        dig_a.fill(0x11);
        dig_b.fill(0x22);
        {
            auto owner = std::make_unique<DiskPayloadBackend>();
            auto & backend = *owner;
            LuceEngine engine(std::move(owner));
            ServerConfig config = disk_session_config(dir);
            config.model_path = model_file;
            config.ds4_routing_digest = dig_a;
            HttpServer server(engine, tokenizer, config);
            TEST_ASSERT(commit_turn(server, backend, prompt) >= 0);
            SchedulerTestHarness::flush_sessions(server);
            TEST_ASSERT(SchedulerTestHarness::disk_cache(server).longest_prefix(prompt).len == 5);
        }
        {
            auto owner = std::make_unique<DiskPayloadBackend>();
            LuceEngine engine(std::move(owner));
            ServerConfig config = disk_session_config(dir);
            config.model_path = model_file;
            config.ds4_routing_digest = dig_a;
            HttpServer server(engine, tokenizer, config);
            TEST_ASSERT(SchedulerTestHarness::disk_cache(server).longest_prefix(prompt).len == 5);
        }
        {
            auto owner = std::make_unique<DiskPayloadBackend>();
            LuceEngine engine(std::move(owner));
            ServerConfig config = disk_session_config(dir);
            config.model_path = model_file;
            config.ds4_routing_digest = dig_b;
            HttpServer server(engine, tokenizer, config);
            TEST_ASSERT(SchedulerTestHarness::disk_cache(server).longest_prefix(prompt).len == 0);
        }
    }
    rm_rf(dir);
    unlink(model_file.c_str());
    unlink(bias_a.c_str());
    unlink(bias_b.c_str());
    unlink(prot_a.c_str());
    unlink(prot_b.c_str());
    unlink(big_prot.c_str());
    unlink(tok_path.c_str());
}

TEST_CASE(ServerUnitFixture, test_disk_session_failed_init_keeps_ram_cache_working) {
    const std::string path = write_deepseek_marker_tokenizer_fixture();
    Tokenizer tokenizer;
    TEST_ASSERT(tokenizer.load_from_gguf(path.c_str()));
    {
        auto backend_owner = std::make_unique<DiskPayloadBackend>();
        auto & backend = *backend_owner;
        LuceEngine engine(std::move(backend_owner));
        // A file cannot contain a cache directory: deterministic on every OS.
        ServerConfig config = disk_session_config(path + "/cache");
        config.prefix_cache_max_bytes = 3000;
        HttpServer server(engine, tokenizer, config);
        DiskPrefixCache & disk = SchedulerTestHarness::disk_cache(server);
        TEST_ASSERT(disk.disabled());
        TEST_ASSERT(!SchedulerTestHarness::props(server)["full_cache"].value("disk_enabled", true));
        const std::vector<int32_t> a = {1, 100, 3, 101};
        const std::vector<int32_t> b = {1, 200, 3, 201};
        const std::vector<int32_t> c = {1, 300, 3, 301};
        TEST_ASSERT(commit_turn(server, backend, a) >= 0);
        const int slot_b = commit_turn(server, backend, b);
        TEST_ASSERT(slot_b >= 0);
        TEST_ASSERT(commit_turn(server, backend, c) >= 0);  // evict a without disk work
        const auto restored = SchedulerTestHarness::prepare_cache(server, {1, 200, 3, 201, 4, 102});
        TEST_ASSERT(restored.restore_slot == slot_b && restored.prefix_len == 4);
        TEST_ASSERT(disk.entry_count() == 0 && disk.stats().pending_bytes == 0);
        SchedulerTestHarness::flush_sessions(server);
        TEST_ASSERT(disk.stats().writes == 0);
    }
    unlink(path.c_str());
}

// "Another conversation" means the restoring prompt does not extend the
// capturing prompt's history. Two conversations of one project open their
// first user message alike (a harness's CLAUDE.md reminder or environment
// context, far more than 32 tokens) and must still count as two.
TEST_CASE(ServerUnitFixture, test_shared_prefix_another_conversation_by_extension) {
    const std::string path = write_deepseek_marker_tokenizer_fixture();
    Tokenizer tokenizer;
    TEST_ASSERT(tokenizer.load_from_gguf(path.c_str()));
    PrefixCache cache(4, tokenizer, 0);
    std::vector<int32_t> opening;  // the same first 40 tokens of every first user message
    for (int i = 0; i < 40; ++i) opening.push_back(500 + i);
    std::vector<int32_t> first = {1, 100, 3};
    first.insert(first.end(), opening.begin(), opening.end());
    std::vector<int32_t> other = first;
    first.insert(first.end(), {600, 4});
    other.insert(other.end(), {700, 4});
    const auto bounds = find_all_boundaries(first, cache.chat_markers());
    TEST_ASSERT(bounds.size() >= 2);
    const int cut = bounds.front();
    cache.confirm_inline_snap(0, cut, first, /*protect=*/true, 64);
    TEST_ASSERT(cache.shared_prefix(0));

    // The same conversation's next turn extends the capturing prompt.
    std::vector<int32_t> next = first;
    next.insert(next.end(), {800, 801, 3, 900, 4});
    TEST_ASSERT(!cache.restored_by_another_conversation(0, next));
    // Another conversation of the project: the same opening, then other words.
    TEST_ASSERT(cache.restored_by_another_conversation(0, other));
    // An edit that shortens the history counts too.
    TEST_ASSERT(cache.restored_by_another_conversation(0, {1, 100, 3, 500, 4}));
    // An entry that is not a shared prefix never does.
    cache.confirm_inline_snap(1, (int)first.size(), first, /*protect=*/false, 64);
    TEST_ASSERT(!cache.restored_by_another_conversation(1, next));
    unlink(path.c_str());
}

// A shared prefix another conversation restores is pinned: its KV goes to
// disk after the response, the pin is saved with the ring, a restart loads
// it, and its file outlives the TTL. Its own conversation does not pin it.
TEST_CASE(ServerUnitFixture, test_shared_prefix_pinned_on_restore_by_another_conversation) {
    const std::string path = write_deepseek_marker_tokenizer_fixture();
    Tokenizer tokenizer;
    TEST_ASSERT(tokenizer.load_from_gguf(path.c_str()));
    const std::string dir = test_tmp_path("luce_test_shared_prefix_pins").string();
    rm_rf(dir);
    const std::vector<int32_t> first = {1, 100, 3, 101};
    // The head: up to the prompt's first chat boundary.
    PrefixCache markers_only(1, tokenizer, 0);
    const auto bounds = find_all_boundaries({1, 100, 3, 101, 4, 102}, markers_only.chat_markers());
    TEST_ASSERT(!bounds.empty() && bounds.front() < 4);
    const int cut = bounds.front();
    const std::vector<int32_t> head(first.begin(), first.begin() + cut);
    std::string pin_id;
    {
        auto backend_owner = std::make_unique<DiskPayloadBackend>();
        auto & backend = *backend_owner;
        LuceEngine engine(std::move(backend_owner));
        HttpServer server(engine, tokenizer, disk_session_config(dir));
        PrefixCache & cache = SchedulerTestHarness::prefix_cache(server);
        // The head, captured as a shared prefix by the first conversation.
        backend.slots[0] = DiskPayloadBackend::make(cut);
        cache.confirm_inline_snap(0, cut, first, /*protect=*/true, 64);
        SchedulerTestHarness::set_slot_tokens(server, 0, head);

        // The same conversation's next turn restores it: no pin.
        SchedulerTestHarness::prepare_cache(server, {1, 100, 3, 101, 4, 102});
        SchedulerTestHarness::flush_pins(server);
        TEST_ASSERT(SchedulerTestHarness::pins(server).size() == 0);
        TEST_ASSERT(!cache.pinned(0));

        // Another conversation restores it: pinned, written after the response.
        const auto other = SchedulerTestHarness::prepare_cache(server, {1, 100, 3, 201, 4, 202});
        TEST_ASSERT(other.restore_slot == 0);
        TEST_ASSERT(cache.pinned(0));
        SchedulerTestHarness::flush_pins(server);
        auto & disk = SchedulerTestHarness::disk_cache(server);
        disk.drain();
        TEST_ASSERT(disk.contains(head));
        const auto pins = SchedulerTestHarness::pins(server).list();
        TEST_ASSERT(pins.size() == 1);
        TEST_ASSERT(pins[0].tokens == head && pins[0].files.size() == 1);
        TEST_ASSERT(pins[0].files[0].disk_tokens == cut && !pins[0].files[0].path.empty());
        TEST_ASSERT(pins[0].files[0].layout == disk.layout_name());
        TEST_ASSERT(pins[0].source == "learned");
        pin_id = pins[0].id;
        SchedulerTestHarness::flush_sessions(server);
    }
    {
        // A restart reads the pin and the ring back. The pinned head is
        // served by a disk hit, which counts as the pin's hit.
        auto backend_owner = std::make_unique<DiskPayloadBackend>();
        LuceEngine engine(std::move(backend_owner));
        HttpServer server(engine, tokenizer, disk_session_config(dir));
        TEST_ASSERT(SchedulerTestHarness::pins(server).size() == 1);
        TEST_ASSERT(SchedulerTestHarness::pins(server).has(pin_id));
        TEST_ASSERT(fs::exists(SchedulerTestHarness::pins(server).path()));
        SchedulerTestHarness::load_pins(server);
        TEST_ASSERT(SchedulerTestHarness::prefix_cache(server).slot_of(head) < 0);
        TEST_ASSERT(!SchedulerTestHarness::kv_cache(server).warm_pending());
        const uint64_t hits = SchedulerTestHarness::pins(server).get(pin_id)->hits;
        const auto restored = SchedulerTestHarness::prepare_cache(server, {1, 100, 3, 301, 4, 302});
        TEST_ASSERT(restored.restore_slot == ModelBackend::kMaxSlots - 1);  // staging
        TEST_ASSERT(restored.prefix_len == cut);
        TEST_ASSERT(SchedulerTestHarness::pins(server).get(pin_id)->hits == hits + 1);
    }
    {
        // The pinned file outlives the TTL; the others do not.
        MockBackendWithAdopt backend;
        DiskCacheConfig cfg; cfg.cache_dir = dir; cfg.min_tokens = 1;
        cfg.ttl_seconds = 3600;
        DiskPrefixCache cache(cfg, backend);
        const uint64_t later = (uint64_t)std::time(nullptr) + 30 * 24 * 3600;
        cache.set_clock([later] { return later; });
        TEST_ASSERT(cache.init());
        TEST_ASSERT(cache.entry_count() == 1);
    }
    {
        auto backend_owner = std::make_unique<DiskPayloadBackend>();
        LuceEngine engine(std::move(backend_owner));
        HttpServer server(engine, tokenizer, disk_session_config(dir));
        TEST_ASSERT(SchedulerTestHarness::unpin(server, pin_id));
        TEST_ASSERT(!SchedulerTestHarness::unpin(server, pin_id));
        TEST_ASSERT(SchedulerTestHarness::pins(server).size() == 0);
    }
    rm_rf(dir);
    unlink(path.c_str());
}

// Regression test: KvCache's EngineCheckpoints adapter must outlive
// BatchScheduler so the final shutdown flush after stop_serving() can estimate
// and persist pending shared-prefix pins without dereferencing a dead stack
// object from the joined worker thread.
TEST_CASE(ServerUnitFixture, test_scheduler_shutdown_flush_uses_live_engine_checkpoints) {
    constexpr size_t kBytesPerToken = 1234;
    class ShutdownPinEngine final : public BatchEngine {
    public:
        std::function<void()> on_step_complete;
        std::atomic<int> estimate_calls{0};

        int slot_count() const override { return 2; }
        int max_context() const override { return 4096; }
        bool token_is_eos(int32_t) const override { return false; }
        bool supports_prefix_store() const override { return true; }
        bool prefix_store_in_backend_snapshots() const override { return true; }
        size_t estimate_prefix_store_bytes(int tokens) const override {
            const_cast<ShutdownPinEngine *>(this)->estimate_calls.fetch_add(
                1, std::memory_order_relaxed);
            return static_cast<size_t>(tokens) * kBytesPerToken;
        }
        StepPlanLimits step_plan_limits(int) const override { return {1, 64, 64, 64}; }
        AdmitResult admit(uint64_t, const std::vector<int32_t> &,
                          const SamplerCfg &) override {
            AdmitResult r;
            r.status = AdmitResult::Status::admitted;
            r.slot = 0;
            return r;
        }
        AdmitResult admit_with_prefix(uint64_t, const std::vector<int32_t> &,
                                      const SamplerCfg &,
                                      const PrefixStorePlan & plan) override {
            AdmitResult r;
            r.status = AdmitResult::Status::admitted;
            r.slot = 0;
            if (plan.restore.valid()) {
                r.prefix_store.restore_attempted = true;
                r.prefix_store.restored = plan.restore;
            }
            return r;
        }
        StepResult step(const StepPlan & plan) override {
            StepResult res;
            for (const PrefillSlice & slice : plan.prefills) {
                PrefillOutput out;
                out.slot = slice.slot;
                out.status = PrefillOutput::Status::completed;
                out.token = 7;
                res.prefills.push_back(out);
            }
            if (on_step_complete) on_step_complete();
            return res;
        }
        void retire(int) override {}
    };

    struct ShutdownPinBackend : DiskPayloadBackend {
        ShutdownPinEngine engine;
        BatchEngine * batch_engine() override { return &engine; }
    };

    const std::string path = write_deepseek_marker_tokenizer_fixture();
    Tokenizer tokenizer;
    TEST_ASSERT(tokenizer.load_from_gguf(path.c_str()));
    const std::string dir = test_tmp_path("luce_test_shutdown_pin_flush").string();
    rm_rf(dir);

    const std::vector<int32_t> first = {1, 100, 3, 101};
    PrefixCache markers_only(1, tokenizer, 0);
    const auto bounds = find_all_boundaries({1, 100, 3, 101, 4, 102},
                                            markers_only.chat_markers());
    TEST_ASSERT(!bounds.empty() && bounds.front() < 4);
    const int cut = bounds.front();
    const std::vector<int32_t> head(first.begin(), first.begin() + cut);

    {
        auto backend_owner = std::make_unique<ShutdownPinBackend>();
        auto & backend = *backend_owner;
        LuceEngine engine(std::move(backend_owner));
        ServerConfig cfg = disk_session_config(dir);
        cfg.concurrent_prefix_cache = true;
        cfg.admission_coalesce_ms = 0;
        HttpServer server(engine, tokenizer, cfg);

        // Seed a resident shared-prefix entry in slot 0 from conversation 1.
        PrefixCache & cache = SchedulerTestHarness::prefix_cache(server);
        backend.slots[0] = DiskPayloadBackend::make(cut);
        cache.confirm_inline_snap(0, cut, first, /*protect=*/true, 64);
        SchedulerTestHarness::set_slot_tokens(server, 0, head);

        // Stop the scheduler right as the restoring step finishes so the worker
        // exits without running an idle flush_pins(), leaving a pending pin with a
        // disk key for the post-join shutdown flush.
        backend.engine.on_step_complete = [&] { SchedulerTestHarness::stop(server); };

        int sockets[2] = {-1, -1};
        TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sockets) == 0);
        ServerJob job;
        job.fd = sockets[0];
        job.req.format = ApiFormat::OPENAI_CHAT;
        job.req.prompt_tokens = {1, 100, 3, 201, 4, 202};  // different conversation
        job.req.max_output = 1;
        job.req.stream = false;
        job.req.model = "shutdown-pin-test";
        job.req.response_id = "resp-other";

        SchedulerTestHarness::enqueue(server, &job);
        std::thread scheduler([&] { SchedulerTestHarness::run(server, backend.engine); });
        bool done = false;
        {
            std::unique_lock<std::mutex> lock(job.mu);
            done = job.cv.wait_for(lock, std::chrono::seconds(10),
                                   [&] { return job.done; });
        }
        SchedulerTestHarness::stop(server);
        scheduler.join();  // BatchScheduler is now destroyed and thread stack gone.
        close(sockets[0]);
        close(sockets[1]);
        TEST_ASSERT(done);

        // Pending pin has not been flushed to disk yet; flush_sessions() must
        // still safely invoke EngineCheckpoints::estimate_bytes() after join.
        TEST_ASSERT(SchedulerTestHarness::pins(server).size() == 0);
        backend.engine.estimate_calls.store(0, std::memory_order_relaxed);
        SchedulerTestHarness::flush_sessions(server);

        TEST_ASSERT(backend.engine.estimate_calls.load(std::memory_order_relaxed) >= 1);
        const auto pins = SchedulerTestHarness::pins(server).list();
        TEST_ASSERT(pins.size() == 1);
        TEST_ASSERT(pins[0].files.size() == 1);
        TEST_ASSERT(pins[0].files[0].bytes == static_cast<size_t>(cut) * kBytesPerToken);
    }

    rm_rf(dir);
    unlink(path.c_str());
}

// At startup a pin longer than the context is not warmed (it stays for
// settings that can serve it), the single-sequence path warms nothing, and a
// pinned file of this layout no pin lists (a crash between the mark and the
// catalog's save) is unpinned.
TEST_CASE(ServerUnitFixture, test_shared_prefix_startup_skips_long_pins_and_stray_marks) {
    const std::string path = write_deepseek_marker_tokenizer_fixture();
    Tokenizer tokenizer;
    TEST_ASSERT(tokenizer.load_from_gguf(path.c_str()));
    const std::string dir = test_tmp_path("luce_test_shared_prefix_startup").string();
    rm_rf(dir);
    ServerConfig config = disk_session_config(dir);
    config.max_ctx = 64;
    const std::vector<int32_t> head = {1, 100, 3};
    const std::vector<int32_t> stray = {1, 700, 3};
    std::vector<int32_t> long_pin(100, 5);
    long_pin[0] = 1;
    {
        auto backend_owner = std::make_unique<DiskPayloadBackend>();
        auto & backend = *backend_owner;
        LuceEngine engine(std::move(backend_owner));
        HttpServer server(engine, tokenizer, config);
        auto & disk = SchedulerTestHarness::disk_cache(server);
        backend.put(0, 3);
        disk.learn_layout(Checkpoint::of_cache_slot(0));
        TEST_ASSERT(disk.save(Checkpoint::of_cache_slot(0), head));
        TEST_ASSERT(disk.save(Checkpoint::of_cache_slot(0), stray));
        disk.drain();
        SharedPrefixPin pin;
        pin.tokens = head;
        pin.files.push_back({disk.layout_name(), 3, disk.pin(head, true), 64, 0});
        TEST_ASSERT(!pin.files[0].path.empty() && !disk.pin(stray, true).empty());
        SharedPrefixPin longer;
        longer.tokens = long_pin;
        auto & pins = SchedulerTestHarness::pins(server);
        TEST_ASSERT(pins.add(pin).empty() && pins.add(longer).empty());
        TEST_ASSERT(pins.save(true));
        TEST_ASSERT(disk.pinned_files().size() == 2);
        SchedulerTestHarness::flush_sessions(server);
    }
    {
        auto backend_owner = std::make_unique<DiskPayloadBackend>();
        LuceEngine engine(std::move(backend_owner));
        HttpServer server(engine, tokenizer, config);
        auto & disk = SchedulerTestHarness::disk_cache(server);
        SchedulerTestHarness::load_pins(server);
        const auto marked = disk.pinned_files();
        TEST_ASSERT(marked.size() == 1 && marked[0] == SchedulerTestHarness::pins(server)
                        .get(PrefixPins::id_of(head))->files[0].path);
        TEST_ASSERT(SchedulerTestHarness::prefix_cache(server).slot_of(head) < 0);
        TEST_ASSERT(!SchedulerTestHarness::kv_cache(server).warm_pending());
        TEST_ASSERT(SchedulerTestHarness::pins(server).has(PrefixPins::id_of(long_pin)));
    }
    rm_rf(dir);
    unlink(path.c_str());
}

// `freeze` keeps the pin set as it is: no pin expires, as none is added.
TEST_CASE(ServerUnitFixture, test_shared_prefix_freeze_keeps_pins) {
    const std::string path = write_deepseek_marker_tokenizer_fixture();
    Tokenizer tokenizer;
    TEST_ASSERT(tokenizer.load_from_gguf(path.c_str()));
    const std::string dir = test_tmp_path("luce_test_shared_prefix_freeze").string();
    rm_rf(dir);
    std::string pins_path;
    const auto serve = [&](SharedPrefixMode mode, size_t & before, size_t & after) {
        auto backend_owner = std::make_unique<DiskPayloadBackend>();
        LuceEngine engine(std::move(backend_owner));
        ServerConfig config = disk_session_config(dir);
        config.shared_prefix = mode;
        HttpServer server(engine, tokenizer, config);
        pins_path = SchedulerTestHarness::pins(server).path();
        before = SchedulerTestHarness::pins(server).size();
        SchedulerTestHarness::flush_pins(server);
        after = SchedulerTestHarness::pins(server).size();
    };
    size_t before = 0, after = 0;
    serve(SharedPrefixMode::learn, before, after);
    TEST_ASSERT(!pins_path.empty() && before == 0);
    // A pin last hit long ago.
    const auto write_old_pin = [&] {
        fs::create_directories(fs::path(pins_path).parent_path());
        std::ofstream(pins_path) << R"({"version":2,"ring":[],"pins":[{"tokens":[1,100,3],)"
                                    R"("created":1,"last_hit":1,"hits":4,"files":[]}]})";
    };
    write_old_pin();
    serve(SharedPrefixMode::freeze, before, after);
    TEST_ASSERT(before == 1 && after == 1);
    serve(SharedPrefixMode::learn, before, after);
    TEST_ASSERT(before == 1 && after == 0);
    rm_rf(dir);
    unlink(path.c_str());
}

// The pins catalog: one per path in a process (the models of one token
// identity share it), one file per model layout, the caps, and a reload.
TEST_CASE(ServerUnitFixture, test_prefix_pins_catalog) {
    const std::string dir = test_tmp_path("luce_test_prefix_pins_catalog").string();
    rm_rf(dir);
    const std::string path = dir + "/pins/identity.json";
    uint64_t now = 1000;
    PrefixPins::Limits limits;
    limits.max_pins = 2;
    limits.max_files = 2;
    limits.unpin_after_s = 100;
    const auto file = [](const std::string & layout, int tokens, uint64_t bytes) {
        SharedPrefixPin::File f;
        f.layout = layout;
        f.disk_tokens = tokens;
        f.path = layout + "/x.dkv";
        f.bytes = bytes;
        return f;
    };
    const auto pin = [](std::vector<int32_t> tokens) {
        SharedPrefixPin p;
        p.tokens = std::move(tokens);
        p.source = "learned";
        return p;
    };
    const std::vector<int32_t> a = {1, 2, 3, 4};
    const std::vector<int32_t> b = {1, 2, 9};
    const std::vector<int32_t> c = {7, 7};
    {
        auto pins = PrefixPins::open(path, limits, [&] { return now; });
        auto again = PrefixPins::open(dir + "/pins/../pins/identity.json", limits);
        TEST_ASSERT(pins == again);  // one catalog per path

        auto pa = pin(a);
        pa.files.push_back(file("L1", 3, 10));
        TEST_ASSERT(pins->add(pa).empty());
        // The second model's file joins the same pin.
        auto pa2 = pin(a);
        now = 1010;
        pa2.files.push_back(file("L2", 4, 20));
        TEST_ASSERT(pins->add(pa2).empty());
        TEST_ASSERT(pins->size() == 1);
        auto got = pins->get(PrefixPins::id_of(a));
        TEST_ASSERT(got && got->files.size() == 2 && got->bytes() == 30);
        TEST_ASSERT(got->file_for("L1")->disk_tokens == 3 && got->file_for("L2")->disk_tokens == 4);
        TEST_ASSERT(pins->find_by_disk_key({1, 2, 3}, "L1"));
        TEST_ASSERT(!pins->find_by_disk_key({1, 2, 3}, "L2"));
        TEST_ASSERT(pins->find_by_disk_key({1, 2, 3, 4}, "L2"));

        // A third layout: the least recently hit file is dropped, the pin stays.
        now = 1020;
        pins->hit(PrefixPins::id_of(a), "L2");
        auto pa3 = pin(a);
        pa3.files.push_back(file("L3", 4, 5));
        const auto dropped_file = pins->add(pa3);
        TEST_ASSERT(dropped_file.size() == 1 && dropped_file[0].files.size() == 1);
        TEST_ASSERT(dropped_file[0].files[0].layout == "L1");
        TEST_ASSERT(pins->has(PrefixPins::id_of(a)));
        TEST_ASSERT(!pins->get(PrefixPins::id_of(a))->file_for("L1"));

        // Pins without a file (an engine without a disk tier) count too.
        now = 1030;
        TEST_ASSERT(pins->add(pin(b)).empty());
        now = 1040;
        const auto dropped_pin = pins->add(pin(c));  // over max_pins: a, least recently hit
        TEST_ASSERT(dropped_pin.size() == 1 && dropped_pin[0].id == PrefixPins::id_of(a));
        TEST_ASSERT(pins->size() == 2);

        pins->set_ring({b, c});
        TEST_ASSERT(pins->save());
        TEST_ASSERT(!pins->due(0));
        TEST_ASSERT(fs::exists(path));

        // No hit for unpin_after seconds: dropped.
        now = 1030 + 101;
        const auto expired = pins->expire();
        TEST_ASSERT(expired.size() == 1 && expired[0].id == PrefixPins::id_of(b));
        TEST_ASSERT(pins->due(0));
    }
    {
        // Closed by every model: the next open reads the file (as saved,
        // before the expiry).
        auto pins = PrefixPins::open(path, limits, [&] { return now; });
        TEST_ASSERT(pins->size() == 2 && pins->has(PrefixPins::id_of(b)));
        TEST_ASSERT(pins->ring().size() == 2 && pins->ring()[0] == b);
        const auto list = pins->list();
        TEST_ASSERT(list[0].id == PrefixPins::id_of(c));  // most recently hit first
        TEST_ASSERT(pins->remove(PrefixPins::id_of(c)) && !pins->remove(PrefixPins::id_of(c)));
    }
    {
        // In memory only.
        auto mem = PrefixPins::open("", limits);
        auto other = PrefixPins::open("", limits);
        TEST_ASSERT(mem != other && mem->save());
    }
    {
        // Two cuts saved at one chunk start share a file: dropping one pin
        // leaves the file to the other; dropping both releases it.
        auto pins = PrefixPins::open("", PrefixPins::Limits{}, [&] { return now; });
        const std::vector<int32_t> p1 = {5, 6, 7, 8}, p2 = {5, 6, 7, 9};
        auto a1 = pin(p1), a2 = pin(p2);
        a1.files.push_back(file("L1", 3, 10));
        a2.files.push_back(file("L1", 3, 10));
        TEST_ASSERT(pins->add(a1).empty() && pins->add(a2).empty());
        const auto first = pins->remove(PrefixPins::id_of(p1));
        TEST_ASSERT(first && first->files.empty());
        const auto second = pins->remove(PrefixPins::id_of(p2));
        TEST_ASSERT(second && second->files.size() == 1 && second->files[0].path == "L1/x.dkv");

        // A warm's file goes only into a pin still listed.
        TEST_ASSERT(!pins->attach(PrefixPins::id_of(p1), file("L1", 3, 10)));
        TEST_ASSERT(pins->size() == 0);
        TEST_ASSERT(pins->add(pin(p1)).empty());
        const auto attached = pins->attach(PrefixPins::id_of(p1), file("L1", 3, 10));
        TEST_ASSERT(attached && attached->empty());
        TEST_ASSERT(pins->get(PrefixPins::id_of(p1))->file_for("L1"));

        // A layout's file replaced by another: the old one is released.
        auto moved = file("L1", 2, 8);
        moved.path = "L1/y.dkv";
        const auto replaced = pins->attach(PrefixPins::id_of(p1), moved);
        TEST_ASSERT(replaced && replaced->size() == 1 && replaced->front().files.size() == 1);
        TEST_ASSERT(replaced->front().files[0].path == "L1/x.dkv");
        TEST_ASSERT(pins->get(PrefixPins::id_of(p1))->file_for("L1")->path == "L1/y.dkv");
    }
    {
        // A client string that is not UTF-8 is saved (replaced), not thrown;
        // a malformed entry is skipped on load, not the whole catalog.
        const std::string bad_path = dir + "/pins/bad.json";
        {
            auto pins = PrefixPins::open(bad_path, PrefixPins::Limits{}, [&] { return now; });
            auto odd = pin({9, 9, 9});
            odd.client = std::string("cli\xff\xfe");
            TEST_ASSERT(pins->add(odd).empty());
            TEST_ASSERT(pins->save(true));
        }
        {
            auto pins = PrefixPins::open(bad_path, PrefixPins::Limits{});
            TEST_ASSERT(pins->size() == 1 && pins->has(PrefixPins::id_of({9, 9, 9})));
        }
        {
            std::ofstream out(bad_path, std::ios::trunc);
            out << R"({"version":2,"ring":[],"pins":[{"tokens":"oops"},{"tokens":[4,5,6],"hits":2}]})";
        }
        auto pins = PrefixPins::open(bad_path, PrefixPins::Limits{});
        TEST_ASSERT(pins->size() == 1 && pins->has(PrefixPins::id_of({4, 5, 6})));
    }
    rm_rf(dir);
}

// A pin deleted over HTTP (any thread) leaves its RAM entry unpinned at the
// next flush_pins, run on the cache's own thread.
TEST_CASE(ServerUnitFixture, test_shared_prefix_delete_unpins_ram_entry) {
    const std::string path = write_deepseek_marker_tokenizer_fixture();
    Tokenizer tokenizer;
    TEST_ASSERT(tokenizer.load_from_gguf(path.c_str()));
    const std::string dir = test_tmp_path("luce_test_shared_prefix_delete").string();
    rm_rf(dir);
    {
        auto backend_owner = std::make_unique<DiskPayloadBackend>();
        auto & backend = *backend_owner;
        LuceEngine engine(std::move(backend_owner));
        HttpServer server(engine, tokenizer, disk_session_config(dir));
        PrefixCache & cache = SchedulerTestHarness::prefix_cache(server);
        const std::vector<int32_t> head = {1, 100, 3};
        backend.slots[0] = DiskPayloadBackend::make(3);
        cache.confirm_inline_snap(0, 3, {1, 100, 3, 101}, /*protect=*/true, 64);
        SharedPrefixPin pin;
        pin.tokens = head;
        TEST_ASSERT(SchedulerTestHarness::pins(server).add(pin).empty());
        cache.set_pinned(0, true);
        SchedulerTestHarness::flush_pins(server);
        TEST_ASSERT(cache.pinned(0));  // still listed
        TEST_ASSERT(SchedulerTestHarness::unpin(server, PrefixPins::id_of(head)));
        SchedulerTestHarness::flush_pins(server);
        TEST_ASSERT(!cache.pinned(0) && cache.slot_of(head) == 0);
    }
    rm_rf(dir);
    unlink(path.c_str());
}

// A pinned file on disk: kept by ancestor pruning and by the budget, and
// its bit survives a restart.
TEST_CASE(ServerUnitFixture, test_disk_pinned_files) {
    MockBackendWithAdopt backend;
    const std::string dir = test_tmp_path("luce_test_disk_pinned_files").string();
    rm_rf(dir);
    DiskCacheConfig cfg; cfg.cache_dir = dir; cfg.min_tokens = 1;
    const auto turn3 = disk_test_key(60);
    const std::vector<int32_t> head(turn3.begin(), turn3.begin() + 40);
    const std::vector<int32_t> turn2(turn3.begin(), turn3.begin() + 48);
    std::string pinned_path;
    {
        DiskPrefixCache cache(cfg, backend);
        TEST_ASSERT(cache.init());
        cache.learn_layout(Checkpoint::of_cache_slot(0));
        TEST_ASSERT(cache.save(Checkpoint::of_cache_slot(0), head));
        TEST_ASSERT(cache.save(Checkpoint::of_cache_slot(0), turn2));
        // Pinned while still queued: the writer writes the bit.
        pinned_path = cache.pin(turn2, true);
        TEST_ASSERT(!pinned_path.empty() && pinned_path.find(cache.layout_name() + "/") == 0);
        TEST_ASSERT(cache.pin({5, 5, 5}, true).empty());  // no such file
        TEST_ASSERT(cache.save(Checkpoint::of_cache_slot(0), turn3));
        cache.drain();
        // turn2 is an ancestor of turn3 above keep_max, but pinned.
        TEST_ASSERT(cache.prune_ancestors(turn3, 40) == 0);
        TEST_ASSERT(cache.entry_count() == 3);
    }
    {
        cfg.ttl_seconds = 3600;
        DiskPrefixCache cache(cfg, backend);
        const uint64_t later = (uint64_t)std::time(nullptr) + 30 * 24 * 3600;
        cache.set_clock([later] { return later; });
        TEST_ASSERT(cache.init());
        cache.learn_layout(Checkpoint::of_cache_slot(0));
        // Past the TTL only the pinned file is left; its bit was read back.
        TEST_ASSERT(cache.entry_count() == 1 && cache.contains(turn2));
        TEST_ASSERT(cache.save(Checkpoint::of_cache_slot(0), head));
        TEST_ASSERT(cache.save(Checkpoint::of_cache_slot(0), turn3));
        cache.drain();
        TEST_ASSERT(cache.prune_ancestors(turn3, 40) == 0);
        // Unpinned, it is an ancestor like any other.
        cache.unpin_file(pinned_path);
        TEST_ASSERT(cache.prune_ancestors(turn3, 40) == 1);
        TEST_ASSERT(!cache.contains(turn2) && cache.contains(head));
    }
    rm_rf(dir);
    cfg.ttl_seconds = 0;
    // The budget evicts unpinned files only; a save that would need a
    // pinned file's room is skipped.
    uint64_t one = 0;
    {
        DiskPrefixCache sizing(cfg, backend);
        TEST_ASSERT(sizing.init());
        sizing.learn_layout(Checkpoint::of_cache_slot(0));
        TEST_ASSERT(sizing.save(Checkpoint::of_cache_slot(0), head));
        sizing.drain();
        one = sizing.total_bytes();
        TEST_ASSERT(one > 0 && !sizing.pin(head, true).empty());
    }
    {
        cfg.budget_bytes = (size_t)(one + one / 2);  // the pinned file and half another
        DiskPrefixCache cache(cfg, backend);
        cache.set_free_space_probe([] { return (uint64_t)1 << 40; });
        TEST_ASSERT(cache.init());
        cache.learn_layout(Checkpoint::of_cache_slot(0));
        TEST_ASSERT(cache.contains(head));
        TEST_ASSERT(!cache.save(Checkpoint::of_cache_slot(0), disk_test_key(40, 3000)));
        TEST_ASSERT(cache.contains(head) && cache.entry_count() == 1);
    }
    {
        cfg.budget_bytes = (size_t)(2 * one + one / 2);  // the pinned file and one more
        DiskPrefixCache cache(cfg, backend);
        cache.set_free_space_probe([] { return (uint64_t)1 << 40; });
        TEST_ASSERT(cache.init());
        cache.learn_layout(Checkpoint::of_cache_slot(0));
        TEST_ASSERT(cache.save(Checkpoint::of_cache_slot(0), disk_test_key(40, 3000)));
        cache.drain();
        // The next one replaces the unpinned file, never the pinned one.
        TEST_ASSERT(cache.save(Checkpoint::of_cache_slot(0), disk_test_key(40, 4000)));
        cache.drain();
        TEST_ASSERT(cache.contains(head) && cache.contains(disk_test_key(40, 4000)));
        TEST_ASSERT(!cache.contains(disk_test_key(40, 3000)) && cache.entry_count() == 2);
    }
    rm_rf(dir);
}

// Persist-on-evict policy: every conversation's newest snapshot and the
// shared heads are written; a previous turn kept only as an edit backup is
// not, while its conversation's deeper snapshot is resident.
TEST_CASE(ServerUnitFixture, test_prefix_cache_persist_on_evict_skips_edit_backups) {
    const std::string path = write_deepseek_marker_tokenizer_fixture();
    Tokenizer tokenizer;
    TEST_ASSERT(tokenizer.load_from_gguf(path.c_str()));
    PrefixCache cache(8, tokenizer, 0);
    const std::vector<int32_t> head = {1, 100};
    const std::vector<int32_t> turn1 = {1, 100, 3, 101};
    const std::vector<int32_t> turn2 = {1, 100, 3, 101, 4, 102};
    const std::vector<int32_t> turn3 = {1, 100, 3, 101, 4, 102, 3, 103};
    cache.confirm_inline_snap(0, (int)head.size(), head);
    cache.confirm_inline_snap(1, (int)turn1.size(), turn1);
    cache.confirm_inline_snap(2, (int)turn2.size(), turn2);
    TEST_ASSERT(cache.persist_on_evict(1));  // nothing marked yet
    cache.confirm_inline_snap(3, (int)turn3.size(), turn3);
    const auto pruned = cache.prune_superseded_ancestors(3);
    TEST_ASSERT(pruned == std::vector<int>({1}));
    TEST_ASSERT(cache.persist_on_evict(0));   // head
    TEST_ASSERT(!cache.persist_on_evict(2));  // edit backup of turn3
    TEST_ASSERT(cache.persist_on_evict(3));   // newest
    TEST_ASSERT(!cache.persist_on_evict(5));  // no entry
    const auto all = cache.entries_for_shutdown();
    TEST_ASSERT(all.size() == 3 && all[0].slot == 3);  // most recent first
    for (const auto & e : all) TEST_ASSERT(e.persist == (e.slot != 2));

    // A protected pin (the system/tools head of a tool request) is always
    // written, even with a deeper snapshot after it.
    PrefixCache pinned(8, tokenizer, 0);
    pinned.confirm_inline_snap(0, (int)turn1.size(), turn1, /*protect=*/true);
    pinned.confirm_inline_snap(1, (int)turn2.size(), turn2);
    pinned.confirm_inline_snap(2, (int)turn3.size(), turn3);
    pinned.prune_superseded_ancestors(2);
    TEST_ASSERT(pinned.persist_on_evict(0));
    TEST_ASSERT(pinned.persist_on_evict(2));

    // Once the deeper snapshot is gone, the kept turn is the newest again.
    cache.invalidate_inline_snap(3);
    TEST_ASSERT(cache.persist_on_evict(2));

    // Commit victims are logged (with their flag) only when recording.
    cache.confirm_inline_snap(3, (int)turn3.size(), turn3);
    cache.prune_superseded_ancestors(3);
    TEST_ASSERT(!cache.persist_on_evict(2));
    PrefixCache small(2, tokenizer, 0);
    small.set_record_evictions(true);
    small.confirm_inline_snap(0, (int)turn1.size(), turn1);
    small.confirm_inline_snap(1, (int)head.size(), {1, 200});
    const std::vector<int32_t> other = {1, 300, 3, 301};
    auto reservation = small.reserve_inline_snap(other, 0, false, (int)other.size());
    TEST_ASSERT(reservation.active());
    const int victim_slot = reservation.slot();
    TEST_ASSERT(reservation.commit(other));
    const auto evicted = small.take_evicted();
    TEST_ASSERT(evicted.size() == 1 && evicted[0].persist &&
                evicted[0].slot == victim_slot &&
                (evicted[0].ids == turn1 || evicted[0].ids == std::vector<int32_t>({1, 200})));
    TEST_ASSERT(small.take_evicted().empty());
    unlink(path.c_str());
}

// Single-sequence path: a snapshot the resident budget evicts is written to
// disk in the background and a later request restores it from there.

// An entry's disk key, aux blob and agent-turn mark live and die with it:
// every way an entry leaves the index drops them, and the eviction records
// carry them out (the disk writer needs them after the entry is gone).
TEST_CASE(ServerUnitFixture, test_prefix_cache_entry_state_follows_the_entry) {
    const std::string path = write_deepseek_marker_tokenizer_fixture();
    Tokenizer tokenizer;
    TEST_ASSERT(tokenizer.load_from_gguf(path.c_str()));
    const std::vector<int32_t> head = {1, 100};
    const std::vector<int32_t> turn1 = {1, 100, 3, 101};
    const std::vector<int32_t> turn2 = {1, 100, 3, 101, 4, 102};
    const std::vector<int32_t> turn3 = {1, 100, 3, 101, 4, 102, 3, 103};
    const std::vector<int32_t> other = {1, 100, 3, 105};
    const auto mark = [](PrefixCache & cache, int slot) {
        cache.set_disk_key(slot, 3);
        cache.set_aux(slot, "replay");
        cache.mark_agent_turn(slot);
    };
    const auto clean = [](const PrefixCache & cache, int slot) {
        const auto e = cache.entry(slot);
        return !cache.has_disk_key(slot) && !cache.agent_turn(slot) &&
               e.disk_key.empty() && e.aux.empty();
    };

    PrefixCache cache(8, tokenizer, 0);
    cache.confirm_inline_snap(0, (int)turn1.size(), turn1);
    TEST_ASSERT(clean(cache, 0));
    mark(cache, 0);
    const auto e = cache.entry(0);
    TEST_ASSERT(e.slot == 0 && e.ids == turn1 && e.aux == "replay");
    TEST_ASSERT(e.disk_key == std::vector<int32_t>(turn1.begin(), turn1.begin() + 3));
    TEST_ASSERT(cache.has_disk_key(0) && cache.agent_turn(0));
    cache.set_disk_key(0, 99);  // a disk key never runs past the entry's ids
    TEST_ASSERT(cache.entry(0).disk_key == turn1);
    cache.mark_agent_turn(5);   // no entry there: nothing to mark
    TEST_ASSERT(!cache.agent_turn(5) && cache.entry(5).slot == -1);

    // A commit into the same slot starts the new entry clean.
    cache.confirm_inline_snap(0, (int)other.size(), other);
    TEST_ASSERT(clean(cache, 0));
    // An invalidation drops it.
    mark(cache, 0);
    cache.invalidate_inline_snap(0);
    TEST_ASSERT(cache.entry(0).slot == -1 && clean(cache, 0));

    // The shutdown flush sees it.
    cache.confirm_inline_snap(1, (int)turn1.size(), turn1);
    mark(cache, 1);
    const auto all = cache.entries_for_shutdown();
    TEST_ASSERT(all.size() == 1 && all[0].slot == 1 && all[0].aux == "replay");
    TEST_ASSERT(all[0].disk_key.size() == 3 && all[0].persist);

    // Pruning a superseded turn drops it.
    PrefixCache pruned(8, tokenizer, 0);
    pruned.confirm_inline_snap(0, (int)head.size(), head);
    pruned.confirm_inline_snap(1, (int)turn1.size(), turn1);
    pruned.confirm_inline_snap(2, (int)turn2.size(), turn2);
    mark(pruned, 1);
    pruned.confirm_inline_snap(3, (int)turn3.size(), turn3);
    TEST_ASSERT(pruned.prune_superseded_ancestors(3) == std::vector<int>({1}));
    TEST_ASSERT(pruned.entry(1).slot == -1 && clean(pruned, 1));

    // A budget eviction returns the entry as it was, then drops it.
    PrefixCache budget(8, tokenizer, 150);
    budget.confirm_inline_snap(0, (int)head.size(), head, false, 100);
    mark(budget, 0);
    budget.confirm_inline_snap(1, (int)other.size(), other, false, 100);
    const auto evicted = budget.enforce_resident_budget(1);
    TEST_ASSERT(evicted.size() == 1 && evicted[0].slot == 0);
    TEST_ASSERT(evicted[0].disk_key == head && evicted[0].aux == "replay");
    TEST_ASSERT(budget.entry(0).slot == -1 && clean(budget, 0));

    // A commit that replaces an entry logs it with its state (the
    // concurrent path writes it from that record).
    PrefixCache recorded(8, tokenizer, 0);
    recorded.set_record_evictions(true);
    recorded.confirm_inline_snap(0, (int)turn1.size(), turn1);
    mark(recorded, 0);
    recorded.confirm_inline_snap(0, (int)other.size(), other);
    const auto log = recorded.take_evicted();
    TEST_ASSERT(log.size() == 1 && log[0].slot == 0 && log[0].ids == turn1);
    TEST_ASSERT(log[0].aux == "replay" && log[0].disk_key.size() == 3);
    TEST_ASSERT(clean(recorded, 0));

    // A capture that fails after taking the slot drops the victim's state.
    PrefixCache one(1, tokenizer, 0);
    one.confirm_inline_snap(0, (int)turn1.size(), turn1);
    mark(one, 0);
    auto reservation = one.reserve_inline_snap(other, 0, false, (int)other.size());
    TEST_ASSERT(reservation.active() && reservation.slot() == 0);
    reservation.abort();
    TEST_ASSERT(one.entry(0).slot == -1 && clean(one, 0));
}

TEST_CASE(ServerUnitFixture, test_disk_session_ram_eviction_writes_and_restores) {
    const std::string path = write_deepseek_marker_tokenizer_fixture();
    Tokenizer tokenizer;
    TEST_ASSERT(tokenizer.load_from_gguf(path.c_str()));
    const std::string dir = test_tmp_path("luce_test_session_evict").string();
    rm_rf(dir);
    const std::vector<int32_t> a = {1, 100, 3, 101};
    const std::vector<int32_t> b = {1, 200, 3, 201};
    const std::vector<int32_t> c = {1, 300, 3, 301};
    {
        auto backend_owner = std::make_unique<DiskPayloadBackend>();
        DiskPayloadBackend & backend = *backend_owner;
        LuceEngine engine(std::move(backend_owner));
        ServerConfig config = disk_session_config(dir);
        config.prefix_cache_max_bytes = 3000;  // two 4-token snapshots (1400 B)
        HttpServer server(engine, tokenizer, config);
        DiskPrefixCache & disk = SchedulerTestHarness::disk_cache(server);
        TEST_ASSERT(!disk.disabled());
        const int slot_a = commit_turn(server, backend, a);
        TEST_ASSERT(slot_a >= 0 && commit_turn(server, backend, b) >= 0);
        TEST_ASSERT(disk.entry_count() == 0);       // nothing written per turn
        TEST_ASSERT(commit_turn(server, backend, c) >= 0);  // evicts a
        // c reuses a's slot: a was handed to the disk writer first.
        TEST_ASSERT(SchedulerTestHarness::prefix_cache(server).lookup(a).first != slot_a);
        TEST_ASSERT(disk.entry_count() == 1);
        TEST_ASSERT(disk.longest_prefix(a).len == (int)a.size());
        // The next turn of conversation a restores from disk (served from
        // memory if the write is still queued), into the staging slot.
        std::vector<int32_t> next = a;
        next.insert(next.end(), {4, 102, 3, 103});
        auto prepared = SchedulerTestHarness::prepare_cache(server, next);
        TEST_ASSERT(prepared.restore_slot == ModelBackend::kMaxSlots - 1);
        TEST_ASSERT(prepared.prefix_len == (int)a.size());
        disk.drain();
        // a, then b and c: this turn's 7-token capture needs both out of RAM
        // before it is saved.
        TEST_ASSERT(disk.stats().writes == 3 && disk.stats().pending_files == 0);
    }
    rm_rf(dir);
    unlink(path.c_str());
}

// Single-sequence path: a long session that arrives after several short
// ones is captured; the short ones it pushes out of RAM go to disk first.
TEST_CASE(ServerUnitFixture, test_disk_session_large_capture_evicts_several_to_disk) {
    const std::string path = write_deepseek_marker_tokenizer_fixture();
    Tokenizer tokenizer;
    TEST_ASSERT(tokenizer.load_from_gguf(path.c_str()));
    const std::string dir = test_tmp_path("luce_test_session_several").string();
    rm_rf(dir);
    const std::vector<std::vector<int32_t>> small = {
        {1, 100, 3, 101}, {1, 200, 3, 201}, {1, 300, 3, 301}, {1, 400, 3, 401}};
    std::vector<int32_t> big = {1, 900, 3};
    big.insert(big.end(), 40, 901);  // 43 tokens: 5300 bytes, 1400 per short one
    {
        auto backend_owner = std::make_unique<DiskPayloadBackend>();
        DiskPayloadBackend & backend = *backend_owner;
        LuceEngine engine(std::move(backend_owner));
        ServerConfig config = disk_session_config(dir);
        config.prefix_cache_max_bytes = 7000;
        HttpServer server(engine, tokenizer, config);
        DiskPrefixCache & disk = SchedulerTestHarness::disk_cache(server);
        PrefixCache & cache = SchedulerTestHarness::prefix_cache(server);
        std::vector<int> slots;
        for (const auto & ids : small) {
            slots.push_back(commit_turn(server, backend, ids));
            TEST_ASSERT(slots.back() >= 0);
        }
        TEST_ASSERT(disk.entry_count() == 0);
        const int big_slot = commit_turn(server, backend, big);
        TEST_ASSERT(big_slot >= 0);
        TEST_ASSERT(cache.stats().budget_skips == 0);
        TEST_ASSERT(cache.stats().resident_bytes == 1400 + 5300);
        // The three oldest left RAM, written then freed; the newest stays.
        for (int i = 0; i < 3; ++i) {
            TEST_ASSERT(std::count(backend.freed.begin(), backend.freed.end(), slots[i]) >= 1);
            TEST_ASSERT(!backend.snapshot_used(slots[i]));
            TEST_ASSERT(cache.lookup_candidate(small[i], 4).first < 0);
            TEST_ASSERT(disk.longest_prefix(small[i]).len == 4);
        }
        TEST_ASSERT(cache.lookup_candidate(small[3], 4).first == slots[3]);
        TEST_ASSERT(disk.longest_prefix(small[3]).len == 0);
        std::vector<int32_t> next = big;
        next.insert(next.end(), {4, 902});
        TEST_ASSERT(cache.lookup_candidate(next, (int)next.size()).second == (int)big.size());
        disk.drain();
        TEST_ASSERT(disk.stats().writes == 3 && disk.stats().pending_files == 0);
        // A short session restores from disk afterwards.
        std::vector<int32_t> again = small[0];
        again.insert(again.end(), {4, 102});
        const auto prepared = SchedulerTestHarness::prepare_cache(server, again);
        TEST_ASSERT(prepared.restore_slot == ModelBackend::kMaxSlots - 1);
        TEST_ASSERT(prepared.prefix_len == 4);
    }
    rm_rf(dir);
    unlink(path.c_str());
}

// Refuses a save that would take its resident snapshots past a byte
// allowance, as Qwen4ExpBackend::snapshot_fits does.
namespace {
struct SaveAllowanceBackend : DiskPayloadBackend {
    size_t allowance = 0;
    size_t resident_bytes(int except = -1) const {
        size_t total = 0;
        for (const auto & [slot, p] : slots) {
            if (slot != except) total += snapshot_bytes_estimate(p.pos);
        }
        return total;
    }
    bool snapshot_save(int slot) override {
        return resident_bytes(slot) + snapshot_bytes_estimate(live_position) <= allowance &&
               DiskPayloadBackend::snapshot_save(slot);
    }
};
}  // namespace

// Four 4-token turns resident (1400 bytes each), then an agent turn saved at
// 43 tokens (5300 bytes): a 7000-byte budget evicts the three oldest for it.
namespace {
struct SeveralVictims {
    std::vector<std::vector<int32_t>> small = {
        {1, 100, 3, 101}, {1, 200, 3, 201}, {1, 300, 3, 301}, {1, 400, 3, 401}};
    std::vector<int32_t> prompt, generated, canonical;
    std::vector<int> slots;
    SeveralVictims() {
        prompt = {1, 900, 3};
        prompt.insert(prompt.end(), 30, 901);
        generated.assign(10, 902);
        canonical = prompt;
        canonical.insert(canonical.end(), generated.begin(), generated.end());
        canonical.push_back(7);
    }
    bool save_big_turn(HttpServer & server, SaveAllowanceBackend & backend) {
        for (const auto & ids : small) slots.push_back(commit_turn(server, backend, ids));
        backend.live_position = (int) canonical.size() - 1;
        return SchedulerTestHarness::save_generated_turn(server, prompt, generated, canonical);
    }
};
}  // namespace

namespace {
ServerConfig several_victims_config() {
    ServerConfig config;
    config.prefix_cache_cap = 8;
    config.prefix_cache_max_bytes = 7000;
    return config;
}
}  // namespace

// The backend checks its allowance when it saves, so every victim the plan
// counted on must be gone by then (qwen4exp on 2026-11-13: once 8k turns were
// resident, no 32k turn was ever saved).
TEST_CASE(ServerUnitFixture, test_capture_evicting_several_fits_backend_allowance) {
    const std::string path = write_deepseek_marker_tokenizer_fixture();
    Tokenizer tokenizer;
    TEST_ASSERT(tokenizer.load_from_gguf(path.c_str()));
    {
        auto backend_owner = std::make_unique<SaveAllowanceBackend>();
        SaveAllowanceBackend & backend = *backend_owner;
        backend.allowance = 7000;
        LuceEngine engine(std::move(backend_owner));
        HttpServer server(engine, tokenizer, several_victims_config());
        PrefixCache & cache = SchedulerTestHarness::prefix_cache(server);
        SeveralVictims s;
        TEST_ASSERT(s.save_big_turn(server, backend));
        TEST_ASSERT(cache.stats().resident_bytes == 1400 + 5300);
        TEST_ASSERT(backend.resident_bytes() == 1400 + 5300);
        for (int i = 0; i < 3; ++i) {
            TEST_ASSERT(!backend.snapshot_used(s.slots[i]));
            TEST_ASSERT(cache.lookup_candidate(s.small[i], 4).first < 0);
        }
        TEST_ASSERT(cache.lookup_candidate(s.small[3], 4).first == s.slots[3]);
        std::vector<int32_t> next = s.canonical;
        next.insert(next.end(), {8, 9});
        TEST_ASSERT(cache.lookup(next).second == (int) s.canonical.size() - 1);
    }
    unlink(path.c_str());
}

// A capture that fails anyway leaves no index entry pointing at a victim
// whose payload already left RAM.
TEST_CASE(ServerUnitFixture, test_failed_capture_keeps_index_and_payloads_in_step) {
    const std::string path = write_deepseek_marker_tokenizer_fixture();
    Tokenizer tokenizer;
    TEST_ASSERT(tokenizer.load_from_gguf(path.c_str()));
    {
        auto backend_owner = std::make_unique<SaveAllowanceBackend>();
        SaveAllowanceBackend & backend = *backend_owner;
        backend.allowance = 5000;  // under 1400 + 5300: the save fails after the evictions
        LuceEngine engine(std::move(backend_owner));
        HttpServer server(engine, tokenizer, several_victims_config());
        PrefixCache & cache = SchedulerTestHarness::prefix_cache(server);
        SeveralVictims s;
        TEST_ASSERT(!s.save_big_turn(server, backend));
        for (size_t i = 0; i < s.small.size(); ++i) {
            const bool listed = cache.lookup_candidate(s.small[i], 4).first >= 0;
            TEST_ASSERT(listed == backend.snapshot_used(s.slots[i]));
        }
        TEST_ASSERT(cache.stats().resident_bytes == backend.resident_bytes());
    }
    unlink(path.c_str());
}

// Tool path: an agent turn saved with its generated text (the live state
// after generation) is written when the resident budget evicts it, keyed
// by the tokens the next request renders.
TEST_CASE(ServerUnitFixture, test_disk_session_agent_turn_eviction_writes_live_state) {
    const std::string path = write_deepseek_marker_tokenizer_fixture();
    Tokenizer tokenizer;
    TEST_ASSERT(tokenizer.load_from_gguf(path.c_str()));
    const std::string dir = test_tmp_path("luce_test_session_agent").string();
    rm_rf(dir);
    const std::vector<int32_t> prompt = {1, 100, 3, 101};
    const std::vector<int32_t> generated = {200, 201, 202};
    const std::vector<int32_t> canonical = {1, 100, 3, 101, 200, 201, 202, 7};
    {
        auto backend_owner = std::make_unique<DiskPayloadBackend>();
        DiskPayloadBackend & backend = *backend_owner;
        LuceEngine engine(std::move(backend_owner));
        ServerConfig config = disk_session_config(dir);
        config.prefix_cache_max_bytes = 3500;
        HttpServer server(engine, tokenizer, config);
        DiskPrefixCache & disk = SchedulerTestHarness::disk_cache(server);
        backend.live_position = 6;  // the last sampled token is not decoded
        TEST_ASSERT(SchedulerTestHarness::save_generated_turn(
            server, prompt, generated, canonical));
        TEST_ASSERT(commit_turn(server, backend, {1, 200, 3, 201}) >= 0);
        TEST_ASSERT(disk.entry_count() == 0);
        TEST_ASSERT(commit_turn(server, backend, {1, 300, 3, 301}) >= 0);
        std::vector<int32_t> next = canonical;
        next.insert(next.end(), {8, 9});
        const auto probe = disk.longest_prefix(next);
        TEST_ASSERT(probe.len == 6 && probe.cur_pos == 6);
        disk.drain();
        TEST_ASSERT(disk.stats().writes == 1);
    }
    rm_rf(dir);
    unlink(path.c_str());
}

TEST_CASE(ServerUnitFixture, test_qwen_disk_adopt_restores_dense_state_and_rejects_failed_restore) {
    struct CpuSnapshotBackend : Qwen35Backend {
        CpuSnapshotBackend() : Qwen35Backend(Qwen35Config{}) {
            target_weights().n_layer = 0;
            target_weights().full_attention_interval = 1;
            auto & c = target_cache();
            c.max_ctx = c.target_feat_cap = 16;
            ggml_init_params ip{};
            ip.mem_size = 4 * ggml_tensor_overhead() + 1024;
            ip.no_alloc = true;
            c.base_ctx = ggml_init(ip);
            c.target_feat = ggml_new_tensor_2d(c.base_ctx, GGML_TYPE_F32, 2, 16);
            c.base_buf = ggml_backend_alloc_ctx_tensors_from_buft(c.base_ctx, ggml_backend_cpu_buffer_type());
            ggml_backend_buffer_clear(c.base_buf, 0);
        }
        bool restore(int slot) { return restore_target_cache_from_snapshot(slot); }
        TargetCache & cache() { return target_cache(); }
    } backend;
    const std::string dir = test_tmp_path("luce_test_qwen_disk_adopt").string();
    rm_rf(dir);
    {
        DiskCacheConfig cfg; cfg.cache_dir = dir; cfg.min_tokens = 1;
        DiskPrefixCache disk(cfg, backend);
        TEST_ASSERT(disk.init());
        ggml_init_params ip{};
        ip.mem_size = 4 * ggml_tensor_overhead() + 1024;
        ip.no_alloc = true;
        auto * ctx = ggml_init(ip);
        auto * t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2, 3);
        ggml_set_name(t, "snap_target_feat");
        auto buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, ggml_backend_cpu_buffer_type());
        const std::vector<float> values = {1, 2, 3, 4, 5, 6};
        ggml_backend_tensor_set(t, values.data(), 0, values.size() * sizeof(float));
        const std::vector<int32_t> key = {1, 2, 3};
        TEST_ASSERT(disk.save_async(OwnedSnapshot(ctx, buf, 3, 3), key));
        disk.drain();
        TEST_ASSERT(disk.lookup(key, Checkpoint::of_cache_slot(0)));  // actual Qwen35Backend::snapshot_adopt
        TEST_ASSERT(backend.restore(0)); // requires the adopted layout to be dense
        TEST_ASSERT(backend.cache().cur_pos == 3);
        std::vector<float> restored(values.size());
        ggml_backend_tensor_get(backend.cache().target_feat, restored.data(), 0,
                                restored.size() * sizeof(float));
        TEST_ASSERT(restored == values);
        // A restore failure must return before any prefill or decode on cleared KV.
        ++backend.cache().max_ctx;
        GenerateRequest req;
        req.prompt = key;
        req.n_gen = 1;
        DaemonIO io;
        const auto failed = backend.restore_and_generate_impl(0, req, io);
        TEST_ASSERT(!failed.ok() && failed.tokens.empty());
        TEST_ASSERT(failed.error && failed.error->code == GenerateErrorCode::InvalidSnapshotSlot);
        TEST_ASSERT(backend.cache().cur_pos == 0);
    }
    rm_rf(dir);
}

TEST_CASE(ServerUnitFixture, test_disk_agent_turn_respects_request_scope) {
    const std::string path = write_deepseek_marker_tokenizer_fixture();
    Tokenizer tokenizer;
    TEST_ASSERT(tokenizer.load_from_gguf(path.c_str()));
    const std::string dir = test_tmp_path("luce_test_agent_disk_scope").string();
    const std::vector<int32_t> prompt = {1, 100, 3, 101};
    const std::vector<int32_t> generated = {200, 201, 202};
    const std::vector<int32_t> canonical = {1, 100, 3, 101, 200, 201, 202, 7};
    for (auto scope : {DiskPrefixCacheMode::Off, DiskPrefixCacheMode::Fixed,
                       DiskPrefixCacheMode::Full}) {
        rm_rf(dir);
        {
            auto backend_owner = std::make_unique<DiskPayloadBackend>();
            auto & backend = *backend_owner;
            LuceEngine engine(std::move(backend_owner));
            HttpServer server(engine, tokenizer, disk_session_config(dir));
            backend.live_position = 6;
            TEST_ASSERT(SchedulerTestHarness::save_generated_turn(
                server, prompt, generated, canonical, -1, scope));
            // All scopes keep the RAM checkpoint, but only full keys it for disk.
            const auto hit = SchedulerTestHarness::prefix_cache(server).lookup_candidate(canonical, 8);
            TEST_ASSERT(hit.first >= 0 && hit.second == 6);
            SchedulerTestHarness::flush_sessions(server);
            auto & disk = SchedulerTestHarness::disk_cache(server);
            TEST_ASSERT(disk.stats().writes == (scope == DiskPrefixCacheMode::Full ? 1 : 0));
        }
    }
    rm_rf(dir);
    unlink(path.c_str());
}

// Graceful shutdown is one last eviction: the head and each conversation's
// newest snapshot are written, the edit backup and pruned turns are not, and
// a restarted server restores the session from disk.
TEST_CASE(ServerUnitFixture, test_disk_session_shutdown_flush_then_restart_restores) {
    const std::string path = write_deepseek_marker_tokenizer_fixture();
    Tokenizer tokenizer;
    TEST_ASSERT(tokenizer.load_from_gguf(path.c_str()));
    const std::string dir = test_tmp_path("luce_test_session_flush").string();
    rm_rf(dir);
    const std::vector<int32_t> head = {1, 100};
    const std::vector<int32_t> turn1 = {1, 100, 3, 101};
    const std::vector<int32_t> turn2 = {1, 100, 3, 101, 4, 102};
    const std::vector<int32_t> turn3 = {1, 100, 3, 101, 4, 102, 3, 103};
    {
        auto backend_owner = std::make_unique<DiskPayloadBackend>();
        DiskPayloadBackend & backend = *backend_owner;
        LuceEngine engine(std::move(backend_owner));
        HttpServer server(engine, tokenizer, disk_session_config(dir));
        PrefixCache & cache = SchedulerTestHarness::prefix_cache(server);
        // The head, then three turns, each restoring the previous one.
        int prev = -1;
        for (const auto * turn : {&head, &turn1, &turn2, &turn3}) {
            if (turn == &head) {
                backend.put(0, (int)head.size());
                cache.confirm_inline_snap(0, (int)head.size(), head);
                SchedulerTestHarness::set_slot_tokens(server, 0, head);
                prev = 0;
                continue;
            }
            prev = commit_turn(server, backend, *turn, prev);
            TEST_ASSERT(prev >= 0);
        }
        DiskPrefixCache & disk = SchedulerTestHarness::disk_cache(server);
        TEST_ASSERT(disk.entry_count() == 0);
        SchedulerTestHarness::flush_sessions(server);
        TEST_ASSERT(disk.stats().pending_files == 0);
        TEST_ASSERT(disk.entry_count() == 2);  // head + turn3
        TEST_ASSERT(disk.longest_prefix(turn3).len == (int)turn3.size());
        TEST_ASSERT(disk.longest_prefix(turn2).len == (int)head.size());
        TEST_ASSERT(dkv_files(dir).size() == 2);
    }
    {
        auto backend_owner = std::make_unique<DiskPayloadBackend>();
        DiskPayloadBackend & backend = *backend_owner;
        LuceEngine engine(std::move(backend_owner));
        HttpServer server(engine, tokenizer, disk_session_config(dir));
        std::vector<int32_t> next = turn3;
        next.insert(next.end(), {4, 104});
        const auto prepared = SchedulerTestHarness::prepare_cache(server, next);
        TEST_ASSERT(prepared.restore_slot == ModelBackend::kMaxSlots - 1);
        TEST_ASSERT(prepared.prefix_len == (int)turn3.size());
        TEST_ASSERT(backend.adopted == std::vector<int>({ModelBackend::kMaxSlots - 1}));
        // Another conversation on the same head restores the head.
        const std::vector<int32_t> other = {1, 100, 3, 555, 4, 556};
        TEST_ASSERT(SchedulerTestHarness::prepare_cache(server, other).prefix_len ==
                    (int)head.size());
    }
    rm_rf(dir);
    unlink(path.c_str());
}

// A session evicted to disk still matches the shared head in RAM; its
// next request restores the deeper disk state, not the head. When that read
// fails, the RAM head is still used.
TEST_CASE(ServerUnitFixture, test_disk_session_deeper_than_ram_hit_restores_from_disk) {
    const std::string path = write_deepseek_marker_tokenizer_fixture();
    Tokenizer tokenizer;
    TEST_ASSERT(tokenizer.load_from_gguf(path.c_str()));
    const std::string dir = test_tmp_path("luce_test_session_deeper").string();
    rm_rf(dir);
    const std::vector<int32_t> head = {1, 100};
    const std::vector<int32_t> turn1 = {1, 100, 3, 101};
    {
        auto backend_owner = std::make_unique<DiskPayloadBackend>();
        DiskPayloadBackend & backend = *backend_owner;
        LuceEngine engine(std::move(backend_owner));
        HttpServer server(engine, tokenizer, disk_session_config(dir));
        PrefixCache & cache = SchedulerTestHarness::prefix_cache(server);
        backend.put(0, (int)head.size());
        cache.confirm_inline_snap(0, (int)head.size(), head);
        SchedulerTestHarness::set_slot_tokens(server, 0, head);
        const int slot = commit_turn(server, backend, turn1, 0);
        TEST_ASSERT(slot > 0);
        SchedulerTestHarness::evict_inline_slot(server, slot);
        DiskPrefixCache & disk = SchedulerTestHarness::disk_cache(server);
        disk.drain();
        TEST_ASSERT(disk.stats().writes == 1);
        std::vector<int32_t> next = turn1;
        next.insert(next.end(), {4, 104});
        const auto prepared = SchedulerTestHarness::prepare_cache(server, next);
        TEST_ASSERT(prepared.restore_slot == ModelBackend::kMaxSlots - 1);
        TEST_ASSERT(prepared.prefix_len == (int)turn1.size());
        backend.snapshot_free(ModelBackend::kMaxSlots - 1);
        // The file is gone: the index still names it, the read fails and
        // the request restores the resident head.
        for (const auto & f : dkv_files(dir)) fs::remove(f);
        const auto fallback = SchedulerTestHarness::prepare_cache(server, next);
        TEST_ASSERT(fallback.restore_slot == 0);
        TEST_ASSERT(fallback.prefix_len == (int)head.size());
    }
    rm_rf(dir);
    unlink(path.c_str());
}

// Corruption fails closed: a flipped payload byte or a cut file is a logged
// miss, the file is deleted, and nothing is adopted.
TEST_CASE(ServerUnitFixture, test_disk_cache_checksum_rejects_corrupt_payload) {
    MockBackendWithAdopt backend;
    const std::string dir = test_tmp_path("luce_test_disk_checksum").string();
    rm_rf(dir);
    DiskCacheConfig cfg; cfg.cache_dir = dir; cfg.min_tokens = 1;
    DiskPrefixCache cache(cfg, backend);
    TEST_ASSERT(cache.init());
    cache.learn_layout(Checkpoint::of_cache_slot(0));
    const auto a = disk_test_key(40, 1);
    const auto b = disk_test_key(40, 500);
    TEST_ASSERT(cache.save(Checkpoint::of_cache_slot(0), a));
    TEST_ASSERT(cache.save(Checkpoint::of_cache_slot(0), b));
    cache.drain();
    const auto path_of = [&](const std::vector<int32_t> & k) {
        for (const auto & f : dkv_files(dir)) {
            const PrefixHash h = hash_prefix(k.data(), (int)k.size());
            static const char * hx = "0123456789abcdef";
            std::string name;
            for (uint8_t byte : h) { name += hx[byte >> 4]; name += hx[byte & 15]; }
            if (fs::path(f).filename().string() == name + ".dkv") return f;
        }
        return std::string();
    };
    const std::string fa = path_of(a), fb = path_of(b);
    TEST_ASSERT(!fa.empty() && !fb.empty());
    // One bit in the middle of the tensor payload.
    {
        FILE * f = std::fopen(fa.c_str(), "r+b");
        TEST_ASSERT(f != nullptr);
        const long at = (long)fs::file_size(fa) - 8 - 100;
        std::fseek(f, at, SEEK_SET);
        const int byte = std::fgetc(f);
        std::fseek(f, at, SEEK_SET);
        std::fputc(byte ^ 0x10, f);
        std::fclose(f);
    }
    const size_t adopted_before = backend.adopted_.size();
    TEST_ASSERT(!cache.lookup(a, Checkpoint::of_cache_slot(1)));
    TEST_ASSERT(!fs::exists(fa));
    TEST_ASSERT(cache.stats().load_failures == 1);
    // Cut short after the index was built (no startup scan in between).
    fs::resize_file(fb, fs::file_size(fb) - 3);
    TEST_ASSERT(!cache.lookup(b, Checkpoint::of_cache_slot(1)));
    TEST_ASSERT(!fs::exists(fb));
    TEST_ASSERT(backend.adopted_.size() == adopted_before);
    TEST_ASSERT(cache.entry_count() == 0);
    rm_rf(dir);
}

// Tensor metadata is untrusted too: reject it before GGML can assert,
// divide by zero on a removed type, or allocate from overflowing dimensions.
TEST_CASE(ServerUnitFixture, test_disk_cache_rejects_corrupt_tensor_metadata) {
    MockBackendWithAdopt backend;
    const std::string dir = test_tmp_path("luce_test_disk_tensor_metadata").string();
    rm_rf(dir);
    DiskCacheConfig cfg; cfg.cache_dir = dir; cfg.min_tokens = 1;
    const auto key = disk_test_key(40);
    for (int corruption = 0; corruption < 4; ++corruption) {
        for (bool restart : {false, true}) {
            rm_rf(dir);
            auto cache = std::make_unique<DiskPrefixCache>(cfg, backend);
            TEST_ASSERT(cache->init());
            TEST_ASSERT(cache->save(Checkpoint::of_cache_slot(0), key));
            cache->drain();
            const auto files = dkv_files(dir);
            TEST_ASSERT(files.size() == 1);
            FILE * f = std::fopen(files[0].c_str(), "r+b");
            TEST_ASSERT(f != nullptr);
            std::fseek(f, DISK_CACHE_HEADER_SIZE, SEEK_SET);
            uint16_t name_len = 0;
            TEST_ASSERT(std::fread(&name_len, sizeof(name_len), 1, f) == 1);
            const long type_at = DISK_CACHE_HEADER_SIZE + 2 + name_len;
            std::fseek(f, type_at, SEEK_SET);
            const uint32_t type = corruption == 0 ? 4 : GGML_TYPE_Q4_0;
            TEST_ASSERT(std::fwrite(&type, sizeof(type), 1, f) == 1);
            if (corruption != 0) {
                const int64_t ne = corruption == 1 ? 1 :
                    (corruption == 2 ? INT64_MAX - 31 : 32);
                TEST_ASSERT(std::fwrite(&ne, sizeof(ne), 1, f) == 1);
                if (corruption == 3) {
                    const int64_t huge = INT64_MAX;
                    TEST_ASSERT(std::fwrite(&huge, sizeof(huge), 1, f) == 1);
                }
            }
            std::fclose(f);
            if (restart) {
                cache.reset();
                cache = std::make_unique<DiskPrefixCache>(cfg, backend);
                TEST_ASSERT(cache->init());
            }
            TEST_ASSERT(!cache->lookup(key, Checkpoint::of_cache_slot(1)));
            TEST_ASSERT(!fs::exists(files[0]));
            TEST_ASSERT(cache->entry_count() == 0);
            TEST_ASSERT(backend.adopted_.empty());
        }
    }
    rm_rf(dir);
}

// Writes are asynchronous: a queued snapshot counts against the budget and
// is served from memory at once; the payload handed over is owned by the
// cache; the budget is clamped to the free space.
TEST_CASE(ServerUnitFixture, test_disk_cache_save_async_queue_and_free_space) {
    MockBackendWithAdopt backend;
    const std::string dir = test_tmp_path("luce_test_disk_async").string();
    rm_rf(dir);
    const auto key = disk_test_key(40, 1);
    const auto ref = backend.snapshot_ref(0);
    {
        DiskCacheConfig cfg; cfg.cache_dir = dir; cfg.min_tokens = 1;
        DiskPrefixCache cache(cfg, backend);
        TEST_ASSERT(cache.init());
        TEST_ASSERT(cache.save_async(
            OwnedSnapshot::clone_to_host(ref.ctx, ref.cur_pos, ref.last_tok), key, "aux"));
        TEST_ASSERT(cache.total_bytes() > 0);
        TEST_ASSERT(cache.lookup(key, Checkpoint::of_cache_slot(1)));  // from memory or from the file
        TEST_ASSERT(backend.adopted_cur_pos_ == ref.cur_pos);
        const auto drained = cache.drain();
        TEST_ASSERT(drained.cancelled == 0);
        TEST_ASSERT(cache.stats().writes == 1 && cache.stats().pending_bytes == 0);
        TEST_ASSERT(dkv_files(dir).size() == 1);
        // An empty payload or one past its key is refused.
        TEST_ASSERT(!cache.save_async(OwnedSnapshot{}, disk_test_key(40, 99)));
        TEST_ASSERT(!cache.save_async(
            OwnedSnapshot::clone_to_host(ref.ctx, ref.cur_pos, ref.last_tok),
            disk_test_key(ref.cur_pos - 1, 99)));
    }
    {
        // 1 MB free and no reserve: the configured 128 GB budget shrinks to
        // the bytes already used plus the free space.
        DiskCacheConfig cfg; cfg.cache_dir = dir; cfg.min_tokens = 1;
        cfg.free_space_reserve_bytes = 0;
        DiskPrefixCache cache(cfg, backend);
        cache.set_free_space_probe([] { return (uint64_t)1 << 20; });
        TEST_ASSERT(cache.init());
        TEST_ASSERT(cache.budget_bytes() == cache.total_bytes() + (1u << 20));
        cache.set_free_space_probe([] { return (uint64_t)0; });
        cache.learn_layout(Checkpoint::of_cache_slot(0));
        TEST_ASSERT(cache.save(Checkpoint::of_cache_slot(0), disk_test_key(40, 700)));  // evicts the old one
        TEST_ASSERT(cache.entry_count() == 1);
        TEST_ASSERT(!cache.lookup(key, Checkpoint::of_cache_slot(1)));
    }
    // Two models of one process with the same identity (replicas of one GGUF
    // under --load-balancing) share the directory's store and its lock.
    {
        DiskCacheConfig cfg; cfg.cache_dir = dir; cfg.min_tokens = 1;
        DiskPrefixCache first(cfg, backend);
        TEST_ASSERT(first.init() && !first.disabled());
        DiskPrefixCache second(cfg, backend);
        TEST_ASSERT(second.init());
        TEST_ASSERT(!second.disabled());
        TEST_ASSERT(second.entry_count() == first.entry_count());
    }
    rm_rf(dir);
}

#if !defined(_WIN32)
// Concurrent (paged) serving: a checkpoint evicted by another capture is
// written to disk, the conversation's next request is restored from it
// through the staging checkpoint, and shutdown writes the rest.
TEST_CASE(ServerUnitFixture, test_disk_session_concurrent_eviction_and_restore) {
    const std::string path = write_deepseek_marker_tokenizer_fixture();
    Tokenizer tokenizer;
    TEST_ASSERT(tokenizer.load_from_gguf(path.c_str()));
    const std::string dir = test_tmp_path("luce_test_session_paged").string();
    rm_rf(dir);

    auto backend_owner = std::make_unique<DiskCheckpointBackend>();
    DiskCheckpointBackend & backend = *backend_owner;
    LuceEngine engine(std::move(backend_owner));
    ServerConfig config = disk_session_config(dir);
    config.arch = "qwen35";
    config.max_ctx = 64;
    config.prefix_cache_cap = 2;  // a third conversation evicts the first
    config.concurrent_prefix_cache_max_bytes = 4096;
    config.concurrent_prefix_cache = true;
    config.admission_coalesce_ms = 0;
    HttpServer server(engine, tokenizer, config);
    DiskPrefixCache & disk = SchedulerTestHarness::disk_cache(server);
    TEST_ASSERT(!disk.disabled());

    std::vector<std::unique_ptr<ServerJob>> jobs;
    std::vector<int> fds;
    const auto make_job = [&](std::vector<int32_t> prompt, const char * id) {
        int sockets[2] = {-1, -1};
        TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sockets) == 0);
        fds.push_back(sockets[0]);
        fds.push_back(sockets[1]);
        auto job = std::make_unique<ServerJob>();
        job->fd = sockets[0];
        job->req.format = ApiFormat::OPENAI_CHAT;
        job->req.prompt_tokens = std::move(prompt);
        job->req.max_output = 1;
        job->req.stream = false;
        job->req.model = "scheduler-test";
        job->req.response_id = id;
        jobs.push_back(std::move(job));
        return jobs.back().get();
    };
    const auto run_one = [&](std::vector<int32_t> prompt, const char * id) {
        ServerJob * job = make_job(std::move(prompt), id);
        SchedulerTestHarness::enqueue(server, job);
        std::unique_lock<std::mutex> lock(job->mu);
        return job->cv.wait_for(lock, std::chrono::seconds(5), [&] { return job->done; });
    };
    std::thread scheduler([&] { SchedulerTestHarness::run(server, backend.engine); });
    const std::vector<int32_t> a = {1, 100, 3, 101, 4};
    const std::vector<int32_t> b = {1, 200, 3, 201, 4};
    const std::vector<int32_t> c = {1, 300, 3, 301, 4};
    const bool abc = run_one(a, "a") && run_one(b, "b") && run_one(c, "c");
    disk.drain();
    const auto written = disk.stats().writes;
    const auto probe_a = disk.longest_prefix({1, 100, 3, 101, 4, 9});
    // Conversation a again: RAM lost it, disk has it.
    const bool again = run_one({1, 100, 3, 101, 4, 9, 2, 3, 102, 4}, "a2");
    SchedulerTestHarness::stop(server);
    scheduler.join();
    for (const int fd : fds) close(fd);

    TEST_ASSERT(abc && again);
    TEST_ASSERT(written == 1);
    TEST_ASSERT(probe_a.len == 3 && probe_a.cur_pos == 3);
    bool restored_from_disk = false;
    for (const auto & r : backend.engine.restores) {
        restored_from_disk |= r == PrefixStoreRef{(uint64_t)ModelBackend::kMaxSlots, 3};
    }
    TEST_ASSERT(restored_from_disk);
    TEST_ASSERT(!backend.snapshot_used(ModelBackend::kMaxSlots - 1));  // staging freed
    TEST_ASSERT(backend.displaced.empty());  // every displaced payload claimed

    // Shutdown writes what is still in RAM.
    SchedulerTestHarness::flush_sessions(server);
    TEST_ASSERT(disk.stats().pending_files == 0);
    TEST_ASSERT(disk.longest_prefix({1, 300, 3, 301, 4, 9}).len == 3);
    rm_rf(dir);
    unlink(path.c_str());
}

// A request whose disk read finishes while another one waits for KV room
// must not take the waiting one's place: both are answered once room frees.
TEST_CASE(ServerUnitFixture, test_disk_read_ready_while_deferred_keeps_the_deferred_job) {
    const std::string path = write_deepseek_marker_tokenizer_fixture();
    Tokenizer tokenizer;
    TEST_ASSERT(tokenizer.load_from_gguf(path.c_str()));
    const std::string dir = test_tmp_path("luce_test_session_deferred_disk").string();
    rm_rf(dir);

    bool seeded = true, turned_away = false, served = false;
    std::vector<std::string> wires;
    {
        auto backend_owner = std::make_unique<DiskCheckpointBackend>();
        DiskCheckpointBackend & backend = *backend_owner;
        LuceEngine engine(std::move(backend_owner));
        ServerConfig config = disk_session_config(dir);
        config.arch = "qwen35";
        config.max_ctx = 64;
        config.prefix_cache_cap = 2;  // a third conversation evicts the first to disk
        config.concurrent_prefix_cache_max_bytes = 4096;
        config.concurrent_prefix_cache = true;
        config.admission_coalesce_ms = 0;
        HttpServer server(engine, tokenizer, config);
        DiskPrefixCache & disk = SchedulerTestHarness::disk_cache(server);
        TEST_ASSERT(!disk.disabled());

        std::vector<std::unique_ptr<ServerJob>> jobs;
        std::vector<int> clients;
        const auto make_job = [&](std::vector<int32_t> prompt, const char * id) {
            int sockets[2] = {-1, -1};
            TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sockets) == 0);
            clients.push_back(sockets[1]);
            auto job = std::make_unique<ServerJob>();
            job->fd = sockets[0];
            job->req.format = ApiFormat::OPENAI_CHAT;
            job->req.prompt_tokens = std::move(prompt);
            job->req.max_output = 1;
            job->req.stream = false;
            job->req.model = "scheduler-test";
            job->req.response_id = id;
            jobs.push_back(std::move(job));
            return jobs.back().get();
        };
        const auto wait_done = [](ServerJob * job) {
            std::unique_lock<std::mutex> lock(job->mu);
            return job->cv.wait_for(lock, std::chrono::seconds(5), [&] { return job->done; });
        };
        std::thread scheduler([&] { SchedulerTestHarness::run(server, backend.engine); });
        for (const auto & [prompt, id] : std::vector<std::pair<std::vector<int32_t>, const char *>>{
                 {{1, 100, 3, 101, 4}, "a"}, {{1, 200, 3, 201, 4}, "b"}, {{1, 300, 3, 301, 4}, "c"}}) {
            ServerJob * job = make_job(prompt, id);
            SchedulerTestHarness::enqueue(server, job);
            seeded = wait_done(job) && seeded;
        }
        disk.drain();

        backend.engine.busy = true;
        backend.engine.pool_tokens = 64;
        // A long prompt is deferred; a short one backfills behind it, finds its
        // prefix on disk and waits for the read.
        std::vector<int32_t> long_prompt = {1, 700, 3};
        long_prompt.insert(long_prompt.end(), 30, 701);
        long_prompt.push_back(4);
        ServerJob * deferred = make_job(long_prompt, "deferred");
        SchedulerTestHarness::enqueue(server, deferred);
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        ServerJob * from_disk = make_job({1, 100, 3, 101, 4, 9, 2, 3, 102, 4}, "from-disk");
        SchedulerTestHarness::enqueue(server, from_disk);
        // Its read is done and its admission came back busy, with KV still full.
        const auto read_by = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (backend.engine.busy_restores == 0 && std::chrono::steady_clock::now() < read_by) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        turned_away = backend.engine.busy_restores > 0;
        backend.engine.busy = false;
        served = wait_done(from_disk) && wait_done(deferred);
        SchedulerTestHarness::stop(server);
        scheduler.join();
        for (size_t i = 3; i < clients.size(); ++i) {
            std::string wire;
            char buf[4096];
            for (ssize_t n; (n = ::recv(clients[i], buf, sizeof(buf), MSG_DONTWAIT)) > 0;) {
                wire.append(buf, (size_t) n);
            }
            wires.push_back(std::move(wire));
        }
        for (const auto & job : jobs) close(job->fd);
        for (const int fd : clients) close(fd);
    }

    TEST_ASSERT(seeded && turned_away && served);
    for (const std::string & wire : wires) {
        TEST_ASSERT_MSG(wire.rfind("HTTP/1.1 200 ", 0) == 0 &&
                            wire.find("HTTP/1.1 ", 1) == std::string::npos, wire);
    }
    rm_rf(dir);
    unlink(path.c_str());
}

// Without a disk cache, the checkpoint a capture displaces is freed rather
// than left in the backend until its slot is captured again.
TEST_CASE(ServerUnitFixture, test_concurrent_capture_frees_displaced_without_disk) {
    const std::string path = write_deepseek_marker_tokenizer_fixture();
    Tokenizer tokenizer;
    TEST_ASSERT(tokenizer.load_from_gguf(path.c_str()));

    auto backend_owner = std::make_unique<DiskCheckpointBackend>();
    DiskCheckpointBackend & backend = *backend_owner;
    LuceEngine engine(std::move(backend_owner));
    ServerConfig config;
    config.arch = "qwen35";
    config.max_ctx = 64;
    config.prefix_cache_cap = 2;  // a third conversation displaces the first
    config.prefix_cache_max_bytes = 0;
    config.concurrent_prefix_cache_max_bytes = 4096;
    config.concurrent_prefix_cache = true;
    config.admission_coalesce_ms = 0;
    HttpServer server(engine, tokenizer, config);
    TEST_ASSERT(SchedulerTestHarness::disk_cache(server).disabled());

    std::vector<std::unique_ptr<ServerJob>> jobs;
    std::vector<int> fds;
    const auto run_one = [&](std::vector<int32_t> prompt, const char * id) {
        int sockets[2] = {-1, -1};
        TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sockets) == 0);
        fds.push_back(sockets[0]);
        fds.push_back(sockets[1]);
        auto job = std::make_unique<ServerJob>();
        job->fd = sockets[0];
        job->req.format = ApiFormat::OPENAI_CHAT;
        job->req.prompt_tokens = std::move(prompt);
        job->req.max_output = 1;
        job->req.stream = false;
        job->req.model = "scheduler-test";
        job->req.response_id = id;
        jobs.push_back(std::move(job));
        ServerJob * j = jobs.back().get();
        SchedulerTestHarness::enqueue(server, j);
        std::unique_lock<std::mutex> lock(j->mu);
        return j->cv.wait_for(lock, std::chrono::seconds(5), [&] { return j->done; });
    };
    std::thread scheduler([&] { SchedulerTestHarness::run(server, backend.engine); });
    const bool abc = run_one({1, 100, 3, 101, 4}, "a") &&
                     run_one({1, 200, 3, 201, 4}, "b") &&
                     run_one({1, 300, 3, 301, 4}, "c");
    SchedulerTestHarness::stop(server);
    scheduler.join();
    for (const int fd : fds) close(fd);

    TEST_ASSERT(abc);
    TEST_ASSERT(backend.displaced.empty());
    unlink(path.c_str());
}

// Concurrent serving: a pin with no KV for these settings (token ids only)
// is warmed on the engine at idle: captured into RAM at its cut, written to
// disk and pinned, and a later request on that head restores from it.
TEST_CASE(ServerUnitFixture, test_shared_prefix_concurrent_warm) {
    const std::string path = write_deepseek_marker_tokenizer_fixture();
    Tokenizer tokenizer;
    TEST_ASSERT(tokenizer.load_from_gguf(path.c_str()));
    const std::string dir = test_tmp_path("luce_test_shared_prefix_paged_warm").string();
    rm_rf(dir);

    auto backend_owner = std::make_unique<DiskCheckpointBackend>();
    DiskCheckpointBackend & backend = *backend_owner;
    LuceEngine engine(std::move(backend_owner));
    ServerConfig config = disk_session_config(dir);
    config.arch = "qwen35";
    config.max_ctx = 64;
    config.prefix_cache_cap = 2;
    config.concurrent_prefix_cache_max_bytes = 4096;
    config.concurrent_prefix_cache = true;
    config.admission_coalesce_ms = 0;
    config.shared_prefix_warm_grace_ms = 0;
    HttpServer server(engine, tokenizer, config);
    PrefixCache & cache = SchedulerTestHarness::prefix_cache(server);
    PrefixPins & pins = SchedulerTestHarness::pins(server);
    const std::vector<int32_t> head = {1, 500, 3};
    SharedPrefixPin pin;
    pin.tokens = head;
    TEST_ASSERT(pins.add(pin).empty());
    const std::string id = PrefixPins::id_of(head);

    std::vector<std::unique_ptr<ServerJob>> jobs;
    std::vector<int> fds;
    const auto run_one = [&](std::vector<int32_t> prompt, const char * rid) {
        int sockets[2] = {-1, -1};
        TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sockets) == 0);
        fds.push_back(sockets[0]);
        fds.push_back(sockets[1]);
        auto job = std::make_unique<ServerJob>();
        job->fd = sockets[0];
        job->req.format = ApiFormat::OPENAI_CHAT;
        job->req.prompt_tokens = std::move(prompt);
        job->req.max_output = 1;
        job->req.stream = false;
        job->req.model = "scheduler-test";
        job->req.response_id = rid;
        jobs.push_back(std::move(job));
        ServerJob * j = jobs.back().get();
        SchedulerTestHarness::enqueue(server, j);
        std::unique_lock<std::mutex> lock(j->mu);
        return j->cv.wait_for(lock, std::chrono::seconds(5), [&] { return j->done; });
    };
    std::thread scheduler([&] { SchedulerTestHarness::run(server, backend.engine); });
    // The warm runs as soon as the scheduler is idle; its file marks the end.
    bool warmed = false;
    for (int i = 0; i < 500 && !warmed; ++i) {
        const auto got = pins.get(id);
        warmed = got && got->files.size() == 1;
        if (!warmed) std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    const bool e = warmed && run_one({1, 500, 3, 501, 4}, "e");
    SchedulerTestHarness::stop(server);
    scheduler.join();
    for (const int fd : fds) close(fd);

    TEST_ASSERT(warmed && e);
    const int slot = cache.slot_of(head);
    TEST_ASSERT(slot >= 0 && cache.pinned(slot));
    bool restored_from_warm = false;
    for (const auto & r : backend.engine.restores) {
        restored_from_warm |= r == PrefixStoreRef{(uint64_t)slot + 1, 3};
    }
    TEST_ASSERT(restored_from_warm);
    const auto got = pins.get(id);
    TEST_ASSERT(got && got->hits >= 1 && got->files[0].disk_tokens == 3);
    TEST_ASSERT(SchedulerTestHarness::disk_cache(server).contains(head));
    TEST_ASSERT(backend.displaced.empty());
    rm_rf(dir);
    unlink(path.c_str());
}

TEST_CASE(ServerUnitFixture, test_disk_session_concurrent_respects_request_scope) {
    const std::string path = write_deepseek_marker_tokenizer_fixture();
    Tokenizer tokenizer;
    TEST_ASSERT(tokenizer.load_from_gguf(path.c_str()));
    const std::string dir = test_tmp_path("luce_test_session_paged_scope").string();
    for (const auto mode : {DiskPrefixCacheMode::Off, DiskPrefixCacheMode::Fixed}) {
        rm_rf(dir);
        auto owner = std::make_unique<DiskCheckpointBackend>();
        auto & backend = *owner;
        LuceEngine engine(std::move(owner));
        ServerConfig config = disk_session_config(dir);
        config.arch = "qwen35";
        config.max_ctx = 64;
        config.prefix_cache_cap = 2;
        config.concurrent_prefix_cache_max_bytes = 4096;
        config.concurrent_prefix_cache = true;
        config.admission_coalesce_ms = 0;
        HttpServer server(engine, tokenizer, config);
        auto & disk = SchedulerTestHarness::disk_cache(server);
        const std::vector<int32_t> a = {1, 100, 3, 101, 4};
        backend.slots[62] = DiskPayloadBackend::make(3);
        disk.learn_layout(Checkpoint::of_cache_slot(62));
        TEST_ASSERT(disk.save(Checkpoint::of_cache_slot(62), {1, 100, 3}));
        disk.drain();
        backend.drop(62);

        std::vector<std::unique_ptr<ServerJob>> jobs;
        std::vector<int> fds;
        const auto run_one = [&](std::vector<int32_t> prompt) {
            int sockets[2] = {-1, -1};
            TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sockets) == 0);
            fds.insert(fds.end(), {sockets[0], sockets[1]});
            auto job = std::make_unique<ServerJob>();
            job->fd = sockets[0];
            job->req.format = ApiFormat::OPENAI_CHAT;
            job->req.prompt_tokens = std::move(prompt);
            job->req.max_output = 1;
            job->req.model = "scheduler-test";
            job->req.disk_cache_policy.mode = mode;
            job->req.disk_cache_policy.fixed_tokens = 2;
            ServerJob * raw = job.get();
            jobs.push_back(std::move(job));
            SchedulerTestHarness::enqueue(server, raw);
            std::unique_lock<std::mutex> lock(raw->mu);
            return raw->cv.wait_for(lock, std::chrono::seconds(5), [&] { return raw->done; });
        };
        std::thread scheduler([&] { SchedulerTestHarness::run(server, backend.engine); });
        const std::vector<int32_t> c = {1, 300, 3, 301, 4};
        const bool ok = run_one(a) && run_one({1, 200, 3, 201, 4}) &&
                        run_one(c) && run_one(c);
        SchedulerTestHarness::stop(server);
        scheduler.join();
        for (int fd : fds) close(fd);
        SchedulerTestHarness::flush_sessions(server);

        TEST_ASSERT(ok);
        bool disk_restored = false, ram_restored = false;
        for (const auto & r : backend.engine.restores) {
            disk_restored |= r.id == (uint64_t)ModelBackend::kMaxSlots;
            ram_restored |= r.id != (uint64_t)ModelBackend::kMaxSlots;
        }
        TEST_ASSERT(!disk_restored);  // neither scope reads the seeded full entry
        TEST_ASSERT(ram_restored);  // scoped disk policy still allows RAM reuse
        TEST_ASSERT(disk.stats().writes == 1);  // only the seeded Full entry
        TEST_ASSERT(disk.entry_count() == 1);
        TEST_ASSERT(backend.displaced.empty());
    }
    rm_rf(dir);
    unlink(path.c_str());
}

// Concurrent (paged) serving does the same: a long session's checkpoint
// that no single resident one makes room for evicts several when it lands,
// writes them to disk (with the disk on) and frees their payloads.
TEST_CASE(ServerUnitFixture, test_disk_session_concurrent_large_capture_evicts_several) {
    const std::string path = write_deepseek_marker_tokenizer_fixture();
    Tokenizer tokenizer;
    TEST_ASSERT(tokenizer.load_from_gguf(path.c_str()));
    const std::string dir = test_tmp_path("luce_test_session_paged_several").string();
    for (const bool disk_on : {true, false}) {
        rm_rf(dir);
        auto backend_owner = std::make_unique<DiskCheckpointBackend>();
        DiskCheckpointBackend & backend = *backend_owner;
        backend.engine.bytes_per_token = 100;
        LuceEngine engine(std::move(backend_owner));
        ServerConfig config = disk_session_config(disk_on ? dir : std::string());
        config.arch = "qwen35";
        config.max_ctx = 64;
        config.prefix_cache_cap = 8;
        config.concurrent_prefix_cache_max_bytes = 4500;
        config.concurrent_prefix_cache = true;
        config.admission_coalesce_ms = 0;
        HttpServer server(engine, tokenizer, config);
        DiskPrefixCache & disk = SchedulerTestHarness::disk_cache(server);
        TEST_ASSERT(disk.disabled() == !disk_on);

        std::vector<std::unique_ptr<ServerJob>> jobs;
        std::vector<int> fds;
        const auto run_one = [&](std::vector<int32_t> prompt, const char * id) {
            int sockets[2] = {-1, -1};
            TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sockets) == 0);
            fds.push_back(sockets[0]);
            fds.push_back(sockets[1]);
            auto job = std::make_unique<ServerJob>();
            job->fd = sockets[0];
            job->req.format = ApiFormat::OPENAI_CHAT;
            job->req.prompt_tokens = std::move(prompt);
            job->req.max_output = 1;
            job->req.stream = false;
            job->req.model = "scheduler-test";
            job->req.response_id = id;
            jobs.push_back(std::move(job));
            ServerJob * raw = jobs.back().get();
            SchedulerTestHarness::enqueue(server, raw);
            std::unique_lock<std::mutex> lock(raw->mu);
            return raw->cv.wait_for(lock, std::chrono::seconds(5), [&] { return raw->done; });
        };
        std::thread scheduler([&] { SchedulerTestHarness::run(server, backend.engine); });
        // Four short conversations save their 3-token heads (300 bytes each),
        // then a long one saves its 42-token head (4200 bytes): 900 must go.
        const std::vector<std::vector<int32_t>> small = {
            {1, 100, 3, 101, 4}, {1, 200, 3, 201, 4},
            {1, 300, 3, 301, 4}, {1, 400, 3, 401, 4}};
        std::vector<int32_t> big = {1};
        big.insert(big.end(), 40, 900);
        big.insert(big.end(), {3, 901, 4});
        bool ok = true;
        for (size_t i = 0; i < small.size(); ++i) {
            ok = ok && run_one(small[i], "s");
        }
        const auto before = SchedulerTestHarness::prefix_cache(server).stats();
        ok = ok && run_one(big, "big");
        disk.drain();
        SchedulerTestHarness::stop(server);
        scheduler.join();
        for (const int fd : fds) close(fd);

        TEST_ASSERT(ok);
        TEST_ASSERT(before.in_use == 4 && before.resident_bytes == 1200);
        PrefixCache & cache = SchedulerTestHarness::prefix_cache(server);
        const auto after = cache.stats();
        TEST_ASSERT(after.budget_skips == 0);
        TEST_ASSERT(after.in_use == 2 && after.resident_bytes == 300 + 4200);
        std::vector<int32_t> next = big;
        next.push_back(9);
        TEST_ASSERT(cache.lookup_candidate(next, (int)next.size()).second == 42);
        TEST_ASSERT(cache.lookup_candidate(small[3], 5).second == 3);
        // Only the newest short head and the long one keep a payload.
        TEST_ASSERT(backend.slots.size() == 2);
        TEST_ASSERT(backend.displaced.empty());
        if (disk_on) {
            TEST_ASSERT(disk.stats().writes == 3);
            for (int i = 0; i < 4; ++i) {
                std::vector<int32_t> probe = small[(size_t)i];
                probe.push_back(9);
                TEST_ASSERT(disk.longest_prefix(probe).len == (i < 3 ? 3 : 0));
            }
        }
    }
    rm_rf(dir);
    unlink(path.c_str());
}

#endif  // #if !defined(_WIN32)
TEST_CASE(ServerUnitFixture, test_backend_ipc_rejects_file_work_dir) {
    const std::string file_path = test_tmp_path(
        "luce_test_backend_ipc_work_dir_file").string();
    remove_test_path(file_path);
    FILE * file = std::fopen(file_path.c_str(), "wb");
    TEST_ASSERT(file != nullptr);
    if (file != nullptr) {
        const char payload[] = "not a dir";
        (void)std::fwrite(payload, 1, sizeof(payload) - 1, file);
        std::fclose(file);
    }

    BackendIpcLaunchConfig cfg;
    cfg.bin = "/bin/true";
    cfg.payload_path = "/tmp/luce_test_backend_ipc_payload";
    cfg.work_dir = file_path;

    BackendIpcProcess proc;
    TEST_ASSERT(!proc.start(cfg));
    TEST_ASSERT(!proc.active());
    remove_test_path(file_path);
}

#if !defined(_WIN32)
TEST_CASE(ServerUnitFixture, test_backend_ipc_payload_pipe_round_trip) {
    int payload_pipe[2] = {-1, -1};
    TEST_ASSERT(pipe(payload_pipe) == 0);
    if (payload_pipe[0] < 0 || payload_pipe[1] < 0) {
        if (payload_pipe[0] >= 0) close(payload_pipe[0]);
        if (payload_pipe[1] >= 0) close(payload_pipe[1]);
        return;
    }

    const std::vector<float> payload = {1.0f, 2.5f, -3.0f, 4.25f};
    TEST_ASSERT(write_exact_fd(payload_pipe[1],
                               payload.data(),
                               payload.size() * sizeof(float)));
    close(payload_pipe[1]);
    payload_pipe[1] = -1;

    std::vector<float> received(payload.size(), 0.0f);
    TEST_ASSERT(read_exact_fd(payload_pipe[0],
                              received.data(),
                              received.size() * sizeof(float)));
    close(payload_pipe[0]);
    payload_pipe[0] = -1;
    TEST_ASSERT(received == payload);

    // A peer that dies after half a message reads as a failure, not a short payload.
    int short_pipe[2] = {-1, -1};
    TEST_ASSERT(pipe(short_pipe) == 0);
    if (short_pipe[0] < 0 || short_pipe[1] < 0) {
        if (short_pipe[0] >= 0) close(short_pipe[0]);
        if (short_pipe[1] >= 0) close(short_pipe[1]);
        return;
    }
    TEST_ASSERT(write_exact_fd(short_pipe[1], payload.data(), 2 * sizeof(float)));
    close(short_pipe[1]);
    std::vector<float> partial(payload.size(), 0.0f);
    TEST_ASSERT(!read_exact_fd(short_pipe[0], partial.data(), partial.size() * sizeof(float)));
    close(short_pipe[0]);
}

#endif  // #if !defined(_WIN32)
TEST_CASE(ServerUnitFixture, test_backend_ipc_payload_transport_parse) {
    BackendIpcMode mode = BackendIpcMode::DFlashDraft;
    TEST_ASSERT(parse_backend_ipc_mode("dflash-draft", mode));
    TEST_ASSERT(mode == BackendIpcMode::DFlashDraft);
    TEST_ASSERT(parse_backend_ipc_mode("pflash-compress", mode));
    TEST_ASSERT(mode == BackendIpcMode::PFlashCompress);
    TEST_ASSERT(parse_backend_ipc_mode("qwen35-target-shard", mode));
    TEST_ASSERT(mode == BackendIpcMode::Qwen35TargetShard);
    TEST_ASSERT(parse_backend_ipc_mode("moe-expert-compute", mode));
    TEST_ASSERT(mode == BackendIpcMode::MoeExpertCompute);
    TEST_ASSERT(parse_backend_ipc_mode("deepseek4-target-shard", mode));
    TEST_ASSERT(mode == BackendIpcMode::DeepSeek4TargetShard);
    TEST_ASSERT(!parse_backend_ipc_mode("moe-ffn", mode));

    BackendIpcPayloadTransport transport = BackendIpcPayloadTransport::Auto;
    TEST_ASSERT(parse_backend_ipc_payload_transport("stream", transport));
    TEST_ASSERT(transport == BackendIpcPayloadTransport::Stream);
    TEST_ASSERT(parse_backend_ipc_payload_transport("shared", transport));
    TEST_ASSERT(transport == BackendIpcPayloadTransport::Shared);
    TEST_ASSERT(parse_backend_ipc_payload_transport("auto", transport));
    TEST_ASSERT(transport == BackendIpcPayloadTransport::Auto);
    TEST_ASSERT(!parse_backend_ipc_payload_transport("pipe", transport));
    TEST_ASSERT(std::strcmp(
        backend_ipc_payload_transport_name(BackendIpcPayloadTransport::Stream),
        "stream") == 0);
}

TEST_CASE(ServerUnitFixture, test_backend_ipc_payload_bounds) {
    size_t out = 0;
    TEST_ASSERT(backend_ipc_checked_add_size(4, 8, out));
    TEST_ASSERT(out == 12);
    TEST_ASSERT(!backend_ipc_checked_add_size(
        std::numeric_limits<size_t>::max(), 1, out));
    TEST_ASSERT(backend_ipc_payload_in_bounds(0, 16, 16));
    TEST_ASSERT(backend_ipc_payload_in_bounds(4, 8, 16));
    TEST_ASSERT(!backend_ipc_payload_in_bounds(9, 8, 16));
    TEST_ASSERT(!backend_ipc_payload_in_bounds(
        std::numeric_limits<size_t>::max(), 1, 16));
}

TEST_CASE(ServerUnitFixture, test_backend_ipc_shared_payload_map_sizing) {
    size_t map_bytes = 0;
    TEST_ASSERT(backend_ipc_shared_payload_map_bytes(1024, map_bytes));
    TEST_ASSERT(map_bytes == 1024 + backend_ipc_shared_payload_header_bytes());

    BackendIpcSharedPayloadHeader header;
    backend_ipc_publish_shared_payload_header(&header, 7, 1024);
    TEST_ASSERT(backend_ipc_shared_payload_header_matches(&header, 7, 1024));
    TEST_ASSERT(!backend_ipc_shared_payload_header_matches(&header, 0, 1024));
    TEST_ASSERT(!backend_ipc_shared_payload_header_matches(&header, 8, 1024));
    TEST_ASSERT(!backend_ipc_shared_payload_header_matches(&header, 7, 512));
    uint64_t sequence = 0;
    uint64_t bytes = 0;
    backend_ipc_load_shared_payload_header(&header, sequence, bytes);
    TEST_ASSERT(sequence == 7);
    TEST_ASSERT(bytes == 1024);

    TEST_ASSERT(!backend_ipc_shared_payload_map_bytes(
        std::numeric_limits<size_t>::max(), map_bytes));
}

TEST_CASE(ServerUnitFixture, test_moe_hybrid_expert_compute_batch_default) {
    luce_unsetenv("LUCE_MOE_EXPERT_COMPUTE_BATCH");
    luce_unsetenv("LUCE_MOE_EXPERT_COMPUTE_BATCH_MAX");
    TEST_ASSERT(moe_hybrid_expert_compute_batch_limit() == 32);
}

TEST_CASE(ServerUnitFixture, test_moe_hybrid_prefill_hot_sub_batch_limit) {
    luce_unsetenv("LUCE_MOE_PREFILL_HOT_SUB_BATCH");
    TEST_ASSERT(moe_hybrid_prefill_hot_sub_batch_limit() == 4);

    luce_setenv("LUCE_MOE_PREFILL_HOT_SUB_BATCH", "0");
    TEST_ASSERT(moe_hybrid_prefill_hot_sub_batch_limit() == 4);

    luce_setenv("LUCE_MOE_PREFILL_HOT_SUB_BATCH", "3");
    TEST_ASSERT(moe_hybrid_prefill_hot_sub_batch_limit() == 3);

    luce_setenv("LUCE_MOE_PREFILL_HOT_SUB_BATCH", "8");
    TEST_ASSERT(moe_hybrid_prefill_hot_sub_batch_limit() == 4);

    luce_unsetenv("LUCE_MOE_PREFILL_HOT_SUB_BATCH");
}

TEST_CASE(ServerUnitFixture, test_moe_hybrid_uma_core_memory_is_saturating) {
    constexpr size_t gib = (size_t) 1024 * 1024 * 1024;
    TEST_ASSERT(moe_hybrid_core_bytes_from_memory(
        "test", 6 * gib, 8 * gib) == 2 * gib);
    TEST_ASSERT(moe_hybrid_core_bytes_from_memory(
        "test", 10 * gib, 8 * gib) == 0);
}

TEST_CASE(ServerUnitFixture, test_moe_hybrid_canonical_rocmfp2_q2_is_tokenwise) {
    // ROCmFP2's safe q>1 fallback builds one owner graph per token. Canonical
    // route-order joins must preserve [hidden, route, token] while appending
    // those token slices; concatenating the route dimension makes the final
    // owner reduction invalid.
    luce_unsetenv("LUCE_MOE_TP_GROUPED_MMVQ");
    luce_unsetenv("LUCE_DS4_TP_GROUPED_MMVQ");

    ggml_init_params params{};
    params.mem_size = 16 * 1024 * 1024;
    params.no_alloc = true;
    ggml_context * ctx = ggml_init(params);
    TEST_ASSERT(ctx != nullptr);

    constexpr int n_embd = 32;
    constexpr int n_ff = 32;
    constexpr int n_expert = 4;
    constexpr int n_used = 2;
    constexpr int n_tokens = 2;

    MoeHybridConfig cfg;
    cfg.n_embd = n_embd;
    cfg.n_ff_exp = n_ff;
    cfg.n_expert = n_expert;
    cfg.n_expert_used = n_used;

    MoeHybridLayerStorage storage;
    storage.gate_hot = ggml_new_tensor_3d(
        ctx, GGML_TYPE_Q2_0_ROCMFP2, n_embd, n_ff, 2);
    storage.up_hot = ggml_new_tensor_3d(
        ctx, GGML_TYPE_Q2_0_ROCMFP2, n_embd, n_ff, 2);
    storage.down_hot = ggml_new_tensor_3d(
        ctx, GGML_TYPE_Q3_0_ROCMFPX, n_ff, n_embd, 2);
    storage.gate_cold = ggml_new_tensor_3d(
        ctx, GGML_TYPE_Q2_0_ROCMFP2, n_embd, n_ff, 2);
    storage.up_cold = ggml_new_tensor_3d(
        ctx, GGML_TYPE_Q2_0_ROCMFP2, n_embd, n_ff, 2);
    storage.down_cold = ggml_new_tensor_3d(
        ctx, GGML_TYPE_Q3_0_ROCMFPX, n_ff, n_embd, 2);
    storage.hot_local_by_global = {0, 1, -1, -1};
    storage.cold_local_by_global = {-1, -1, 0, 1};

    MoeLayerDesc desc;
    ggml_tensor * input = ggml_new_tensor_2d(
        ctx, GGML_TYPE_F32, n_embd, n_tokens);
    ggml_tensor * ids = ggml_new_tensor_2d(
        ctx, GGML_TYPE_I32, n_used, n_tokens);
    ggml_tensor * weights = ggml_new_tensor_2d(
        ctx, GGML_TYPE_F32, n_used, n_tokens);
    MoeHybridGraphInputs out;
    const bool built = build_moe_hybrid_ffn_graph(
        ctx, nullptr, cfg, desc, storage, input, ids, weights, n_tokens,
        out, /*include_shared=*/false, /*allow_fused_combine=*/false,
        MoeHybridJoinMode::CanonicalRouteOrder);
    TEST_ASSERT(built);
    TEST_ASSERT(out.output != nullptr);
    TEST_ASSERT(out.output->ne[0] == n_embd);
    TEST_ASSERT(out.output->ne[1] == n_tokens);

    const auto count_mul_mat_id = [](const std::vector<ggml_tensor *> & nodes) {
        int count = 0;
        for (const ggml_tensor * node : nodes) {
            if (node && node->op == GGML_OP_MUL_MAT_ID) ++count;
        }
        return count;
    };
    TEST_ASSERT(count_mul_mat_id(out.hot_nodes) == 3 * n_tokens);
    TEST_ASSERT(count_mul_mat_id(out.cold_nodes) == 3 * n_tokens);

    ggml_free(ctx);
}

// Overlapping owners (moe_overlap.h) with ROCmFP2 owners and a shared expert:
// every node has an owner, the secondary owner's nodes come before the main
// owner's in graph order, and the join is last. Token by token, the input
// crosses to the secondary owner once, not per token, and each owner runs three
// products per token. With batch-invariant rows (moe_overlap.h, 3), each owner
// runs one grouped product per projection over all rows instead, with no
// per-row concat. check = false (one row) only builds. Returns the graph's
// nodes, op by op, with their placement.
namespace {
static std::string check_moe_hybrid_overlap_owners(int n_tokens, bool batch_invariant_rows, bool check = true) {
    luce_unsetenv("LUCE_MOE_TP_GROUPED_MMVQ");
    luce_unsetenv("LUCE_DS4_TP_GROUPED_MMVQ");

    ggml_init_params params{};
    params.mem_size = 32 * 1024 * 1024;
    params.no_alloc = true;
    ggml_context * ctx = ggml_init(params);
    TEST_ASSERT(ctx != nullptr);

    constexpr int n_embd = 32;
    constexpr int n_ff = 32;
    constexpr int n_expert = 4;
    constexpr int n_used = 2;

    MoeHybridConfig cfg;
    cfg.n_embd = n_embd;
    cfg.n_ff_exp = n_ff;
    cfg.n_expert = n_expert;
    cfg.n_expert_used = n_used;

    MoeHybridLayerStorage storage;
    storage.gate_hot = ggml_new_tensor_3d(ctx, GGML_TYPE_Q2_0_ROCMFP2, n_embd, n_ff, 2);
    storage.up_hot = ggml_new_tensor_3d(ctx, GGML_TYPE_Q2_0_ROCMFP2, n_embd, n_ff, 2);
    storage.down_hot = ggml_new_tensor_3d(ctx, GGML_TYPE_Q3_0_ROCMFPX, n_ff, n_embd, 2);
    storage.gate_cold = ggml_new_tensor_3d(ctx, GGML_TYPE_Q2_0_ROCMFP2, n_embd, n_ff, 2);
    storage.up_cold = ggml_new_tensor_3d(ctx, GGML_TYPE_Q2_0_ROCMFP2, n_embd, n_ff, 2);
    storage.down_cold = ggml_new_tensor_3d(ctx, GGML_TYPE_Q3_0_ROCMFPX, n_ff, n_embd, 2);
    storage.hot_local_by_global = {0, 1, -1, -1};
    storage.cold_local_by_global = {-1, -1, 0, 1};

    MoeLayerDesc desc;
    desc.ffn_gate_shexp = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n_embd, n_ff);
    desc.ffn_up_shexp = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n_embd, n_ff);
    desc.ffn_down_shexp = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n_ff, n_embd);
    const std::vector<const ggml_tensor *> weights_list = {
        storage.gate_hot, storage.up_hot, storage.down_hot,
        storage.gate_cold, storage.up_cold, storage.down_cold,
        desc.ffn_gate_shexp, desc.ffn_up_shexp, desc.ffn_down_shexp};

    ggml_tensor * input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, n_tokens);
    ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n_tokens);
    ggml_tensor * weights = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_used, n_tokens);
    ggml_cgraph * gf = ggml_new_graph_custom(ctx, 4096, false);
    MoeHybridGraphInputs out;
    out.overlap_owners = true;
    out.batch_invariant_rows = batch_invariant_rows;
    const bool built = build_moe_hybrid_ffn_graph(
        ctx, gf, cfg, desc, storage, input, ids, weights, n_tokens,
        out, /*include_shared=*/true, /*allow_fused_combine=*/false,
        MoeHybridJoinMode::OwnerPartialSums, MoeHybridRouteBalance::Disabled);
    TEST_ASSERT(built);
    TEST_ASSERT(out.output != nullptr);
    TEST_ASSERT(out.join_nodes.size() == 1);
    ggml_build_forward_expand(gf, out.output);

    const auto in = [](const std::vector<ggml_tensor *> & list, const ggml_tensor * t) {
        return std::find(list.begin(), list.end(), t) != list.end();
    };
    std::string nodes;
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        const ggml_tensor * t = ggml_graph_node(gf, i);
        char buf[96];
        std::snprintf(buf, sizeof(buf), "%s:%s:%lld,%lld,%lld,%lld:%c%c%c", ggml_op_name(t->op), ggml_type_name(t->type),
                      (long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2], (long long) t->ne[3],
                      in(out.hot_nodes, t) || in(out.hot_remap_nodes, t) ? 'h' : '-',
                      in(out.cold_nodes, t) || in(out.cold_remap_nodes, t) ? 'c' : '-',
                      in(out.join_nodes, t) ? 'j' : '-');
        nodes += buf;
        for (size_t k = 0; k < sizeof(t->op_params) / sizeof(t->op_params[0]); ++k) {
            nodes += ":" + std::to_string(t->op_params[k]);
        }
        nodes += "\n";
    }
    if (!check) {
        ggml_free(ctx);
        return nodes;
    }
    const auto is_view = [](const ggml_tensor * t) {
        return t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE ||
               t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE;
    };
    const auto reads_weight = [&](const ggml_tensor * t) {
        for (const ggml_tensor * src : t->src) {
            if (src && std::find(weights_list.begin(), weights_list.end(), src) != weights_list.end()) return true;
        }
        return false;
    };
    const auto cold = [&](const ggml_tensor * t) {
        return in(out.cold_nodes, t) || in(out.cold_remap_nodes, t);
    };
    const auto hot = [&](const ggml_tensor * t) {
        return in(out.hot_nodes, t) || in(out.hot_remap_nodes, t);
    };

    // Every node reachable from the output has an owner (or reads a weight,
    // which places it with that weight).
    int unplaced = 0;
    std::vector<const ggml_tensor *> stack{out.output};
    std::vector<const ggml_tensor *> seen;
    while (!stack.empty()) {
        const ggml_tensor * t = stack.back();
        stack.pop_back();
        if (!t || std::find(seen.begin(), seen.end(), t) != seen.end()) continue;
        seen.push_back(t);
        if (t->op != GGML_OP_NONE && !is_view(t) && !cold(t) && !hot(t) &&
            !in(out.join_nodes, t) && !reads_weight(t)) {
            std::fprintf(stderr, "unplaced node %s (%s)\n", t->name, ggml_op_name(t->op));
            ++unplaced;
        }
        for (const ggml_tensor * src : t->src) stack.push_back(src);
    }
    TEST_ASSERT(unplaced == 0);

    // Graph order: every secondary-owner node before every main-owner expert
    // or shared-expert node; the join after all of them.
    int last_cold = -1, first_hot = ggml_graph_n_nodes(gf), last_owner = -1, join_at = -1;
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        ggml_tensor * t = ggml_graph_node(gf, i);
        if (cold(t)) last_cold = i;
        if (in(out.hot_nodes, t) && i < first_hot) first_hot = i;
        if (cold(t) || hot(t)) last_owner = i;
        if (t == out.join_nodes[0]) join_at = i;
    }
    TEST_ASSERT(last_cold >= 0);
    TEST_ASSERT(last_cold < first_hot);
    TEST_ASSERT(join_at > last_owner);

    // The input crosses to the secondary owner in one copy; the main owner
    // reads it in place; no copies per token.
    const auto count_cont_of_input = [&](const std::vector<ggml_tensor *> & list) {
        int count = 0;
        for (const ggml_tensor * node : list) {
            if (node && node->op == GGML_OP_CONT && node->src[0] == input) ++count;
        }
        return count;
    };
    const auto count_op = [](const std::vector<ggml_tensor *> & list, ggml_op op) {
        int count = 0;
        for (const ggml_tensor * node : list) {
            if (node && node->op == op) ++count;
        }
        return count;
    };
    // (Shared rows: the owners' products read the input as it is, one copy to
    // the secondary owner from the scheduler.)
    TEST_ASSERT(count_cont_of_input(out.cold_nodes) == (batch_invariant_rows ? 0 : 1));
    TEST_ASSERT(count_cont_of_input(out.hot_nodes) == 0);
    TEST_ASSERT(count_op(out.cold_nodes, GGML_OP_CONT) <= 1);
    TEST_ASSERT(count_op(out.hot_nodes, GGML_OP_CONT) == 0);

    // Products: three per token, or with shared rows one grouped product per
    // projection over all rows (gate, up, down), whose rows share each expert's
    // reads, and no per-row concat.
    ggml_tensor * marked = moe_overlap_expert_product(
        ctx, storage.gate_hot, ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd, 1, n_tokens), ids);
    const auto count_grouped = [&](const std::vector<ggml_tensor *> & list) {
        int count = 0;
        for (const ggml_tensor * node : list) {
            if (node && node->op == GGML_OP_MUL_MAT_ID && node->op_params[1] == marked->op_params[1]) {
                TEST_ASSERT(node->ne[2] == n_tokens);
                ++count;
            }
        }
        return count;
    };
    const int products = batch_invariant_rows ? 3 : 3 * n_tokens;
    TEST_ASSERT(count_op(out.hot_nodes, GGML_OP_MUL_MAT_ID) == products);
    TEST_ASSERT(count_op(out.cold_nodes, GGML_OP_MUL_MAT_ID) == products);
    TEST_ASSERT(count_grouped(out.hot_nodes) == (batch_invariant_rows ? 3 : 0));
    TEST_ASSERT(count_grouped(out.cold_nodes) == (batch_invariant_rows ? 3 : 0));
    if (batch_invariant_rows) {
        TEST_ASSERT(count_op(out.hot_nodes, GGML_OP_CONCAT) == 0);
        TEST_ASSERT(count_op(out.cold_nodes, GGML_OP_CONCAT) == 0);
    }

    ggml_free(ctx);
    return nodes;
}
}  // namespace

TEST_CASE(ServerUnitFixture, test_moe_hybrid_overlap_owners_order_and_placement) {
    check_moe_hybrid_overlap_owners(/*n_tokens=*/2, /*batch_invariant_rows=*/false);
}

TEST_CASE(ServerUnitFixture, test_moe_hybrid_overlap_owners_shared_rows) {
    for (int n_tokens : {2, 4, 6, 8}) {
        check_moe_hybrid_overlap_owners(n_tokens, /*batch_invariant_rows=*/true);
    }
    // One row: the same graph, node for node, whether or not the rows run
    // batch-invariant products (a one-row step has nothing to share).
    const std::string plain = check_moe_hybrid_overlap_owners(1, false, /*check=*/false);
    const std::string invariant = check_moe_hybrid_overlap_owners(1, true, /*check=*/false);
    TEST_ASSERT(!plain.empty());
    TEST_ASSERT(plain == invariant);
}

// ═══════════════════════════════════════════════════════════════════════
// Sampler tests (model-independent, CPU-only)
// ═══════════════════════════════════════════════════════════════════════

TEST_CASE(ServerUnitFixture, test_sampler_cfg_defaults) {
    SamplerCfg cfg;
    TEST_ASSERT(cfg.temp == 0.0f);
    TEST_ASSERT(cfg.top_p == 1.0f);
    TEST_ASSERT(cfg.top_k == 0);
    TEST_ASSERT(cfg.rep_pen == 1.0f);
    TEST_ASSERT(cfg.rep_window == 256);
    TEST_ASSERT(cfg.seed == 0);
    TEST_ASSERT(cfg.freq_pen == 0.0f);
    TEST_ASSERT(cfg.pres_pen == 0.0f);
}

TEST_CASE(ServerUnitFixture, test_sampler_greedy_argmax) {
    // With temp=0 logic, caller uses argmax. But sample_logits with very
    // low temp should still pick the highest logit token reliably.
    float logits[] = {1.0f, 5.0f, 2.0f, 3.0f, 0.5f};
    SamplerCfg cfg;
    cfg.temp = 0.001f;  // near-zero temp → essentially greedy
    std::vector<int32_t> history;
    std::mt19937_64 rng(42);

    int tok = sample_logits(logits, 5, cfg, history, rng);
    TEST_ASSERT(tok == 1);  // token 1 has logit 5.0 (highest)
}

TEST_CASE(ServerUnitFixture, test_sampler_temperature_affects_distribution) {
    // High temperature should spread probability; verify by sampling many
    // times and checking that non-top tokens appear.
    float logits[] = {0.0f, 1.0f, 0.0f, 0.0f, 0.0f};
    SamplerCfg cfg;
    cfg.temp = 2.0f;  // high temp → more uniform
    std::vector<int32_t> history;
    std::mt19937_64 rng(123);

    int counts[5] = {};
    for (int i = 0; i < 1000; i++) {
        int tok = sample_logits(logits, 5, cfg, history, rng);
        TEST_ASSERT(tok >= 0 && tok < 5);
        counts[tok]++;
    }
    // With high temp, non-max tokens should appear frequently
    TEST_ASSERT(counts[0] > 50);  // token 0 should appear sometimes
    TEST_ASSERT(counts[1] > 100); // token 1 still most likely
}

TEST_CASE(ServerUnitFixture, test_sampler_top_p_truncation) {
    // With very low top_p, only the top token(s) should be selected.
    float logits[] = {0.0f, 10.0f, 0.0f, 0.0f, 0.0f};
    SamplerCfg cfg;
    cfg.temp = 1.0f;
    cfg.top_p = 0.01f;  // very restrictive → only the top token
    std::vector<int32_t> history;
    std::mt19937_64 rng(42);

    for (int i = 0; i < 100; i++) {
        int tok = sample_logits(logits, 5, cfg, history, rng);
        TEST_ASSERT(tok == 1);  // only token 1 should survive top_p
    }
}

TEST_CASE(ServerUnitFixture, test_sampler_top_k_truncation) {
    // top_k=2 should limit candidates to the top 2.
    float logits[] = {1.0f, 5.0f, 3.0f, 0.0f, 0.0f};
    SamplerCfg cfg;
    cfg.temp = 1.0f;
    cfg.top_k = 2;
    std::vector<int32_t> history;
    std::mt19937_64 rng(42);

    int counts[5] = {};
    for (int i = 0; i < 500; i++) {
        int tok = sample_logits(logits, 5, cfg, history, rng);
        counts[tok]++;
    }
    // Only tokens 1 (logit=5) and 2 (logit=3) should appear
    TEST_ASSERT(counts[0] == 0);
    TEST_ASSERT(counts[3] == 0);
    TEST_ASSERT(counts[4] == 0);
    TEST_ASSERT(counts[1] > 0);
    TEST_ASSERT(counts[2] > 0);
}

TEST_CASE(ServerUnitFixture, test_sampler_repetition_penalty) {
    // Multiplicative rep_pen should reduce probability of repeated tokens.
    float logits[] = {3.0f, 3.0f, 3.0f, 3.0f};
    SamplerCfg cfg;
    cfg.temp = 1.0f;
    cfg.rep_pen = 2.0f;
    std::vector<int32_t> history = {0, 1};  // tokens 0 and 1 in history
    std::mt19937_64 rng(42);

    int counts[4] = {};
    for (int i = 0; i < 2000; i++) {
        int tok = sample_logits(logits, 4, cfg, history, rng);
        counts[tok]++;
    }
    // Tokens 0,1 are penalized → tokens 2,3 should appear more
    TEST_ASSERT(counts[2] + counts[3] > counts[0] + counts[1]);
}

TEST_CASE(ServerUnitFixture, test_sampler_frequency_penalty) {
    // freq_pen subtracts freq_pen * count(token) from logits.
    // Token 0 appears 5 times → logit reduced by 5*1.0 = 5.0
    float logits[] = {5.0f, 5.0f, 5.0f, 5.0f};
    SamplerCfg cfg;
    cfg.temp = 1.0f;
    cfg.freq_pen = 1.0f;
    std::vector<int32_t> history = {0, 0, 0, 0, 0, 1};  // token 0 x5, token 1 x1
    std::mt19937_64 rng(42);

    int counts[4] = {};
    for (int i = 0; i < 2000; i++) {
        int tok = sample_logits(logits, 4, cfg, history, rng);
        counts[tok]++;
    }
    // Token 0 penalized most (5*1.0=5), token 1 penalized some (1*1.0=1).
    // Tokens 2,3 unpenalized → should dominate.
    TEST_ASSERT(counts[2] + counts[3] > counts[0] + counts[1]);
    // Token 0 should appear less than token 1 (penalized more).
    TEST_ASSERT(counts[0] < counts[1]);
}

TEST_CASE(ServerUnitFixture, test_sampler_presence_penalty) {
    // pres_pen subtracts pres_pen * 1(appeared) from logits.
    float logits[] = {5.0f, 5.0f, 5.0f, 5.0f};
    SamplerCfg cfg;
    cfg.temp = 1.0f;
    cfg.pres_pen = 3.0f;
    std::vector<int32_t> history = {0, 1};  // tokens 0,1 appeared
    std::mt19937_64 rng(42);

    int counts[4] = {};
    for (int i = 0; i < 2000; i++) {
        int tok = sample_logits(logits, 4, cfg, history, rng);
        counts[tok]++;
    }
    // Tokens 0,1 penalized (logit 5-3=2), tokens 2,3 unpenalized (logit 5).
    TEST_ASSERT(counts[2] + counts[3] > counts[0] + counts[1]);
}

TEST_CASE(ServerUnitFixture, test_sampler_negative_frequency_penalty) {
    // Negative freq_pen should encourage repetition.
    float logits[] = {3.0f, 3.0f, 3.0f};
    SamplerCfg cfg;
    cfg.temp = 1.0f;
    cfg.freq_pen = -2.0f;
    std::vector<int32_t> history = {0, 0, 0};  // token 0 appears 3x
    std::mt19937_64 rng(42);

    int counts[3] = {};
    for (int i = 0; i < 2000; i++) {
        int tok = sample_logits(logits, 3, cfg, history, rng);
        counts[tok]++;
    }
    // Token 0 logit boosted by 6.0 (3*2.0) → should dominate.
    TEST_ASSERT(counts[0] > counts[1]);
    TEST_ASSERT(counts[0] > counts[2]);
}

TEST_CASE(ServerUnitFixture, test_sampler_seed_reproducibility) {
    // Same seed should produce identical sequences.
    float logits[] = {1.0f, 2.0f, 3.0f, 2.0f, 1.0f};
    SamplerCfg cfg;
    cfg.temp = 1.0f;
    std::vector<int32_t> history;

    std::mt19937_64 rng1(12345);
    std::mt19937_64 rng2(12345);

    for (int i = 0; i < 50; i++) {
        int t1 = sample_logits(logits, 5, cfg, history, rng1);
        int t2 = sample_logits(logits, 5, cfg, history, rng2);
        TEST_ASSERT(t1 == t2);
    }
}

TEST_CASE(ServerUnitFixture, test_sampler_rep_window_limits_scope) {
    // With rep_window=2, only the last 2 history tokens should be penalized.
    float logits[] = {5.0f, 5.0f, 5.0f, 5.0f};
    SamplerCfg cfg;
    cfg.temp = 1.0f;
    cfg.pres_pen = 5.0f;
    cfg.rep_window = 2;
    // History: [0, 1, 2, 3] but window=2 → only tokens 2,3 penalized.
    std::vector<int32_t> history = {0, 1, 2, 3};
    std::mt19937_64 rng(42);

    int counts[4] = {};
    for (int i = 0; i < 2000; i++) {
        int tok = sample_logits(logits, 4, cfg, history, rng);
        counts[tok]++;
    }
    // Tokens 0,1 should appear much more than 2,3 (which are in-window).
    TEST_ASSERT(counts[0] + counts[1] > counts[2] + counts[3]);
}

TEST_CASE(ServerUnitFixture, test_parse_sampler_token_with_penalties) {
    std::string line = "gen 64 samp=0.5,0.95,20,1.1,42,0.8,1.2";
    SamplerCfg cfg;
    TEST_ASSERT(parse_sampler_token(line, cfg));
    TEST_ASSERT(line == "gen 64");
    TEST_ASSERT(std::abs(cfg.temp - 0.5f) < 1e-5f);
    TEST_ASSERT(std::abs(cfg.top_p - 0.95f) < 1e-5f);
    TEST_ASSERT(cfg.top_k == 20);
    TEST_ASSERT(std::abs(cfg.rep_pen - 1.1f) < 1e-5f);
    TEST_ASSERT(cfg.seed == 42);
    TEST_ASSERT(std::abs(cfg.freq_pen - 0.8f) < 1e-5f);
    TEST_ASSERT(std::abs(cfg.pres_pen - 1.2f) < 1e-5f);
}

TEST_CASE(ServerUnitFixture, test_parse_sampler_token_minimal) {
    // Only temp specified.
    std::string line = "gen 32 samp=0.3";
    SamplerCfg cfg;
    TEST_ASSERT(parse_sampler_token(line, cfg));
    TEST_ASSERT(line == "gen 32");
    TEST_ASSERT(std::abs(cfg.temp - 0.3f) < 1e-5f);
    TEST_ASSERT(cfg.top_p == 1.0f);  // default
    TEST_ASSERT(cfg.top_k == 0);
    TEST_ASSERT(cfg.freq_pen == 0.0f);
    TEST_ASSERT(cfg.pres_pen == 0.0f);
}

TEST_CASE(ServerUnitFixture, test_parse_sampler_token_no_samp) {
    std::string line = "gen 128";
    SamplerCfg cfg;
    TEST_ASSERT(!parse_sampler_token(line, cfg));
    TEST_ASSERT(line == "gen 128");  // unchanged
}

TEST_CASE(ServerUnitFixture, test_sampler_temp_zero_with_penalties_uses_argmax) {
    // temp=0 + penalties should apply penalties then return argmax (deterministic).
    float logits[] = {5.0f, 5.0f, 5.0f, 5.0f};
    SamplerCfg cfg;
    cfg.temp = 0.0f;
    cfg.pres_pen = 3.0f;
    std::vector<int32_t> history = {0, 1};  // penalize tokens 0,1
    std::mt19937_64 rng(42);

    // Tokens 0,1 have logit 5-3=2; tokens 2,3 have logit 5 (unpenalized).
    int tok = sample_logits(logits, 4, cfg, history, rng);
    TEST_ASSERT(tok == 2);  // ties go to the lowest id, as the GPU kernel picks

    // Must be deterministic: same result every time.
    for (int i = 0; i < 10; i++) {
        int t = sample_logits(logits, 4, cfg, history, rng);
        TEST_ASSERT(t == tok);
    }

    // freq and pres add: token 0 = 5-0.5*4-1 = 2.0, token 1 = 4-0.5-1 = 2.5, token 2 = 3.2.
    // freq alone picks 1 (3.5), pres alone picks 0 (4.0).
    {
        float l3[] = {5.0f, 4.0f, 3.2f};
        SamplerCfg both;
        both.temp = 0.0f;
        both.freq_pen = 0.5f;
        both.pres_pen = 1.0f;
        const std::vector<int32_t> h3 = {0, 0, 0, 0, 1};
        TEST_ASSERT(sample_logits(l3, 3, both, h3, rng) == 2);
    }
}

TEST_CASE(ServerUnitFixture, test_sampler_needs_logit_processing) {
    SamplerCfg cfg;
    TEST_ASSERT(!cfg.needs_logit_processing());  // all defaults → no processing

    cfg.temp = 0.5f;
    TEST_ASSERT(cfg.needs_logit_processing());

    cfg.temp = 0.0f;
    cfg.freq_pen = 1.0f;
    TEST_ASSERT(cfg.needs_logit_processing());

    cfg.freq_pen = 0.0f;
    cfg.pres_pen = 0.5f;
    TEST_ASSERT(cfg.needs_logit_processing());

    cfg.pres_pen = 0.0f;
    cfg.rep_pen = 1.5f;
    TEST_ASSERT(cfg.needs_logit_processing());

    cfg.rep_pen = 1.0f;
    TEST_ASSERT(!cfg.needs_logit_processing());

    // min_p has no effect on greedy (temp == 0) decoding, so it must not disable
    // the argmax fast path.
    cfg.min_p = 0.005f;
    TEST_ASSERT(!cfg.needs_logit_processing());
    cfg.temp = 0.5f;
    TEST_ASSERT(cfg.needs_logit_processing());
}

TEST_CASE(ServerUnitFixture, test_auto_concurrent_prefix_budget) {
    const size_t MiB = 1024 * 1024, GiB = 1024 * MiB;
    const size_t floor = ServerConfig::kConcurrentPrefixBudgetFloor;
    // Small checkpoints stay at the former 4 GiB default.
    TEST_ASSERT(auto_concurrent_prefix_budget(100 * MiB, 4, 128 * GiB) == floor);
    // 2 x slots + 1 checkpoints when that is above the floor and under the cap.
    TEST_ASSERT(auto_concurrent_prefix_budget(1237 * MiB, 4, 128 * GiB) == 9 * 1237 * MiB);
    // Capped at a quarter of the available memory...
    TEST_ASSERT(auto_concurrent_prefix_budget(4 * GiB, 8, 64 * GiB) == 16 * GiB);
    // ...but never below the floor, and unknown memory does not cap.
    TEST_ASSERT(auto_concurrent_prefix_budget(4 * GiB, 8, 8 * GiB) == floor);
    TEST_ASSERT(auto_concurrent_prefix_budget(1 * GiB, 4, 0) == 9 * GiB);
    // A non-positive slot count sizes one slot.
    TEST_ASSERT(auto_concurrent_prefix_budget(2 * GiB, 0, 0) == 6 * GiB);
}

namespace {
struct AllowanceBackend : MockBackend {
    size_t allowance = SIZE_MAX;
    size_t snapshot_allowance_bytes() const override { return allowance; }
};
}  // namespace

namespace {
struct AllowancePrefixBackend : MockBackend {
    size_t allowance = 0;
    SchedulerPrefixEngine engine;
    BatchEngine * batch_engine() override { return &engine; }
    size_t snapshot_allowance_bytes() const override { return allowance; }
};
}  // namespace

TEST_CASE(ServerUnitFixture, test_concurrent_prefix_budget_allowance_clamping) {
    const std::string path = write_deepseek_marker_tokenizer_fixture();
    Tokenizer tokenizer;
    TEST_ASSERT(tokenizer.load_from_gguf(path.c_str()));
    const size_t MiB = 1024 * 1024, GiB = 1024 * MiB;

    // 1. Discrete GPU: snapshot_allowance_bytes() == SIZE_MAX preserves host RAM auto budget
    {
        auto backend = std::make_unique<AllowanceBackend>();
        backend->allowance = SIZE_MAX;
        LuceEngine engine(std::move(backend));
        ServerConfig config;
        HttpServer server(engine, tokenizer, config);
        const size_t auto_budget = auto_concurrent_prefix_budget(1237 * MiB, 4, budgetable_memory_bytes());
        TEST_ASSERT(SchedulerTestHarness::concurrent_prefix_budget(server, 1237 * MiB, 4) == auto_budget);
    }

    // 2. Finite allowance on UMA: clamps when auto_budget exceeds device allowance
    {
        auto backend = std::make_unique<AllowanceBackend>();
        backend->allowance = 2 * GiB;
        LuceEngine engine(std::move(backend));
        ServerConfig config;
        HttpServer server(engine, tokenizer, config);
        TEST_ASSERT(SchedulerTestHarness::concurrent_prefix_budget(server, 1237 * MiB, 4) == 2 * GiB);
    }

    // 3. Finite allowance larger than auto budget: preserves auto budget
    {
        auto backend = std::make_unique<AllowanceBackend>();
        backend->allowance = 64 * GiB;
        LuceEngine engine(std::move(backend));
        ServerConfig config;
        HttpServer server(engine, tokenizer, config);
        const size_t auto_budget = auto_concurrent_prefix_budget(1237 * MiB, 4, budgetable_memory_bytes());
        TEST_ASSERT(SchedulerTestHarness::concurrent_prefix_budget(server, 1237 * MiB, 4) == auto_budget);
    }

    // 4. Zero allowance: returns 0 bytes
    {
        auto backend = std::make_unique<AllowanceBackend>();
        backend->allowance = 0;
        LuceEngine engine(std::move(backend));
        ServerConfig config;
        HttpServer server(engine, tokenizer, config);
        TEST_ASSERT(SchedulerTestHarness::concurrent_prefix_budget(server, 1237 * MiB, 4) == 0);
    }

    // 5. PrefixCache::disable() explicitly disables and clears cap, and blocks lookup/reservation
    {
        PrefixCache cache(16, tokenizer, 1024 * MiB);
        TEST_ASSERT(!cache.disabled());
        cache.disable();
        TEST_ASSERT(cache.disabled());
        const std::vector<int32_t> prompt = {1, 100, 3, 101, 4};
        auto hit = cache.lookup(prompt);
        TEST_ASSERT(hit.first == -1 && hit.second == 0);
        auto res = cache.reserve_inline_snap(prompt);
        TEST_ASSERT(!res.active());
    }

    // 6. Scheduler loop disables PrefixCache when backend snapshot allowance is 0
    {
        auto backend_owner = std::make_unique<AllowancePrefixBackend>();
        backend_owner->allowance = 0;
        AllowancePrefixBackend & backend = *backend_owner;
        LuceEngine engine(std::move(backend_owner));
        ServerConfig config;
        config.arch = "qwen35";
        config.max_ctx = 64;
        config.prefix_cache_cap = 8;
        config.concurrent_prefix_cache = true;
        config.concurrent_prefix_cache_max_bytes = ServerConfig::kPrefixCacheBudgetAuto;
        HttpServer server(engine, tokenizer, config);

        PrefixCache & cache = SchedulerTestHarness::prefix_cache(server);
        TEST_ASSERT(!cache.disabled());

        std::thread worker([&] {
            SchedulerTestHarness::run(server, backend.engine);
        });
        SchedulerTestHarness::stop(server);
        worker.join();

        TEST_ASSERT(cache.disabled());
    }

    // 7. Explicit configured concurrent budget (6 GiB) clamped by backend allowance (2 GiB)
    {
        auto backend_owner = std::make_unique<AllowancePrefixBackend>();
        backend_owner->allowance = 2 * GiB;
        AllowancePrefixBackend & backend = *backend_owner;
        LuceEngine engine(std::move(backend_owner));
        ServerConfig config;
        config.arch = "qwen35";
        config.max_ctx = 64;
        config.prefix_cache_cap = 8;
        config.concurrent_prefix_cache = true;
        config.concurrent_prefix_cache_max_bytes = 6 * GiB;
        HttpServer server(engine, tokenizer, config);

        TEST_ASSERT(resolve_prefix_cache_budget(config, backend).bytes == 2 * GiB);

        PrefixCache & cache = SchedulerTestHarness::prefix_cache(server);

        std::thread worker([&] {
            SchedulerTestHarness::run(server, backend.engine);
        });
        SchedulerTestHarness::stop(server);
        worker.join();

        TEST_ASSERT(!cache.disabled());
        TEST_ASSERT(cache.stats().max_resident_bytes == 2 * GiB);
    }

    // 8. Explicit configured concurrent budget disabled when backend allowance is 0
    {
        auto backend_owner = std::make_unique<AllowancePrefixBackend>();
        backend_owner->allowance = 0;
        AllowancePrefixBackend & backend = *backend_owner;
        LuceEngine engine(std::move(backend_owner));
        ServerConfig config;
        config.arch = "qwen35";
        config.max_ctx = 64;
        config.prefix_cache_cap = 8;
        config.concurrent_prefix_cache = true;
        config.concurrent_prefix_cache_max_bytes = 6 * GiB;
        HttpServer server(engine, tokenizer, config);

        TEST_ASSERT(resolve_prefix_cache_budget(config, backend).bytes == 0);

        PrefixCache & cache = SchedulerTestHarness::prefix_cache(server);
        TEST_ASSERT(!cache.disabled());

        std::thread worker([&] {
            SchedulerTestHarness::run(server, backend.engine);
        });
        SchedulerTestHarness::stop(server);
        worker.join();

        TEST_ASSERT(cache.disabled());
    }

    // 9. Explicit concurrent 0 (unlimited) stays enabled and clamps to finite backend allowance
    {
        auto backend_owner = std::make_unique<AllowancePrefixBackend>();
        backend_owner->allowance = 512 * MiB;
        AllowancePrefixBackend & backend = *backend_owner;
        LuceEngine engine(std::move(backend_owner));
        ServerConfig config;
        config.arch = "qwen35";
        config.max_ctx = 64;
        config.prefix_cache_cap = 8;
        config.concurrent_prefix_cache = true;
        config.concurrent_prefix_cache_max_bytes = 0;
        const PrefixCacheBudget resolved = resolve_prefix_cache_budget(config, backend);
        TEST_ASSERT(resolved.bounded && resolved.bytes == 512 * MiB);

        HttpServer server(engine, tokenizer, config);
        PrefixCache & cache = SchedulerTestHarness::prefix_cache(server);
        std::thread worker([&] {
            SchedulerTestHarness::run(server, backend.engine);
        });
        SchedulerTestHarness::stop(server);
        worker.join();

        TEST_ASSERT(!cache.disabled());
        TEST_ASSERT(cache.resident_budget_bounded());
        TEST_ASSERT(cache.max_resident_bytes() == 512 * MiB);
    }

    unlink(path.c_str());
}

namespace {
struct StandaloneAllowanceBackend : MockBackend {
    size_t allowance = SIZE_MAX;
    size_t full_ctx_snap_bytes = 256ULL << 20;
    bool released = false;
    size_t snapshot_allowance_bytes() const override { return allowance; }
    size_t snapshot_bytes_estimate(int) const override { return full_ctx_snap_bytes; }
    Residency residency() const override {
        Residency r;
        r.supported = true;
        r.gpus = {0};
        if (released) r.released = {0};
        r.bytes = {released ? 0u : 1024u};
        return r;
    }
    bool release_gpus(const std::vector<int> &, std::string &) override {
        released = true;
        return true;
    }
    bool reinstate(std::string &) override {
        released = false;
        return true;
    }
};
}  // namespace

TEST_CASE(ServerUnitFixture, test_snapshot_allowance_zero_standalone_and_peak_budget) {
    const std::string path = write_deepseek_marker_tokenizer_fixture();
    Tokenizer tokenizer;
    TEST_ASSERT(tokenizer.load_from_gguf(path.c_str()));
    const size_t MiB = 1024 * 1024, GiB = 1024 * MiB;
    const std::vector<int32_t> prompt_a = {1, 100, 3, 101, 4};
    const std::vector<int32_t> prompt_b = {1, 200, 3, 201, 4};

    // 1. Zero allowance in single-sequence auto mode must be strictly 0 bounded (NOT unlimited).
    {
        auto backend_owner = std::make_unique<StandaloneAllowanceBackend>();
        backend_owner->allowance = 0;
        LuceEngine engine(std::move(backend_owner));
        ServerConfig config;
        config.prefix_cache_cap = 8;
        config.prefix_cache_max_bytes = ServerConfig::kPrefixCacheBudgetAuto;
        const PrefixCacheBudget resolved = resolve_prefix_cache_budget(config, engine.backend());
        TEST_ASSERT(resolved.bounded);
        TEST_ASSERT(resolved.bytes == 0);

        HttpServer server(engine, tokenizer, config);
        PrefixCache & cache = SchedulerTestHarness::prefix_cache(server);
        TEST_ASSERT(cache.resident_budget_bounded());
        TEST_ASSERT(cache.max_resident_bytes() == 0);
        auto res = cache.reserve_inline_snap(
            prompt_a, 0, false, 0, -1, [&](int) { return GiB; });
        TEST_ASSERT(!res.active());
    }

    // 2. Standalone explicit budget (2 GiB) is clamped to backend allowance (512 MiB)
    //    at startup AND updates on manual reinstate without a swap group.
    {
        auto backend_owner = std::make_unique<StandaloneAllowanceBackend>();
        backend_owner->allowance = 512 * MiB;
        StandaloneAllowanceBackend & backend = *backend_owner;
        LuceEngine engine(std::move(backend_owner));
        ServerConfig config;
        config.prefix_cache_cap = 8;
        config.prefix_cache_max_bytes = 2 * GiB;
        const PrefixCacheBudget resolved = resolve_prefix_cache_budget(config, backend);
        TEST_ASSERT(resolved.bounded);
        TEST_ASSERT(resolved.bytes == 512 * MiB);

        HttpServer server(engine, tokenizer, config);
        PrefixCache & cache = SchedulerTestHarness::prefix_cache(server);
        TEST_ASSERT(cache.max_resident_bytes() == 512 * MiB);
        auto too_big = cache.reserve_inline_snap(
            prompt_a, 0, false, 0, -1, [&](int) { return GiB; });
        TEST_ASSERT(!too_big.active());
        auto fits = cache.reserve_inline_snap(
            prompt_a, 0, false, 0, -1, [&](int) { return 256 * MiB; });
        TEST_ASSERT(fits.active());
        fits.commit(prompt_a, 256 * MiB);
        TEST_ASSERT(cache.resident_bytes() == 256 * MiB);

        // Release and reinstate with 0 allowance (standalone, no swap_group_):
        // budget must shrink to strictly bounded 0 and evict existing snapshots.
        std::string err;
        TEST_ASSERT(SchedulerTestHarness::residency_release(server, {0}, err));
        backend.allowance = 0;
        TEST_ASSERT(SchedulerTestHarness::ensure_resident(server, err));
        TEST_ASSERT(cache.resident_budget_bounded());
        TEST_ASSERT(cache.max_resident_bytes() == 0);
        TEST_ASSERT(cache.resident_bytes() == 0);
        auto blocked = cache.reserve_inline_snap(
            prompt_b, 0, false, 0, -1, [&](int) { return 64 * MiB; });
        TEST_ASSERT(!blocked.active());
    }

    // 3. Standalone budget recovery across explicit, unlimited, and automatic configs after reinstatement.
    {
        auto check_recovery = [&](size_t configured_bytes, size_t init_allow, size_t new_allow, size_t expected_after) {
            auto backend_owner = std::make_unique<StandaloneAllowanceBackend>();
            backend_owner->allowance = init_allow;
            backend_owner->full_ctx_snap_bytes = 2 * GiB;
            StandaloneAllowanceBackend & backend = *backend_owner;
            LuceEngine engine(std::move(backend_owner));
            ServerConfig config;
            config.prefix_cache_cap = 8;
            config.prefix_cache_max_bytes = configured_bytes;
            const PrefixCacheBudget resolved = resolve_prefix_cache_budget(config, backend);
            config.prefix_cache_budget_auto = resolved.automatic;
            if (!config.concurrent_prefix_cache && resolved.automatic &&
                resolved.uncapped_bounded && resolved.uncapped_bytes > 0) {
                config.prefix_cache_max_bytes = resolved.uncapped_bytes;
            }
            HttpServer server(engine, tokenizer, config);
            PrefixCache & cache = SchedulerTestHarness::prefix_cache(server);
            TEST_ASSERT(cache.max_resident_bytes() == init_allow);
            std::string err;
            TEST_ASSERT(SchedulerTestHarness::residency_release(server, {0}, err));
            backend.allowance = new_allow;
            TEST_ASSERT(SchedulerTestHarness::ensure_resident(server, err));
            const size_t expected = (configured_bytes == ServerConfig::kPrefixCacheBudgetAuto && resolved.uncapped_bounded)
                ? std::min(resolved.uncapped_bytes, new_allow)
                : expected_after;
            TEST_ASSERT(cache.resident_budget_bounded());
            TEST_ASSERT(cache.max_resident_bytes() == expected);
        };
        check_recovery(2 * GiB, 512 * MiB, 1024 * MiB, 1024 * MiB);
        check_recovery(0, 512 * MiB, 1024 * MiB, 1024 * MiB);
        check_recovery(0, 0, 1024 * MiB, 1024 * MiB);
        check_recovery(ServerConfig::kPrefixCacheBudgetAuto, 0, 1024 * MiB, 1024 * MiB);
    }

#if !defined(_WIN32)
    // 4. Swap-group recovery across disk-only (0->SIZE_MAX), explicit 2 GiB (0->SIZE_MAX),
    //    and automatic (0->128 MiB, bypassing 256 MiB hysteresis floor when leaving 0).
    {
        const std::string swap_dir = (fs::temp_directory_path() /
            ("luce_test_swap_r9_" + std::to_string(current_pid()))).string();
        rm_rf(swap_dir);
        for (int mode = 0; mode < 3; ++mode) {
            auto backend_owner = std::make_unique<StandaloneAllowanceBackend>();
            backend_owner->allowance = 0;
            backend_owner->full_ctx_snap_bytes = 2 * GiB;
            StandaloneAllowanceBackend & backend = *backend_owner;
            LuceEngine engine(std::move(backend_owner));
            ServerConfig config;
            config.port = 19090 + mode;
            config.swap_group_dir = swap_dir;
            if (mode == 0) {
                config.prefix_cache_cap = 0;
                config.prefill_cache_cap = 0;
            } else if (mode == 1) {
                config.prefix_cache_cap = 8;
                config.prefix_cache_max_bytes = 2 * GiB;
                config.prefix_cache_budget_auto = false;
            } else {
                config.prefix_cache_cap = 8;
                config.prefix_cache_max_bytes = ServerConfig::kPrefixCacheBudgetAuto;
                const PrefixCacheBudget resolved = resolve_prefix_cache_budget(config, backend);
                config.prefix_cache_budget_auto = resolved.automatic;
                if (resolved.automatic && resolved.uncapped_bounded && resolved.uncapped_bytes > 0) {
                    config.prefix_cache_max_bytes = resolved.uncapped_bytes;
                }
            }
            HttpServer server(engine, tokenizer, config);
            std::string swap_err;
            auto group = luce::server::SwapGroup::open(swap_dir, config.port, swap_err);
            TEST_ASSERT(group != nullptr);
            server.attach_swap_group(std::move(group));
            PrefixCache & cache = SchedulerTestHarness::prefix_cache(server);
            TEST_ASSERT(cache.resident_budget_bounded());
            TEST_ASSERT(cache.max_resident_bytes() == 0);

            std::string err;
            TEST_ASSERT(SchedulerTestHarness::residency_release(server, {0}, err));
            backend.allowance = (mode == 2) ? (128 * MiB) : SIZE_MAX;
            TEST_ASSERT(SchedulerTestHarness::ensure_resident(server, err));
            if (mode == 0) {
                TEST_ASSERT(!cache.resident_budget_bounded());
            } else if (mode == 1) {
                TEST_ASSERT(cache.resident_budget_bounded());
                TEST_ASSERT(cache.max_resident_bytes() == 2 * GiB);
            } else {
                TEST_ASSERT(cache.resident_budget_bounded());
                TEST_ASSERT(cache.max_resident_bytes() > 0);
            }
        }
        rm_rf(swap_dir);
    }
#endif

    // 5. Full-prompt cache respects positive resident limits on admission and eviction.
    {
        PrefixCache cache(0, tokenizer, 0);
        cache.init_full_cache(2);
        cache.set_resident_budget(1 * MiB, true);
        const std::vector<int32_t> p1 = {10, 11, 12, 13};
        const std::vector<int32_t> p2 = {20, 21, 22, 23};
        TEST_ASSERT(cache.prepare_full_snap(p1, 2 * MiB) < 0);
        const int s1 = cache.prepare_full_snap(p1, 512 * 1024);
        TEST_ASSERT(s1 >= 0);
        cache.confirm_full_snap(s1, p1, 4, 512 * 1024);
        TEST_ASSERT(cache.resident_bytes() == 512 * 1024);
        cache.set_resident_budget(256 * 1024, true);
        const auto evicted = cache.enforce_resident_budget(-1);
        TEST_ASSERT(evicted.size() == 1 && evicted[0].slot == s1);
        TEST_ASSERT(cache.resident_bytes() == 0);
        TEST_ASSERT(cache.lookup_full(p1).first < 0);
        TEST_ASSERT(cache.prepare_full_snap(p2, 256 * 1024) >= 0);
    }

    unlink(path.c_str());
}
