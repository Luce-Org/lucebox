// Tool memory — exact text replay for assistant tool-calling turns.
//
// Ported from tool_memory.py.
// When the model generates tool calls, we remember the exact raw text.
// On subsequent turns where the client sends those tool_call IDs back,
// we replay the original text instead of re-rendering from JSON,
// preserving tokenization and KV cache alignment.

#pragma once

#include <cstddef>
#include <list>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace luce::common {

// Thread-safe: lookup() is called from HTTP client threads during request
// parsing while the worker/scheduler thread calls remember() at stream
// finish, and lookup() mutates the LRU. One mutex covers both.
class ToolMemory {
public:
    explicit ToolMemory(size_t max_entries = 50000,
                        size_t max_bytes = 64 * 1024 * 1024);

    // Remember one assistant turn. Its IDs must be nonempty and distinct.
    void remember(const std::vector<std::string> & call_ids,
                  const std::string & raw_text);

    // Only the complete sequence of calls, in the generated order, can
    // replay the raw text. Otherwise the caller renders its own history.
    std::string lookup(const std::vector<std::string> & call_ids);

    bool disabled() const { return max_entries_ == 0 || max_bytes_ == 0; }

    // /props counts call IDs as entries and the bytes of IDs and raw text.
    struct Stats {
        size_t max_entries;
        size_t max_bytes;
        size_t current_entries;
        size_t current_bytes;
    };
    Stats stats() const {
        std::lock_guard<std::mutex> lk(mu_);
        return {max_entries_, max_bytes_, by_id_.size(), total_bytes_};
    }

private:
    mutable std::mutex mu_;
    struct Turn {
        std::vector<std::string> ids;
        std::string text;
    };

    void drop(std::list<Turn>::iterator turn);

    size_t max_entries_;
    size_t max_bytes_;
    size_t total_bytes_ = 0;

    // Views point into the list's immutable IDs. Splicing a turn keeps
    // those strings in place; drop() removes the views before the turn.
    std::list<Turn> lru_;  // front: oldest
    std::unordered_map<std::string_view, std::list<Turn>::iterator> by_id_;
};

}  // namespace luce::common
