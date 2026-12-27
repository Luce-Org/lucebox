// Tool memory implementation.

#include "tool_memory.h"

#include <iterator>
#include <unordered_set>

namespace luce::common {

ToolMemory::ToolMemory(size_t max_entries, size_t max_bytes)
    : max_entries_(max_entries)
    , max_bytes_(max_bytes)
{}

void ToolMemory::remember(const std::vector<std::string> & call_ids,
                          const std::string & raw_text) {
    if (disabled() || call_ids.empty() || raw_text.empty()) return;

    size_t bytes = raw_text.size();
    std::unordered_set<std::string_view> seen;
    for (const auto & id : call_ids) {
        if (id.empty() || (call_ids.size() > 1 && !seen.insert(id).second)) return;
        bytes += id.size();
    }

    std::lock_guard<std::mutex> lk(mu_);
    // Reusing any ID retires its entire old turn, even if the replacement
    // cannot fit. An oversized turn must not flush unrelated history.
    for (const auto & id : call_ids) {
        const auto it = by_id_.find(id);
        if (it != by_id_.end()) drop(it->second);
    }
    if (call_ids.size() > max_entries_ || bytes > max_bytes_) return;
    while (by_id_.size() > max_entries_ - call_ids.size() || total_bytes_ > max_bytes_ - bytes) {
        drop(lru_.begin());
    }

    lru_.push_back({call_ids, raw_text});
    const auto turn = std::prev(lru_.end());
    for (const auto & id : turn->ids) by_id_.emplace(id, turn);
    total_bytes_ += bytes;
}

std::string ToolMemory::lookup(const std::vector<std::string> & call_ids) {
    if (call_ids.empty()) return {};
    std::lock_guard<std::mutex> lk(mu_);
    const auto it = by_id_.find(call_ids.front());
    if (it == by_id_.end() || it->second->ids != call_ids) return {};
    lru_.splice(lru_.end(), lru_, it->second);
    return it->second->text;
}

void ToolMemory::drop(std::list<Turn>::iterator turn) {
    for (const auto & id : turn->ids) {
        by_id_.erase(id);
        total_bytes_ -= id.size();
    }
    total_bytes_ -= turn->text.size();
    lru_.erase(turn);
}

}  // namespace luce::common
