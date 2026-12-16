#pragma once

#include "common/batching/batch_slot_manager.h"

namespace luce::common {

// Compatibility aliases keep the Qwen engine source stable while both Qwen
// and DeepSeek share the current model-neutral slot lifecycle implementation.
using Qwen35SlotPhase = BatchSlotPhase;
using Qwen35Slot = BatchSlot;
using Qwen35SlotManager = BatchSlotManager;

}  // namespace luce::common
