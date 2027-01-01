#pragma once
#include "engine/profile.h"
#include <algorithm>
#include <cstdlib>
#include <string>
#include <string_view>

namespace ni::mistral5 {
// Snapshot the dispatch policy once. Planning and loading must agree about
// scratch space, and layer loops should never need to query the environment.
struct KernelPolicy {
  static bool flag(const char* key, bool fallback) {
    const char* value = std::getenv(key);
    return value ? std::string_view(value) != "0" : fallback;
  }

  bool fast = profile() == Profile::kFast;
  bool affine_batch = flag("NI_M5_AFFINE_BATCH", fast);
  bool vocab = flag("NI_M5_VOCAB", fast);
  bool plain24 = flag("NI_M5_PLAIN24", fast);
  bool bfs = flag("NI_M5_BFS", fast);
  bool stream = flag("NI_M5_STREAM", fast);
  bool fht = flag("NI_M5_FHT", fast);
  bool wide_fht = flag("NI_M5_WIDE_FHT", fast);
  bool groups = flag("NI_M5_GROUPS", fast);
  bool duo = flag("NI_M5_DUO", fast);
  bool center = flag("NI_M5_CENTER", fast);
  bool tile = flag("NI_M5_TILE", fast);
  bool k16 = flag("NI_M5_K16", fast);
  bool index_tile = flag("NI_M5_INDEX_TILE", fast);
  bool pack_index = flag("NI_M5_PACK_INDEX", fast);
  bool pack_query = flag("NI_M5_PACK_QUERY", fast);
  bool index_verify = flag("NI_M5_INDEX_VERIFY", fast);
  bool split_pair = flag("NI_M5_SPLIT_PAIR", fast);
  bool heads4 = flag("NI_M5_HEADS4", fast);
  bool pipeline = flag("NI_M5_PIPELINE", fast);
  bool recur = flag("NI_M5_RECUR", fast);
  bool expand_weights = flag("NI_M5_EXPAND", fast);
  bool plain_mm = flag("NI_M5_PLAIN_MM", false);
  bool mm64 = flag("NI_M5_MM64", false);
  bool transpose = flag("NI_M5_TRANSPOSE", false);
  bool align = flag("NI_M5_ALIGN", false);
  bool bundle = flag("NI_M5_BUNDLE", false);
  bool index1 = flag("NI_M5_INDEX1", false);
  bool index_short = flag("NI_M5_INDEX_SHORT", false);
  bool cache_slots = flag("NI_M5_CACHE_SLOTS", false);
  bool serial_select = flag("NI_M5_SERIAL_SELECT", false);
  bool heads = flag("NI_M5_HEADS", false);
  int chunk = chunk_size();
  int width = group_width();
  int shards = split_size();

 private:
  int chunk_size() const {
    if (!groups) return 64;
    const char* setting = std::getenv("NI_M5_CHUNK");
    if (!setting) return fast ? 2048 : 256;
    for (int n : {512, 1024, 2048, 4096, 8192})
      if (std::to_string(n) == setting) return n;
    return 256;
  }

  int group_width() const {
    const char* setting = std::getenv("NI_M5_GATHER");
    if (!setting) return fast ? 32 : 4;
    std::string_view value(setting);
    return value == "32" ? 32 : value == "16" ? 16 : 8;
  }

  int split_size() const {
    const char* value = std::getenv("NI_M5_SPLIT");
    if (!value) return fast ? 128 : 0;
    return std::string_view(value) == "0" ? 0 : std::clamp(std::atoi(value), 8, 256);
  }
};
}  // namespace ni::mistral5
