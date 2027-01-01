// Per-request token trie for Mistral's native [TOOL_CALLS]name[ARGS] format.
// The target sampler owns the decision, including every row of an MTP verification.
#pragma once
#include "model/model.h"
#include "tokenizer/tokenizer.h"

#include <array>
#include <map>
#include <stdexcept>

namespace ni::mistral5 {
inline std::vector<uint32_t> tool_table(const Tokenizer& tok, const std::vector<std::string>& names,
                                        int prompt, bool thinking) {
  // Eight ring positions, prompt boundary, control IDs, initial state and EOS.
  std::vector<uint32_t> table(16);
  table[8] = uint32_t(prompt);
  int slot = 9;
  for (auto tag : {"[TOOL_CALLS]", "[ARGS]", "[THINK]", "[/THINK]"}) {
    int id = tok.find(tag);
    if (id < 0 || id >= 262144) throw std::invalid_argument("missing Mistral control token");
    table[slot++] = uint32_t(id);
  }
  table[14] = thinking;
  table[15] = 2;
  std::vector<std::map<int, size_t>> nodes(1);
  for (const auto& name : names) {
    if (name.empty() || name.size() > 4096) throw std::invalid_argument("invalid Mistral tool name length");
    auto ids = tok.encode(name);
    if (ids.empty() || tok.decode(ids) != name) throw std::invalid_argument("invalid Mistral tool name");
    size_t node = 0;
    for (int id : ids) {
      if (id < 0 || id >= 262144 || tok.is_added(id))
        throw std::invalid_argument("control token in Mistral tool name");
      const auto [it, inserted] = nodes[node].emplace(id, nodes.size());
      node = it->second;
      if (inserted) {
        if (nodes.size() >= 262144) throw std::invalid_argument("Mistral tool list too large");
        nodes.emplace_back();
      }
    }
    nodes[node][int(table[10])] = 0;  // [ARGS] is legal at complete names only.
  }
  std::vector<uint32_t> offsets;
  uint32_t offset = 16;
  for (auto& node : nodes) {
    offsets.push_back(offset);
    offset += 1 + 2 * uint32_t(node.size());
  }
  table.reserve(offset);
  for (auto& node : nodes) {
    table.push_back(uint32_t(node.size()));
    for (auto [label, child] : node) {
      table.push_back(uint32_t(label));
      table.push_back(child ? offsets[child] : 2u);
    }
  }
  return table;
}

inline void set_tools(Seq& s, const std::vector<uint32_t>& table) {
  auto& gpu = Gpu::get();
  const size_t bytes = table.size() * sizeof(uint32_t);
  if (s.nano_tools.size < bytes) {
    if (s.nano_tools) gpu.release(s.nano_tools);
    s.nano_tools = gpu.alloc(bytes, "nano_tool_trie");
  }
  std::copy(table.begin(), table.end(), s.nano_tools.as<uint32_t>());
}

inline void mask_tools(Encoder& e, const Seq& s, const Buffer& logits, int pos, int rows, bool siblings) {
  if (!s.nano_tools) return;
  static const Pipeline pipe = Gpu::get().pipeline("m5_tool_mask");
  e.use(pipe);
  e.buf(0, logits);
  e.buf(1, s.tok);
  e.buf(2, s.nano_tools);
  e.val(3, std::array<int, 2>{pos, int(siblings)});
  e.dispatch(rows, 1, 1, 256);
}

// sample_full divides by temperature. For zero temperature use the same
// deterministic argmax as the Nano drafter, including on masked verify rows.
inline void greedy(Encoder& e, Buffer logits, Buffer scratch, Buffer tokens, int pos, int rows) {
  static const Pipeline peak = Gpu::get().pipeline("m5_peak");
  static const Pipeline best = Gpu::get().pipeline("m5_argmax");
  for (int i = 0; i < rows; ++i) {
    e.use(peak);
    e.buf(0, logits, size_t(i) * 262144 * sizeof(float));
    e.buf(1, scratch);
    e.val(2, 0u);
    e.dispatch(8192, 1, 1, 32);
    e.use(best);
    e.buf(0, scratch);
    e.buf(1, tokens);
    e.val(2, pos + i);
    e.dispatch(1, 1, 1, 1024);
  }
}

inline void keep_sibling(Seq& s, int pos) {
  if (!s.nano_tools) return;
  auto* states = s.nano_tools.as<uint32_t>();
  states[(pos + 2) % 8] = states[(pos + 3) % 8];
}
}  // namespace ni::mistral5
