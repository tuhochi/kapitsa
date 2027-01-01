// A state describes the prefix BEFORE the token at its ring position. The
// previous pass wrote the accepted position. Rejected positions are never read.
// 0 text, 1 reasoning, 2 arguments, 3 unreachable proposal, >=16 trie node.
inline uint m5_lower(device const uint* edges, uint n, uint token) {
  uint lo = 0;
  while (lo < n) {
    uint m = (lo + n) / 2;
    if (edges[2 * m] < token) lo = m + 1;
    else n = m;
  }
  return lo;
}

inline uint m5_transition(device const uint* table, uint state, uint id) {
  if (state >= 16) {
    device const uint* edges = table + state + 1;
    uint n = table[state], k = m5_lower(edges, n, id);
    return k < n && edges[2 * k] == id ? edges[2 * k + 1] : 3;
  }
  if (state == 3) return 3;
  if (id == table[9]) return state != 1 && table[16] ? 16 : 3;
  if (id == table[10]) return 3;
  if (id == table[11]) return 1;
  if (id == table[12]) return 0;
  return state;
}

kernel void m5_tool_mask(device float* logits, device const uint* tokens, device uint* table,
                         constant uint2& p, uint row [[threadgroup_position_in_grid]],
                         uint t [[thread_index_in_threadgroup]]) {
  const uint pos = p.x;
  logits += row * 262144;
  threadgroup uint next;
  if (!t) {
    uint state = table[14];
    if (pos >= table[8]) {
      state = table[pos % 8];
      for (uint j = 0; j <= row; ++j) {
        if (p.y && row == 2 && j == 1) continue;  // sibling B does not follow A
        state = m5_transition(table, state, tokens[pos + j]);
      }
    }
    table[(pos + row + 1) % 8] = state;
    next = state;
    if (state < 3) {
      logits[table[10]] = -INFINITY;
      if (!table[16] || state == 1) logits[table[9]] = -INFINITY;
      if (state == 2) logits[table[11]] = logits[table[12]] = -INFINITY;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint state = next;
  if (state < 3) return;
  // Only name rows touch the vocabulary.
  // An impossible draft prefix cannot be accepted, but still needs a finite sample.
  if (state == 3) {
    for (uint j = t; j < 262144; j += 256) logits[j] = j == table[15] ? 0.f : -INFINITY;
    return;
  }
  device const uint* edges = table + state + 1;
  uint n = table[state];
  // Preserve the actual target scores, including any earlier masks. Use
  // contiguous vector stores for the common case of a small fan-out.
  threadgroup float saved[1024];
  if (n <= 1024) {
    for (uint j = t; j < n; j += 256) saved[j] = logits[edges[2 * j]];
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    device float4* dst = (device float4*)logits;
    for (uint j = t; j < 65536; j += 256) dst[j] = float4(-INFINITY);
    threadgroup_barrier(mem_flags::mem_device);
    for (uint j = t; j < n; j += 256) logits[edges[2 * j]] = saved[j];
    return;
  }
  uint start = t * 1024, end = start + 1024;
  uint k = m5_lower(edges, n, start);
  for (uint j = start; j < end; ++j) {
    if (k < n && edges[2 * k] == j) ++k;
    else logits[j] = -INFINITY;
  }
}
