#include "model/mistral5_kernels.h"
#include "model/mistral5.h"
#include "model/mistral5_tools.h"
#include "model/mistral5_oq.h"
#include "model/sampler.h"
#include <cstring>
#include <cmath>
#include <bit>

namespace ni {
using Pair5 = std::array<int, 2>;
using Four5 = std::array<int, 4>;

bool Mistral5::is_model(const std::string& dir) {
  auto c = json_file(dir + "/config.json");
  return c && c->is_object() && c->value("model_type", "") == "mistral_large5";
}

MemPlan Mistral5::plan(const std::string& dir) {
  SafetensorsIndex idx(dir);
  bool mtp = std::getenv("NI_M5_MTP");
  mistral5::routed_projections(idx, mtp);
  const mistral5::KernelPolicy kernels;
  MemPlan m;
  for (auto& [k, w] : idx.all())
    if ((mtp && k.starts_with("language_model.mtp.")) || k.starts_with("language_model.model.") ||
        k.starts_with("language_model.lm_head.")) {
      m.weights += w.len;
      if (k.ends_with(".tq_words") && w.shape.size() == 2 && !std::getenv("NI_M5_PACKED_T6")) m.weights += w.len / 3;
      m.decode_bytes += k.find(".switch_mlp.") != std::string::npos ? w.len * 10 / 512 : w.len;
    }
  m.kv_per_pos = 1280 * (8 + mtp);
  m.slot_state = 3 * 32 * (16896 * 3 + 1536 * 128) * 4;
  m.activations = (size_t(kernels.chunk) << 20) + (size_t(std::min(128, kernels.chunk)) << 21);
  if (kernels.expand_weights) m.activations += 18432 * 3072 * 4;
  if (mtp) {
    m.activations += 262144 * 4;
    m.slot_state += (1 + requested_depth()) * 3072 * 4;
    m.activations += requested_depth() * (32 * (1536 * 128 + 16896 * 3) * 4 + 262144 * 4);
  }
  m.layers = 40;
  m.hidden = 3072;
  m.ffn_ane = false;
  m.formats = "Mistral 5 Nano oQh v2, 2.5/3-bit routed experts";
  return m;
}

Mistral5::Mistral5(const std::string& path, bool mtp) : use_mtp(mtp), max_depth(mtp ? requested_depth() : 0) {
  SafetensorsIndex idx(path);
  mistral5::routed_projections(idx, mtp);
  auto& gpu = Gpu::get();
  compile_mistral5_kernels();
  race = std::getenv("NI_M5_RACE") != nullptr;
  ws.open_dir(
      path,
      [mtp](const std::string& name) {
        return (mtp && name.starts_with("language_model.mtp.")) || name.starts_with("language_model.model.") ||
               name.starts_with("language_model.lm_head.");
      },
      nullptr,
      [&](const std::string& name) {
        return !std::getenv("NI_M5_PACKED_T6") && name.ends_with(".tq_words") && idx.get(name).shape.size() == 2;
      });
  if (!std::getenv("NI_M5_PACKED_T6")) {
    for (auto& [name, t] : ws.all()) {
      if (!name.ends_with(".tq_words") || t.shape.size() != 2) continue;
      if (t.dtype != DType::U32 || t.shape[0] < 32 || t.shape[0] > 18432 || t.shape[0] % 32 || t.shape[1] < 48 ||
          t.shape[1] > 2304 || t.shape[1] % 48 || idx.get(name).len != size_t(t.numel()) * 4)
        throw std::invalid_argument("invalid T6 dimensions");
      int n = int(t.shape[0]), k = int(t.shape[1]) * 16 / 3;
      Buffer source = gpu.alloc(idx.get(name).len);
      ws.read_deferred(name, source.ptr());
      auto enc = gpu.begin();
      Buffer b = gpu.alloc(size_t(n) * k);
      packed[name] = b;
      run(*enc, "m5_unpack", n / 4, 1, 32, {source, b}, Pair5{n, k});
      enc->commit_and_wait();
      gpu.release(source);
    }
  }
  auto a = [&](size_t width) { return gpu.alloc(width * chunk * 4); };
  if (kernels.expand_weights) expanded = gpu.alloc(18432 * 3072 * 4);
  if (std::getenv("NI_M5_SPARSITY")) {
    sparsity = gpu.alloc(256 * 24 * 4);
    std::memset(sparsity.ptr(), 0, sparsity.size);
  }
  streams = a(9216);
  input = a(3072);
  shortcut = a(3072);
  qkv = a(18432);
  gates = a(512);
  conv = a(16896);
  temp = a(4096);
  mix = a(3072);
  ffn = a(3072);
  hidden = a(40960);
  routed = a(7680);
  summed = a(768);
  latent = a(768);
  ids = a(10);
  scores = a(10);
  rot = a(40960);
  raw = gpu.alloc(std::max(size_t(chunk) * 40960, size_t(max_depth + 1) * 16 * 256 * 260) * 4);
  shared = a(3072);
  idx_q = a(512);
  idx_k = a(128);
  idx_w = a(4);
  ranks = gpu.alloc(size_t(std::min(128, chunk)) * 524288 * 4);
  sel = a(2048);
  if (mtp) {
    verified = gpu.alloc(16);
    draft_logits = gpu.alloc(vocab() * 4);
    std::fill_n(draft_logits.as<float>(), vocab(), -INFINITY);
    if (auto v = std::getenv("NI_M5_CANDIDATES")) {
      candidates = std::atoi(v);
      if (candidates < 1024 || candidates > vocab()) throw std::invalid_argument("invalid MTP candidate count");
    }
    steps = gpu.alloc(16);
    for (int i = 0; i < 3; i++) steps.as<int>()[i] = i;
    const char* mode = std::getenv("NI_M5_MTP");
    history_tree = mode && std::string(mode) == "tree-history";
    tree = history_tree || (mode && std::string(mode) == "tree");
    if (tree) {
      branch_steps = gpu.alloc(16);
      branch_steps.as<int>()[0] = 0;
      branch_steps.as<int>()[1] = branch_steps.as<int>()[2] = 1;
    }
    if (!tree && max_depth == 2 && std::getenv("NI_M5_CONFIDENCE"))
      threshold = std::clamp(std::atoi(std::getenv("NI_M5_CONFIDENCE")), 0, 100) * 0.01f;
    for (int i = 0; i < 32; i++) {
      if (max_depth == 2) {
        second_row.rec.push_back(gpu.alloc(1536 * 128 * 4));
        second_row.conv.push_back(gpu.alloc(16896 * 3 * 4));
      }
      first_row.rec.push_back(gpu.alloc(1536 * 128 * 4));
      first_row.conv.push_back(gpu.alloc(16896 * 3 * 4));
    }
  }
  logits_ = gpu.alloc(vocab() * 4 * (max_depth + 1));
  prob = gpu.alloc(16);
}

void Mistral5::save(Encoder& e, const Seq& s, Checkpoint& c, int pos) {
  c.rec.resize(32);
  c.conv.resize(32);
  for (int i = 0; i < 32; i++)
    for (int j = 0; j < 2; j++) {
      auto& from = j ? s.conv[i] : s.rec[i];
      auto& to = j ? c.conv[i] : c.rec[i];
      if (!to) to = Gpu::get().alloc(from.size);
      run(e, "copy_u32", int((from.size + 4095) / 4096), 1, 256, {from, to}, uint32_t(from.size / 16));
    }
  c.pos = pos;
}

void Mistral5::restore(Encoder& e, Seq& s, const Checkpoint& c) {
  for (int i = 0; i < 32; i++)
    for (int j = 0; j < 2; j++) {
      auto& from = j ? c.conv.at(i) : c.rec.at(i);
      auto& to = j ? s.conv[i] : s.rec[i];
      run(e, "copy_u32", int((from.size + 4095) / 4096), 1, 256, {from, to}, uint32_t(from.size / 16));
    }
}

std::unique_ptr<Seq> Mistral5::new_seq(int limit, int initial) {
  if (limit < 1 || limit > 524288) throw std::invalid_argument("Nano context must be in [1,524288]");
  auto& g = Gpu::get();
  auto s = std::make_unique<Seq>();
  s->limit = limit;
  if (use_mtp) s->mtp_vc = g.alloc((max_depth + 1) * 3072 * 4);
  s->tok = g.alloc((limit + 8) * 4);
  for (int i = 0; i < 32; i++) {
    s->conv.push_back(g.alloc(16896 * 3 * 4));
    s->rec.push_back(g.alloc(1536 * 128 * 4));
  }
  if (initial != 0 && !reserve(*s, initial > 0 ? std::min(initial, limit) : limit))
    throw std::runtime_error("Mistral KV allocation exceeds budget");
  return s;
}

bool Mistral5::reserve(Seq& s, int need) {
  if (need <= s.cap) return true;
  if (need > s.limit) return false;
  int cap = std::min(s.limit, std::max(need, std::max(4096, 2 * s.cap)));
  auto& g = Gpu::get();
  if (budget_) {
    const size_t peak = g.allocated_bytes() + size_t(s.cap) * 1280;
    auto fits = [&](int n) { return peak + size_t(n - s.cap) * kv_bytes_per_pos() <= budget_; };
    if (!fits(cap)) cap = need;
    if (!fits(cap)) return false;
  }
  s.kc.resize(8 + use_mtp);
  if (s.cap) g.drain();
  for (auto& cache : s.kc) {
    auto b = g.alloc(size_t(cap) * 1280);
    if (cache) {
      std::memcpy(b.ptr(), cache.ptr(), cache.size);
      g.release(cache);
    }
    cache = b;
  }
  s.cap = cap;
  return true;
}

void Mistral5::drop_kv(Seq& s) {
  for (auto& cache : s.kc) Gpu::get().release(cache);
  s.kc.clear();
  s.cap = 0;
}

void Mistral5::linear(Encoder& e, const std::string& p, Buffer x, Buffer y, int rows, int k, int n, int mode,
                      bool relu) {
  auto m = "language_model." + p + ".";
  auto get = [&](const char* name) { return ws.get(m + name).buf; };
  auto w = ws.find(m + "tq_words");
  if (!w) {
    if (n == 18432 && (rows == 2 || rows == 3) && ws.has(m + "scales") && kernels.affine_batch)
      run(e, rows == 2 ? "m5_affine2" : "m5_affine3", n / 4, 1, 32, {x, get("weight"), get("scales"), get("biases"), y},
          Pair5{n, k});
    else if (n == vocab() && rows <= 3 && kernels.vocab)
      run(e,
          rows == 3   ? "m5_vocab3"
          : rows == 2 ? "m5_vocab2"
                      : "m5_vocab1",
          n / (rows == 1 ? 4 : 8), 1, 32, {x, get("weight"), get("scales"), get("biases"), y}, Pair5{n, k});
    else if (rows == 3 && n == vocab() && max_depth == 2)
      run(e, "m5_affine_three", n, 1, 32, {x, get("weight"), get("scales"), get("biases"), y}, Pair5{n, k});
    else if (rows == 2 && n == vocab() && use_mtp)
      run(e, "m5_affine_pair", n, 1, 32, {x, get("weight"), get("scales"), get("biases"), y}, Pair5{n, k});
    else if (expanded && rows >= 32 && n % 32 == 0 && size_t(n) * k * 4 <= expanded.size) {
      bool affine = ws.has(m + "scales");
      run(e, "m5_expand_plain", n * k / 1024, 1, 256,
          {get("weight"), affine ? get("scales") : x, affine ? get("biases") : x, expanded}, int(affine));
      const bool tall = n >= 512 && kernels.plain24;
      run(e, tall ? "m5_plain24" : "m5_stream_plain", n / 32, tall ? (rows + 23) / 24 : (rows + 15) / 16, 32,
          {expanded, x, y}, Four5{n, k, rows, 0});
    } else if (rows % 32 == 0 && n % 32 == 0 && kernels.plain_mm) {
      bool affine = ws.has(m + "scales");
      run(e, "m5_plain_mm", n / 32, rows / 32, 32,
          {x, get("weight"), affine ? get("scales") : x, affine ? get("biases") : x, y}, Four5{n, k, rows, affine});
    } else if (ws.has(m + "scales"))
      run(e, "m5_affine", n, rows, 32, {x, get("weight"), get("scales"), get("biases"), y}, Pair5{n, k});
    else if ((rows == 1 || (use_mtp && rows <= max_depth + 1)) && kernels.bfs)
      run(e, "m5_bf_split", n, rows, 256, {x, get("weight"), y}, Pair5{n, k});
    else
      run(e, "m5_bf16", n, rows, 32, {x, get("weight"), y}, Pair5{n, k});
    return;
  }
  int block = int(ws.get(m + "tq_isign").shape.back()) * 32;
  int count = mode ? rows * 10 : rows;
  bool transpose =
      !mode && count % 32 == 0 && !packed.empty() && !kernels.mm64 && kernels.transpose;
  // rot and raw are sized to a whole chunk. The last matrix tile can
  // consume spare input rows since m5_out only sees the requested rows.
  bool stream = !transpose && !mode && !packed.empty() && count >= 16 && kernels.stream;
  int threads = 256;
  const char* transform = "m5_in";
  if (kernels.fht) {
    if (block == 256) transform = "m5_fht256";
    if (block == 512) transform = "m5_fht512";
    if (block == 1024) transform = "m5_fht1024";
    if (block == 4096) transform = "m5_fht4096";
    if (kernels.wide_fht) {
      if (block == 512 && rows <= 3) {
        transform = "m5_wide512";
        threads = 512;
      }
      if (block == 1024 && rows <= 3) {
        transform = "m5_wide1024";
        threads = 1024;
      }
      if (block == 4096) {
        transform = "m5_wide4096";
        threads = 512;
      }
    }
  }
  run(e, transform, k / block, count, threads, {x, get("tq_isign"), rot, ids},
      Four5{k, block, mode,
            stream      ? -1
            : transpose ? count
                        : 0});
  if (sparsity && (mode == 2 || p.ends_with(".w2"))) {
    int off = mode == 2 ? 0 : k == 4096 ? 8 : 16;
    run(e, "m5_sparsity", 1, count, 32, {x, sparsity}, Pair5{k, off});
    if (!transpose)
      run(e, "m5_sparsity", 1, count, 32, {rot, sparsity}, Pair5{stream ? int(0x80000000u | k) : k, off + 4});
  }
  if (mode && rows >= 8 && kernels.groups) {
    const int width = kernels.width;
    if (mode == 1) run(e, "m5_group_list", 1, 1, 512, {ids, idx_q, idx_k}, Pair5{count, width});
    std::string prefix = width == 32 ? "m5_g32_" : width == 16 ? "m5_g16_" : width == 8 ? "m5_gather" : "m5_bundle";
    bool duo = width >= 16 && kernels.duo;
    if (duo) prefix = width == 32 ? "m5_duo32_" : "m5_duo16_";
    if (duo && kernels.align) prefix = width == 32 ? "m5_align32_" : "m5_align16_";
    if (duo && kernels.center) prefix = width == 32 ? "m5_center32_" : "m5_center16_";
    if (duo && kernels.center && width == 32 && kernels.cache_slots) prefix = "m5_cached32_";
    auto pl = Gpu::get().pipeline(prefix + (w->shape.back() == k * 5 / 64 ? "25" : "30"));
    e.use(pl);
    e.buf(0, w->buf);
    e.buf(1, rot);
    e.buf(2, raw);
    e.buf(3, ids);
    e.buf(4, idx_q);
    e.val(5, Pair5{n, k});
    e.dispatch_indirect(idx_k, mode == 1 ? 0 : 12, duo ? 64 : 32);
  } else if (mode && rows >= 8 && kernels.bundle) {
    if (mode == 1) run(e, "m5_bundle", (count + 255) / 256, 1, 256, {ids, idx_q}, count);
    run(e, w->shape.back() == k * 5 / 64 ? "m5_bundle25" : "m5_bundle30", n / 4, count, 32,
        {w->buf, rot, raw, ids, idx_q}, Pair5{n, k});
  } else if (mode)
    run(e, w->shape.back() == k * 5 / 64 ? "m5_route25" : "m5_route30", n / 4, count, 32, {w->buf, rot, raw, ids},
        Pair5{n, k});
  else if (auto it = packed.find(m + "tq_words"); it != packed.end()) {
    if (max_depth == 2 && count == 3)
      run(e, "m5_dense_three", n / 4, 1, 32, {it->second, rot, raw}, Pair5{n, k});
    else if (use_mtp && count == 2)
      run(e, "m5_dense_pair", n / 4, 1, 32, {it->second, rot, raw}, Pair5{n, k});
    else if (stream && expanded && kernels.tile && size_t(n) * k <= expanded.size && k % 64 == 0) {
      run(e, "m5_tile_weights", n / 32, k / 64, 32, {it->second, expanded}, Pair5{n, k});
      run(e, "m5_s442", n / 32, (count + 31) / 32, 32, {expanded, rot, raw}, Four5{n, k, count, 0});
    } else if (stream)
      run(e, "m5_s440", n / 32, (count + 31) / 32, 32, {it->second, rot, raw}, Four5{n, k, count, 0});
    else if (count == 64 && kernels.mm64)
      run(e, "m5_mm64", n / 64, 1, 128, {it->second, rot, raw}, Four5{n, k, count, 0});
    else if (count % 32 == 0 && !transpose && kernels.k16)
      run(e, "m5_mm16k", n / 32, count / 32, 32, {it->second, rot, raw}, Four5{n, k, count, 0});
    else if (count >= 8)
      run(e, "m5_dense_mm", n / 32, (count + 31) / 32, 32, {it->second, rot, raw}, Four5{n, k, count, int(transpose)});
    else
      run(e, "m5_dense_vec", n / 4, count, 32, {it->second, rot, raw}, Pair5{n, k});
  } else
    run(e, "m5_t6", n / 4, count, 32, {w->buf, rot, raw}, Pair5{n, k});
  run(e, "m5_out", n / 128, count, 32, {raw, get("tq_rscale"), get("tq_osign"), y, ids}, Four5{n, block, mode, relu});
}

void Mistral5::attention(Encoder& e, const std::string& a, Buffer cache, int pos, int rows, bool kv_only, bool fork) {
  const int flag = fork ? (1 << 30) : 0;
  auto W = [&](const std::string& key) { return weight(key); };
  auto ix = a + "indexer.";
  linear(e, a + "qkv_proj", input, qkv, rows, 3072, 4608);
  linear(e, ix + "wk", input, temp, rows, 3072, 128);
  run(e, "m5_layer_norm", rows, 1, 128, {temp, W(ix + "k_norm.weight"), W(ix + "k_norm.bias"), idx_k}, 128);
  run(e, "m5_save", 5, rows, 128, {qkv, idx_k, cache}, pos);
  if (kv_only) return;
  if (pos + rows > 2048) {
    run(e, "m5_layer_norm", rows, 1, 128, {input, W(ix + "q_input_norm.weight"), W(ix + "q_input_norm.bias"), temp},
        3072);
    linear(e, ix + "wq_b", temp, idx_q, rows, 3072, 512);
    linear(e, ix + "weights_proj", input, idx_w, rows, 3072, 4);
    // The GDP convolution scratch is idle throughout this attention layer.
    const bool pack_keys = rows >= 512 && pos + rows >= 16384 && size_t(pos + rows) * 256 <= conv.size &&
                           kernels.index_tile && kernels.pack_index &&
                           !kernels.index1;
    if (pack_keys) run(e, "m5_pack_index", (pos + rows) / 8, 16, 32, {cache, conv}, 0);
    const bool pack_queries = pack_keys && kernels.pack_query;
    if (pack_queries) run(e, "m5_pack_query", rows / 2, 16, 32, {idx_q, temp}, 0);
    // A bounded score buffer is reused over independent query ranges.
    // Each range has its own causal offset and writes disjoint selections.
    for (int start = 0; start < rows; start += 128) {
      int batch = std::min(rows - start, 128), offset = pos + start, end = offset + batch;
      if (end <= 2048) continue;
      auto q = idx_q.view(start * 512 * 4, batch * 512 * 4);
      auto w = idx_w.view(start * 4 * 4, batch * 4 * 4);
      auto dst = sel.view(start * 2048 * 4, batch * 2048 * 4);
      bool grouped =
          offset >= (kernels.tile ? 2048 : 16384) && batch % 8 == 0 && !kernels.index1;
      if (batch <= 3 && kernels.index_verify)
        run(e, "m5_index_verify", (end + 15) / 16, flag ? batch : 1, 32, {q, w, cache, ranks},
            Four5{offset | flag, end, flag ? 1 : batch, 0});
      else if (!flag && grouped && end % 16 == 0 && offset >= 16384 && kernels.index_tile)
        run(e,
            pack_queries ? "m5_dual_index"
            : pack_keys  ? "m5_packed_index"
                         : "m5_index_tile",
            end / 16, batch / 8, 32,
            {pack_queries ? temp.view(start * 512 * 4, batch * 512 * 4) : q, w, pack_keys ? conv : cache, ranks},
            Pair5{offset, end});
      else if (!flag && batch >= 2 && batch <= 3 && kernels.index_short)
        run(e, "m5_index_short", (end + 3) / 4, 1, 32, {q, w, cache, ranks}, Four5{offset, end, batch, 0});
      else
        run(e, grouped ? "m5_index8" : "m5_index", end, grouped ? batch / 8 : batch, 32, {q, w, cache, ranks},
            Pair5{offset | flag, end});
      if (offset >= 16384 && !kernels.serial_select)
        mistral5::select_long(e, offset, batch, ranks, dst, hidden, raw, rot, flag);
      else
        run(e, "m5_select", batch, 1, 256, {ranks, dst}, Pair5{offset | flag, end});
    }
  }
  if (rows <= max_depth + 1 && kernels.shards) {
    int shards = kernels.shards;
    const bool paired = kernels.split_pair;
    if (pos >= 256) {
      run(e, paired ? "m5_split_pair" : "m5_split_attn", rows * (paired ? 8 : 16) * shards, 1, 32,
          {qkv, cache, sel, raw}, Pair5{pos | flag, shards});
      run(e, "m5_merge_attn", rows * 16, 1, 256, {raw, temp}, shards);
      linear(e, a + "o_proj", temp, mix, rows, 4096, 3072);
      return;
    }
    for (int i = 0; i < rows; i++) {
      auto q = qkv.view(i * 4608 * 4, 4608 * 4), which = sel.view(i * 2048 * 4, 2048 * 4),
           dst = temp.view(i * 4096 * 4, 4096 * 4);
      int physical = pos + i;
      bool last = fork && i == 2;
      int tagged = physical | (last ? (1 << 29) : 0);
      if (physical - int(last) >= 256) {
        run(e, paired ? "m5_split_pair" : "m5_split_attn", (paired ? 8 : 16) * shards, 1, 32, {q, cache, which, raw},
            Pair5{tagged, shards});
        run(e, "m5_merge_attn", 16, 1, 256, {raw, dst}, shards);
      } else
        run(e, "m5_attn", 16, 1, 256, {q, cache, which, dst}, tagged);
    }
  } else if (rows >= 32 && kernels.heads4)
    run(e, "m5_attn4", 4, rows, 256, {qkv, cache, sel, temp}, pos | flag);
  else if (rows >= 32 && kernels.heads)
    run(e, "m5_attn2", 8, rows, 256, {qkv, cache, sel, temp}, pos | flag);
  else
    run(e, "m5_attn", 16, rows, 256, {qkv, cache, sel, temp}, pos | flag);
  linear(e, a + "o_proj", temp, mix, rows, 4096, 3072);
}

void Mistral5::encode_prefill(Encoder& e, Seq& s, int pos, int rows, const SamplingParams& sp, uint32_t step,
                              bool sample, Checkpoint* snap, int) {
  bool pair = use_mtp && snap == &first_row && rows >= 2 && rows <= max_depth + 1;
  if (pos < 0 || rows < 1 || rows > chunk || pos > s.cap - rows) throw std::out_of_range("Nano prefill range");
  const bool fork = pair && siblings;
  const int chain_rows = fork ? 2 : rows;
  auto W = [&](const std::string& p) { return weight("model." + p); };
  auto read = [&](std::string prefix, std::string norm, Buffer dst) {
    run(e, "m5_norm", rows, 1, 256, {streams, W(norm + ".weight"), W(prefix + ".read_logit"), dst}, Pair5{3072, 1});
  };
  auto write = [&](std::string prefix, bool add) {
    run(e, "m5_write", 12 * rows, 1, 256,
        {streams, mix, W(prefix + ".write_logit"), W(prefix + ".retention_logit"), shared}, int(add));
  };
  run(e, "m5_embedding", 12, rows, 256,
      {s.tok, W("embed_tokens.weight"), W("embed_tokens.scales"), W("embed_tokens.biases"), streams}, pos);
  if (s.embeds) {
    for (const auto& image : *s.embeds) {
      const int first = std::max(pos, image.pos);
      const int end = std::min(pos + rows, image.pos + image.n);
      if (first < end)
        run(e, "m5_image_rows", 12, end - first, 256, {image.src, streams},
            Pair5{image.row + first - image.pos, first - pos});
    }
  }
  int gi = 0, ai = 0;
  // Commit an early prefix so Metal can run while the host encodes the
  // remaining layers. Bound command-buffer duration for long sparse prompts.
  const bool pipeline = kernels.pipeline;
  for (int l = 0; l < 40; l++) {
    if (pipeline && (rows >= 256 ? l > 0 && l % 4 == 0 : l == 3)) e.split();
    std::string p = "layers." + std::to_string(l) + ".", a = p + "self_attn.", f = p + "mlp.";
    auto has = [&](const std::string& name) { return ws.has("language_model.model." + name); };
    bool moe = has(f + "gate.weight");
    read(p + "attention_wide_residual", p + "input_layernorm", input);
    if (moe) read(f + "shortcut_wide_residual", f + "shortcut_norm", shortcut);
    if (has(a + "A_log")) {
      linear(e, "model." + a + "wqkv_gate", input, qkv, rows, 3072, 18432);
      linear(e, "model." + a + "w_decay_beta", input, gates, rows, 3072, 96);
      if (pair) {
        run(e, "m5_conv_pair", 66, 1, 256,
            {qkv, W(a + "conv1d.weight"), s.conv.at(gi), conv, snap->conv[gi],
             rows == 3 ? second_row.conv[gi] : snap->conv[gi]},
            Pair5{chain_rows, pos});
        run(e, "m5_gdp_pair", 1536, 1, 32,
            {conv, gates, W(a + "A_log"), W(a + "dt_bias"), s.rec.at(gi), temp, snap->rec[gi],
             rows == 3 ? second_row.rec[gi] : snap->rec[gi]},
            Pair5{chain_rows, pos});
        if (fork) {
          auto last = [](Buffer b, int width) { return b.view(2 * width * 4, width * 4); };
          run(e, "m5_conv_branch", 66, 1, 256,
              {last(qkv, 18432), W(a + "conv1d.weight"), snap->conv[gi], last(conv, 16896), second_row.conv[gi]},
              Pair5{1, pos + 1});
          run(e, "m5_gdp_branch", 1536, 1, 32,
              {last(conv, 16896), last(gates, 96), W(a + "A_log"), W(a + "dt_bias"), snap->rec[gi], last(temp, 1536),
               second_row.rec[gi]},
              Pair5{1, pos + 1});
        }
        gi++;
      } else {
        run(e, "m5_conv", 66, 1, 256, {qkv, W(a + "conv1d.weight"), s.conv.at(gi), conv}, Pair5{rows, pos});
        if (rows >= 32 && kernels.recur) {
          run(e, "m5_prepare", 24, rows, 32, {conv, gates, W(a + "A_log"), W(a + "dt_bias"), raw}, 0);
          run(e, "m5_recur", 1536, 1, 32, {conv, gates, raw, s.rec.at(gi++), temp}, Pair5{rows, pos});
        } else
          run(e, "m5_gdp", 1536, 1, 32, {conv, gates, W(a + "A_log"), W(a + "dt_bias"), s.rec.at(gi++), temp},
              Pair5{rows, pos});
      }
      run(e, "m5_gate_norm", 24, rows, 32, {temp, qkv, W(a + "o_norm.weight"), conv}, 0);
      linear(e, "model." + a + "o_proj", conv, mix, rows, 1536, 3072);
    } else {
      attention(e, "model." + a, s.kc.at(ai++), pos, rows, false, fork);
    }
    write(p + "attention_wide_residual", false);
    if (!has(p + "post_attention_layernorm.weight")) continue;
    read(p + "ffn_wide_residual", p + "post_attention_layernorm", ffn);
    if (moe) {
      linear(e, "model." + f + "gate", shortcut, gates, rows, 3072, 512);
      run(e, "m5_route", rows, 1, 32, {gates, W(f + "router_biases"), ids, scores}, 0);
      linear(e, "model." + f + "routed_expert_down_proj", shortcut, latent, rows, 3072, 768);
      linear(e, "model." + f + "switch_mlp.gate_up_proj", latent, hidden, rows, 768, 4096, 1, true);
      linear(e, "model." + f + "switch_mlp.down_proj", hidden, routed, rows, 4096, 768, 2);
      run(e, "m5_combine", 3 * rows, 1, 256, {routed, scores, summed}, 0);
      run(e, "m5_norm", rows, 1, 256, {summed, W(f + "routed_expert_norm.weight"), scores, latent}, Pair5{768, 0});
      linear(e, "model." + f + "routed_expert_up_proj", latent, mix, rows, 768, 3072);
      linear(e, "model." + f + "shared_experts.w1", ffn, hidden, rows, 3072, 4096, 0, true);
      linear(e, "model." + f + "shared_experts.w2", hidden, shared, rows, 4096, 3072);
    } else {
      linear(e, "model." + f + "w1", ffn, hidden, rows, 3072, 12288, 0, true);
      linear(e, "model." + f + "w2", hidden, mix, rows, 12288, 3072);
    }
    write(p + "ffn_wide_residual", moe);
  }
  if (!sample && !use_mtp) return;
  read("wide_residual_readout", "norm", input);
  if (!sample) return;
  linear(e, "lm_head", input.view((rows - 1) * 3072 * 4, 3072 * 4), logits_, 1, 3072, vocab());
  enc_token_suppression(e, s, logits_, 1, vocab(), vocab());
  enc_logit_mask(e, s, logits_, 1, vocab(), vocab());
  mistral5::mask_tools(e, s, logits_, pos + rows - 1, 1, false);
  if (sp.min_p > 0 && sp.temperature > 0)
    nano_min_p(e, logits_, raw, 1, sp.temperature * std::log(sp.min_p));
  if (sp.temperature <= 0)
    mistral5::greedy(e, logits_, raw, s.tok, pos + rows, 1);
  else if (race && sp.top_k == 0 && sp.top_p == 1)
    sample_race(e, logits_, s.tok, pos + rows, 1, sp, step);
  else
    enc_sample_full(e, logits_, vocab(), s.tok, pos + rows, prob, sp, step);
}

void Mistral5::sample_race(Encoder& e, Buffer logits, Buffer tokens, int pos, int rows, const SamplingParams& sp,
                           uint32_t step) {
  run(e, "m5_race", 8192, rows, 32, {logits, raw},
      std::array<uint32_t, 4>{sp.seed, step, std::bit_cast<uint32_t>(sp.temperature), 0});
  for (int i = 0; i < rows; i++) run(e, "m5_argmax", 1, 1, 1024, {raw.view(i * 65536, 65536), tokens}, pos + i);
}

// Feed shifted token embeddings alongside the normalized trunk outputs.
// Only the last row needs the draft FFN. Older rows populate the MTP KV.
void Mistral5::draft(Encoder& e, Seq& s, int pos, int rows, bool predict, int base) {
  if (!use_mtp || base < 0 || pos < base || rows < 1 || rows > chunk || pos + rows > s.cap ||
      (predict && rows > max_depth + 1))
    throw std::invalid_argument("invalid MTP range");
  std::string p = "mtp.layers.0.", f = p + "mlp.";
  auto norm = [&](Buffer src, std::string path, Buffer dst, int count) {
    run(e, "m5_norm", count, 1, 256, {src, weight(path + ".weight"), scores, dst}, Pair5{3072, 0});
  };
  auto emb = [&](std::string suffix) { return weight("model.embed_tokens." + suffix); };
  run(e, "m5_next", 12, rows, 256, {s.tok, emb("weight"), emb("scales"), emb("biases"), mix}, pos + 1);
  norm(mix, "mtp.norm_e", ffn, rows);
  norm(input, "mtp.norm_h", shortcut, rows);
  run(e, "m5_join", 12, rows, 256, {ffn, shortcut, streams}, 0);
  linear(e, "mtp.eagle_linear", streams, shared, rows, 6144, 3072);
  norm(shared, p + "input_layernorm", input, rows);
  attention(e, p + "self_attn.", s.kc.at(8), pos - base, rows, !predict);
  if (!predict) return;
  auto last = [&](Buffer b) { return b.view((rows - 1) * 3072 * 4, 3072 * 4); };
  // Keep the residual outside the scratch used by the shared expert.
  norm(last(shared), f + "shortcut_norm", shortcut, 1);
  run(e, "m5_draft_add", 12, 1, 256, {last(shared), last(mix), scores}, 0);
  norm(last(shared), p + "post_attention_layernorm", ffn, 1);
  linear(e, f + "gate", shortcut, gates, 1, 3072, 512);
  run(e, "m5_route", 1, 1, 32, {gates, weight(f + "router_biases"), ids, scores}, 0);
  linear(e, f + "routed_expert_down_proj", shortcut, latent, 1, 3072, 768);
  auto mx = [&](std::string key, Buffer src, Buffer dst, int n, int k) {
    auto base = f + "switch_mlp." + key + ".";
    run(e, "m5_mx", n, 10, 32, {src, weight(base + "weight"), weight(base + "scales"), ids, dst}, Pair5{n, k});
  };
  mx("w1", latent, hidden, 4096, 768);
  mx("w2", hidden, routed, 768, 4096);
  run(e, "m5_combine", 3, 1, 256, {routed, scores, summed}, 0);
  run(e, "m5_norm", 1, 1, 256, {summed, weight(f + "routed_expert_norm.weight"), scores, latent}, Pair5{768, 0});
  linear(e, f + "routed_expert_up_proj", latent, mix, 1, 768, 3072);
  linear(e, f + "shared_experts.w1", ffn, hidden, 1, 3072, 4096);
  run(e, "m5_activation", 16, 1, 256, {hidden}, 0);
  linear(e, f + "shared_experts.w2", hidden, shortcut, 1, 4096, 3072);
  run(e, "m5_draft_add", 12, 1, 256, {last(shared), mix, shortcut}, 1);
  norm(last(shared), "mtp.norm", ffn, 1);
  const bool grouped_head = candidates % 4 == 0 && kernels.vocab;
  run(e, grouped_head ? "m5_vocab1" : "m5_affine", grouped_head ? candidates / 4 : candidates, 1, 32,
      {ffn, weight("lm_head.weight"), weight("lm_head.scales"), weight("lm_head.biases"), draft_logits},
      Pair5{vocab(), 3072});
  mistral5::greedy(e, draft_logits, raw, s.tok, pos + rows + 1, 1);
}

// Only the drafter may use a shorter history. Start its cache afresh on
// every request, including requests that reuse a target prefix.
int Mistral5::warm(Encoder& e, Seq& s, int end, int rows, int history) {
  if (!use_mtp || rows < 1 || rows > chunk || rows > end || end > s.cap || history < 0)
    throw std::invalid_argument("invalid MTP history");
  s.nano_hits = 0;
  int count = std::min(history, rows - 1), base = end - 1 - count;
  run(e, "copy_u32", 3, 1, 256, {input.view((rows - 1) * 3072 * 4, 3072 * 4), s.mtp_vc}, 768u);
  if (count) {
    int offset = rows - count - 1;
    if (offset) {
      run(e, "copy_u32", 3 * count, 1, 256, {input.view(offset * 3072 * 4, count * 3072 * 4), raw}, 768u * count);
      run(e, "copy_u32", 3 * count, 1, 256, {raw, input}, 768u * count);
    }
    draft(e, s, base, count, false, base);
  }
  return base;
}

// Keep only the longest matching prefix, plus the target sample after it.
int Mistral5::verify(Seq& s, int pos, const SamplingParams& sp, uint32_t step, int previous, int base, int depth,
                     Buffer* first_logits) {
  int rows = depth + 1;
  if (depth < 1 || depth > max_depth || previous < 1 || previous > max_depth + 1 || pos < previous ||
      pos + rows > s.cap || s.mask_rows)
    throw std::invalid_argument("invalid MTP verify");
  auto enc = Gpu::get().begin();
  run(*enc, "copy_u32", 3 * previous, 1, 256, {s.mtp_vc, input}, 768u * previous);
  draft(*enc, s, pos - previous, previous, true, base);
  if (first_logits) {
    if (first_logits->size < vocab() * sizeof(float)) throw std::invalid_argument("short draft logit buffer");
    run(*enc, "copy_u32", vocab() / 1024, 1, 256, {draft_logits, *first_logits}, unsigned(vocab() / 4));
  }
  siblings = alternate = false;
  // A rolling policy can schedule the full cycle without waiting on the draft.
  int hits = std::popcount(s.nano_hits);
  if (depth == 2 && history_tree && hits < 6) {
    depth = 1;
    rows = 2;
  }
  if (depth == 2 && tree && (!history_tree || hits == 6)) {
    run(*enc, "m5_choices", 1024, 1, 256, {draft_logits, s.tok, raw}, pos + 1);
    run(*enc, "m5_plan", 1, 1, 1024, {raw, draft_logits, s.tok, prob}, pos + 1);
    if (history_tree) {
      siblings = true;
    } else {
      enc->commit_and_wait();
      const int choice = prob.as<int>()[0];
      siblings = choice == 3;
      if (choice == 1) {
        depth = 1;
        rows = 2;
      }
      enc = Gpu::get().begin();
    }
  } else if (depth == 2 && threshold > 0) {
    run(*enc, "m5_mass", 1024, 1, 256, {draft_logits, s.tok, raw}, pos + 1);
    run(*enc, "m5_confidence", 1, 1, 1024, {raw, prob}, 0);
    enc->commit_and_wait();
    if (!(prob.as<float>()[0] >= threshold) || s.tokens()[pos + 1] == 2) {
      depth = 1;
      rows = 2;
    }
    enc = Gpu::get().begin();
  }
  actual_depth = depth;
  auto& e = *enc;
  bool coupled = race && sp.temperature > 0 && sp.top_k == 0 && sp.top_p == 1;
  if (coupled && !siblings) sample_race(e, draft_logits, s.tok, pos + 1, 1, sp, step);
  if (depth == 2 && !siblings) {
    // Use the normalized output of the shared MTP layer for the next depth.
    // The following cycle overwrites this speculative KV row with trunk data.
    run(e, "copy_u32", 3, 1, 256, {ffn, input}, 768u);
    draft(e, s, pos, 1, true, base);
    if (coupled) sample_race(e, draft_logits, s.tok, pos + 2, 1, sp, step + 1);
  }
  encode_prefill(e, s, pos, rows, sp, step, false, &first_row);
  run(e, "copy_u32", 3 * rows, 1, 256, {input, s.mtp_vc}, 768u * rows);
  linear(e, "lm_head", input, logits_, rows, 3072, vocab());
  enc_token_suppression(e, s, logits_, rows, vocab(), vocab());
  mistral5::mask_tools(e, s, logits_, pos, rows, siblings);
  if (sp.min_p > 0 && sp.temperature > 0)
    nano_min_p(e, logits_, raw, rows, sp.temperature * std::log(sp.min_p));
  if (sp.temperature <= 0) {
    mistral5::greedy(e, logits_, raw, verified, 0, rows);
  } else if (coupled) {
    sample_race(e, logits_, verified, 0, siblings ? 2 : rows, sp, step);
    if (siblings) sample_race(e, logits_.view(2 * vocab() * 4, vocab() * 4), verified, 2, 1, sp, step + 1);
  } else
    enc_sample_full_rows(e, logits_, vocab(), rows, verified, 0, prob, sp, step, siblings ? branch_steps : steps, 0);
  e.commit_and_wait();
  last_proposal = s.tokens()[pos + 1];
  int kept = 1;
  auto samples = verified.as<int>();
  if (history_tree) s.nano_hits = uint8_t((s.nano_hits << 1) | (samples[0] == last_proposal));
  if (siblings) {
    // All buffers are shared and the command buffer has completed. Row 1
    // holds A's KV, row 2 B's. The live recurrent state is A's.
    const int target = samples[0];
    alternate = target != 2 && target == s.tokens()[pos + 2];
    s.tokens()[pos + 1] = target;
    if (alternate) {
      mistral5::keep_sibling(s, pos);
      rewind_second(s);
      for (int i = 0; i < 8; ++i) {
        auto dst = s.kc[i].as<char>() + size_t(pos + 1) * 1280;
        std::memcpy(dst, dst + 1280, 1280);
      }
      auto hidden = s.mtp_vc.as<float>();
      std::copy_n(hidden + 6144, 3072, hidden + 3072);
      s.tokens()[pos + 2] = samples[2];
      return 2;
    }
    if (target != 2 && target == last_proposal) {
      s.tokens()[pos + 2] = samples[1];
      return 2;
    }
    s.rec.swap(first_row.rec);
    s.conv.swap(first_row.conv);
    return 1;
  }
  while (kept < rows && samples[kept - 1] != 2 && samples[kept - 1] == s.tokens()[pos + kept]) ++kept;
  std::copy_n(samples, kept, s.tokens() + pos + 1);
  if (kept == 1) {
    s.rec.swap(first_row.rec);
    s.conv.swap(first_row.conv);
  } else if (kept < rows)
    rewind_second(s);
  return kept;
}
}  // namespace ni
