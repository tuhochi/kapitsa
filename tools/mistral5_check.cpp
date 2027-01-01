#include "model/mistral5_kernels.h"
#include "bench/bench.h"
#include "model/mistral5_oq.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <numeric>
#include <cstring>

using namespace ni;

// Undo the packet transpose before walking a circular bitstream, one quad at a time.
static void reference(const uint32_t* src, const float* x, float* dst, int n, int k, int bits2) {
  constexpr uint32_t mul[] = {0x229c08b7, 0x1721c301, 0x1cbe79b1, 0xef93fded};
  int words = bits2 * 4;
  std::fill_n(dst, n, 0.f);
  for (int r = 0; r < n; r += 16) {
    for (int col = 0; col < k; col += 512) {
      int count = std::min(k - col, 512) / 16;
      for (int t = 0; t < count; ++t) {
        uint32_t tile[24];
        for (int i = 0; i < words; ++i) {
          int group = i / bits2, j = i % bits2;
          int p = j < 4 ? 4 * group + j : 16 + (bits2 - 4) * group + j - 4;
          tile[i] = src[(p / 4 * count + t) * 4 + p % 4];
        }
        uint64_t window = tile[words - 1];
        int left = 0, pos = 0;
        for (int q = 0; q < 64; ++q) {
          if (left < 2 * bits2) {
            window = (window << 32) | tile[pos++];
            left += 32;
          }
          left -= 2 * bits2;
          uint32_t v = uint32_t(window >> left) * mul[q % 4];
          v += (v & 0x87878787u) * 17;
          for (int b = 0; b < 4; ++b)
            dst[r + q / 4] += (float((v >> (8 * b)) & 255) - 32347.f / 256) * x[col + 16 * t + 4 * (q % 4) + b];
        }
      }
      src += count * words;
    }
  }
}

static void measure(const SafetensorsIndex& idx, const mistral5::Projection& d) {
  auto& gpu = Gpu::get();
  const auto& w = idx.get(d.prefix + "tq_words");
  constexpr int slots = 10;
  auto weights = gpu.alloc(slots * (w.len / 512));
  auto x = gpu.alloc(slots * d.k * sizeof(float));
  auto y = gpu.alloc(slots * d.n * sizeof(float));
  idx.read(w, 0, weights.ptr(), weights.size);
  std::mt19937 rng(123);
  for (int i = 0; i < slots * d.k; ++i) x.as<float>()[i] = (int(rng() % 3) - 1) / 64.f;
  std::vector<float> expected(slots * d.n);
  for (int i = 0; i < slots; ++i)
    reference(weights.as<uint32_t>() + i * w.len / 512 / 4, x.as<float>() + i * d.k, expected.data() + i * d.n, d.n,
              d.k, d.bits2);
  std::array<int, 2> shape{d.n, d.k};
  for (int rows : {4, 2, 1}) {
    auto kernel = gpu.pipeline("m5_t" + std::to_string(d.bits2 * 5) + "_r" + std::to_string(rows));
    std::vector<double> times;
    for (int run = 0; run < 12; ++run) {
      auto enc = gpu.begin();
      enc->use(kernel);
      enc->buf(0, weights);
      enc->buf(1, x);
      enc->buf(2, y);
      enc->val(3, shape);
      for (int i = 0; i < 32; ++i) enc->dispatch(d.n / rows, slots, 1, 32);
      enc->commit_and_wait();
      if (run > 0) times.push_back(enc->gpu_ms() * 1000 / 32);
      if (run == 0)
        for (int i = 0; i < slots * d.n; ++i) {
          if (expected[i] != y.as<float>()[i]) {
            fprintf(stderr, "mismatch at %d: expected %f got %f\n", i, expected[i], y.as<float>()[i]);
            throw std::runtime_error("Mistral dot product mismatch");
          }
        }
    }
    std::sort(times.begin(), times.end());
    printf("t%.1f %dx%d x%d rows=%d median_us=%.2f\n", d.bits2 * .5, d.n, d.k, slots, rows, times[5]);
  }
  // Exercise all 32 rows of the largest tile and an incomplete final group.
  constexpr int routed = 41;
  gpu.release(x);
  gpu.release(y);
  x = gpu.alloc(routed * d.k * 4);
  y = gpu.alloc(routed * d.n * 4);
  expected.resize(routed * d.n);
  for (int i = 0; i < routed * d.k; i++) x.as<float>()[i] = (int(rng() % 3) - 1) / 64.f;
  auto ids = gpu.alloc(routed * 4), bundles = gpu.alloc(routed * 128);
  for (int i = 0; i < routed; i++) {
    int expert = i == 1 ? 8 : i % 7 ? 3 : 5;
    ids.as<int>()[i] = expert;
    reference(weights.as<uint32_t>() + expert * w.len / 512 / 4, x.as<float>() + i * d.k, expected.data() + i * d.n,
              d.n, d.k, d.bits2);
  }
  auto args = gpu.alloc(24 + 4 * routed);
  for (int variant : {0, 1, 2, 4, 8, 14, 18, 24, 28, 38}) {
    int compact = variant % 10;
    std::fill_n(y.as<float>(), routed * d.n, NAN);
    auto e = gpu.begin();
    e->use(gpu.pipeline(compact ? "m5_group_list" : "m5_bundle"));
    e->buf(0, ids);
    e->buf(1, bundles);
    if (compact) e->buf(2, args);
    if (compact)
      e->val(3, std::array<int, 2>{routed, compact * 4});
    else
      e->val(2, routed);
    e->dispatch(1, 1, 1, compact ? 512 : 256);
    std::string prefix = compact == 8 ? "m5_g32_" : compact == 4 ? "m5_g16_" : compact == 2 ? "m5_gather" : "m5_bundle";
    if (variant == 38)
      prefix = "m5_cached32_";
    else if (variant >= 20)
      prefix = compact == 4 ? "m5_center16_" : "m5_center32_";
    else if (variant >= 10)
      prefix = compact == 4 ? "m5_align16_" : "m5_align32_";
    e->use(gpu.pipeline(prefix + (d.bits2 == 5 ? "25" : "30")));
    e->buf(0, weights);
    e->buf(1, x);
    e->buf(2, y);
    e->buf(3, ids);
    e->buf(4, bundles);
    e->val(5, shape);
    if (compact)
      e->dispatch_indirect(args, d.n == 4096 ? 0 : 12, variant >= 10 ? 64 : 32);
    else
      e->dispatch(d.n / 4, routed, 1, 32);
    e->commit_and_wait();
    if (!std::equal(expected.begin(), expected.end(), y.as<float>()))
      throw std::runtime_error("expert bundle mismatch");
  }
  gpu.release(args);
  gpu.release(ids);
  gpu.release(bundles);
  gpu.release(weights);
  gpu.release(x);
  gpu.release(y);
}

static void expert_check(const SafetensorsIndex& idx, const mistral5::Projection& d) {
  auto& g = Gpu::get();
  const auto& w = idx.get(d.prefix + "tq_words");
  constexpr int n = 32, slots = 2;
  int k = d.k, bytes = n * k * d.bits2 / 16;
  auto weights = g.alloc(slots * bytes), x = g.alloc(slots * k * 4), y = g.alloc(slots * n * 4), ids = g.alloc(8);
  std::mt19937 rng(123);
  for (int i = 0; i < slots; i++) {
    idx.read(w, i * (w.len / 512), weights.as<char>() + i * bytes, bytes);
    ids.as<int>()[i] = 1 - i;
  }
  for (int i = 0; i < slots * k; i++) x.as<float>()[i] = (int(rng() % 3) - 1) / 64.f;
  std::string bits = std::to_string(d.bits2 * 5);
  for (int rows : {1, 2, 4, 0}) {
    std::string name = rows ? "m5_t" + bits + "_r" + std::to_string(rows) : "m5_route" + bits;
    std::fill_n(y.as<float>(), slots * n, NAN);
    auto e = g.begin();
    e->use(g.pipeline(name));
    e->buf(0, weights);
    e->buf(1, x);
    e->buf(2, y);
    if (!rows) e->buf(3, ids);
    e->val(rows ? 3 : 4, std::array<int, 2>{n, k});
    e->dispatch(n / (rows ? rows : 4), slots, 1, 32);
    e->commit_and_wait();
    for (int i = 0; i < slots; i++) {
      float expected[n];
      int expert = rows ? i : 1 - i;
      reference(weights.as<uint32_t>() + expert * bytes / 4, x.as<float>() + i * k, expected, n, k, d.bits2);
      if (!std::equal(expected, expected + n, y.as<float>() + i * n))
        throw std::runtime_error(name + " mismatch at width " + std::to_string(k));
    }
  }
  for (auto buf : {weights, x, y, ids}) g.release(buf);
  printf("T%.1f width %d passed r1/r2/r4 and reversed routing\n", d.bits2 * .5, k);
}

// Exact, non-constant binary fractions keep the two accumulation orders comparable.
static void dense_check(const SafetensorsIndex& idx) {
  auto& g = Gpu::get();
  for (auto& [key, w] : idx.all()) {
    if (!key.ends_with("wqkv_gate.tq_words") || w.shape.size() != 2) continue;
    constexpr int n = 128, k = 3072, m = 64;
    auto packed = g.alloc(n * k * 3 / 4), unpacked = g.alloc(n * k), x = g.alloc(m * k * 4);
    auto ref = g.alloc(n * m * 4), y = g.alloc(n * m * 4);
    idx.read(w, 0, packed.ptr(), packed.size);
    std::mt19937 rng(37);
    for (int i = 0; i < m; i++)
      for (int j = 0; j < k; j++) {
        float v = (int(rng() % 17) - 8) / 64.f;
        x.as<float>()[i * k + j] = v;
      }
    auto enc = g.begin();
    std::array<int, 2> shape{n, k};
    enc->use(g.pipeline("m5_unpack"));
    enc->buf(0, packed);
    enc->buf(1, unpacked);
    enc->val(2, shape);
    enc->dispatch(n / 4, 1, 1, 32);
    enc->use(g.pipeline("m5_t6"));
    enc->buf(0, packed);
    enc->buf(1, x);
    enc->buf(2, ref);
    enc->val(3, shape);
    enc->dispatch(n / 4, m, 1, 32);
    enc->commit_and_wait();
    for (auto [mode, rows] : {std::pair{0, m}, {1, m}, {2, m}, {3, m}, {1, 41}, {5, m}, {2, 41}, {2, 42}, {2, 1}}) {
      auto input = x;
      if (mode == 2) {
        input = g.alloc(rows * k * 2);
        for (int j = 0; j < k; j++)
          for (int i = 0; i < rows; i++) input.as<_Float16>()[j * rows + i] = x.as<float>()[i * k + j] / 64.f;
      }
      auto e = g.begin();
      e->use(g.pipeline(mode == 0 ? "m5_dense_vec" : mode == 3 ? "m5_mm64" : mode == 5 ? "m5_mm16k" : "m5_dense_mm"));
      e->buf(0, unpacked);
      e->buf(1, input);
      e->buf(2, y);
      if (mode == 0)
        e->val(3, shape);
      else
        e->val(3, std::array<int, 4>{n, k, rows, mode == 2});
      std::fill_n(y.as<float>(), n * m, NAN);
      if (mode == 0)
        e->dispatch(n / 4, m, 1, 32);
      else if (mode == 3)
        e->dispatch(n / 64, 1, 1, 128);
      else
        e->dispatch(n / 32, (rows + 31) / 32, 1, 32);
      e->commit_and_wait();
      if (mode == 2) g.release(input);
      for (int i = 0; i < n * m; i++) {
        if (i < n * rows ? ref.as<float>()[i] != y.as<float>()[i] : !std::isnan(y.as<float>()[i]))
          throw std::runtime_error("T6 projection mismatch, mode " + std::to_string(mode) + ", rows " + std::to_string(rows));
      }
    }
    printf("T6 decode, MM32, transposed, MM64 and partial tile passed\n");
    for (auto b : {packed, unpacked, x, ref, y}) g.release(b);
    return;
  }
  throw std::runtime_error("No T6 fixture");
}

// A kernel benchmark with synthetic history, never an end-to-end speed result.
static void index_check(int len, int rows = 8) {
  auto& g = Gpu::get();
  auto kv = g.alloc(size_t(len) * 1280), q = g.alloc(rows * 512 * 4), w = g.alloc(rows * 4 * 4);
  auto scores = g.alloc(rows * len * 4), other = g.alloc(rows * len * 4), ids = g.alloc(rows * 2048 * 4);
  std::mt19937 rng(914);
  for (int j = 0; j < len; j++)
    for (int i = 0; i < 128; i++) kv.as<uint16_t>()[640 * j + 512 + i] = 0x3f00 + (rng() % 128);
  for (int i = 0; i < rows * 512; i++) q.as<float>()[i] = (int(rng() % 17) - 8) / 64.f;
  for (int i = 0; i < rows * 4; i++) w.as<float>()[i] = i < 4 ? 0.f : (int(rng() % 15) - 7) / 64.f;
  std::array<int, 2> shape{len - rows, len};
  auto bins = g.alloc(rows * 128 * 256 * 4), state = g.alloc(rows * 8), counts = g.alloc(rows * 1024 * 8),
       alt = g.alloc(rows * 2048 * 4);
  auto packed_keys = g.alloc(len * 256), packed_q = g.alloc(q.size);
  auto pack = g.begin();
  pack->use(g.pipeline("m5_pack_index"));
  pack->buf(0, kv);
  pack->buf(1, packed_keys);
  pack->val(2, 0);
  pack->dispatch(len / 8, 16, 1, 32);
  pack->use(g.pipeline("m5_pack_query"));
  pack->buf(0, q);
  pack->buf(1, packed_q);
  pack->val(2, 0);
  pack->dispatch(rows / 2, 16, 1, 32);
  pack->commit_and_wait();
  for (int mode = 0; mode < (len % 16 ? 6 : 9); mode++) {
    if (mode == 1 || mode >= 4) std::fill_n(other.as<uint32_t>(), rows * len, 0xdeadbeefu);
    auto kernel = g.pipeline(mode == 8   ? "m5_dual_index"
                             : mode == 7 ? "m5_packed_index"
                             : mode == 6 ? "m5_index_tile"
                             : mode == 0 ? "m5_index"
                             : mode == 1 ? "m5_index8"
                             : mode >= 4 ? "m5_index_short"
                                         : "m5_select");
    std::vector<double> times;
    for (int rep = 0; rep < 6; rep++) {
      auto e = g.begin();
      e->use(kernel);
      if (mode < 2 || mode >= 4) {
        e->buf(0, mode >= 8 ? packed_q : q);
        e->buf(1, w);
        e->buf(2, mode >= 7 ? packed_keys : kv);
        e->buf(3, mode ? other : scores);
        if (mode == 4 || mode == 5)
          e->val(4, std::array<int, 4>{len - rows, len, mode - 2, 0});
        else
          e->val(4, shape);
        e->dispatch(mode >= 6   ? len / 16
                    : mode >= 4 ? (len + 3) / 4
                                : len,
                    mode == 0                ? rows
                    : mode == 4 || mode == 5 ? 1
                                             : rows / 8,
                    1, 32);
      } else if (mode == 3) {
        mistral5::select_long(*e, len - rows, rows, scores, alt, bins, state, counts);
      } else {
        e->buf(0, scores);
        e->buf(1, ids);
        e->val(2, shape);
        e->dispatch(rows, 1, 1, 256);
      }
      e->commit_and_wait();
      if (rep) times.push_back(e->gpu_ms());
    }
    std::sort(times.begin(), times.end());
    if (mode == 1 || mode >= 4) {
      for (int row = 0; row < (mode == 4 || mode == 5 ? mode - 2 : rows); ++row)
        if (std::memcmp(scores.as<uint32_t>() + row * len, other.as<uint32_t>() + row * len,
                        (len - rows + row + 1) * 4))
          throw std::runtime_error("index score mismatch mode " + std::to_string(mode));
    }
    printf("index len=%d rows=%d mode=%d median_ms=%.4f\n", len, rows, mode, times[2]);
  }
  for (int row = 0; row < rows; row++) {
    int valid = len - rows + row + 1;
    auto src = scores.as<uint32_t>() + row * len;

    std::vector<int> expected(valid);
    std::iota(expected.begin(), expected.end(), 0);
    std::partial_sort(expected.begin(), expected.begin() + 2048, expected.end(),
                      [&](int a, int b) { return src[a] != src[b] ? src[a] > src[b] : a < b; });
    auto got = ids.as<int>() + 2048 * row;
    std::sort(expected.begin(), expected.begin() + 2048);
    if (std::memcmp(got, alt.as<int>() + 2048 * row, 2048 * 4)) throw std::runtime_error("parallel selection mismatch");
    std::sort(got, got + 2048);
    if (!std::equal(got, got + 2048, expected.begin())) throw std::runtime_error("sparse selection mismatch");
  }
  for (int batch : {1, 2, 3, 4}) {
    bool fork = batch == 4;
    int count = fork ? 3 : batch;
    int end = len - rows + count;
    std::fill_n(other.as<uint32_t>(), rows * len, 0xdeadbeefu);
    auto e = g.begin();
    e->use(g.pipeline("m5_index_verify"));
    e->buf(0, q);
    e->buf(1, w);
    e->buf(2, kv);
    e->buf(3, other);
    e->val(4, std::array<int, 4>{(len - rows) | (fork ? 1 << 30 : 0), end, fork ? 1 : count, 0});
    e->dispatch((end + 15) / 16, fork ? count : 1, 1, 32);
    e->commit_and_wait();
    for (int row = 0; row < count; row++) {
      int valid = len - rows + row + 1 - int(fork && row == 2);
      for (int key = 0; key < end; key++) {
        int slot = key + int(fork && row == 2 && key == valid - 1);
        auto expected = key < valid ? scores.as<uint32_t>()[row * len + slot] : 0xdeadbeefu;
        if (other.as<uint32_t>()[row * end + key] != expected) throw std::runtime_error("verify index mismatch");
      }
    }
  }
  for (auto b : {kv, q, w, scores, other, ids, bins, state, counts, alt, packed_keys, packed_q}) g.release(b);
}

static void attention_check() {
  auto& g = Gpu::get();
  auto kv = g.alloc(2048 * 1280), q = g.alloc(4608 * 4), tmp = g.alloc(256 * 260 * 16 * 4);
  auto ref = g.alloc(4096 * 4), y = g.alloc(4096 * 4), ids = g.alloc(2048 * 4);
  std::mt19937 rng(193);
  for (int j = 0; j < 2048 * 640; j++) kv.as<uint16_t>()[j] = (rng() % 2 ? 0x3e00 : 0xbe00) + (rng() % 128);
  for (int i = 0; i < 4608; i++) q.as<float>()[i] = (int(rng() % 17) - 8) / 16.f;
  for (int shards : {0, 8, 32, 64, 128, 256}) {
    auto pl = g.pipeline(shards ? "m5_split_attn" : "m5_attn"), merge = g.pipeline("m5_merge_attn");
    std::vector<double> times;
    for (int rep = 0; rep < 6; rep++) {
      auto e = g.begin();
      for (int iter = 0; iter < 16; iter++) {
        e->use(pl);
        e->buf(0, q);
        e->buf(1, kv);
        e->buf(2, ids);
        e->buf(3, shards ? tmp : ref);
        if (shards) {
          e->val(4, std::array<int, 2>{2047, shards});
          e->dispatch(16 * shards, 1, 1, 32);
          e->use(merge);
          e->buf(0, tmp);
          e->buf(1, y);
          e->val(2, shards);
        } else
          e->val(4, 2047);
        e->dispatch(16, 1, 1, 256);
      }
      e->commit_and_wait();
      if (rep) times.push_back(e->gpu_ms() / 16);
    }
    std::sort(times.begin(), times.end());
    int diff = 0;
    if (shards)
      for (int j = 0; j < 4096; j++) {
        float error = std::abs(y.as<float>()[j] - ref.as<float>()[j]);
        if (!(error <= 0.00025f)) throw std::runtime_error("attention mismatch");
        diff += error != 0;
      }
    if (shards) {
      auto bytes = size_t(shards) * 16 * 260 * 4;
      std::vector<char> expected(tmp.as<char>(), tmp.as<char>() + bytes);
      std::memset(tmp.ptr(), 0, bytes);
      auto e = g.begin();
      e->use(g.pipeline("m5_split_pair"));
      e->buf(0, q);
      e->buf(1, kv);
      e->buf(2, ids);
      e->buf(3, tmp);
      e->val(4, std::array<int, 2>{2047, shards});
      e->dispatch(8 * shards, 1, 1, 32);
      e->commit_and_wait();
      for (int i = 0; i < 16 * shards; i++)
        if (std::memcmp(expected.data() + i * 1040, tmp.as<char>() + i * 1040, 258 * 4))
          throw std::runtime_error("paired attention mismatch");
    }
    printf("attention shards=%d median_ms=%.4f differing=%d\n", shards, times[2], diff);
  }
  for (int heads : {2, 4}) {
    auto e = g.begin();
    e->use(g.pipeline(heads == 4 ? "m5_attn4" : "m5_attn2"));
    e->buf(0, q);
    e->buf(1, kv);
    e->buf(2, ids);
    e->buf(3, y);
    e->val(4, 2047);
    e->dispatch(16 / heads, 1, 1, 256);
    e->commit_and_wait();
    if (std::memcmp(y.ptr(), ref.ptr(), 4096 * 4)) throw std::runtime_error("grouped attention mismatch");
  }
  for (auto b : {kv, q, tmp, ref, y, ids}) g.release(b);
}

static void plain_check() {
  auto& g = Gpu::get();
  auto w = g.alloc(64 * 128 * 2), x = g.alloc(32 * 128 * 4), y = g.alloc(3 * 262144 * 4), ref = g.alloc(3 * 262144 * 4);
  auto tmp = g.alloc(64 * 128 * 4);
  auto scales = g.alloc(128 * 2), biases = g.alloc(128 * 2);
  for (int j = 0; j < 128; j++) {
    scales.as<uint16_t>()[j] = 0x3c00;
    biases.as<uint16_t>()[j] = 0xbf80;
  }
  for (int j = 0; j < 32 * 128; j++) x.as<float>()[j] = (j % 19 - 9) / 64.f;
  for (int affine : {0, 1}) {
    for (int j = 0; j < 64 * 128; j++) w.as<uint16_t>()[j] = affine ? j * 97 : 0x3e00 + j % 128;
    auto e = g.begin();
    e->use(g.pipeline(affine ? "m5_affine" : "m5_bf16"));
    e->buf(0, x);
    e->buf(1, w);
    if (affine) {
      e->buf(2, scales);
      e->buf(3, biases);
    }
    e->buf(affine ? 4 : 2, ref);
    e->val(affine ? 5 : 3, std::array<int, 2>{64, 128});
    e->dispatch(64, 32, 1, 32);
    e->use(g.pipeline("m5_expand_plain"));
    e->buf(0, w);
    e->buf(1, scales);
    e->buf(2, biases);
    e->buf(3, tmp);
    e->val(4, affine);
    e->dispatch(8, 1, 1, 256);
    e->use(g.pipeline("m5_stream_plain"));
    e->buf(0, tmp);
    e->buf(1, x);
    e->buf(2, y);
    e->val(3, std::array<int, 4>{64, 128, 32, 0});
    e->dispatch(2, 2, 1, 32);
    e->commit_and_wait();
    if (!std::equal(ref.as<float>(), ref.as<float>() + 32 * 64, y.as<float>()))
      throw std::runtime_error("expanded tile mismatch");
    for (int count : {24, 29, 32}) {
      std::fill_n(y.as<float>(), 32 * 64, NAN);
      auto tile = g.begin();
      tile->use(g.pipeline("m5_plain24"));
      tile->buf(0, tmp);
      tile->buf(1, x);
      tile->buf(2, y);
      tile->val(3, std::array<int, 4>{64, 128, count, 0});
      tile->dispatch(2, (count + 23) / 24, 1, 32);
      tile->commit_and_wait();
      for (int j = 0; j < 32 * 64; j++)
        if (j < count * 64 ? y.as<float>()[j] != ref.as<float>()[j] : !std::isnan(y.as<float>()[j]))
          throw std::runtime_error("plain24 tile mismatch");
    }
    e = g.begin();
    if (!affine) {
      e->use(g.pipeline("m5_bf_split"));
      e->buf(0, x);
      e->buf(1, w);
      e->buf(2, y);
      e->val(3, std::array<int, 2>{64, 128});
      e->dispatch(64, 32, 1, 256);
      e->commit_and_wait();
      if (!std::equal(ref.as<float>(), ref.as<float>() + 32 * 64, y.as<float>()))
        throw std::runtime_error("split reduction mismatch");
      e = g.begin();
    }
    e->use(g.pipeline("m5_plain_mm"));
    e->buf(0, x);
    e->buf(1, w);
    e->buf(2, scales);
    e->buf(3, biases);
    e->buf(4, y);
    e->val(5, std::array<int, 4>{64, 128, 32, affine});
    e->dispatch(2, 1, 1, 32);
    e->commit_and_wait();
    if (!std::equal(ref.as<float>(), ref.as<float>() + 32 * 64, y.as<float>()))
      throw std::runtime_error("plain tile mismatch");
    if (affine) {
      for (int rows : {2, 3}) {
        auto batch = g.begin();
        std::fill_n(y.as<float>(), 32 * 64, NAN);
        batch->use(g.pipeline(rows == 2 ? "m5_affine2" : "m5_affine3"));
        batch->buf(0, x);
        batch->buf(1, w);
        batch->buf(2, scales);
        batch->buf(3, biases);
        batch->buf(4, y);
        batch->val(5, std::array<int, 2>{64, 128});
        batch->dispatch(16, 1, 1, 32);
        batch->commit_and_wait();
        if (std::memcmp(y.ptr(), ref.ptr(), rows * 64 * 4)) throw std::runtime_error("batched affine mismatch");
      }
      for (int rows : {1, 2, 3}) {
        auto check = g.begin();
        std::fill_n(y.as<float>(), 3 * 262144, NAN);
        for (int variant : {0, 1}) {
          check->use(g.pipeline(!variant    ? "m5_affine"
                                : rows == 1 ? "m5_vocab1"
                                : rows == 2 ? "m5_vocab2"
                                            : "m5_vocab3"));
          check->buf(0, x);
          check->buf(1, w);
          check->buf(2, scales);
          check->buf(3, biases);
          check->buf(4, variant ? y : ref);
          check->val(5, std::array<int, 2>{262144, 128});
          check->dispatch(variant ? (rows == 1 ? 16 : 8) : 64, variant ? 1 : rows, 1, 32);
        }
        check->commit_and_wait();
        for (int r = 0; r < rows; r++)
          if (!std::equal(ref.as<float>() + 262144 * r, ref.as<float>() + 262144 * r + 64, y.as<float>() + 262144 * r))
            throw std::runtime_error("vocabulary projection mismatch");
      }
    }
  }
  for (auto b : {w, x, y, ref, scales, biases, tmp}) g.release(b);
}

static void recurrent_check() {
  auto& g = Gpu::get();
  constexpr int rows = 65;
  auto x = g.alloc(rows * 16896 * 4), gates = g.alloc(rows * 96 * 4), a = g.alloc(24 * 4), dt = g.alloc(24 * 4);
  auto norms = g.alloc(rows * 24 * 4), state = g.alloc(1536 * 128 * 4), baseline = g.alloc(state.size);
  auto out = g.alloc(rows * 1536 * 4), ref = g.alloc(out.size);
  std::mt19937 rng(4242);
  for (int pos : {0, rows}) {
    for (auto b : {x, gates, a, dt})
      for (size_t i = 0; i < b.size / 4; i++) b.as<float>()[i] = (int(rng() % 513) - 256) / 256.f;
    auto e = g.begin();
    auto bind = [&](const char* name, std::initializer_list<Buffer> bs) {
      e->use(g.pipeline(name));
      int slot = 0;
      for (auto b : bs) e->buf(slot++, b);
      e->val(slot, std::array<int, 2>{rows, pos});
    };
    bind("m5_gdp", {x, gates, a, dt, baseline, ref});
    e->dispatch(1536, 1, 1, 32);
    bind("m5_prepare", {x, gates, a, dt, norms});
    e->dispatch(24, rows, 1, 32);
    bind("m5_recur", {x, gates, norms, state, out});
    e->dispatch(1536, 1, 1, 32);
    e->commit_and_wait();
    for (auto [lhs, rhs] : {std::pair{baseline, state}, std::pair{ref, out}}) {
      float diff = 0;
      for (size_t i = 0; i < lhs.size / 4; i++) {
        float err = std::abs(lhs.as<float>()[i] - rhs.as<float>()[i]);
        if (!std::isfinite(err)) throw std::runtime_error("nonfinite recurrent result");
        diff = std::max(diff, err);
      }
      printf("recurrent pos=%d max_error=%g\n", pos, diff);
      if (diff > 1e-5f) throw std::runtime_error("recurrent state or output mismatch");
    }
  }
  for (auto b : {x, gates, a, dt, norms, state, baseline, out, ref}) g.release(b);
}

static void transform_check() {
  auto& g = Gpu::get();
  std::mt19937 rng(44);
  for (int width : {256, 512, 1024, 4096}) {
    int k = width * 3, rows = 10;
    auto x = g.alloc(rows * k * 4), y = g.alloc(x.size), ref = g.alloc(x.size), ids = g.alloc(rows * 4),
         signs = g.alloc(rows * k / 8);
    for (int i = 0; i < rows * k; i++) x.as<float>()[i] = (int(rng() % 4097) - 2048) / 2048.f;
    for (int i = 0; i < rows * k / 32; i++) signs.as<unsigned>()[i] = rng();
    for (int i = 0; i < rows; i++) ids.as<int>()[i] = rows - 1 - i;
    for (int wide = 0; wide <= (width != 256); wide++)
      for (int mode = 0; mode < 3; mode++)
        for (int layout : {0, -1, rows}) {
          auto e = g.begin();
          for (int fast : {0, 1}) {
            e->use(g.pipeline(fast ? (wide ? "m5_wide" : "m5_fht") + std::to_string(width) : "m5_in"));
            e->buf(0, x);
            e->buf(1, signs);
            e->buf(2, fast ? y : ref);
            e->buf(3, ids);
            e->val(4, std::array<int, 4>{k, width, mode, layout});
            e->dispatch(3, rows, 1, wide && fast ? (width == 1024 ? 1024 : 512) : 256);
          }
          e->commit_and_wait();
          if (std::memcmp(y.ptr(), ref.ptr(), rows * k * (layout ? 2 : 4)))
            throw std::runtime_error("transform mismatch");
        }
    for (auto b : {x, y, ref, ids, signs}) g.release(b);
  }
  printf("Hadamard transforms passed for 4 widths and 3 layouts\n");
}

static void race_check() {
  auto& g = Gpu::get();
  constexpr int vocab = 262144, trials = 2048;
  auto logits = g.alloc(vocab * 4), partial = g.alloc(8192 * 8), samples = g.alloc(trials * 4);
  std::fill_n(logits.as<float>(), vocab, -INFINITY);
  logits.as<float>()[0] = std::log(0.1f);
  logits.as<float>()[65536] = std::log(0.3f);
  logits.as<float>()[vocab - 1] = std::log(0.6f);
  auto race = g.pipeline("m5_race"), peak = g.pipeline("m5_argmax");
  for (int base = 0; base < trials; base += 128) {
    auto e = g.begin();
    for (int i = base; i < base + 128; i++) {
      e->use(race);
      e->buf(0, logits);
      e->buf(1, partial);
      e->val(2, std::array<uint32_t, 4>{311u, uint32_t(i), 0x3f800000u, 0u});
      e->dispatch(8192, 1, 1, 32);
      e->use(peak);
      e->buf(0, partial);
      e->buf(1, samples);
      e->val(2, i);
      e->dispatch(1, 1, 1, 1024);
    }
    e->commit_and_wait();
  }
  int counts[3] = {};
  for (int i = 0; i < trials; i++) {
    int t = samples.as<int>()[i];
    if (t != 0 && t != 65536 && t != vocab - 1) throw std::runtime_error("masked token in race");
    ++counts[t == 0 ? 0 : t == 65536 ? 1 : 2];
  }
  const double target[] = {0.1, 0.3, 0.6};
  for (int i = 0; i < 3; i++)
    if (std::abs(double(counts[i]) / trials - target[i]) > 0.05)
      throw std::runtime_error("unexpected race frequencies");
  printf("race samples %d %d %d\n", counts[0], counts[1], counts[2]);
  for (auto b : {logits, partial, samples}) g.release(b);
}

static void draft_check() {
  auto& g = Gpu::get();
  // One nonzero activation per row exercises all E2M1 nibbles, both
  // signs, the E8M0 exponent and reverse expert routing independently.
  constexpr int k = 4096, n = 16, experts = 10;
  auto x = g.alloc(experts * k * 4), w = g.alloc(experts * n * k / 2), scales = g.alloc(experts * n * k / 32);
  auto ids = g.alloc(experts * 4), y = g.alloc(experts * n * 4);
  std::fill_n(x.as<float>(), experts * k, 0.f);
  for (int j = 0; j < experts; j++) {
    ids.as<int>()[j] = experts - 1 - j;
    x.as<float>()[j * k + 33 * j] = 1;
    for (int r = 0; r < n; r++) {
      int row = j * n + r;
      std::fill_n(w.as<uint8_t>() + row * (k / 2), k / 2, 17 * r);
      std::fill_n(scales.as<uint8_t>() + row * (k / 32), k / 32, 126 + j % 3);
    }
  }
  auto e = g.begin();
  e->use(g.pipeline("m5_mx"));
  e->buf(0, x);
  e->buf(1, w);
  e->buf(2, scales);
  e->buf(3, ids);
  e->buf(4, y);
  e->val(5, std::array<int, 2>{n, k});
  e->dispatch(n, experts, 1, 32);
  e->commit_and_wait();
  const float expected[] = {0, .5, 1, 1.5, 2, 3, 4, 6};
  for (int j = 0; j < experts; j++)
    for (int r = 0; r < n; r++) {
      float v = std::ldexp(expected[r % 8], (experts - 1 - j) % 3 - 1);
      if (y.as<float>()[j * n + r] != (r < 8 ? v : -v)) throw std::runtime_error("MXFP4 decoding mismatch");
    }
  for (auto b : {x, w, scales, ids, y}) g.release(b);
  auto logits = g.alloc(262144 * 4), tokens = g.alloc(16);
  std::fill_n(logits.as<float>(), 262144, -1.f);
  logits.as<float>()[42000] = logits.as<float>()[222222] = 3.f;
  auto op = g.begin();
  auto tmp = g.alloc(8192 * 8), confidence = g.alloc(4);
  op->use(g.pipeline("m5_peak"));
  op->buf(0, logits);
  op->buf(1, tmp);
  op->val(2, 0);
  op->dispatch(8192, 1, 1, 32);
  op->use(g.pipeline("m5_argmax"));
  op->buf(0, tmp);
  op->buf(1, tokens);
  op->val(2, 1);
  op->dispatch(1, 1, 1, 1024);
  op->use(g.pipeline("m5_mass"));
  op->buf(0, logits);
  op->buf(1, tokens);
  op->buf(2, tmp);
  op->val(3, 1);
  op->dispatch(1024, 1, 1, 256);
  op->use(g.pipeline("m5_confidence"));
  op->buf(0, tmp);
  op->buf(1, confidence);
  op->val(2, 0);
  op->dispatch(1, 1, 1, 1024);
  op->commit_and_wait();
  float expectedMass = 1.f / (2.f + 262142.f * std::exp(-4.f));
  if (!(std::abs(confidence.as<float>()[0] - expectedMass) < 1.e-8f))
    throw std::runtime_error("draft probability mismatch");
  g.release(tmp);
  g.release(confidence);
  if (tokens.as<int>()[1] != 42000) throw std::runtime_error("draft argmax tie mismatch");
  g.release(logits);
  g.release(tokens);
  printf("MXFP4 and draft argmax passed\n");
}

int main(int argc, char** argv) try {
  if (argc != 2 && argc != 3) return 2;
  SafetensorsIndex idx(argv[1]);
  auto all = mistral5::routed_projections(idx);
  printf("Validated %zu routed projections\n", all.size());
  if (argc == 3 && std::string(argv[2]) != "--short") return std::string(argv[2]) == "--inspect" ? 0 : 2;
  bench::GpuLock lock;
  if (!bench::GpuLock::held_by_caller() && !lock.acquire()) throw std::runtime_error("cannot acquire GPU lock");
  compile_mistral5_kernels();
  draft_check();
  race_check();
  transform_check();
  recurrent_check();
  plain_check();
  for (int bits : {5, 6})
    for (int k : {768, 4096}) {
      auto it = std::find_if(all.begin(), all.end(), [&](auto& d) { return d.bits2 == bits && d.k == k; });
      if (it == all.end()) throw std::runtime_error("Missing expert fixture");
      expert_check(idx, *it);
      measure(idx, *it);
    }
  dense_check(idx);
  attention_check();
  {
    auto& gpu = Gpu::get();
    constexpr int vocab = 262144, rows = 3;
    auto logits = gpu.alloc(vocab * rows * sizeof(float));
    auto scratch = gpu.alloc(256 * rows * sizeof(float));
    std::vector<float> expected(vocab * rows);
    for (int r = 0; r < rows; ++r) {
      auto* row = logits.as<float>() + r * vocab;
      for (int i = 0; i < vocab; ++i) row[i] = i % 37 == 0 ? -INFINITY : float(i % 17) / 16.f;
      row[17 + r * 1024] = 4.f + r;
      row[vocab - 1] = 3.f + r;
      if (r == 2) row[0] = 6.f;
      float limit = *std::max_element(row, row + vocab) - 1.f;
      for (int i = 0; i < vocab; ++i) expected[r * vocab + i] = row[i] < limit ? -INFINITY : row[i];
    }
    auto e = gpu.begin();
    nano_min_p(*e, logits, scratch, rows, -1.f);
    e->commit_and_wait();
    if (!std::equal(expected.begin(), expected.end(), logits.as<float>()))
      throw std::runtime_error("relative logit cutoff mismatch");
    gpu.release(scratch);
    gpu.release(logits);
  }
  index_check(4096);
  index_check(4128, 24);
  index_check(4101);
  if (argc == 2)
    for (int len : {32768, 400000, 524288}) index_check(len);
  return 0;
} catch (const std::exception& e) {
  fprintf(stderr, "%s\n", e.what());
  return 1;
}
