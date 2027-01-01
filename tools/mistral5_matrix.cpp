#include "model/mistral5_kernels.h"
#include "bench/bench.h"
#include "metal/gpu.h"
#include <algorithm>
#include <array>
#include <cstdio>
#include <cmath>
#include <random>
#include <stdexcept>
using namespace ni;

static void dense(int n, int k, int m) {
  auto& gpu = Gpu::get();
  auto w = gpu.alloc(n * k), x = gpu.alloc(m * k * 4), y = gpu.alloc(m * n * 4), ref = gpu.alloc(m * n * 4);
  auto fp = gpu.alloc(n * k * 2), inputs = gpu.alloc(((m + 31) / 32) * 32 * k * 2);
  std::mt19937 rng(123);
  for (int i = 0; i < n * k; i++) w.as<unsigned char>()[i] = rng() % 226;
  for (int i = 0; i < m * k; i++) x.as<float>()[i] = (int(rng() % 17) - 8) / 64.f;
  for (int i = 0; i < n * k; i++) fp.as<_Float16>()[i] = float(w.as<unsigned char>()[i]) - 112.5f;
  for (int i = 0; i < m * k; i++) inputs.as<_Float16>()[i] = x.as<float>()[i] / 64.f;
  auto tiled = gpu.alloc(n * k);
  {
    auto e = gpu.begin();
    e->use(gpu.pipeline("m5_tile_weights"));
    e->buf(0, w);
    e->buf(1, tiled);
    e->val(2, std::array<int, 2>{n, k});
    e->dispatch(n / 32, k / 64, 1, 32);
    e->commit_and_wait();
    printf("tile %.4f ms\n", e->gpu_ms());
  }
  for (const std::string name :
       {"m5_dense_mm", "m5_mm16k", "m5_s220", "m5_s221", "m5_s420", "m5_s421", "m5_s440", "m5_s441", "m5_s442"}) {
    bool stream = name.starts_with("m5_s");
    int nx = stream ? 8 * (name[4] - '0') : 32, ny = stream ? 8 * (name[5] - '0') : 32;
    auto pl = gpu.pipeline(name);
    auto dest = name == "m5_dense_mm" ? ref : y;
    std::fill_n(dest.as<float>(), n * m, NAN);
    std::vector<double> times;
    for (int rep = 0; rep < 6; rep++) {
      auto e = gpu.begin();
      e->use(pl);
      e->buf(0, name == "m5_s442" ? tiled : stream && name.back() == '1' ? fp : w);
      e->buf(1, stream ? inputs : x);
      e->buf(2, dest);
      e->val(3, std::array<int, 4>{n, k, m, 0});
      e->dispatch(n / nx, m / ny, 1, 32);
      e->commit_and_wait();
      if (rep)
        times.push_back(e->gpu_ms());
      else if (!std::equal(ref.as<float>(), ref.as<float>() + n * m, dest.as<float>()))
        throw std::runtime_error(name + " mismatch");
    }
    std::sort(times.begin(), times.end());
    printf("%dx%dx%d %s %.4f ms %.2f TFLOPS\n", n, k, m, name.c_str(), times[2], 2. * n * k * m / 1e9 / times[2]);
  }
  for (auto b : {w, x, y, ref, fp, inputs, tiled}) gpu.release(b);
}

static void experts(int n, int k, int bits) {
  constexpr int experts = 128, slots = 2560;
  auto& g = Gpu::get();
  auto w = g.alloc(size_t(n) * k * experts * bits / 80), x = g.alloc(slots * k * 4);
  auto y = g.alloc(slots * n * 4), ref = g.alloc(slots * n * 4);
  auto ids = g.alloc(slots * 4), list = g.alloc(128 * slots), args = g.alloc(24 + 4 * slots);
  std::mt19937 rng(31);
  for (size_t i = 0; i < w.size / 4; i++) w.as<unsigned>()[i] = rng();
  for (int i = 0; i < slots * k; i++) x.as<float>()[i] = (int(rng() % 3) - 1) / 64.f;
  for (int i = 0; i < slots; i++) ids.as<int>()[i] = rng() % (i % 2 ? experts : experts / 4);
  for (std::string prefix : {"m5_g16_", "m5_duo16_", "m5_align16_", "m5_align32_", "m5_center16_", "m5_center32_"}) {
    int width = prefix.ends_with("32_") ? 32 : 16;
    auto pl = g.pipeline(prefix + std::to_string(bits));
    auto dest = prefix == "m5_g16_" ? ref : y;
    std::fill_n(dest.as<float>(), n * slots, NAN);
    std::vector<double> times;
    for (int rep = 0; rep < 6; rep++) {
      auto e = g.begin();
      e->use(g.pipeline("m5_group_list"));
      e->buf(0, ids);
      e->buf(1, list);
      e->buf(2, args);
      e->val(3, std::array<int, 2>{slots, width});
      e->dispatch(1, 1, 1, 512);
      e->use(pl);
      e->buf(0, w);
      e->buf(1, x);
      e->buf(2, dest);
      e->buf(3, ids);
      e->buf(4, list);
      e->val(5, std::array<int, 2>{n, k});
      e->dispatch_indirect(args, n == 4096 ? 0 : 12, prefix == "m5_g16_" ? 32 : 64);
      e->commit_and_wait();
      if (rep)
        times.push_back(e->gpu_ms());
      else if (!std::equal(ref.as<float>(), ref.as<float>() + n * slots, dest.as<float>()))
        throw std::runtime_error(prefix + " mismatch");
    }
    std::sort(times.begin(), times.end());
    printf("%dx%d %s%d %.4f ms\n", n, k, prefix.c_str(), bits, times[2]);
  }
  for (auto b : {w, x, y, ref, ids, list, args}) g.release(b);
}

static void arithmetic() {
  constexpr int groups = 8192, loops = 1024;
  auto& g = Gpu::get();
  auto x = g.alloc(groups * 512 * 2), y = g.alloc(groups * 1024 * 4);
  for (int j = 0; j < groups; j++)
    for (int i = 0; i < 8; i++) std::fill_n(x.as<_Float16>() + j * 512 + i * 64, 64, float(i + 1) / 32.f);
  for (std::string name :
       {"m5_reg_h1", "m5_reg_h2", "m5_reg_h3", "m5_reg_h4", "m5_reg_f1", "m5_reg_f2", "m5_reg_f3", "m5_reg_f4"}) {
    int m = name.back() - '0';
    auto kernel = g.pipeline(name);
    std::vector<double> times;
    for (int rep = 0; rep < 10; rep++) {
      auto e = g.begin();
      e->use(kernel);
      e->buf(0, x);
      e->buf(1, y);
      e->val(2, loops);
      e->dispatch(groups, 1, 1, 32);
      e->commit_and_wait();
      if (rep)
        times.push_back(e->gpu_ms());
      else
        for (int i = 0; i < groups * m * 4 * 64; i++) {
          float expected = 8.f * loops * (1 + i / 256 % m) * (5 + i / 64 % 4) / 1024.f;
          if (y.as<float>()[i] != expected) throw std::runtime_error(name + " product mismatch");
        }
    }
    std::sort(times.begin(), times.end());
    double work = double(groups) * loops * m * 4 * 8 * 8 * 8 * 2;
    printf("%s median %.3f ms %.3f TFLOPS best %.3f TFLOPS\n", name.c_str(), times[4], work / times[4] / 1e9,
           work / times.front() / 1e9);
  }
  g.release(x);
  g.release(y);
}

int main(int argc, char** argv) try {
  bench::GpuLock lock;
  if (!bench::GpuLock::held_by_caller() && !lock.acquire()) throw std::runtime_error("cannot acquire GPU lock");
  compile_mistral5_kernels();
  if (argc == 2 && std::string(argv[1]) == "--arithmetic") {
    arithmetic();
    return 0;
  }

  for (int b : {25, 30}) {
    experts(4096, 768, b);
    experts(768, 4096, b);
  }
  if (argc == 2 && std::string(argv[1]) == "--experts") return 0;
  dense(18432, 3072, 1024);
  dense(4096, 3072, 1024);

  dense(768, 3072, 1024);
} catch (const std::exception& e) {
  fprintf(stderr, "%s\n", e.what());
  return 1;
}
