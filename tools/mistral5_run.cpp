#include "bench/bench.h"
#include "model/mistral5.h"
#include "tokenizer/tokenizer.h"
#include <chrono>
#include <cstdio>
#include <iostream>
#include <cmath>
#include <cstring>

using namespace ni;
int main(int argc, char** argv) try {
  if (argc < 2) return 2;
  std::string path = argv[1];
  Tokenizer tok;
  tok.load(path + "/tokenizer.json");
  bool mtp = argc == 4 && std::string(argv[3]) == "--mtp";
  bench::GpuLock lock;
  if (!bench::GpuLock::held_by_caller() && !lock.acquire()) throw std::runtime_error("cannot acquire GPU lock");
  Mistral5 m(path, mtp);
  int limit = argc > 2 ? std::stoi(argv[2]) : 32;
  auto s = m.new_seq(524288, 4096);
  Buffer trace;
  const bool ranks = mtp && getenv("NI_M5_RANKS") && !getenv("NI_M5_RACE");
  if (ranks) trace = Gpu::get().alloc(m.vocab() * sizeof(float));
  auto shadow = mtp && getenv("NI_M5_CHECK_STATE") ? m.new_seq(524288, 4096) : nullptr;
  std::string msg;
  while (std::getline(std::cin, msg)) {
    auto t =
        tok.encode(msg.starts_with("<s>")
                       ? msg
                       : "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"low\"}[/MODEL_SETTINGS][INST]" + msg + "[/INST]");
    int n = int(t.size());
    if (limit < 1 || n < 1 || n > s->limit - limit || !m.reserve(*s, n + limit)) return 3;
    std::copy(t.begin(), t.end(), s->tokens());
    SamplingParams sp{1.f, 1.f, 0, 311};
    if (getenv("NI_M5_MINP")) sp.min_p = 0.005f;
    int base = 0, history = getenv("NI_M5_HISTORY") ? std::max(0, atoi(getenv("NI_M5_HISTORY"))) : m.prefill_chunk();
    if (m.sparsity) std::memset(m.sparsity.ptr(), 0, m.sparsity.size);
    auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < n; i += m.prefill_chunk()) {
      auto e = Gpu::get().begin();
      int rows = std::min(n - i, m.prefill_chunk());
      m.encode_prefill(*e, *s, i, rows, sp, 0, i + rows == n);
      if (mtp && i + rows == n) {
        base = m.warm(*e, *s, n, rows, history);
      }
      e->commit_and_wait();
    }
    if (m.sparsity)
      for (int j = 0; j < 6; j++) {
        unsigned long long p[4] = {};
        for (int b = 0; b < 256; b++)
          for (int t = 0; t < 4; t++) p[t] += m.sparsity.as<uint32_t>()[b * 24 + j * 4 + t];
        fprintf(stderr, "zeros[%d]=%llu blocks=%llu rows=%llu total=%llu\n", j, p[0], p[1], p[2], p[3]);
      }
    auto first = std::chrono::steady_clock::now();
    if (getenv("NI_PROFILE")) Encoder::profile_report(n);
    const float* p = m.logits().as<float>();
    if (!std::isfinite(*std::max_element(p, p + m.vocab())) ||
        !std::all_of(p, p + m.vocab(), [&](float v) { return std::isfinite(v) || (sp.min_p > 0 && v == -INFINITY); }))
      throw std::runtime_error("nonfinite logits");
    auto best = std::max_element(p, p + m.vocab());
    fprintf(stderr, "prompt=%d best=%td max=%.4f\n", n, best - p, *best);
    // Opt-in diagnostic stream for comparisons using exactly the same input IDs.
    if (argc == 4 && std::string(argv[3]) == "--compare") {
      std::cout.write(reinterpret_cast<const char*>(&n), sizeof(n));
      std::cout.write(reinterpret_cast<const char*>(s->tokens()), n * sizeof(int));
      std::cout.write(reinterpret_cast<const char*>(p), m.vocab() * sizeof(float));
      continue;
    }
    if (shadow) {
      if (!m.reserve(*shadow, n + limit)) return 3;
      std::copy_n(s->tokens(), n + 1, shadow->tokens());
      for (int j = 0; j < 32; ++j) {
        std::memcpy(shadow->rec[j].ptr(), s->rec[j].ptr(), s->rec[j].size);
        std::memcpy(shadow->conv[j].ptr(), s->conv[j].ptr(), s->conv[j].size);
      }
      for (int j = 0; j < 8; ++j) std::memcpy(shadow->kc[j].ptr(), s->kc[j].ptr(), size_t(n) * 1280);
    }
    int outcomes[3] = {}, forks[3] = {}, singles = 0;
    int cycles = 0, top1 = 0, second = 0, third = 0;
    int len = 1, previous = 1, hits = 0, tries = 0;
    while (len < limit && s->tokens()[n + len - 1] != 2) {
      if (mtp && len + 2 <= limit) {
        int depth = std::min(m.depth(), limit - len - 1);
        previous = m.verify(*s, n + len - 1, sp, len, previous, base, depth, ranks ? &trace : nullptr);
        if (shadow) {
          const int pos = n + len - 1;
          auto serial = Gpu::get().begin();
          for (int j = 0; j < previous; ++j) m.encode_step(*serial, *shadow, pos + j, sp, len + j);
          serial->commit_and_wait();
          auto check = [&](bool ok, const char* field, int layer) {
            if (!ok)
              throw std::runtime_error(std::string(field) + " mismatch at " + std::to_string(pos) + " layer " +
                                       std::to_string(layer) + " accepted " + std::to_string(previous - 1) +
                                       (m.forked() ? (m.took_second() ? " second" : " fork") : " chain"));
          };
          for (int j = 0; j < previous; ++j)
            check(shadow->tokens()[pos + j + 1] == s->tokens()[pos + j + 1], "token", j);
          for (int j = 0; j < 32; ++j) {
            check(!std::memcmp(shadow->conv[j].ptr(), s->conv[j].ptr(), s->conv[j].size), "conv", j);
            check(!std::memcmp(shadow->rec[j].ptr(), s->rec[j].ptr(), s->rec[j].size), "GDP", j);
          }
          for (int j = 0; j < 8; ++j)
            check(!std::memcmp(shadow->kc[j].as<char>() + size_t(pos) * 1280, s->kc[j].as<char>() + size_t(pos) * 1280,
                               size_t(previous) * 1280),
                  "KV", j);
        }
        if (ranks) {
          const int target = s->tokens()[n + len];
          auto x = trace.as<float>();
          int rank = 1;
          for (int j = 0; j < m.vocab() && rank <= 3; ++j)
            rank += x[j] > x[target] || (x[j] == x[target] && j < target);
          if ((rank == 1) != (target == m.proposal())) throw std::runtime_error("draft rank mismatch");
          ++cycles;
          if (target == 2) rank = 0;  // EOS ends the cycle even when the draft predicts it.
          top1 += rank == 1;
          second += rank == 2;
          third += rank == 3;
        }
        if (m.forked())
          ++forks[m.took_second() ? 2 : previous - 1];
        else if (m.proposals() == 2)
          outcomes[previous - 1]++;
        else
          ++singles;
        hits += previous - 1;
        tries += m.proposals();
        len += previous;
        continue;
      }
      auto e = Gpu::get().begin();
      m.encode_step(*e, *s, n + len - 1, sp, len);
      e->commit_and_wait();
      ++len;
    }
    auto stop = std::chrono::steady_clock::now();
    if (ranks) fprintf(stderr, "cycles=%d first=%d second=%d third=%d\n", cycles, top1, second, third);
    if (mtp) fprintf(stderr, "singles=%d forks=%d,%d,%d\n", singles, forks[0], forks[1], forks[2]);
    if (m.depth() == 2) fprintf(stderr, "triples=%d,%d,%d\n", outcomes[0], outcomes[1], outcomes[2]);
    if (mtp) fprintf(stderr, "accepted=%d proposed=%d\n", hits, tries);
    if ((ranks || shadow) && !getenv("NI_M5_IDS")) continue;
    if (getenv("NI_M5_IDS")) {
      std::cout.write(reinterpret_cast<const char*>(s->tokens() + n), len * 4);
      continue;
    }
    if (getenv("NI_PROFILE") && len > 1) Encoder::profile_report(len - 1);
    printf("tokens=%d PP=%.2f TG=%.2f\n", len, n / std::chrono::duration<double>(first - start).count(),
           (len - 1) / std::chrono::duration<double>(stop - first).count());
    std::cout << tok.decode(std::vector<int>(s->tokens() + n, s->tokens() + n + len)) << std::endl;
  }
} catch (const std::exception& e) {
  fprintf(stderr, "%s\n", e.what());
  return 1;
}
