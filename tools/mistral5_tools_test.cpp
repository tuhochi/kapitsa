// Exercise the real GPU mask with deliberately hostile logits. No model weights required.
#include "bench/bench.h"
#include "model/mistral5_kernels.h"
#include "model/mistral5_tools.h"
#include "model/sampler.h"
#include <cmath>
#include <iostream>

using namespace ni;
using namespace ni::mistral5;

int main(int argc, char** argv) try {
  if (argc != 2) return 2;
  Tokenizer tok;
  tok.load(std::string(argv[1]) + "/tokenizer.json");
  auto require = [](bool ok, const char* msg) {
    if (!ok) throw std::runtime_error(msg);
  };
  for (auto bad : {"", "[ARGS]", "read[TOOL_CALLS]", "a[/THINK]"}) {
    bool rejected = false;
    try {
      tool_table(tok, {bad}, 7, false);
    } catch (const std::invalid_argument&) {
      rejected = true;
    }
    require(rejected, "unsafe tool declaration");
  }
  const int open = tok.find("[TOOL_CALLS]"), args = tok.find("[ARGS]");
  const int think = tok.find("[THINK]"), close = tok.find("[/THINK]");
  const auto read = tok.encode("read"), file = tok.encode("read_file"), write = tok.encode("write_stdin");
  require(read.size() == 1 && file.size() > 1 && file.front() == read.front() && write.size() > 1,
          "test needs distinct names sharing a prefix");
  bench::GpuLock lock;
  if (!bench::GpuLock::held_by_caller() && !lock.acquire()) throw std::runtime_error("cannot acquire GPU lock");
  compile_mistral5_kernels();
  auto& g = Gpu::get();
  constexpr int vocab = 262144;
  Buffer logits = g.alloc(vocab * 3 * sizeof(float));
  Seq s;
  s.tok = g.alloc(512 * sizeof(int));
  auto init = [&](std::vector<std::string> names, bool thinking = false) {
    set_tools(s, tool_table(tok, names, 7, thinking));
  };
  auto run = [&](int pos, std::vector<int> ids, bool siblings = false) {
    std::copy(ids.begin(), ids.end(), s.tokens() + pos);
    std::fill_n(logits.as<float>(), vocab * ids.size(), 11.f);
    auto e = g.begin();
    mask_tools(*e, s, logits, pos, int(ids.size()), siblings);
    e->commit_and_wait();
  };
  auto allowed = [&](int row, int id) { return logits.as<float>()[row * vocab + id] == 11.f; };
  auto exact = [&](int row, std::vector<int> ids) {
    for (int id = 0; id < vocab; ++id) {
      bool keep = std::find(ids.begin(), ids.end(), id) != ids.end();
      float score = logits.as<float>()[row * vocab + id];
      require(keep ? score == 11.f : score == -INFINITY, "wrong allowed set");
    }
  };

  init({"read", "read_file", "read"});
  run(6, {open});  // prompt suffix is not a generated opener
  require(allowed(0, open) && !allowed(0, args), "first sample");
  run(7, {open, read[0], args});
  exact(0, {read[0]});
  exact(1, {args, file[1]});
  require(!allowed(2, args) && !allowed(2, think) && allowed(2, open), "argument framing");
  // Reject both draft rows. The target's first correction replaces the first proposal.
  run(8, {read[0], file[1]});
  exact(0, {args, file[1]});
  for (size_t j = 1; j < file.size(); ++j) {
    run(8 + int(j), {file[j]});
    exact(0, {j + 1 == file.size() ? args : file[j + 1]});
  }
  init({"read", "write_stdin"});
  run(6, {0});
  run(7, {open, write.front(), read.front()}, true);
  exact(0, {read.front(), write.front()});
  exact(1, {write[1]});
  exact(2, {args});
  keep_sibling(s, 7);
  run(9, {args, open, read.front()});
  require(!allowed(0, args), "sibling state");
  exact(1, {read.front(), write.front()});
  exact(2, {args});
  run(12, {args, args});
  require(logits.as<float>()[vocab + 2] == 0.f && !allowed(1, args), "rejected path needs finite EOS");
  run(13, {open});
  exact(0, {read.front(), write.front()});

  init({"read"}, true);
  run(6, {0});
  require(!allowed(0, open) && !allowed(0, args), "reasoning at prompt boundary");
  run(7, {close, think, close});
  require(allowed(0, open) && !allowed(1, open) && allowed(2, open), "reasoning transitions");
  for (int pos = 10; pos < 40; ++pos) {
    run(pos, {read[0]});
    require(!allowed(0, args) && allowed(0, open), "orphan after text or ring wrap");
  }
  init({});
  run(6, {0});
  require(!allowed(0, open) && !allowed(0, args), "stale tools after slot reuse");
  init({"write_stdin"});
  run(6, {0});
  run(7, {open});
  exact(0, {write[0]});
  for (size_t j = 0; j < write.size(); ++j) {
    run(8 + int(j), {write[j]});
    exact(0, {j + 1 == write.size() ? args : write[j + 1]});
  }
  std::cout << "Mistral tool masks passed: serial, MTP, siblings, rollback, reasoning, slot reuse\n";
  // Force the invalid token to be the unambiguous winner before masking.
  Buffer prob = g.alloc(16), scratch = g.alloc(65536);
  auto force = [&](int pos, int input, int bad, int good, float temp) {
    s.tokens()[pos] = input;
    float* f = logits.as<float>();
    std::fill_n(f, vocab, -10.f);
    f[bad] = 1000.f;
    f[good] = 100.f;
    auto e = g.begin();
    mask_tools(*e, s, logits, pos, 1, false);
    if (temp == 0) greedy(*e, logits, scratch, s.tok, pos + 1, 1);
    else enc_sample_full(*e, logits, vocab, s.tok, pos + 1, prob, SamplingParams{temp, 1.f, 0, 123}, 1);
    e->commit_and_wait();
    require(f[bad] == -INFINITY && f[good] == 100.f, "mask did not preserve the requested alternative");
    if (s.tokens()[pos + 1] != good) {
      std::cerr << "position " << pos << " temperature " << temp << " expected " << good
                << " got " << s.tokens()[pos + 1] << '\n';
      throw std::runtime_error("invalid token won sampling");
    }
  };
  for (float temp : {0.f, 1.f}) {
    init({"read"});
    force(6, open, args, open, temp);
    force(7, open, write.front(), read.front(), temp);
    force(8, read.front(), file[1], args, temp);
    force(9, args, args, read.front(), temp);
  }
  std::cout << "Forced invalid logits rejected by greedy and sampled decoding\n";

  // A GPU dispatch microbenchmark, not model throughput. Repeat the same
  // position to keep the input state fixed across all command buffers.
  for (int rows : {1, 3}) {
    for (int id : {read.front(), open}) {
      init({"read", "write_stdin"});
      run(6, {0});
      s.tokens()[7] = id;
      s.tokens()[8] = read.front();
      s.tokens()[9] = id == open ? args : read.front();
      std::vector<double> times;
      for (int batch = 0; batch <= 9; ++batch) {
        auto e = g.begin();
        for (int j = 0; j < 64; ++j) mask_tools(*e, s, logits, 7, rows, false);
        e->commit_and_wait();
        if (batch) times.push_back(1000 * e->gpu_ms() / 64);
      }
      std::sort(times.begin(), times.end());
      std::cout << rows << " rows, " << (id == open ? "name" : "text") << ": " << times[4] << " GPU us\n";
    }
  }
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
