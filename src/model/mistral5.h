#pragma once
#include "model/model.h"
#include "model/mistral5_policy.h"
#include "loader/safetensors.h"

namespace ni {
class Mistral5 final : public Model {
 public:
  static bool is_model(const std::string& path);
  static MemPlan plan(const std::string& path);
  explicit Mistral5(const std::string& path, bool mtp = false);
  void draft(Encoder&, Seq&, int pos, int rows, bool predict, int base = 0);
  int warm(Encoder&, Seq&, int end, int rows, int history);
  static int requested_depth() {
    auto v = std::getenv("NI_M5_MTP");
    return v && (std::string(v) == "2" || std::string(v) == "tree" || std::string(v) == "tree-history") ? 2 : 1;
  }
  bool forked() const { return siblings; }
  bool took_second() const { return alternate; }
  int depth() const { return max_depth; }
  int proposals() const { return actual_depth; }
  int verify(Seq&, int pos, const SamplingParams&, uint32_t step, int previous, int base, int depth,
             Buffer* first_logits = nullptr);
  void rewind_second(Seq& s) {
    s.rec.swap(second_row.rec);
    s.conv.swap(second_row.conv);
  }
  int proposal() const { return last_proposal; }
  int vocab() const override { return 262144; }
  const std::vector<int>& eos_ids() const override { return eos_; }
  void set_mem_budget(size_t bytes) override { budget_ = bytes; }
  std::unique_ptr<Seq> new_seq(int limit, int initial = -1) override;
  bool reserve(Seq& s, int need) override;
  void drop_kv(Seq& s) override;
  size_t kv_bytes_per_pos() const override { return (8 + use_mtp) * 640 * 2; }
  void reset(Seq&) override {}  // GDP initializes its state at position zero.
  Checkpoint new_checkpoint() override { return {}; }
  void save(Encoder&, const Seq&, Checkpoint&, int) override;
  void restore(Encoder&, Seq&, const Checkpoint&) override;
  void encode_step(Encoder& e, Seq& s, int pos, const SamplingParams& sp, uint32_t step, bool sample = true) override {
    encode_prefill(e, s, pos, 1, sp, step, sample);
  }
  void encode_prefill(Encoder& e, Seq& s, int pos, int rows, const SamplingParams& sp, uint32_t step, bool sample,
                      Checkpoint* snap = nullptr, int snap_row = 0) override;
  int prefill_chunk() const override { return chunk; }
  bool can_snapshot() const override { return false; }
  Buffer sparsity;
  const Buffer& logits() const { return logits_; }

 private:
  const mistral5::KernelPolicy kernels;
  int chunk = kernels.chunk;
  size_t budget_ = 0;
  std::vector<int> eos_{2};
  WeightStore ws;
  bool use_mtp;
  int last_proposal = -1;
  int max_depth;
  Checkpoint first_row, second_row;
  Buffer verified, steps, branch_steps, draft_logits;
  bool race = false;
  int candidates = 262144;
  void sample_race(Encoder&, Buffer, Buffer, int, int, const SamplingParams&, uint32_t);
  bool history_tree = false, tree = false, siblings = false, alternate = false;
  float threshold = 0;
  int actual_depth = 0;
  void attention(Encoder&, const std::string&, Buffer, int, int, bool, bool fork = false);
  Buffer expanded;
  Buffer streams, input, shortcut, qkv, gates, conv, temp, mix, ffn, hidden, routed, summed, latent;
  Buffer ids, scores, rot, raw, shared, idx_q, idx_k, idx_w, ranks, sel, logits_, prob;
  std::unordered_map<std::string, Pipeline> pipelines;
  std::unordered_map<std::string, Buffer> packed;
  const Buffer& weight(const std::string& key) const { return ws.get("language_model." + key).buf; }
  template <class T>
  void run(Encoder& e, const char* name, int groups, int rows, int threads, std::initializer_list<Buffer> buffers,
           T param) {
    auto [it, inserted] = pipelines.try_emplace(name);
    if (inserted) it->second = Gpu::get().pipeline(name);
    e.use(it->second);
    int slot = 0;
    for (auto& b : buffers) e.buf(slot++, b);
    e.val(slot, param);
    e.dispatch(groups, rows, 1, threads);
  }
  void linear(Encoder& e, const std::string& p, Buffer x, Buffer y, int rows, int k, int n, int mode = 0,
              bool relu = false);
};
}  // namespace ni
