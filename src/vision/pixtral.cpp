// Pixtral for Mistral 5 Nano oQ2h. All image weights are deferred until the first image.
#include "vision/qwen_vit.h"
#include "model/mistral5_kernels.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>

namespace ni::vision {
namespace {
struct Block {
  Buffer attn_norm, ffn_norm;
  VitLin q, k, v, o, gate, up, down;
};

class Pixtral final : public ImageEncoder {
  std::string dir;
  long cap;
  VitWeights tower, projector;
  VitLin patch, merge, fc1, fc2;
  Buffer pre, post;
  std::array<Block, 30> layers;
  bool ready = false;

 public:
  Pixtral(std::string path, long limit) : dir(std::move(path)), cap(limit) {}
  std::string name() const override { return "Pixtral (Mistral 5 Nano)"; }
  int placeholder() const override { return 10; }
  int out_dim() const override { return 3072; }
  bool loaded() const override { return ready; }
  size_t weight_bytes() const override { return 3200ULL << 20; }
  size_t work_bytes(const Prepared& p) const override { return size_t(p.tokens) * 4 * 90000 + 4096; }
  Prepared prepare(const Image& im) const override {
    Prepared p;
    double ratio = std::max({1., im.width / 1540., im.height / 1540.});
    if (cap > 0) ratio = std::max(ratio, std::sqrt(double(im.width) * im.height / cap));
    auto grid = [ratio](int d) { return std::max(1, (int(d / ratio) + 27) / 28); };
    p.grid_w = grid(im.width);
    p.grid_h = grid(im.height);
    if (cap > 0) {
      while (long(p.grid_w) * p.grid_h * 784 > cap) {
        if (p.grid_w * p.grid_h == 1) throw Error("Pixtral needs at least 784 pixels");
        --(p.grid_w >= p.grid_h ? p.grid_w : p.grid_h);
      }
    }
    p.tokens = p.grid_w * p.grid_h;
    p.row_break = 12;
    p.image_end = 13;
    p.width = p.grid_w * 28;
    p.height = p.grid_h * 28;
    p.pixels = pil_resize_bicubic(im.rgb, im.width, im.height, p.width, p.height);
    uint8_t key[40];
    memcpy(key, im.digest.data(), 32);
    memcpy(key + 32, "pixtr5", 6);
    key[38] = uint8_t(p.grid_w);
    key[39] = uint8_t(p.grid_h);
    p.digest = sha256(key, sizeof key);
    return p;
  }
  void unload() override {
    ready = false;
    tower.release();
    projector.release();
  }
  void load() override {
    if (ready) return;
    compile_mistral5_kernels();
    tower.open(dir, "vision_tower.");
    projector.open(dir, "multi_modal_projector.");
    auto require = [](VitWeights& w, const std::string& key, std::vector<int64_t> shape) {
      const auto* t = w.find(key);
      if (!t || t->dtype != DType::BF16 || t->shape != shape) throw Error("invalid Pixtral tensor " + key);
    };
    auto linear = [&](VitWeights& w, const std::string& key, int n, int k) {
      require(w, key + ".weight", {n, k});
      return w.lin(key, 0, 0, false);
    };
    auto norm = [&](VitWeights& w, const std::string& key) {
      require(w, key, {2048});
      return w.vec(key);
    };
    try {
      require(tower, "patch_conv.weight", {2048, 14, 14, 3});
      patch.N = 2048;
      patch.K = 640;
      patch.w = tower.alloc(2048 * 640 * 2, "pixtral_patch");
      tower.read_bf16("patch_conv.weight", patch.w.as<uint16_t>(), 2048, 588, 640);
      pre = norm(tower, "ln_pre.weight");
      int i = 0;
      for (Block& b : layers) {
        std::string l = "transformer.layers." + std::to_string(i++) + ".";
        b.attn_norm = norm(tower, l + "attention_norm.weight");
        b.ffn_norm = norm(tower, l + "ffn_norm.weight");
        b.q = linear(tower, l + "attention.q_proj", 2048, 2048);
        b.k = linear(tower, l + "attention.k_proj", 2048, 2048);
        b.v = linear(tower, l + "attention.v_proj", 2048, 2048);
        b.o = linear(tower, l + "attention.o_proj", 2048, 2048);
        b.gate = linear(tower, l + "feed_forward.gate_proj", 6144, 2048);
        b.up = linear(tower, l + "feed_forward.up_proj", 6144, 2048);
        b.down = linear(tower, l + "feed_forward.down_proj", 2048, 6144);
      }
      post = norm(projector, "norm.weight");
      merge = linear(projector, "patch_merger.merging_layer", 2048, 8192);
      fc1 = linear(projector, "linear_1", 3072, 2048);
      fc2 = linear(projector, "linear_2", 3072, 3072);
      tower.make_resident();
      projector.make_resident();
      ready = true;
    } catch (...) {
      tower.close();
      projector.close();
      unload();
      throw;
    }
    tower.close();
    projector.close();
  }

  void encode(const Prepared& p, const Buffer& out) override {
    const int n = 4 * p.tokens, width = p.grid_w * 2;
    // Intermediate results cross command buffers. They need Metal hazard tracking, unlike weights.
    struct Scratch {
      std::vector<Buffer> buffers;
      ~Scratch() {
        for (auto& buf : buffers) Gpu::get().release(buf);
      }
    } scratch;
    auto alloc = [&](int bytes) {
      auto buf = Gpu::get().alloc(size_t(n) * bytes + 16, "pixtral_scratch", true);
      scratch.buffers.push_back(buf);
      return buf;
    };
    Buffer x = alloc(8192), h = alloc(12288), q = alloc(4096), k = alloc(4096), v = alloc(4096);
    Buffer a = alloc(24576), b = alloc(24576);
    constexpr float mean[] = {0.48145466f, 0.4578275f, 0.40821073f};
    constexpr float sd[] = {0.26862954f, 0.26130258f, 0.27577711f};
    auto* pixels = h.as<_Float16>();
    std::fill_n(pixels, n * 640, _Float16(0));
    for (int y = 0; y < p.height; ++y)
      for (int col = 0; col < p.width; ++col)
        for (int c = 0; c < 3; ++c) {
          int i = (y / 14 * width + col / 14) * 640 + (y % 14 * 14 + col % 14) * 3 + c;
          pixels[i] = _Float16((p.pixels[(y * p.width + col) * 3 + c] / 255.f - mean[c]) / sd[c]);
        }
    VitCmds cs;
    auto gemm = [&](const VitLin& w, Buffer input, Buffer output, int rows, bool add = false) {
      vit_gemm(cs.at(2.e-9 * w.N * w.K * rows), w, input, w.K, output, w.N, rows, add);
    };
    auto norm = [&](Buffer w, int mode) {
      Encoder& e = cs.at(0);
      e.use(vit_pipe("m5_pixels_norm"));
      e.buf(0, x);
      e.buf(1, w);
      e.buf(2, h);
      e.val(3, std::array<int, 4>{width, mode, 0, 0});
      e.dispatch(n, 1, 1, 32);
    };
    auto project = [&](const VitLin& w, Buffer dst, bool rope) {
      gemm(w, h, a, n);
      Encoder& e = cs.at(0);
      e.use(vit_pipe("m5_pixels_qkv"));
      e.buf(0, a);
      e.buf(1, dst);
      e.val(2, std::array<int, 4>{width, n, int(rope), 0});
      e.dispatch(8, n, 1, 256);
    };
    gemm(patch, h, x, n);
    norm(pre, 1);
    for (const Block& l : layers) {
      norm(l.attn_norm, 0);
      project(l.q, q, true);
      project(l.k, k, true);
      project(l.v, v, false);
      vit_attention(cs, q, k, v, h, n, 2048, 16, 128);
      gemm(l.o, h, x, n, true);
      norm(l.ffn_norm, 0);
      gemm(l.gate, h, a, n);
      gemm(l.up, h, b, n);
      Encoder& e = cs.at(0);
      e.use(vit_pipe("m5_pixels_swiglu"));
      e.buf(0, a);
      e.buf(1, b);
      e.buf(2, h);
      e.dispatch(n * 24, 1, 1, 256);
      gemm(l.down, h, x, n, true);
    }
    norm(post, 2);
    gemm(merge, h, a, p.tokens);
    vit_act(cs.at(0), "vit_bias_act_h", a, 2048, merge.b, h, 2048, p.tokens, 2048, 0);
    gemm(fc1, h, a, p.tokens);
    vit_act(cs.at(0), "vit_bias_act_h", a, 3072, fc1.b, h, 3072, p.tokens, 3072, 1);
    gemm(fc2, h, a, p.tokens);
    vit_act(cs.at(0), "vit_bias_act_b", a, 3072, fc2.b, out, 3072, p.tokens, 3072, 0);
    cs.finish();
  }
};
}  // namespace

std::unique_ptr<ImageEncoder> open_pixtral(const std::string& dir, long max_pixels) {
  const auto cfg = vit_read_json(dir + "/config.json");
  if (!cfg.is_object() || cfg.value("model_type", "") != "mistral_large5" || !cfg.contains("vision_config"))
    return nullptr;
  const auto& v = cfg.at("vision_config");
  if (!v.is_object() || v.value("model_type", "") != "pixtral" || v.value("patch_size", 0) != 14 ||
      v.value("hidden_size", 0) != 2048 || v.value("num_hidden_layers", 0) != 30 ||
      v.value("num_attention_heads", 0) != 16 || v.value("intermediate_size", 0) != 6144 ||
      v.value("head_dim", 0) != 128 || v.value("num_channels", 0) != 3 || v.value("image_size", 0) != 1540 ||
      v.value("hidden_act", "") != "silu" || v.value("rms_norm_eps", 0.) != 1.e-5 ||
      cfg.value("adapter_bias", true) || !cfg.value("add_pre_mm_projector_layer_norm", false) ||
      v.value("rope_theta", 0.) != 10000. || cfg.value("spatial_merge_size", 0) != 2 ||
      cfg.value("image_token_index", -1) != 10 || cfg.value("image_break_token_id", -1) != 12 ||
      cfg.value("image_end_token_id", -1) != 13 || !cfg.value("projector_gelu_tanh_approximate", false))
    return nullptr;
  const auto names = vit_tensor_names(dir);
  if (std::find(names.begin(), names.end(), "vision_tower.patch_conv.weight") == names.end() ||
      std::find(names.begin(), names.end(), "multi_modal_projector.linear_2.weight") == names.end())
    return nullptr;
  return std::make_unique<Pixtral>(dir, max_pixels == kModelDefaultPixels ? kDefaultImageMaxPixels : max_pixels);
}
}  // namespace ni::vision
