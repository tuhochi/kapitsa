#pragma once
#include "metal/gpu.h"

namespace ni {
extern const char* const kMistral5KernelSource;

inline void compile_mistral5_kernels() {
  Gpu::get().compile_extra("Mistral 5 Nano", kMistral5KernelSource);
}
inline void nano_min_p(Encoder& e, Buffer logits, Buffer scratch, int rows, float delta) {
  static const Pipeline parts = Gpu::get().pipeline("m5_min_p_parts");
  static const Pipeline apply = Gpu::get().pipeline("m5_min_p");
  e.use(parts);
  e.buf(0, logits);
  e.buf(1, scratch);
  e.dispatch(256, rows, 1, 32);
  e.use(apply);
  e.buf(0, logits);
  e.buf(1, scratch);
  e.val(2, delta);
  e.dispatch(256, rows, 1, 32);
}
}  // namespace ni
