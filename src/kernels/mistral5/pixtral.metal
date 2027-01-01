// Pixtral's 2D rotary embeddings split the frequencies between height and width.
kernel void m5_pixels_qkv(device const float* x, device half* out, constant uint3& sh,
                          uint2 gid [[thread_position_in_grid]]) {
  uint d = gid.x % 128, h = gid.x / 128, t = gid.y;
  uint i = t * 2048 + gid.x;
  float v = x[i];
  if (sh.z != 0) {
    uint k = d % 64;
    uint coord = k < 32 ? t / sh.x : t % sh.x;
    float phase = float(coord) * pow(10000.f, -float(2 * (k % 32) + k / 32) / 64.f);
    v = v * cos(phase) + (d < 64 ? -x[i + 64] : x[i - 64]) * sin(phase);
  }
  out[(h * sh.y + t) * 128 + d] = half(v);
}

// One simdgroup per row. The projector consumes channel-major 2x2 neighborhoods.
kernel void m5_pixels_norm(device float* x, device const ushort* w, device half* y,
                           constant uint3& sh, uint lane [[thread_index_in_simdgroup]],
                           uint t [[threadgroup_position_in_grid]]) {
  float sum = 0;
  for (uint j = lane; j < 2048; j += 32) {
    float a = x[t * 2048 + j];
    sum += a * a;
  }
  float scale = rsqrt(simd_sum(sum) / 2048.f + 1.e-5f);
  uint row = t / sh.x, col = t % sh.x;
  for (uint j = lane; j < 2048; j += 32) {
    uint i = t * 2048 + j;
    float v = x[i] * scale * as_type<float>(uint(w[j]) << 16);
    if (sh.y == 1) x[i] = v;
    else if (sh.y == 2)
      y[((row / 2 * (sh.x / 2) + col / 2) * 2048 + j) * 4 + row % 2 * 2 + col % 2] = half(v);
    else y[i] = half(v);
  }
}

kernel void m5_pixels_swiglu(device const float* gate, device const float* up, device half* out,
                             uint i [[thread_position_in_grid]]) {
  float v = gate[i];
  out[i] = half(up[i] * v / (1.f + exp(-v)));
}

kernel void m5_image_rows(device const ushort* src, device float* streams, constant uint2& offsets,
                          uint2 gid [[thread_position_in_grid]]) {
  float v = as_type<float>(uint(src[(offsets.x + gid.y) * 3072 + gid.x]) << 16);
  for (uint j = 0; j < 3; ++j) streams[((offsets.y + gid.y) * 3 + j) * 3072 + gid.x] = v;
}
