kernel void m5_save(device const float* x, device const float* ix, device ushort* kv,
                    constant uint& pos, uint2 gid [[thread_position_in_grid]]) {
  uint i=gid.x;
  float v=i<512 ? x[4608*gid.y+4096+i] : ix[128*gid.y+i-512];
  kv[(pos+gid.y)*640+i]=ushort(as_type<uint>(v)>>16);
}

// Keep logical prefix order for selection and tie breaking. Bit 30
// marks the sibling batch, bit 29 a separately dispatched sibling.
inline bool m5_sibling(uint pos, uint row) {
  return ((pos & (1u<<30)) && row==2) || (pos & (1u<<29));
}
inline uint m5_length(uint pos, uint row) {
  return (pos & 0x1fffffffu)+row+1-uint(m5_sibling(pos,row));
}
inline uint m5_slot(uint pos, uint row, uint index) {
  return index+uint(m5_sibling(pos,row) && index+1==m5_length(pos,row));
}
kernel void m5_index(device const float4* q, device const float4* w, device const ushort4* kv,
                     device uint* scores, constant uint2& shape, uint lane [[thread_index_in_simdgroup]],
                     uint2 gid [[threadgroup_position_in_grid]]) {
  if (gid.x>=m5_length(shape.x,gid.y)) return;
  float4 k=as_type<float4>(uint4(kv[m5_slot(shape.x,gid.y,gid.x)*160+128+lane])<<16);
  float4 v;
  for (uint j=0;j<4;j++) v[j]=max(0.f,simd_sum(dot(k,q[gid.y*128+j*32+lane])));
  float a=dot(v,w[gid.y]);
  if (!lane) scores[gid.y*shape.y+gid.x]=as_type<uint>(a)^(a<0 ? 0xffffffffu : 0x80000000u);
}

// Radix selection of the 2048 greatest scores. The final pass orders equal scores by position.
kernel void m5_select(device const uint* scores, device uint* ids, constant uint2& shape,
                      uint row [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
  uint len=m5_length(shape.x,row);
  if (len<=2048) return;
  threadgroup atomic_uint hist[256];
  threadgroup uint prefix, need;
  threadgroup uint2 totals[8];
  if (!t) {prefix=0;need=2048;}
  device const uint* src=scores+row*shape.y;
  for (int shift=24;shift>=0;shift-=8) {
    atomic_store_explicit(hist+t,0,memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint mask=shift==24 ? 0u : (0xffffffffu<<(shift+8));
    for (uint i=t;i<len;i+=256) {
      uint v=src[i];
      if ((v&mask)==prefix) atomic_fetch_add_explicit(hist+((v>>shift)&255),1,memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Scan the 256 bins in descending order, using eight SIMD subtotals.
    uint c=atomic_load_explicit(hist+255-t,memory_order_relaxed);
    uint before=simd_prefix_exclusive_sum(c);
    if(t%32==31) totals[t/32].x=before+c;
    uint target=need;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint j=0;j<t/32;j++) before+=totals[j].x;
    if(before<target && target<=before+c) {
      prefix|=(255-t)<<shift;
      need=target-before;
    }
    // Finish reading every bin before any SIMD group clears the next histogram.
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint start=t*len/256, end=(t+1)*len/256;
  uint gt=0, eq=0;
  for (uint i=start;i<end;i++) {gt+=src[i]>prefix;eq+=src[i]==prefix;}
  uint2 freq=uint2(gt,eq);
  uint2 offsets=uint2(simd_prefix_exclusive_sum(gt),simd_prefix_exclusive_sum(eq));
  if(t%32==31) totals[t/32]=offsets+freq;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for(uint j=0;j<t/32;j++) offsets+=totals[j];
  uint base=offsets.x,ties=2048-need+offsets.y;
  for (uint i=start;i<end;i++) {
    if (src[i]>prefix) ids[row*2048+base++]=i;
    if (src[i]==prefix && ties<2048) ids[row*2048+ties++]=i;
  }
}

template <int Heads>
inline void m5_attention(device const float4* x, device const ushort4* kv, device const uint* ids, device float4* y,
                         uint pos, uint2 g, uint tid, threadgroup float (*part)[8 * 258]) {
  uint sg = tid / 32, l = tid % 32, len = m5_length(pos, g.y);
  uint o = g.y * 1152 + g.x * Heads * 64 + l;
  float4 q0[Heads], q1[Heads], a[Heads] = {}, b[Heads] = {};
  float peak[Heads], total[Heads] = {};
  for (int j = 0; j < Heads; j++) {
    q0[j] = x[o + 64 * j];
    q1[j] = x[o + 64 * j + 32];
    peak[j] = -INFINITY;
  }
  for (uint i = sg; i < min(len, 2048u); i += 8) {
    uint at = m5_slot(pos, g.y, len <= 2048 ? i : ids[g.y * 2048 + i]) * 160 + l;
    float4 k0 = as_type<float4>(uint4(kv[at]) << 16);
    float4 k1 = as_type<float4>(uint4(kv[at + 32]) << 16);
    for (int j = 0; j < Heads; j++) {
      float score = simd_sum(dot(k0, q0[j]) + dot(k1, q1[j])) / 16.f;
      float p = max(score, peak[j]), k = exp(peak[j] - p), v = exp(score - p);
      total[j] = total[j] * k + v;
      peak[j] = p;
      a[j] = a[j] * k + v * as_type<float4>(uint4(kv[at + 64]) << 16);
      b[j] = b[j] * k + v * as_type<float4>(uint4(kv[at + 96]) << 16);
    }
  }
  // Reduce one head at a time so four heads fit in a single scratch block.
  for (int j = 0; j < Heads; j++) {
    if (j) threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!l) {
      part[0][2048 + sg] = peak[j];
      part[0][2056 + sg] = total[j];
    }
    for (uint p = 0; p < 4; p++) {
      part[0][sg * 256 + l * 4 + p] = a[j][p];
      part[0][sg * 256 + l * 4 + 128 + p] = b[j][p];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float m = part[0][2048], z = 0, val = 0;
    for (uint i = 1; i < 8; i++) m = max(m, part[0][2048 + i]);
    for (uint i = 0; i < 8; i++) {
      float c = exp(part[0][2048 + i] - m);
      z += part[0][2056 + i] * c;
      val += part[0][256 * i + tid] * c;
    }
    ((device float*)y)[g.y * 4096 + (g.x * Heads + j) * 256 + tid] = m5_bf(val / z);
  }
}
kernel void m5_attn(device const float4* x, device const ushort4* kv, device const uint* ids, device float4* y,
                    constant uint& pos, uint2 g [[threadgroup_position_in_grid]],
                    uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float part[1][8*258];
  m5_attention<1>(x,kv,ids,y,pos,g,tid,part);
}
kernel void m5_attn2(device const float4* x, device const ushort4* kv, device const uint* ids, device float4* y,
                    constant uint& pos, uint2 g [[threadgroup_position_in_grid]],
                    uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float part[1][8*258];
  m5_attention<2>(x,kv,ids,y,pos,g,tid,part);
}
kernel void m5_attn4(device const float4* x, device const ushort4* kv, device const uint* ids, device float4* y,
                    constant uint& pos, uint2 g [[threadgroup_position_in_grid]],
                    uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float part[1][8*258];
  m5_attention<4>(x,kv,ids,y,pos,g,tid,part);
}

// Eight query heads per matrix. Use the same FP32 summation order for
// serial decode and verification, including an independently verified sibling.
// Arrange query pairs in the SIMD lane order used by the matrix product.
kernel void m5_pack_query(device const float* q,device float2* packedQ,constant uint& unused,
                          uint l [[thread_index_in_simdgroup]],uint2 g [[threadgroup_position_in_grid]]) {
  uint r=(l/4&4)+(l/2)%4,c=(l/4&2)*2+(l%2)*2;
  uint at=g.x*1024+c*128+g.y*8+r;
  packedQ[g.x*512+g.y*32+l]=float2(q[at],q[at+128]);
}

template<uint Rows,bool Packed=false,bool Query=false>
inline void m5_index_product(device const float* q,device const float4* w,device const ushort2* kv,
                             device uint* scores,uint2 s,uint l,uint2 g) {
  constexpr uint Pairs=(Rows+1)/2;
  uint first=g.y*Rows;
  uint r=(l/4&4)+(l/2)%4,c=(l/4&2)*2+(l%2)*2;
  simdgroup_float8x8 acc[2][Pairs];
  for(int j=0;j<2;j++) for(int i=0;i<Pairs;i++) acc[j][i]=simdgroup_float8x8(0);
  #pragma unroll 1
  for(uint d=0;d<128;d+=8) {
    simdgroup_float8x8 a[2];
    for(uint j=0;j<2;j++) {
      uint key=g.x*16+j*8+r;
      if(Rows!=8) key=m5_slot(s.x,first,min(key,s.y-1));
      uint at=Packed ? (key/8)*512+d*4+l : key*320+256+(d+c)/2;
      float2 v=as_type<float2>(uint2(kv[at])<<16);
      a[j].thread_elements()[0]=v.x;
      a[j].thread_elements()[1]=v.y;
    }
    for(uint i=0;i<Pairs;i++) {
      simdgroup_float8x8 b;
      if(Query) {
        float2 pair=((device const float2*)q)[(first/2+i)*512+d*4+l];
        b.thread_elements()[0]=pair.x;
        b.thread_elements()[1]=pair.y;
      } else if (Rows%2 && i+1==Pairs) {
        // Duplicate the last four heads into the unused half of the tile.
        uint off=(first+2*i)*512+(c%4)*128+d+r;
        b.thread_elements()[0]=q[off];
        b.thread_elements()[1]=q[off+128];
      } else simdgroup_load(b,q+first*512+i*1024+d,128,ulong2(0),true);
      for(int j=0;j<2;j++) simdgroup_multiply_accumulate(acc[j][i],a[j],b,acc[j][i]);
    }
  }

  #pragma unroll
  for(uint i=0;i<Pairs;i++){
    uint row=first+i*2+c/4;
    for(uint j=0;j<2;j++) {
      uint key=g.x*16+j*8+r;
      float2 v=float2(acc[j][i].thread_elements()[0],acc[j][i].thread_elements()[1]);
      float2 u=simd_shuffle_xor(v,1);
      if(!(l&1) && row<first+Rows && key<m5_length(s.x,row)) {
        float a=dot(max(float4(v,u),0.f),w[row]);
        scores[row*s.y+key]=as_type<uint>(a)^(a<0 ? 0xffffffffu : 0x80000000u);
      }
    }
  }
}

kernel void m5_dual_index(device const float* q,device const float4* w,device const ushort2* kv,
                            device uint* scores,constant uint2& s,uint l [[thread_index_in_simdgroup]],
                            uint2 g [[threadgroup_position_in_grid]]) {
  m5_index_product<8,true,true>(q,w,kv,scores,s,l,g);
}
kernel void m5_index_tile(device const float* q,device const float4* w,device const ushort2* kv,
                        device uint* scores,constant uint2& s,uint l [[thread_index_in_simdgroup]],
                        uint2 g [[threadgroup_position_in_grid]]) {
  m5_index_product<8>(q,w,kv,scores,s,l,g);
}
// Only complete groups of 16 keys are consumed by the packed kernel.
kernel void m5_pack_index(device const ushort2* kv,device ushort2* packedKeys,constant uint& unused,
                          uint l [[thread_index_in_simdgroup]],uint2 g [[threadgroup_position_in_grid]]) {
  uint r=(l/4&4)+(l/2)%4,c=(l/4&2)*2+(l%2)*2;
  packedKeys[g.x*512+g.y*32+l]=kv[(g.x*8+r)*320+256+g.y*4+c/2];
}
kernel void m5_packed_index(device const float* q,device const float4* w,device const ushort2* kv,
                            device uint* scores,constant uint2& s,uint l [[thread_index_in_simdgroup]],
                            uint2 g [[threadgroup_position_in_grid]]) {
  m5_index_product<8,true>(q,w,kv,scores,s,l,g);
}
kernel void m5_index_verify(device const float* q,device const float4* w,device const ushort2* kv,
                            device uint* scores,constant uint4& s,uint l [[thread_index_in_simdgroup]],
                            uint2 g [[threadgroup_position_in_grid]]) {
  if(s.z==1) m5_index_product<1>(q,w,kv,scores,s.xy,l,g);
  else if(s.z==2) m5_index_product<2>(q,w,kv,scores,s.xy,l,g);
  else m5_index_product<3>(q,w,kv,scores,s.xy,l,g);
}

// Reuse the same key for the adjacent rows of a linear speculative cycle.
template<uint Rows>
inline void m5_score_keys(device const float4* q,device const float4* w,device const ushort4* kv,
                          device uint* scores,constant uint4& s,uint l,uint base) {
  #pragma unroll
  for(uint i=0;i<4;i++){
    uint key=base+i;
    if(key>=s.y) break;
    float4 k=as_type<float4>(uint4(kv[key*160+128+l])<<16);
    #pragma unroll
    for(uint row=0;row<Rows;row++){
      float4 v;
      #pragma unroll
      for(uint j=0;j<4;j++) v[j]=max(0.f,simd_sum(dot(k,q[row*128+j*32+l])));
      float a=dot(v,w[row]);
      if(!l && key<=s.x+row) scores[row*s.y+key]=as_type<uint>(a)^(a<0 ? 0xffffffffu : 0x80000000u);
    }
  }
}
kernel void m5_index_short(device const float4* q,device const float4* w,device const ushort4* kv,
                           device uint* scores,constant uint4& s,uint l [[thread_index_in_simdgroup]],
                           uint g [[threadgroup_position_in_grid]]) {
  if(s.z==2) m5_score_keys<2>(q,w,kv,scores,s,l,g*4);
  else m5_score_keys<3>(q,w,kv,scores,s,l,g*4);
}

kernel void m5_index8(device const float4* q, device const float4* w, device const ushort4* kv,
                      device uint* scores, constant uint2& shape, uint lane [[thread_index_in_simdgroup]],
                      uint2 gid [[threadgroup_position_in_grid]]) {
  float4 k=as_type<float4>(uint4(kv[gid.x*160+128+lane])<<16);
  #pragma unroll
  for (uint i=0;i<8;i++) {
    uint row=8*gid.y+i;
    float4 v;
    for (uint j=0;j<4;j++) v[j]=max(0.f,simd_sum(dot(k,q[row*128+j*32+lane])));
    float a=dot(v,w[row]);
    if (!lane && gid.x<=shape.x+row)
      scores[row*shape.y+gid.x]=as_type<uint>(a)^(a<0 ? 0xffffffffu : 0x80000000u);
  }
}

// A single decode query has only 16 heads. Divide its selected keys over
// independent SIMD groups and merge the partial softmax numerators once.
template<uint Heads>
inline void m5_split_heads(device const float4* x,device const ushort4* kv,device const uint* ids,
                           device float* partial,constant uint2& s,uint g,uint lane) {
  uint head=Heads*(g/s.y), shard=g%s.y, row=head/16, len=m5_length(s.x,row);
  x+=row*128;
  ids+=row*2048;
  float4 q0[Heads],q1[Heads],a[Heads]={},b[Heads]={};
  float peak[Heads],total[Heads]={};
  for(uint j=0;j<Heads;j++){
    q0[j]=x[(head+j)*64+lane];
    q1[j]=x[(head+j)*64+lane+32];
    peak[j]=-INFINITY;
  }
  for(uint i=shard;i<min(len,2048u);i+=s.y) {
    uint at=m5_slot(s.x,row,len<=2048 ? i : ids[i])*160+lane;
    float4 k0=as_type<float4>(uint4(kv[at])<<16);
    float4 k1=as_type<float4>(uint4(kv[at+32])<<16);
    float4 v0=as_type<float4>(uint4(kv[at+64])<<16);
    float4 v1=as_type<float4>(uint4(kv[at+96])<<16);
    for(uint j=0;j<Heads;j++){
      float score=simd_sum(dot(k0,q0[j])+dot(k1,q1[j]))/16.f;
      float p=max(score,peak[j]), k=exp(peak[j]-p), v=exp(score-p);
      total[j]=total[j]*k+v;
      peak[j]=p;
      // Pin the contraction order to the original single-head path.
      a[j]=fma(v0,float4(v),a[j]*k);
      b[j]=fma(v1,float4(v),b[j]*k);
    }
  }
  for(uint j=0;j<Heads;j++){
    device float* dst=partial+((head+j)*s.y+shard)*260;
    if (!lane) { dst[256]=peak[j]; dst[257]=total[j]; }
    ((device float4*)dst)[lane]=a[j];
    ((device float4*)dst)[lane+32]=b[j];
  }
}
kernel void m5_split_attn(device const float4* x, device const ushort4* kv, device const uint* ids,
                           device float* partial, constant uint2& s, uint g [[threadgroup_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]]) {
  m5_split_heads<1>(x,kv,ids,partial,s,g,lane);
}
kernel void m5_split_pair(device const float4* x, device const ushort4* kv, device const uint* ids,
                           device float* partial, constant uint2& s, uint g [[threadgroup_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]]) {
  m5_split_heads<2>(x,kv,ids,partial,s,g,lane);
}

kernel void m5_merge_attn(device const float* partial, device float* y, constant uint& shards,
                          uint head [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
  device const float* src=partial+head*shards*260;
  threadgroup float weights[256];
  threadgroup float scratch[32];
  float peak=t<shards?src[t*260+256]:-INFINITY;
  float high=tg_max(peak,scratch,t,256);
  float coef=exp(peak-high);
  weights[t]=coef;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float z=tg_sum(t<shards ? coef*src[t*260+257] : 0.f,scratch,t,256);
  float val=0;
  for(uint j=0;j<shards;j++) val+=weights[j]*src[j*260+t];
  y[head*256+t]=m5_bf(val/z);
}

// Long contexts: independent 4096-position histograms, then one reduction per
// query. Prefixes and scatter offsets remain on the device between passes.
kernel void m5_hist(device const uint* scores, device uint* bins, device const uint2* state,
                    constant uint4& s, uint2 g [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
  threadgroup atomic_uint hist[256];
  atomic_store_explicit(hist+t,0,memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint mask=s.z==24 ? 0u : (0xffffffffu<<(s.z+8));
  uint prefix=s.z==24 ? 0u : state[g.y].x;
  uint end=min((g.x+1)*4096,m5_length(s.x,g.y));
  for(uint i=g.x*4096+t;i<end;i+=256) {
    uint v=scores[g.y*s.y+i];
    if ((v&mask)==prefix) atomic_fetch_add_explicit(hist+((v>>s.z)&255),1,memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  bins[(g.y*s.w+g.x)*256+t]=atomic_load_explicit(hist+t,memory_order_relaxed);
}

kernel void m5_threshold(device const uint* bins, device uint2* state, constant uint4& s,
                         uint row [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
  // The target rank falls in exactly one of the descending bucket intervals.
  threadgroup uint totals[8];
  uint2 v=s.z==24 ? uint2(0,2048) : state[row];
  uint sum=0;
  #pragma unroll 16
  for(uint j=0;j<s.w;j++) sum+=bins[(row*s.w+j)*256+255-t];
  uint subtotal=simd_sum(sum);
  if(!(t%32)) totals[t/32]=subtotal;
  threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
  uint start=simd_prefix_exclusive_sum(sum);
  for(uint i=0;i<t/32;i++) start+=totals[i];
  if(start<v.y && v.y<=start+sum) state[row]=uint2(v.x|((255-t)<<s.z),v.y-start);
}

// Each SIMD group owns a contiguous segment. Two counts per segment are
// sufficient to scatter greater scores first and ties in increasing index order.
kernel void m5_counts(device const uint* scores, device const uint2* state, device uint2* counts,
                      constant uint4& s, uint2 g [[threadgroup_position_in_grid]], uint l [[thread_index_in_simdgroup]]) {
  uint key=state[g.y].x;
  uint2 n=0;
  #pragma unroll 8
  for(uint i=g.x*512+l;i<min((g.x+1)*512,m5_length(s.x,g.y));i+=32) {
    uint v=scores[g.y*s.y+i];
    n+=uint2(v>key,v==key);
  }
  n=simd_sum(n);
  if(!l) counts[g.y*s.w+g.x]=n;
}
kernel void m5_offsets(device uint2* counts, device const uint2* state, constant uint4& s,
                       uint row [[threadgroup_position_in_grid]],uint t [[thread_index_in_threadgroup]]) {
  threadgroup uint2 sums[32];
  uint2 n=t<s.w ? counts[row*s.w+t] : uint2(0);
  uint2 total=simd_sum(n);
  if(!(t%32)) sums[t/32]=total;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint2 off=simd_prefix_exclusive_sum(n)+uint2(0,2048-state[row].y);
  for(uint j=0;j<t/32;j++) off+=sums[j];
  if(t<s.w) counts[row*s.w+t]=off;
}
kernel void m5_scatter(device const uint* scores, device const uint2* state, device const uint2* offsets,
                       device uint* ids, constant uint4& s, uint2 g [[threadgroup_position_in_grid]],
                       uint l [[thread_index_in_simdgroup]]) {
  uint key=state[g.y].x;
  uint2 off=offsets[g.y*s.w+g.x];
  uint end=min((g.x+1)*512,m5_length(s.x,g.y));
  for(uint base=g.x*512;base<end;base+=32) {
    uint i=base+l;
    uint v=i<end?scores[g.y*s.y+i]:0;
    uint2 n=uint2(i<end && v>key,i<end && v==key);
    if (!simd_any(n.x || n.y)) continue;
    uint2 at=off+simd_prefix_exclusive_sum(n);
    if(n.x) ids[g.y*2048+at.x]=i;
    if(n.y && at.y<2048) ids[g.y*2048+at.y]=i;
    off+=simd_sum(n);
  }
}
