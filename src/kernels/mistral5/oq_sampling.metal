// Reduce each 262144-token row after masking, using 256 independent tiles.
// The second pass reads the 256 maxima per row and applies the same cutoff.
kernel void m5_min_p_parts(device const float4* logits, device float* parts,
                           uint lane [[thread_index_in_simdgroup]], uint2 g [[threadgroup_position_in_grid]]) {
  logits += g.y * 65536 + g.x * 256;
  float4 v = -INFINITY;
  for (uint j = lane; j < 256; j += 32) v = max(v, logits[j]);
  float m = simd_max(max(max(v.x, v.y), max(v.z, v.w)));
  if (!lane) parts[g.y * 256 + g.x] = m;
}

kernel void m5_min_p(device float4* logits, device const float* parts, constant float& delta,
                     uint lane [[thread_index_in_simdgroup]], uint2 g [[threadgroup_position_in_grid]]) {
  logits += g.y * 65536 + g.x * 256;
  parts += g.y * 256;
  float m = -INFINITY;
  for (uint j = lane; j < 256; j += 32) m = max(m, parts[j]);
  const float limit = simd_max(m) + delta;
  for (uint j = lane; j < 256; j += 32) {
    float4 a = logits[j];
    logits[j] = select(a, float4(-INFINITY), a < limit);
  }
}

kernel void m5_bf_split(device const float* x, device const ushort* w, device float* y,
                        constant uint2& shape, uint t [[thread_index_in_threadgroup]],
                        uint2 gid [[threadgroup_position_in_grid]]) {
  threadgroup float partial[32];
  float v=0;
  for(uint j=t;j<shape.y;j+=256) v+=x[gid.y*shape.y+j]*m5_read(w[gid.x*shape.y+j]);
  v=tg_sum(v,partial,t,256);
  if(!t) y[gid.y*shape.x+gid.x]=m5_bf(v);
}

// Diagnostic only. One SIMD group per row, counting exact zeros.
kernel void m5_sparsity(device const float4* data,device atomic_uint* counts,constant uint2& s,
                       uint lane [[thread_index_in_simdgroup]], uint row [[threadgroup_position_in_grid]]) {
  // Shard the counters to keep each 32-bit atomic below the maximum
  // even when a whole prompt is zero. The host reduces in 64 bits.
  counts+=(row%256)*24;
  uint z=0,blocks=0;
  uint k=s.x&0x7fffffffu;
  for(uint j=0;j<k/4;j+=32){
    uint idx=row*(k/4)+j+lane;
    float4 v=s.x==k?data[idx]:float4(((device const half4*)data)[idx]);
    uint n=uint(v.x==0)+uint(v.y==0)+uint(v.z==0)+uint(v.w==0);
    z+=n;
    blocks+=uint(simd_all(n==4));
  }
  z=simd_sum(z);
  if(!lane) {
    atomic_fetch_add_explicit(counts+s.y,z,memory_order_relaxed);
    atomic_fetch_add_explicit(counts+s.y+1,blocks,memory_order_relaxed);
    atomic_fetch_add_explicit(counts+s.y+2,uint(z==k),memory_order_relaxed);
    atomic_fetch_add_explicit(counts+s.y+3,1u,memory_order_relaxed);
  }
}

// MTP consumes the next embedding and the normalized trunk output.
kernel void m5_join(device const float* embedding,device const float* trunk,device float* joined,
                    constant uint& unused,uint2 g [[thread_position_in_grid]]) {
  joined[g.y*6144+g.x]=embedding[g.y*3072+g.x];
  joined[g.y*6144+3072+g.x]=trunk[g.y*3072+g.x];
}
kernel void m5_draft_add(device float* residual,device const float* delta,device const float* other,
                         constant uint& both,uint i [[thread_position_in_grid]]) {
  residual[i]=m5_bf(residual[i]+(both?m5_bf(delta[i]+other[i]):delta[i]));
}
kernel void m5_activation(device float* x,constant uint& unused,uint i [[thread_position_in_grid]]) {
  x[i]=m5_relu(x[i]);
}

// MXFP4 E2M1 nibbles, one E8M0 scale per group of 32 coefficients.
constant float m5_fp4[8]={0.f,0.5f,1.f,1.5f,2.f,3.f,4.f,6.f};
kernel void m5_mx(device const float* x,device const uint* w,device const uchar* scales,
                  device const uint* ids,device float* y,constant uint2& s,
                  uint lane [[thread_index_in_simdgroup]],uint2 g [[threadgroup_position_in_grid]]) {
  uint n=s.x,k=s.y,base=(ids[g.y]*n+g.x)*(k/8);
  uint off=k==768?0:g.y*k;
  float v=0;
  for(uint j=lane;j<k/8;j+=32) {
    uint bits=w[base+j];
    float sum=0;
    for(uint h=0;h<8;h++){
      uint code=(bits>>(h*4))&15;
      sum+=x[off+8*j+h]*((code&8)?-m5_fp4[code&7]:m5_fp4[code&7]);
    }
    v+=sum*as_type<float>(uint(scales[(base+j)/4])<<23);
  }
  v=m5_bf(simd_sum(v));
  if(!lane) y[g.y*n+g.x]=k==768?m5_relu(v):v;
}

// Two target rows reuse the same four output channels and reduction order.
kernel void m5_dense_pair(device const uchar4* w,device const float4* x,device float* out,constant uint2& s,
                          uint lane [[thread_index_in_simdgroup]],uint gid [[threadgroup_position_in_grid]]) {
  float4 a=0,b=0;
  uint k=s.y/4;
  for(uint j=lane;j<k;j+=32){
    float4 u=x[j],v=x[k+j];
    for(uint i=0;i<4;i++){
      float4 r=float4(m5_byte_bias(as_type<uint>(w[(4*gid+i)*k+j])))-1136.5f;
      a[i]+=dot(u,r);b[i]+=dot(v,r);
    }
  }
  a=simd_sum(a);b=simd_sum(b);
  if(!lane) {
    ((device float4*)out)[gid]=a;
    ((device float4*)out)[s.x/4+gid]=b;
  }
}
kernel void m5_next(device const uint* tok,device const uchar* w,device const ushort* scales,
                    device const ushort* biases,device float* dst,constant uint& pos,
                    uint2 g [[thread_position_in_grid]]) {
  uint at=tok[pos+g.y]*3072+g.x;
  dst[g.y*3072+g.x]=m5_bf(m5_read(scales[at/64])*float(w[at])+m5_read(biases[at/64]));
}


// Share each activation across several independent affine output rows.
// Keep the original accumulation and SIMD reduction order for every output.
template<uint Rows,uint Width,bool Round=false>
inline void m5_vocab(device const float4* x,device const uchar4* w,device const ushort* scales,
                     device const ushort* biases,device float* out,constant uint2& s,uint lane,uint group) {
  float sums[Width][Rows]={};
  uint k=s.y/4;
  #pragma clang loop unroll(disable)
  for(uint j=lane;j<k;j+=32) {
    float4 v[Rows];
    for(uint r=0;r<Rows;r++) v[r]=x[r*k+j];
    for(uint h=0;h<Width;h++){
      uint i=(group*Width+h)*k+j;
      float4 a=float4(w[i])*m5_read(scales[i/16])+m5_read(biases[i/16]);
      for(uint r=0;r<Rows;r++) sums[h][r]+=dot(v[r],a);
    }
  }
  for(uint h=0;h<Width;h++) for(uint r=0;r<Rows;r++){
    float a=simd_sum(sums[h][r]);
    if(!lane) out[r*s.x+group*Width+h]=Round?m5_bf(a):a;
  }
}
kernel void m5_affine2(device const float4* x,device const uchar4* w,device const ushort* scales,
                       device const ushort* biases,device float* out,constant uint2& s,
                       uint lane [[thread_index_in_simdgroup]],uint group [[threadgroup_position_in_grid]]) {
  m5_vocab<2,4,true>(x,w,scales,biases,out,s,lane,group);
}
kernel void m5_affine3(device const float4* x,device const uchar4* w,device const ushort* scales,
                       device const ushort* biases,device float* out,constant uint2& s,
                       uint lane [[thread_index_in_simdgroup]],uint group [[threadgroup_position_in_grid]]) {
  m5_vocab<3,4,true>(x,w,scales,biases,out,s,lane,group);
}
kernel void m5_vocab1(device const float4* x,device const uchar4* w,device const ushort* scales,
                      device const ushort* biases,device float* out,constant uint2& s,
                      uint lane [[thread_index_in_simdgroup]],uint group [[threadgroup_position_in_grid]]) {
  m5_vocab<1,4>(x,w,scales,biases,out,s,lane,group);
}
kernel void m5_vocab2(device const float4* x,device const uchar4* w,device const ushort* scales,
                      device const ushort* biases,device float* out,constant uint2& s,
                      uint lane [[thread_index_in_simdgroup]],uint group [[threadgroup_position_in_grid]]) {
  m5_vocab<2,8>(x,w,scales,biases,out,s,lane,group);
}
kernel void m5_vocab3(device const float4* x,device const uchar4* w,device const ushort* scales,
                      device const ushort* biases,device float* out,constant uint2& s,
                      uint lane [[thread_index_in_simdgroup]],uint group [[threadgroup_position_in_grid]]) {
  m5_vocab<3,8>(x,w,scales,biases,out,s,lane,group);
}
kernel void m5_affine_pair(device const float4* x,device const uchar4* w,device const ushort* scales,
                           device const ushort* biases,device float* out,constant uint2& s,
                           uint lane [[thread_index_in_simdgroup]],uint row [[threadgroup_position_in_grid]]) {
  float2 sum=0;
  for(uint j=lane;j<s.y/4;j+=32){
    uint i=row*(s.y/4)+j;
    float4 a=float4(w[i])*m5_read(scales[i/16])+m5_read(biases[i/16]);
    sum+=float2(dot(x[j],a),dot(x[j+s.y/4],a));
  }
  sum=simd_sum(sum);
  if(!lane){out[row]=sum.x;out[row+s.x]=sum.y;}
}

// Three causal positions share the weight reads. Each reduction follows
// the serial lane order so the target can sample at the same RNG steps.
kernel void m5_dense_three(device const uchar4* w,device const float4* x,device float* out,constant uint2& s,
                           uint lane [[thread_index_in_simdgroup]],uint gid [[threadgroup_position_in_grid]]) {
  float4 a=0,b=0,c=0;
  uint k=s.y/4;
  for(uint j=lane;j<k;j+=32){
    float4 u=x[j],v=x[k+j],z=x[2*k+j];
    for(uint i=0;i<4;i++){
      float4 r=float4(m5_byte_bias(as_type<uint>(w[(4*gid+i)*k+j])))-1136.5f;
      a[i]+=dot(u,r); b[i]+=dot(v,r); c[i]+=dot(z,r);
    }
  }
  a=simd_sum(a); b=simd_sum(b); c=simd_sum(c);
  if(!lane) {
    ((device float4*)out)[gid]=a;
    ((device float4*)out)[s.x/4+gid]=b;
    ((device float4*)out)[s.x/2+gid]=c;
  }
}
kernel void m5_affine_three(device const float4* x,device const uchar4* w,device const ushort* scales,
                           device const ushort* biases,device float* out,constant uint2& s,
                           uint lane [[thread_index_in_simdgroup]],uint row [[threadgroup_position_in_grid]]) {
  float2 sum=0;float third=0;
  uint k=s.y/4;
  for(uint j=lane;j<k;j+=32){
    uint i=row*k+j;
    float4 a=float4(w[i])*m5_read(scales[i/16])+m5_read(biases[i/16]);
    sum+=float2(dot(x[j],a),dot(x[j+k],a)); third+=dot(x[j+k*2],a);
  }
  sum=simd_sum(sum);
  third=simd_sum(third);
  if(!lane){out[row]=sum.x;out[row+s.x]=sum.y;out[row+2*s.x]=third;}
}

// Parallel argmax and optional draft probability. The target still samples
// the unmodified full vocabulary using its own per-position RNG step.
kernel void m5_peak(device const float* x,device uint2* partial,constant uint& unused,
                    uint lane [[thread_index_in_simdgroup]], uint g [[threadgroup_position_in_grid]]) {
  uint i=g*32+lane;
  float v=x[i],m=simd_max(v);
  uint idx=simd_min(v==m?i:0xffffffffu);
  if(!lane) partial[g]=uint2(as_type<uint>(m),idx);
}

kernel void m5_argmax(device const uint2* partial,device uint* tok,constant uint& pos,
                      uint t [[thread_index_in_threadgroup]]) {
  threadgroup float scratch[32];
  threadgroup uint ids[32];
  float v=-INFINITY;uint best=0xffffffffu;
  for(uint j=t;j<8192;j+=1024) {
    uint2 pair=partial[j];
    float val=as_type<float>(pair.x);
    if(val>v || (val==v && pair.y<best)){v=val;best=pair.y;}
  }
  float m=tg_max(v,scratch,t,1024);
  uint idx=simd_min(v==m?best:0xffffffffu);
  if(!(t%32)) ids[t/32]=idx;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if(t<32){
    uint result=simd_min(ids[t]);
    if(!t) tok[pos]=min(result,262143u);
  }
}

kernel void m5_mass(device const float* logits,device const uint* tokens,device float* mass,
                    constant uint& pos,uint t [[thread_index_in_threadgroup]],
                    uint g [[threadgroup_position_in_grid]]) {
  threadgroup float scratch[32];
  float v=exp(logits[g*256+t]-logits[tokens[pos]]);
  float total=tg_sum(v,scratch,t,256);
  if(!t) mass[g]=total;
}
kernel void m5_confidence(device const float* mass,device float* result,constant uint& unused,
                          uint t [[thread_index_in_threadgroup]]) {
  threadgroup float scratch[32];
  float total=tg_sum(mass[t],scratch,t,1024);
  if(!t) result[0]=1.f/total;
}

// Compute the runner-up and normalizer together. Keep the candidate IDs
// on device; the host needs only the dispatch choice.
kernel void m5_choices(device const float* logits, device const uint* tokens, device uint4* parts,
                       constant uint& pos, uint g [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
  threadgroup float scratch[32];
  threadgroup uint ids[8];
  uint i=g*256+t, first=tokens[pos];
  float mass=exp(logits[i]-logits[first]);
  float total=tg_sum(mass,scratch,t,256);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float v=i==first ? -INFINITY : logits[i];
  float best=tg_max(v,scratch,t,256);
  uint id=simd_min(v==best ? i : 0xffffffffu);
  if (!(t%32)) ids[t/32]=id;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if(t<32) {
    uint winner=simd_min(t<8 ? ids[t] : 0xffffffffu);
    if(!t) parts[g]=uint4(as_type<uint>(total),as_type<uint>(best),winner,0);
  }
}
kernel void m5_plan(device const uint4* parts, device const float* logits, device uint* tokens,
                    device uint* decision, constant uint& pos, uint t [[thread_index_in_threadgroup]]) {
  threadgroup float scratch[32];
  threadgroup uint ids[32];
  uint4 p=parts[t];
  float total=tg_sum(as_type<float>(p.x),scratch,t,1024);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float best=tg_max(as_type<float>(p.y),scratch,t,1024);
  uint id=simd_min(as_type<float>(p.y)==best ? p.z : 0xffffffffu);
  if(!(t%32)) ids[t/32]=id;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if(t<32) {
    uint winner=simd_min(ids[t]);
    if(!t) {
      uint first=tokens[pos];
      float p1=1.f/total, p2=p1*exp(best-logits[first]);
      tokens[pos+1]=winner;
      decision[0]=(first!=2 && p1>=0.80f) ? 2 : (winner!=2 && p2>=0.12f ? 3 : 1);
    }
  }
}

// Shared exponential race. Each absolute sampling step has a fresh field
// of random variates, reused only between proposal and target at that step.
inline uint m5_mix32(uint v) {
  uint state=v*747796405u+2891336453u;
  uint word=((state>>((state>>28u)+4u))^state)*277803737u;
  return (word>>22u)^word;
}
kernel void m5_race(device const float* x,device uint2* partial,constant uint4& s,
                    uint lane [[thread_index_in_simdgroup]], uint2 g [[threadgroup_position_in_grid]]) {
  uint i=g.x*32+lane;
  uint key=m5_mix32(s.x^m5_mix32(s.y+g.y));
  float u=(float(m5_mix32(key^i)>>9)+0.5f)*0x1p-23f;
  float score=x[g.y*262144+i]-as_type<float>(s.z)*log(-log(u));
  float best=simd_max(score);
  uint idx=simd_min(score==best ? i : 0xffffffffu);
  if(!lane) partial[g.y*8192+g.x]=uint2(as_type<uint>(best),idx);
}
