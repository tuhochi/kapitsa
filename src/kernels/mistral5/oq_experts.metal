// A row's first, fifth, ... occurrence of an expert owns the next four
// products. Preserve the original output slots for the weighted reduction.
kernel void m5_bundle(device const uint* ids, device uint4* bundles, constant uint& count,
                      uint i [[thread_position_in_grid]]) {
  if(i>=count) return;
  uint key=ids[i], rank=0;
  for(uint j=0;j<i;j++) rank+=ids[j]==key;
  uint4 slots=uint4(0xffffffffu);
  if(!(rank%4)) {
    slots[0]=i;
    uint z=1;
    for(uint j=i+1;j<count && z<4;j++) if(ids[j]==key) slots[z++]=j;
  }
  bundles[i]=slots;
}

kernel void m5_bundle25(device const uint4* weights, device const float* x, device float* out,
                         device const uint* ids, device const uint4* bundles, constant uint2& shape,
                         uint lane [[thread_index_in_simdgroup]], uint2 gid [[threadgroup_position_in_grid]]) {
  uint4 slots=bundles[gid.y];
  if(slots.x==0xffffffffu) return;
  gid.y=slots.x;
  if(slots.y==0xffffffffu) m5_dot<20,4>(weights,x,out,shape,lane,gid,ids[gid.y]);
  else m5_dot<20,4,4>(weights,x,out,shape,lane,gid,ids[gid.y],slots);
}

kernel void m5_bundle30(device const uint4* weights, device const float* x, device float* out,
                         device const uint* ids, device const uint4* bundles, constant uint2& shape,
                         uint lane [[thread_index_in_simdgroup]], uint2 gid [[threadgroup_position_in_grid]]) {
  uint4 slots=bundles[gid.y];
  if(slots.x==0xffffffffu) return;
  gid.y=slots.x;
  if(slots.y==0xffffffffu) m5_dot<24,4>(weights,x,out,shape,lane,gid,ids[gid.y]);
  else m5_dot<24,4,4>(weights,x,out,shape,lane,gid,ids[gid.y],slots);
}

// Compact the active groups so the projections never dispatch empty rows.
// Every expert occurs at most once per token. The list stores original slots.
kernel void m5_group_list(device const uint* ids, device uint4* bundles, device uint* args,
                          constant uint2& config, uint t [[thread_index_in_threadgroup]]) {
  uint count=config.x, width=config.y;
  threadgroup atomic_uint used[512], next;
  threadgroup uint starts[512];
  device uint* ranks=args+6;
  atomic_store_explicit(used+t,0,memory_order_relaxed);
  if(!t) atomic_store_explicit(&next,0,memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for(uint i=t;i<count;i+=512) ranks[i]=atomic_fetch_add_explicit(used+ids[i],1,memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint n=(atomic_load_explicit(used+t,memory_order_relaxed)+width-1)/width;
  starts[t]=atomic_fetch_add_explicit(&next,n,memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint groups=atomic_load_explicit(&next,memory_order_relaxed);
  if(!t) {
    args[0]=width==4?1024:128;args[1]=groups;args[2]=1;
    args[3]=width==4?192:24;args[4]=groups;args[5]=1;
  }
  for(uint i=t;i<groups*(width/4);i+=512) bundles[i]=uint4(0xffffffffu);
  threadgroup_barrier(mem_flags::mem_device);
  for(uint i=t;i<count;i+=512) ((device uint*)bundles)[starts[ids[i]]*width+ranks[i]]=i;
}

// One SIMD group reconstructs 32 x 64 coefficients, sharing the tile
// across batches of eight routed tokens in the original slot order.
template<uint W,uint B=1,uint G=1,bool Fast=false,typename T=float,bool Cache=false>
inline void m5_gather(device const uint4* weights, device const float* x, device float* out,
                      device const uint* ids, device const uint* list, constant uint2& s,
                      uint l, uint2 g, threadgroup T* tile) {
  constexpr uint extra=W/4-4;
  uint subgroup=l/32;
  l%=32;
  uint n=s.x,k=s.y, row=g.x*32, group=(l/4)%4;
  device const uint* slots=list+g.y*8*B*G+subgroup*8*B;
  uint expert=ids[list[g.y*8*B*G]];
  uint r=(l/4&4)+(l/2)%4,c=(l/4&2)*2+(l%2)*2;
  simdgroup_float8x8 acc[B][4];
  for(uint u=0;u<B;u++) for(uint j=0;j<4;j++) acc[u][j]=simdgroup_float8x8(0);
  float sum[B]={};
  // Each lane uses the same routed slots across all input tiles.
  uint slot_ids[B];
  if(Cache) for(uint u=0;u<B;u++) slot_ids[u]=slots[u*8+r];
  for(uint col=0;col<k;col+=64) {
    uint base=col&~511u, count=min(32u,(k-base)/16);
    device const uint4* t=weights+(((expert*n+row)/16+l/16)*(k/16)+base/16)*(W/4)+(col-base)/16+l%4;
    uint4 front=t[group*count];
    uint words[1+W/4];
    uint last=((group+3)&3)*extra+extra-1;
    words[0]=t[(4+last/4)*count][last%4];
    for(uint i=0;i<4;i++) words[1+i]=front[i];
    for(uint i=0;i<extra;i++){
      uint pos=group*extra+i;
      words[5+i]=t[(4+pos/4)*count][pos%4];
    }
    // Align the second subgroup's two rows to a fixed bit offset before
    // unpacking. This makes every inner word index and shift a constant.
    if(Fast && subgroup) {
      if(W==20){
        words[0]=(words[2]<<16)|(words[3]>>16);
        words[1]=(words[3]<<16)|(words[4]>>16);
        words[2]=(words[4]<<16)|(words[5]>>16);
        words[3]=words[5]<<16;
      } else {
        words[0]=words[3];words[1]=words[4];words[2]=words[5];words[3]=words[6];
      }
    }
    if(G==1) simdgroup_barrier(mem_flags::mem_threadgroup);
    else threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for(uint ii=0;ii<16/G;ii++) {
      uint i=ii+subgroup*(16/G);
      uint shift=((Fast?ii:i)+1)*(W/2), a=shift/32,b=shift%32;
      uint v=b?(words[a]<<b)|(words[a+1]>>(32-b)):words[a];
      uint h=v*m5_mul[i%4], bytes=h+(h&0x87878787u)*17u;
      vec<T,4> decoded=vec<T,4>(m5_byte_bias(bytes))-T(sizeof(T)==2?1150.f:1150.35546875f);
      ((threadgroup vec<T,4>*)tile)[(l/4*4+i/4)*17+l%4*4+i%4]=decoded;
    }
    if(G==1) simdgroup_barrier(mem_flags::mem_threadgroup);
    else threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for(uint h=0;h<64;h+=8){
      simdgroup_matrix<T,8,8> a[B];
      #pragma unroll
      for(uint u=0;u<B;u++){
        uint slot=Cache?slot_ids[u]:slots[u*8+r];
        float2 v=slot==0xffffffffu?float2(0):((device const float2*)x)[(slot*k+col+h+c)/2];
        if(sizeof(T)==2) sum[u]+=v.x+v.y;
        a[u].thread_elements()[0]=v.x;
        a[u].thread_elements()[1]=v.y;
      }
      #pragma unroll
      for(uint j=0;j<4;j++){
        simdgroup_matrix<T,8,8> b;
        simdgroup_load(b,tile+j*8*68+h,68,ulong2(0),true);
        for(uint u=0;u<B;u++) simdgroup_multiply_accumulate(acc[u][j],a[u],b,acc[u][j]);
      }
    }
  }
  for(uint u=0;u<B;u++){
    uint slot=Cache?slot_ids[u]:slots[u*8+r];
    float bias=0;
    if(sizeof(T)==2) {
      // Four lanes per row account for the fractional zero point.
      float v=sum[u]+simd_shuffle_xor(sum[u],1);
      bias=(v+simd_shuffle_xor(v,8))*0.35546875f;
    }
    if(slot!=0xffffffffu) for(uint j=0;j<4;j++) {
      out[slot*n+row+j*8+c]=(acc[u][j].thread_elements()[0]-bias);
      out[slot*n+row+j*8+c+1]=(acc[u][j].thread_elements()[1]-bias);
    }
  }
}

kernel void m5_gather25(device const uint4* weights, device const float* x, device float* out,
                         device const uint* ids, device const uint* list, constant uint2& shape,
                         uint lane [[thread_index_in_simdgroup]], uint2 gid [[threadgroup_position_in_grid]]) {
  threadgroup float tile[32*68];
  m5_gather<20>(weights,x,out,ids,list,shape,lane,gid,tile);
}

kernel void m5_gather30(device const uint4* weights, device const float* x, device float* out,
                         device const uint* ids, device const uint* list, constant uint2& shape,
                         uint lane [[thread_index_in_simdgroup]], uint2 gid [[threadgroup_position_in_grid]]) {
  threadgroup float tile[32*68];
  m5_gather<24>(weights,x,out,ids,list,shape,lane,gid,tile);
}

// Process the unrotated projections in 32-row tiles as well. Keep the
// multiply and accumulation in float for affine and BF16 input weights.
kernel void m5_plain_mm(device const float* x, device const ushort2* w, device const ushort* scales,
                        device const ushort* biases, device float* out, constant uint4& s,
                        uint l [[thread_index_in_simdgroup]], uint2 g [[threadgroup_position_in_grid]]) {
  uint r=(l/4&4)+(l/2)%4,c=(l/4&2)*2+(l%2)*2;
  uint n=g.x*32, m=g.y*32;
  simdgroup_float8x8 acc[4][4];
  for(int i=0;i<4;i++) for(int j=0;j<4;j++) acc[i][j]=simdgroup_float8x8(0);
  for(uint k=0;k<s.y;k+=8) {
    simdgroup_float8x8 a[4];
    #pragma unroll
    for(uint i=0;i<4;i++) {
      uint at=(n+i*8+r)*s.y+k+c;
      float2 v;
      if(s.w) v=float2(((device const uchar2*)w)[at/2])*m5_read(scales[at/64])+m5_read(biases[at/64]);
      else v=as_type<float2>(uint2(w[at/2])<<16);
      a[i].thread_elements()[0]=v.x;
      a[i].thread_elements()[1]=v.y;
    }
    #pragma unroll
    for(uint j=0;j<4;j++) {
      simdgroup_float8x8 b;
      uint at=(m+j*8+c)*s.y+k+r;
      b.thread_elements()[0]=x[at];
      b.thread_elements()[1]=x[at+s.y];
      for(uint i=0;i<4;i++) simdgroup_multiply_accumulate(acc[i][j],a[i],b,acc[i][j]);
    }
  }
  for(uint i=0;i<4;i++) for(uint j=0;j<4;j++) {
    for(uint b=0;b<2;b++) out[(m+8*j+c+b)*s.x+n+8*i+r]=m5_bf(acc[i][j].thread_elements()[b]);
  }
}
kernel void m5_g16_25(device const uint4* weights, device const float* x, device float* out,
                         device const uint* ids, device const uint* list, constant uint2& shape,
                         uint lane [[thread_index_in_simdgroup]], uint2 gid [[threadgroup_position_in_grid]]) {
  threadgroup float tile[32*68];
  m5_gather<20,2>(weights,x,out,ids,list,shape,lane,gid,tile);
}

kernel void m5_g16_30(device const uint4* weights, device const float* x, device float* out,
                         device const uint* ids, device const uint* list, constant uint2& shape,
                         uint lane [[thread_index_in_simdgroup]], uint2 gid [[threadgroup_position_in_grid]]) {
  threadgroup float tile[32*68];
  m5_gather<24,2>(weights,x,out,ids,list,shape,lane,gid,tile);
}

kernel void m5_g32_25(device const uint4* weights, device const float* x, device float* out,
                         device const uint* ids, device const uint* list, constant uint2& shape,
                         uint lane [[thread_index_in_simdgroup]], uint2 gid [[threadgroup_position_in_grid]]) {
  threadgroup float tile[32*68];
  m5_gather<20,4>(weights,x,out,ids,list,shape,lane,gid,tile);
}

kernel void m5_g32_30(device const uint4* weights, device const float* x, device float* out,
                         device const uint* ids, device const uint* list, constant uint2& shape,
                         uint lane [[thread_index_in_simdgroup]], uint2 gid [[threadgroup_position_in_grid]]) {
  threadgroup float tile[32*68];
  m5_gather<24,4>(weights,x,out,ids,list,shape,lane,gid,tile);
}

template<int N, int M, bool FP>
inline void m5_stream(device const uchar2* w,device const half* x,device float* out,constant uint4& s,
                      uint l,uint2 g) {
  uint r=(l/4&4)+(l/2)%4,c=(l/4&2)*2+(l%2)*2;
  uint n=g.x*N*8,m=g.y*M*8;
  simdgroup_float8x8 acc[M][N];
  for(int j=0;j<M;j++) for(int i=0;i<N;i++) acc[j][i]=simdgroup_float8x8(0);
  #pragma unroll 4
  for(uint k=0;k<s.y;k+=8) {
    simdgroup_half8x8 a[M];
    #pragma unroll
    for(int j=0;j<M;j++) simdgroup_load(a[j],x+(m+j*8)*s.y+k,s.y);
    #pragma unroll
    for(int i=0;i<N;i++) {
      simdgroup_half8x8 b;
      if(FP) simdgroup_load(b,((device const half*)w)+(n+i*8)*s.y+k,s.y,ulong2(0),true);
      else {
        b.thread_elements()[0]=half(((device const uchar*)w)[(n+i*8+c)*s.y+k+r])-half(112.5f);
        b.thread_elements()[1]=half(((device const uchar*)w)[(n+i*8+c+1)*s.y+k+r])-half(112.5f);
      }
      for(int j=0;j<M;j++) simdgroup_multiply_accumulate(acc[j][i],a[j],b,acc[j][i]);
    }
  }
  for(int j=0;j<M;j++) for(int i=0;i<N;i++) {
    float2 v=float2(acc[j][i].thread_elements()[0],acc[j][i].thread_elements()[1]);
    ((device float2*)out)[((m+8*j+r)*s.x+n+8*i+c)/2]=v*64.f;
  }
}

kernel void m5_s220(device const uchar2* w, device const half* x, device float* out, constant uint4& s,
                     uint lane [[thread_index_in_simdgroup]], uint2 g [[threadgroup_position_in_grid]]) {
  m5_stream<2,2,0>(w,x,out,s,lane,g);
}

kernel void m5_s221(device const uchar2* w, device const half* x, device float* out, constant uint4& s,
                     uint lane [[thread_index_in_simdgroup]], uint2 g [[threadgroup_position_in_grid]]) {
  m5_stream<2,2,1>(w,x,out,s,lane,g);
}

kernel void m5_s420(device const uchar2* w, device const half* x, device float* out, constant uint4& s,
                     uint lane [[thread_index_in_simdgroup]], uint2 g [[threadgroup_position_in_grid]]) {
  m5_stream<4,2,0>(w,x,out,s,lane,g);
}

kernel void m5_s421(device const uchar2* w, device const half* x, device float* out, constant uint4& s,
                     uint lane [[thread_index_in_simdgroup]], uint2 g [[threadgroup_position_in_grid]]) {
  m5_stream<4,2,1>(w,x,out,s,lane,g);
}

kernel void m5_s440(device const uchar2* w, device const half* x, device float* out, constant uint4& s,
                     uint lane [[thread_index_in_simdgroup]], uint2 g [[threadgroup_position_in_grid]]) {
  m5_stream<4,4,0>(w,x,out,s,lane,g);
}

kernel void m5_s441(device const uchar2* w, device const half* x, device float* out, constant uint4& s,
                     uint lane [[thread_index_in_simdgroup]], uint2 g [[threadgroup_position_in_grid]]) {
  m5_stream<4,4,1>(w,x,out,s,lane,g);
}

// Expand each weight just once per batch. BF16 inputs and the affine
// dequantization stay in FP32, including the multiply's accumulator.
kernel void m5_expand_plain(device const ushort4* w,device const ushort* scales,device const ushort* biases,
                            device float4* y,constant uint& affine,uint t [[thread_position_in_grid]]) {
  if(affine) y[t]=float4(((device const uchar4*)w)[t])*m5_read(scales[t/16])+m5_read(biases[t/16]);
  else y[t]=as_type<float4>(uint4(w[t])<<16);
}
template<uint Rows>
inline void m5_plain_product(device const float* w,device const float* x,device float* out,
                             constant uint4& s,uint l,uint2 g) {
  uint r=(l/4&4)+(l/2)%4,c=(l/4&2)*2+(l%2)*2;
  uint n=g.x*32,m=g.y*Rows*8;
  simdgroup_float8x8 acc[Rows][4];
  for(int j=0;j<Rows;j++) for(int i=0;i<4;i++) acc[j][i]=simdgroup_float8x8(0);
  #pragma unroll 2
  for(uint k=0;k<s.y;k+=8) {
    simdgroup_float8x8 a[Rows];
    #pragma unroll
    for(int j=0;j<Rows;j++) simdgroup_load(a[j],x+min(m+j*8,(s.z-1)&~7u)*s.y+k,s.y);
    #pragma unroll
    for(int i=0;i<4;i++) {
      simdgroup_float8x8 b;
      simdgroup_load(b,w+(n+i*8)*s.y+k,s.y,ulong2(0),true);
      for(int j=0;j<Rows;j++) simdgroup_multiply_accumulate(acc[j][i],a[j],b,acc[j][i]);
    }
  }
  for(int j=0;j<Rows;j++) for(int i=0;i<4;i++) {
    if(m+8*j+r>=s.z) continue;
    uint at=(m+8*j+r)*s.x+n+8*i+c;
    out[at]=m5_bf(acc[j][i].thread_elements()[0]);
    out[at+1]=m5_bf(acc[j][i].thread_elements()[1]);
  }
}

kernel void m5_stream_plain(device const float* w,device const float* x,device float* out,constant uint4& s,
                            uint l [[thread_index_in_simdgroup]],uint2 g [[threadgroup_position_in_grid]]) {
  m5_plain_product<2>(w,x,out,s,l,g);
}
kernel void m5_plain24(device const float* w,device const float* x,device float* out,constant uint4& s,
                            uint l [[thread_index_in_simdgroup]],uint2 g [[threadgroup_position_in_grid]]) {
  m5_plain_product<3>(w,x,out,s,l,g);
}
kernel void m5_duo16_25(device const uint4* weights, device const float* x, device float* out,
                         device const uint* ids, device const uint* list, constant uint2& shape,
                         uint tid [[thread_index_in_threadgroup]], uint2 gid [[threadgroup_position_in_grid]]) {
  threadgroup float tile[32*68];
  m5_gather<20,1,2>(weights,x,out,ids,list,shape,tid,gid,tile);
}

kernel void m5_duo16_30(device const uint4* weights, device const float* x, device float* out,
                         device const uint* ids, device const uint* list, constant uint2& shape,
                         uint tid [[thread_index_in_threadgroup]], uint2 gid [[threadgroup_position_in_grid]]) {
  threadgroup float tile[32*68];
  m5_gather<24,1,2>(weights,x,out,ids,list,shape,tid,gid,tile);
}

kernel void m5_duo32_25(device const uint4* weights, device const float* x, device float* out,
                         device const uint* ids, device const uint* list, constant uint2& shape,
                         uint tid [[thread_index_in_threadgroup]], uint2 gid [[threadgroup_position_in_grid]]) {
  threadgroup float tile[32*68];
  m5_gather<20,2,2>(weights,x,out,ids,list,shape,tid,gid,tile);
}

kernel void m5_duo32_30(device const uint4* weights, device const float* x, device float* out,
                         device const uint* ids, device const uint* list, constant uint2& shape,
                         uint tid [[thread_index_in_threadgroup]], uint2 gid [[threadgroup_position_in_grid]]) {
  threadgroup float tile[32*68];
  m5_gather<24,2,2>(weights,x,out,ids,list,shape,tid,gid,tile);
}

// Diagnostic: reuse the same register operands for every matrix instruction.
// This measures sustained arithmetic throughput without per-step device reads.
template<typename T, int M>
inline void m5_register_test(device const half* x,device float* y,constant uint& loops,uint t,uint g) {
  simdgroup_matrix<T,8,8> a[M],b[4];
  simdgroup_float8x8 acc[M][4];
  for(int j=0;j<M;j++) {
    for(int h=0;h<2;h++) a[j].thread_elements()[h]=T(x[g*512+j*64+2*t+h]);
    for(int i=0;i<4;i++) acc[j][i]=simdgroup_float8x8(0);
  }
  for(int i=0;i<4;i++) for(int h=0;h<2;h++)
    b[i].thread_elements()[h]=T(x[g*512+256+i*64+2*t+h]);
  #pragma clang loop unroll(disable)
  for(uint rep=0;rep<loops;rep++){
    #pragma unroll
    for(int j=0;j<M;j++) {
      #pragma unroll
      for(int i=0;i<4;i++) simdgroup_multiply_accumulate(acc[j][i],a[j],b[i],acc[j][i]);
    }
  }
  for(int j=0;j<M;j++) for(int i=0;i<4;i++) for(int h=0;h<2;h++)
    y[(g*M*4+j*4+i)*64+2*t+h]=acc[j][i].thread_elements()[h];
}
#define M5_REG(NAME,TYPE,M) \
kernel void NAME(device const half* x,device float* y,constant uint& loops, \
                 uint t [[thread_index_in_simdgroup]],uint g [[threadgroup_position_in_grid]]) { \
  m5_register_test<TYPE,M>(x,y,loops,t,g); \
}
M5_REG(m5_reg_h1,half,1)
M5_REG(m5_reg_h2,half,2)
M5_REG(m5_reg_h3,half,3)
M5_REG(m5_reg_h4,half,4)
M5_REG(m5_reg_f1,float,1)
M5_REG(m5_reg_f2,float,2)
M5_REG(m5_reg_f3,float,3)
M5_REG(m5_reg_f4,float,4)
#undef M5_REG
kernel void m5_align16_25(device const uint4* weights, device const float* x, device float* out,
                         device const uint* ids, device const uint* list, constant uint2& shape,
                         uint tid [[thread_index_in_threadgroup]], uint2 gid [[threadgroup_position_in_grid]]) {
  threadgroup float tile[32*68];
  m5_gather<20,1,2,true>(weights,x,out,ids,list,shape,tid,gid,tile);
}

kernel void m5_align16_30(device const uint4* weights, device const float* x, device float* out,
                         device const uint* ids, device const uint* list, constant uint2& shape,
                         uint tid [[thread_index_in_threadgroup]], uint2 gid [[threadgroup_position_in_grid]]) {
  threadgroup float tile[32*68];
  m5_gather<24,1,2,true>(weights,x,out,ids,list,shape,tid,gid,tile);
}

kernel void m5_align32_25(device const uint4* weights, device const float* x, device float* out,
                         device const uint* ids, device const uint* list, constant uint2& shape,
                         uint tid [[thread_index_in_threadgroup]], uint2 gid [[threadgroup_position_in_grid]]) {
  threadgroup float tile[32*68];
  m5_gather<20,2,2,true>(weights,x,out,ids,list,shape,tid,gid,tile);
}

kernel void m5_align32_30(device const uint4* weights, device const float* x, device float* out,
                         device const uint* ids, device const uint* list, constant uint2& shape,
                         uint tid [[thread_index_in_threadgroup]], uint2 gid [[threadgroup_position_in_grid]]) {
  threadgroup float tile[32*68];
  m5_gather<24,2,2,true>(weights,x,out,ids,list,shape,tid,gid,tile);
}

kernel void m5_center16_25(device const uint4* weights, device const float* x, device float* out,
                         device const uint* ids, device const uint* list, constant uint2& shape,
                         uint tid [[thread_index_in_threadgroup]], uint2 gid [[threadgroup_position_in_grid]]) {
  threadgroup half tile[32*68];
  m5_gather<20,1,2,true,half>(weights,x,out,ids,list,shape,tid,gid,tile);
}

kernel void m5_center16_30(device const uint4* weights, device const float* x, device float* out,
                         device const uint* ids, device const uint* list, constant uint2& shape,
                         uint tid [[thread_index_in_threadgroup]], uint2 gid [[threadgroup_position_in_grid]]) {
  threadgroup half tile[32*68];
  m5_gather<24,1,2,true,half>(weights,x,out,ids,list,shape,tid,gid,tile);
}

kernel void m5_center32_25(device const uint4* weights, device const float* x, device float* out,
                         device const uint* ids, device const uint* list, constant uint2& shape,
                         uint tid [[thread_index_in_threadgroup]], uint2 gid [[threadgroup_position_in_grid]]) {
  threadgroup half tile[32*68];
  m5_gather<20,2,2,true,half>(weights,x,out,ids,list,shape,tid,gid,tile);
}

kernel void m5_center32_30(device const uint4* weights, device const float* x, device float* out,
                         device const uint* ids, device const uint* list, constant uint2& shape,
                         uint tid [[thread_index_in_threadgroup]], uint2 gid [[threadgroup_position_in_grid]]) {
  threadgroup half tile[32*68];
  m5_gather<24,2,2,true,half>(weights,x,out,ids,list,shape,tid,gid,tile);
}

kernel void m5_cached32_25(device const uint4* weights, device const float* x, device float* out,
                         device const uint* ids, device const uint* list, constant uint2& shape,
                         uint tid [[thread_index_in_threadgroup]], uint2 gid [[threadgroup_position_in_grid]]) {
  threadgroup half tile[32*68];
  m5_gather<20,2,2,true,half,true>(weights,x,out,ids,list,shape,tid,gid,tile);
}

kernel void m5_cached32_30(device const uint4* weights, device const float* x, device float* out,
                         device const uint* ids, device const uint* list, constant uint2& shape,
                         uint tid [[thread_index_in_threadgroup]], uint2 gid [[threadgroup_position_in_grid]]) {
  threadgroup half tile[32*68];
  m5_gather<24,2,2,true,half,true>(weights,x,out,ids,list,shape,tid,gid,tile);
}

// Store the four adjacent 8x8 right operands in SIMD lane order.
// One lane reads its eight bytes in a single transaction.
kernel void m5_tile_weights(device const uchar* src, device uint2* dst, constant uint2& s,
                            uint l [[thread_index_in_simdgroup]], uint2 g [[threadgroup_position_in_grid]]) {
  uint r=(l/4&4)+(l/2)%4,c=(l/4&2)*2+(l%2)*2;
  for(uint i=0;i<8;i++) {
    uint k=g.y*64+8*i;
    uchar4 a,b;
    for(uint j=0;j<4;j++) {
      a[j]=src[(g.x*32+j*8+c)*s.y+k+r];
      b[j]=src[(g.x*32+j*8+c+1)*s.y+k+r];
    }
    dst[(g.x*(s.y/8)+k/8)*32+l]=uint2(as_type<uint>(a),as_type<uint>(b));
  }
}
kernel void m5_s442(device const uint2* w,device const half* x,device float* out,constant uint4& s,
                    uint l [[thread_index_in_simdgroup]],uint2 g [[threadgroup_position_in_grid]]) {
  uint r=(l/4&4)+(l/2)%4,c=(l/4&2)*2+(l%2)*2;
  uint n=g.x*32,m=g.y*32;
  simdgroup_float8x8 acc[4][4];
  for(int j=0;j<4;j++) for(int i=0;i<4;i++) acc[j][i]=simdgroup_float8x8(0);
  #pragma unroll 4
  for(uint k=0;k<s.y;k+=8) {
    uint2 v=w[(g.x*(s.y/8)+k/8)*32+l];
    half4 lo=half4(as_type<uchar4>(v.x))-half(112.5f);
    half4 hi=half4(as_type<uchar4>(v.y))-half(112.5f);
    simdgroup_half8x8 a[4];
    for(int j=0;j<4;j++) simdgroup_load(a[j],x+(m+j*8)*s.y+k,s.y);
    for(int i=0;i<4;i++) {
      simdgroup_half8x8 b;
      b.thread_elements()[0]=lo[i];
      b.thread_elements()[1]=hi[i];
      for(int j=0;j<4;j++) simdgroup_multiply_accumulate(acc[j][i],a[j],b,acc[j][i]);
    }
  }
  for(int j=0;j<4;j++) for(int i=0;i<4;i++) {
    float2 v=float2(acc[j][i].thread_elements()[0],acc[j][i].thread_elements()[1]);
    ((device float2*)out)[((m+8*j+r)*s.x+n+8*i+c)/2]=v*64.f;
  }
}
