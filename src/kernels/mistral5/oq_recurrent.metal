template<bool Save> inline void m5_conv_body(device const float* x, device const ushort* weight, device float* history,
                    device float* out, constant uint2& shape, uint i, device float* saved, device float* second, device float* result) {
  float a=shape.y ? history[i] : 0;
  float b=shape.y ? history[16896+i] : 0;
  float c=shape.y ? history[2*16896+i] : 0;
  for (uint r=0;r<shape.x;r++) {
    float d=x[r*18432+i];
    float sum=a*m5_read(weight[4*i])+b*m5_read(weight[4*i+1])+c*m5_read(weight[4*i+2])+d*m5_read(weight[4*i+3]);
    out[r*16896+i]=m5_bf(silu(m5_bf(sum)));
    a=b; b=c; c=d;
    if(Save && shape.x==3 && r==1) {second[i]=a;second[16896+i]=b;second[33792+i]=c;}
    if(Save && !r) {saved[i]=a;saved[16896+i]=b;saved[33792+i]=c;}
  }
  result[i]=a; result[16896+i]=b; result[2*16896+i]=c;
}
kernel void m5_conv(device const float* x, device const ushort* weight, device float* history,
                    device float* out, constant uint2& shape, uint i [[thread_position_in_grid]]) {
  m5_conv_body<false>(x,weight,history,out,shape,i,nullptr,nullptr,history);
}
kernel void m5_conv_pair(device const float* x, device const ushort* weight, device float* history,
                    device float* out, device float* saved, device float* second, constant uint2& shape, uint i [[thread_position_in_grid]]) {
  m5_conv_body<true>(x,weight,history,out,shape,i,saved,second,history);
}
kernel void m5_conv_branch(device const float* x,device const ushort* weight,device float* parent,
                            device float* out,device float* result,constant uint2& shape,uint i [[thread_position_in_grid]]) {
  m5_conv_body<false>(x,weight,parent,out,shape,i,nullptr,nullptr,result);
}

template<bool Save> inline void m5_gdp_body(device const float4* qkv, device const float* gates, device const float* a,
                   device const float* dt, device float4* state, device float* out,
                   constant uint2& shape, uint lane,
                   uint v, device float4* saved, device float4* second, device float4* result) {
  uint h=v/64;
  float4 s=shape.y ? state[v*32+lane] : float4(0);
  for (uint row=0;row<shape.x;row++) {
    device const float4* x=qkv+row*4224;
    s*=exp(-exp(a[h])*softplus(gates[row*96+h]+dt[h]));
    for (uint j=0;j<3;j++) {
      uint step=h*3+j;
      float4 k=x[768+step*32+lane];
      k*=rsqrt(simd_sum(dot(k,k))+1e-6f);
      float val=((device const float*)x)[12288+step*64+v%64];
      s+=k*(sigmoid(gates[row*96+24+step])*(val-simd_sum(dot(s,k))));
    }
    if(Save && shape.x==3 && row==1) second[v*32+lane]=s;
    if(Save && !row) saved[v*32+lane]=s;
    float4 q=x[h*32+lane];
    float res=simd_sum(dot(s,q))*rsqrt(simd_sum(dot(q,q))+1e-6f)*0.08838834765f;
    if (!lane) out[row*1536+v]=m5_bf(res);
  }
  result[v*32+lane]=s;
}
kernel void m5_gdp(device const float4* qkv, device const float* gates, device const float* a,
                   device const float* dt, device float4* state, device float* out,
                   constant uint2& shape, uint lane [[thread_index_in_simdgroup]],
                   uint v [[threadgroup_position_in_grid]]) {
  m5_gdp_body<false>(qkv,gates,a,dt,state,out,shape,lane,v,nullptr,nullptr,state);
}
kernel void m5_gdp_pair(device const float4* qkv, device const float* gates, device const float* a,
                   device const float* dt, device float4* state, device float* out,
                   device float4* saved, device float4* second, constant uint2& shape, uint lane [[thread_index_in_simdgroup]],
                   uint v [[threadgroup_position_in_grid]]) {
  m5_gdp_body<true>(qkv,gates,a,dt,state,out,shape,lane,v,saved,second,state);
}
kernel void m5_gdp_branch(device const float4* qkv, device const float* gates, device const float* a,
                   device const float* dt, device float4* parent, device float* out, device float4* result,
                   constant uint2& shape,uint lane [[thread_index_in_simdgroup]], uint v [[threadgroup_position_in_grid]]) {
  m5_gdp_body<false>(qkv,gates,a,dt,parent,out,shape,lane,v,nullptr,nullptr,result);
}

kernel void m5_gate_norm(device const float* x, device const float* gates, device const ushort* w,
                         device float* out, uint lane [[thread_index_in_simdgroup]], uint2 g [[threadgroup_position_in_grid]]) {
  uint i=g.x*64+lane*2, p=g.y*1536+i;
  float2 v=((device const float2*)x)[p/2];
  v.x*=silu(gates[g.y*18432+16896+i]);
  v.y*=silu(gates[g.y*18432+16896+i+1]);
  v*=rsqrt(simd_sum(dot(v,v))/64.f+1e-5f);
  out[p]=m5_bf(v.x*m5_read(w[i]));
  out[p+1]=m5_bf(v.y*m5_read(w[i+1]));
}

kernel void m5_layer_norm(device const float* x, device const ushort* w, device const ushort* bias,
                          device float* out, constant uint& width,
                          uint t [[thread_index_in_threadgroup]], uint row [[threadgroup_position_in_grid]]) {
  threadgroup float scratch[32];
  float sum=0, ss=0;
  for (uint j=t;j<width;j+=128) sum+=x[row*width+j];
  float mean=tg_sum(sum,scratch,t,128)/width;
  for (uint j=t;j<width;j+=128) {
    float a=x[row*width+j]-mean;
    ss+=a*a;
  }
  float scale=rsqrt(tg_sum(ss,scratch,t,128)/width+1e-6f);
  for (uint j=t;j<width;j+=128)
    out[row*width+j]=m5_bf((x[row*width+j]-mean)*scale*m5_read(w[j])+m5_read(bias[j]));
}

// Normalize each key once for the 64 recurrent values that consume it.
kernel void m5_prepare(device float4* data, device float* gates, device const float* a,
                       device const float* dt, device float* norms, constant uint& unused,
                       uint lane [[thread_index_in_simdgroup]], uint2 g [[threadgroup_position_in_grid]]) {
  uint h=g.x,row=g.y;
  device float4* x=data+row*4224;
  float4 q=x[h*32+lane];
  float inv=rsqrt(simd_sum(dot(q,q))+1e-6f);
  if(!lane) {
    norms[row*24+h]=inv;
    gates[row*96+h]=exp(-exp(a[h])*softplus(gates[row*96+h]+dt[h]));
  }
  for(uint j=0;j<3;j++){
    uint step=h*3+j, i=768+step*32+lane;
    float4 k=x[i];
    x[i]=k*rsqrt(simd_sum(dot(k,k))+1e-6f);
    if(!lane) gates[row*96+24+step]=sigmoid(gates[row*96+24+step]);
  }
}

kernel void m5_recur(device const float4* qkv, device const float* gates, device const float* norms,
                     device float4* state, device float* out, constant uint2& shape,
                     uint lane [[thread_index_in_simdgroup]], uint v [[threadgroup_position_in_grid]]) {
  uint h=v/64;
  float4 s=shape.y ? state[v*32+lane] : float4(0);
  for(uint row=0;row<shape.x;row++){
    device const float4* x=qkv+row*4224;
    s*=gates[row*96+h];
    #pragma unroll
    for(uint j=0;j<3;j++){
      uint step=h*3+j;
      float4 k=x[768+step*32+lane];
      float val=((device const float*)x)[12288+step*64+v%64];
      s+=k*(gates[row*96+24+step]*(val-simd_sum(dot(s,k))));
    }
    float res=simd_sum(dot(s,x[h*32+lane]))*norms[row*24+h]*0.08838834765f;
    if(!lane) out[row*1536+v]=m5_bf(res);
  }
  state[v*32+lane]=s;
}
