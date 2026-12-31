// FP32, NHWC. Keep all intermediate activations resident on the GPU.
__device__ float swoosh(float x, bool left) {
    float z = x - (left ? 4.f : 1.f);
    return fmaxf(z, 0.f) + log1pf(expf(-fabsf(z))) - .08f*x - (left ? .035f : .3132617f);
}

extern "C" __global__ void conv0(const float *x, const float *w, const float *bias, float *y, int n) {
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;
    int c = i%8, f = i/8%80, t = i/640;
    float sum = bias[c];
    for (int a=0; a<3; ++a) for (int b=0; b<3; ++b) {
        int col = f+b-1;
        if (col >= 0 && col < 80) sum += x[(t+a)*80 + col]*w[c*9 + a*3 + b];
    }
    y[i] = swoosh(sum, false);
}

// Form rows of 3x3 patches in the same tap-major order as the repacked weights.
extern "C" __global__ void unfold(const float *x, float *y, int n, int channels, int width, int stride) {
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;
    int tap = i/channels%9, row = i/(channels*9), cols=(width-1)/2;
    int t = row/cols*stride + tap/3, f = row%cols*2 + tap%3;
    y[i] = x[(t*width+f)*channels + i%channels];
}

extern "C" __global__ void depth(const float *x, const float *w, const float *bias, float *y, int rows) {
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= rows*128) return;
    int c = i%128, f = i/128%19, t = i/(128*19);
    float sum = bias[c];
    for (int a=0; a<7; ++a) for (int b=0; b<7; ++b) {
        int u = t+a-3, v = f+b-3;
        if (u >= 0 && u < rows/19 && v >= 0 && v < 19)
            sum += x[(u*19+v)*128+c]*w[c*49+a*7+b];
    }
    y[i] = sum;
}

#ifndef HOST_TEST
// 16x16 threads cooperate on a 32x32 tile. Mask tail rows, columns and K.
extern "C" __global__ void linear(const float *x, const float *w, const float *bias, float *y,
                                  int rows, int k, int cols, int act) {
    __shared__ float X[32][17], W[32][17];
    int a=threadIdx.y, b=threadIdx.x;
    int r=blockIdx.y*32+a, c=blockIdx.x*32+b;
    float acc[2][2] = {};
    for(int p=0; p<k; p+=16) {
        for(int s=0; s<32; s+=16) {
            X[a+s][b] = r+s<rows && p+b<k ? x[(r+s)*k+p+b] : 0;
            int wc=blockIdx.x*32+a+s;
            W[a+s][b] = wc<cols && p+b<k ? w[wc*k+p+b] : 0;
        }
        __syncthreads();
        #pragma unroll
        for(int j=0; j<16; ++j)
            for(int u=0; u<2; ++u) for(int v=0; v<2; ++v)
                acc[u][v] += X[a+16*u][j] * W[b+16*v][j];
        __syncthreads();
    }
    for(int u=0; u<2; ++u) for(int v=0; v<2; ++v) {
        int row=r+16*u, col=c+16*v;
        if(row < rows && col < cols) {
            float value=acc[u][v]+bias[col];
            int i=row*cols+col;
            if(act==0) y[i]+=value;
            else if(act==3) y[i]=value;
            else y[i]=swoosh(value,act==1);
        }
    }
}
#else
extern "C" void linear(const float *x,const float*w,const float*b,float*y,int m,int k,int n,int act) {
    for(int r=0;r<m;++r) for(int c=0;c<n;++c) {
        float a=b[c];
        for(int p=0;p<k;++p) a+=x[r*k+p]*w[c*k+p];
        if(!act)y[r*n+c]+=a;
        else y[r*n+c]=act==3?a:swoosh(a,act==1);
    }
}
#endif

// Small decoder batches: one warp per output, contiguous reads of each filter.
#ifndef HOST_TEST
extern "C" __global__ void project(const float*x,const float*w,const float*b,float*y,int m,int k,int n,int act) {
    int lane=threadIdx.x%32, i=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    if(i>=m*n)return;
    float v=0;
    for(int p=lane;p<k;p+=32) v+=x[(i/n)*k+p]*w[(i%n)*k+p];
    for(int step=16;step;step/=2) v+=__shfl_down_sync(0xffffffff,v,step);
    if(!lane) y[i]=v+b[i%n];
}
#endif

#define FLAT int i=blockDim.x*blockIdx.x+threadIdx.x
extern "C" __global__ void resize_rows(const float*x,float*y,int t,int d,int n,int merge) {
    FLAT;
    if(i>=t*n)return;
    if(i%n<d)y[i]=x[(i/n)*d+i%n];
    else if(!merge)y[i]=0;
}
extern "C" __global__ void down(const float*x,float*y,const float*w,int t,int d,int ds) {
    FLAT;
    if(i>=((t+ds-1)/ds)*d)return;
    float v=0;
    for(int j=0;j<ds;++j) {
        int row=(i/d)*ds+j;
        v+=w[j]*x[(row<t?row:t-1)*d+i%d];
    }
    y[i]=v;
}
extern "C" __global__ void combine(const float*orig,const float*x,const float*w,float*y,int t,int d,int ds) {
    FLAT;
    if(i<t*d)y[i]=orig[i]+(x[(i/d/ds)*d+i%d]-orig[i])*w[i%d];
}
extern "C" __global__ void position(float*y,int t,int d) {
    FLAT;
    if(i>=(2*t-1)*d)return;
    int j=i%d;
    float v=(float)(i/d-t+1),cl=sqrtf((float)d);
    float a=atanf(copysignf(cl*log1pf(fabsf(v)/cl),v)*6.28318530718f/d)*(j/2+1);
    y[i]=j==d-1?1.f:((j&1)?sinf(a):cosf(a));
}
extern "C" __global__ void scores(const float*qkv,const float*pos,float*y,int t,int heads,int q,int p) {
    FLAT;
    if(i>=t*t*heads)return;
    int a=i/t%t,b=i%t,h=i/(t*t),d=heads*(2*q+p);
    float v=0;
    for(int k=0;k<q;k++) v+=qkv[a*d+h*q+k]*qkv[b*d+(heads+h)*q+k];
    for(int k=0;k<p;k++) v+=qkv[a*d+2*heads*q+h*p+k]*pos[((t-1-a+b)*heads+h)*p+k];
    y[i]=v;
}

// One block per row. The host validation path uses one logical lane.
#ifdef HOST_TEST
#define WIDTH 1
__device__ float reduce(float x,bool maximum){return x;}
#else
#define WIDTH 256
__device__ float reduce(float x,bool maximum) {
    __shared__ float buf[WIDTH];
    int i=threadIdx.x;
    buf[i]=x;
    __syncthreads();
    for(int offset=WIDTH/2;offset;offset/=2) {
        if(i<offset)buf[i]=maximum?fmaxf(buf[i],buf[i+offset]):buf[i]+buf[i+offset];
        __syncthreads();
    }
    float v=buf[0];
    __syncthreads();
    return v;
}
#endif
extern "C" __global__ void soft(float*x,int d) {
    float *row=x+blockIdx.x*d;
    float peak=-3.4e38f,sum=0;
    for(int k=threadIdx.x;k<d;k+=WIDTH)peak=fmaxf(peak,row[k]);
    peak=reduce(peak,true);
    for(int k=threadIdx.x;k<d;k+=WIDTH) {
        row[k]=expf(row[k]-peak);
        sum+=row[k];
    }
    sum=reduce(sum,false);
    for(int k=threadIdx.x;k<d;k+=WIDTH)row[k]/=sum;
}
extern "C" __global__ void normalize(float*x,const float*b,const float*s,const float*lang,int d,int add) {
    float *row=x+blockIdx.x*d;
    float sum=0;
    for(int k=threadIdx.x;k<d;k+=WIDTH){
        float v=row[k]-b[k];
        sum+=v*v;
    }
    float scale=expf(s[0])/sqrtf(reduce(sum,false)/d);
    for(int k=threadIdx.x;k<d;k+=WIDTH)row[k]=row[k]*scale+(add?lang[k]:0);
}
extern "C" __global__ void gate(const float*x,float*y,int t,int d,int nl) {
    FLAT;
    if(i>=t*d)return;
    int j=(i/d)*(nl?3:2)*d+i%d;
    y[i]=nl?x[j+d]*tanhf(x[j]):x[j]/(1.f+expf(-x[j+d]));
}
extern "C" __global__ void weighted(const float*a,const float*v,const float*z,float*y,int t,int d,int heads,int nl){
    FLAT;
    if(i>=t*d)return;
    int h=(i%d)/(d/heads);
    float value=0;
    for(int j=0;j<t;++j)value+=a[(h*t+i/d)*t+j]*v[j*d+i%d];
    y[i]=nl?value*z[(i/d*3+2)*d+i%d]:value;
}
extern "C" __global__ void temporal(const float*x,const float*cw,const float*cb,const float*w,
    const float*b,const float*sc,float*y,int t,int d,int k){
    FLAT;
    if(i>=t*d)return;
    int r=i/d,c=i%d,half=k/2;
    float u=cb[c],v=b[c],edge=1;
    for(int j=0;j<k;j++){
        int a=r+j-half;
        if(a<0 || a>=t)continue;
        float g=x[a*d+c];
        if(j<=half)u+=cw[c*(half+1)+j]*g;
        v+=w[c*k+j]*g;
    }
    if(r<k)edge+=sc[c*k+r];
    if(r>=t-k)edge+=sc[(d+c)*k+r-t+k];
    y[i]=swoosh(u+v*edge,false);
}

// Each TDT hypothesis contributes [current embedding, h], plus c and the
// preceding embedding. The gate GEMM combines W_ih and W_hh in one launch.
extern "C" __global__ void recurrence(const float*x,const float*g,float*y,int n) {
    FLAT;
    if(i>=n*512)return;
    int j=i/512*2048+i%512;
    float c=x[1024*n+i]/(1+expf(-g[j+512])) + tanhf(g[j+1024])/(1+expf(-g[j]));
    y[i]=tanhf(c)/(1+expf(-g[j+1536]));
    y[n*512+i]=c;
}
extern "C" __global__ void prediction(const float*x,const float*p,const float*conv,
    const float*gate_scale,const float*lang,float*y,int n) {
    FLAT;
    if(i>=n*512)return;
    int row=i/512,o=i%512;
    float v=0;
    for(int k=0;k<4;k++){
        int c=(o/4)*4+k;
        v+=conv[o*8+2*k]*x[1536*n+row*512+c]+conv[o*8+2*k+1]*x[1024*row+c];
    }
    y[i]=fmaxf(v,0.f)+gate_scale[0]*p[i]+lang[o];
}
extern "C" __global__ void joint(const float*x,float*y,int n) {
    FLAT;
    if(i<n*512)y[i]=tanhf(x[i%512]+x[512+i]);
}
