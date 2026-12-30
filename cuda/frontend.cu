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
            else y[i]=swoosh(value,act==1);
        }
    }
}
