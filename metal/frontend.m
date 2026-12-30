// Manacost host for the selected tinyasr.blood FP32 kernels. One synchronous
// command buffer covers the complete convolution stack and residual block.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

typedef id<MTLBuffer> Buffer;
typedef id<MTLComputePipelineState> Pipeline;
typedef id<MTLComputeCommandEncoder> Encoder;
@interface MCFront : NSObject {
@public
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    Buffer weights[12], scratch[7];
    Pipeline conv, col, depth, mmConv, mmUp, mmAdd;
    unsigned hidden;
}
@end
@implementation MCFront
@end

static Pipeline pipeline(id<MTLDevice> d, id<MTLLibrary> lib, NSString *name, unsigned act, unsigned add) {
    id<MTLFunction> fn;
    if ([name isEqualToString:@"mm"]) {
        MTLFunctionConstantValues *v = [MTLFunctionConstantValues new];
        unsigned bias = 1;
        [v setConstantValue:&bias type:MTLDataTypeUInt atIndex:0];
        [v setConstantValue:&act type:MTLDataTypeUInt atIndex:1];
        [v setConstantValue:&add type:MTLDataTypeUInt atIndex:2];
        fn = [lib newFunctionWithName:name constantValues:v error:NULL];
    } else {
        fn = [lib newFunctionWithName:name];
    }
    if (!fn) return nil;
    Pipeline state = [d newComputePipelineStateWithFunction:fn error:NULL];
    return state.threadExecutionWidth == 32 && state.maxTotalThreadsPerThreadgroup >= 256 ? state : nil;
}

int mc_support(void) {
    @autoreleasepool {
        id<MTLDevice> d = MTLCreateSystemDefaultDevice();
        return d && [d supportsFamily:MTLGPUFamilyApple7];
    }
}

void *mc_create(const char *shader, const float *const *weights, const size_t *lengths, unsigned hidden) {
    @autoreleasepool {
        MCFront *f = [MCFront new];
        f->device = MTLCreateSystemDefaultDevice();
        if (!f->device || ![f->device supportsFamily:MTLGPUFamilyApple7]) return NULL;
        f->queue = [f->device newCommandQueue];
        id<MTLLibrary> lib = [f->device newLibraryWithSource:[NSString stringWithUTF8String:shader] options:nil error:NULL];
        if (!lib || !f->queue) return NULL;
        f->conv = pipeline(f->device,lib,@"conv3",0,0);
        f->col = pipeline(f->device,lib,@"im2col3",0,0);
        f->depth = pipeline(f->device,lib,@"dw7x4",0,0);
        f->mmConv = pipeline(f->device,lib,@"mm",2,0);
        f->mmUp = pipeline(f->device,lib,@"mm",1,0);
        f->mmAdd = pipeline(f->device,lib,@"mm",0,1);
        if (!f->conv || !f->col || !f->depth || !f->mmConv || !f->mmUp || !f->mmAdd) return NULL;
        f->hidden = hidden;
        for (int i=0; i<12; ++i) {
            f->weights[i]=[f->device newBufferWithBytes:weights[i] length:lengths[i]*sizeof(float)
                                               options:MTLResourceStorageModeShared];
            if (!f->weights[i]) return NULL;
        }
        return (__bridge_retained void *)f;
    }
}

void mc_drop(void *ptr) { @autoreleasepool { (void)CFBridgingRelease(ptr); } }

static void run(Encoder enc, Pipeline state, Buffer a, Buffer b, Buffer c, Buffer d,
                const unsigned *params, unsigned count, unsigned gx, unsigned gy) {
    [enc setComputePipelineState:state];
    [enc setBuffer:a offset:0 atIndex:0];
    [enc setBuffer:b offset:0 atIndex:1];
    if (c) [enc setBuffer:c offset:0 atIndex:2];
    if (d) [enc setBuffer:d offset:0 atIndex:3];
    [enc setBytes:params length:count*sizeof(unsigned) atIndex:15];
    [enc dispatchThreadgroups:MTLSizeMake(gx,gy,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
}

static void mm(Encoder enc, MCFront *f, Pipeline state, unsigned w, Buffer x, Buffer y,
               unsigned rows, unsigned input, unsigned output) {
    run(enc,state,f->weights[w],x,y,f->weights[w+1],(unsigned[]){input,output,rows},3,
        (output+63)/64,(rows+63)/64);
}

int mc_encode(void *ptr, const float *x, unsigned t, float *out) {
    @autoreleasepool {
        MCFront *f = (__bridge MCFront *)ptr;
        if (!f || t<16 || t>4096) return 0;
        unsigned t0=t-2, t1=(t0-3)/2+1, tc=t1-2, rows=tc*19;
        unsigned lengths[7]={t*80,t0*640,t1*39*32,MAX(t1*39*72,rows*288),rows*128,rows*128,rows*f->hidden};
        for (int i=0;i<7;++i) {
            size_t bytes = lengths[i]*sizeof(float);
            if (f->scratch[i].length<bytes) {
                f->scratch[i]=[f->device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
                if (!f->scratch[i]) return 0;
            }
        }
        Buffer input=f->scratch[0], c0=f->scratch[1], c1=f->scratch[2], col=f->scratch[3],
               c2=f->scratch[4], dw=f->scratch[5], h=f->scratch[6];
        memcpy(input.contents,x,t*80*sizeof(float));
        id<MTLCommandBuffer> cb=[f->queue commandBuffer];
        Encoder e=[cb computeCommandEncoder];
        if (!e) return 0;
        run(e,f->conv,input,f->weights[0],f->weights[1],c0,(unsigned[]){t0,80,8,1,80,1,1,1},8,(t0*640+255)/256,1);
        run(e,f->col,c0,col,nil,nil,(unsigned[]){t1,39,8,80,2,2,0},7,(t1*39*72+255)/256,1);
        mm(e,f,f->mmConv,2,col,c1,t1*39,72,32);
        run(e,f->col,c1,col,nil,nil,(unsigned[]){tc,19,32,39,1,2,0},7,(rows*288+255)/256,1);
        mm(e,f,f->mmConv,4,col,c2,rows,288,128);
        run(e,f->depth,c2,f->weights[6],f->weights[7],dw,(unsigned[]){tc,19,128},3,(((tc+3)/4)*19*128+255)/256,1);
        mm(e,f,f->mmUp,8,dw,h,rows,128,f->hidden);
        mm(e,f,f->mmAdd,10,h,c2,rows,f->hidden,128);
        [e endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) return 0;
        memcpy(out,c2.contents,rows*128*sizeof(float));
        return 1;
    }
}
