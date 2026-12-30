// CI only: run the graph without CUDA using the same scalar kernel indexing,
// a single lane for reductions, and an independent scalar matrix multiply.
#include <cstdint>
#include <cmath>
#include <utility>
#include <type_traits>
#include <cstring>
#define HOST_TEST
#define __global__
#define __device__
struct Index { int x; };
static thread_local Index threadIdx,blockIdx,blockDim;
#include "frontend.cu"

template<typename T> T get(uint64_t a) {
    if constexpr(std::is_pointer_v<T>)return reinterpret_cast<T>(a);
    else return static_cast<T>(a);
}
template<typename... T, size_t... I> void invoke(void (*f)(T...),const uint64_t* args,std::index_sequence<I...>) {
    f(get<T>(args[I])...);
}
template<typename... T> void call(void (*f)(T...),const uint64_t* args) {
    invoke(f,args,std::index_sequence_for<T...>{});
}
extern "C" int cpu_kernel(const char *name,int blocks,const uint64_t* p) {
    if(!strcmp(name,"linear")||!strcmp(name,"project")){call(linear,p);return 1;}
    blockDim.x=(!strcmp(name,"normalize")||!strcmp(name,"soft"))?1:256;
    #define DISPATCH(f) if(!strcmp(name,#f)){ \
        for(int i=0;i<blocks*blockDim.x;i++){blockIdx.x=i/blockDim.x;threadIdx.x=i%blockDim.x;call(f,p);} \
        return 1;}
    DISPATCH(conv0) DISPATCH(unfold) DISPATCH(depth) DISPATCH(resize_rows)
    DISPATCH(down) DISPATCH(combine) DISPATCH(position) DISPATCH(scores)
    DISPATCH(soft) DISPATCH(normalize) DISPATCH(gate) DISPATCH(weighted) DISPATCH(temporal)
    DISPATCH(recurrence) DISPATCH(prediction) DISPATCH(joint)
    return 0;
}
