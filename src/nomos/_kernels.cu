// Standalone CUDA kernels for NOMOS. All strides are in elements.
using idx = long long;

template<class T> struct Matrix {
    T* data;
    idx row, col, batch;
    __device__ __forceinline__ T& at(int i, int j, int b=0) const {
        return data[i * row + j * col + b * batch];
    }
};

__device__ __forceinline__ double madd(double a, double b, double c) { return __fma_rn(a,b,c); }
__device__ __forceinline__ float madd(float a, float b, float c) { return __fmaf_rn(a,b,c); }

// Each of the 16x16 threads owns registers for a small tile of the output.
// The contracting dimension is always split into K-wide panels. A and B may
// have either orientation, so adjacent lanes load along the lower stride.
template<class T, int H, int W, int K>
__device__ void product(Matrix<T> c, Matrix<T> a, Matrix<T> b,
                        int m, int n, int k, T alpha, T beta, int symmetric) {
    constexpr int M = 16*H, N = 16*W;
    static_assert(K*M % 256 == 0 && K*N % 256 == 0);
    __shared__ T As[K][M+4];
    __shared__ T Bs[K][N+4];
    const int x=threadIdx.x, y=threadIdx.y, tid=y*16+x;
    const int r0=blockIdx.y*M, c0=blockIdx.x*N, batch=blockIdx.z;
    if (symmetric && c0>r0) return;
    T sums[H][W] = {};
    for (int k0=0; k0<k; k0+=K) {
        #pragma unroll
        for (int u=0; u<M*K/256; ++u) {
            const int e=tid+u*256;
            const int i=a.row==1 ? e%M : e/K, l=a.row==1 ? e/M : e%K;
            As[l][i] = r0+i<m && k0+l<k ? a.at(r0+i,k0+l,batch) : T(0);
        }
        #pragma unroll
        for (int u=0; u<N*K/256; ++u) {
            const int e=tid+u*256;
            const int j=b.col==1 ? e%N : e/K, l=b.col==1 ? e/N : e%K;
            Bs[l][j] = c0+j<n && k0+l<k ? b.at(k0+l,c0+j,batch) : T(0);
        }
        __syncthreads();
        #pragma unroll
        for (int l=0; l<K; ++l) {
            T row[H], col[W];
            #pragma unroll
            for (int i=0;i<H;++i) row[i]=As[l][y+16*i];
            #pragma unroll
            for (int j=0;j<W;++j) col[j]=Bs[l][x+16*j];
            #pragma unroll
            for (int i=0;i<H;++i) {
                #pragma unroll
                for (int j=0;j<W;++j) sums[i][j] = madd(row[i],col[j],sums[i][j]);
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i=0;i<H;++i) {
        const int row=r0+y+i*16;
        #pragma unroll
        for (int j=0;j<W;++j) {
            const int col=c0+x+j*16;
            if (row < m && col < n) {
                T value = alpha*sums[i][j];
                if (beta!=0) value=madd(beta,c.at(row,col,batch),value);
                c.at(row,col,batch)=value;
                if (symmetric && c0<r0) {
                    T upper=alpha*sums[i][j];
                    if (beta!=0) upper=madd(beta,c.at(col,row,batch),upper);
                    c.at(col,row,batch)=upper;
                }
            }
        }
    }
}

#define PRODUCT(NAME,T,H,W,K) \
    extern "C" __global__ void NAME(Matrix<T> c, Matrix<T> a, Matrix<T> b, \
                                      int m, int n, int k, T alpha, T beta, int sym) { \
        product<T,H,W,K>(c,a,b,m,n,k,alpha,beta,sym); \
    }
PRODUCT(dgemm, double, 4, 4, 8)
PRODUCT(sgemm, float, 8, 8, 8)
PRODUCT(dgemm_small, double, 1, 1, 16)
PRODUCT(sgemm_small, float, 1, 1, 16)

// Logical indices are (batch,row,column); absent axes and broadcast axes
// have stride zero. A scalar argument has a null pointer and a literal.
struct View {
    void* ptr;
    idx batch, row, col;
    int kind;
    double literal;

    __device__ __forceinline__ idx offset(idx b, idx i, idx j) const {
        return b*batch+i*row+j*col;
    }
    __device__ __forceinline__ double get(idx p) const {
        if (!ptr) return literal;
        switch (kind) {
        case 0: return ((double*)ptr)[p];
        case 1: return ((float*)ptr)[p];
        case 2: return ((idx*)ptr)[p];
        case 3: return ((int*)ptr)[p];
        case 4: return ((signed char*)ptr)[p];
        default: return ((unsigned char*)ptr)[p];
        }
    }
    __device__ __forceinline__ double at(idx b, idx i, idx j) const {
        return get(offset(b,i,j));
    }
    __device__ __forceinline__ void put(idx p, double x) const {
        switch (kind) {
        case 0: ((double*)ptr)[p]=x; break;
        case 1: ((float*)ptr)[p]=(float)x; break;
        case 2: ((idx*)ptr)[p]=(idx)x; break;
        case 3: ((int*)ptr)[p]=(int)x; break;
        case 4: ((signed char*)ptr)[p]=(signed char)x; break;
        case 5: ((unsigned char*)ptr)[p]=(unsigned char)x; break;
        default: ((unsigned char*)ptr)[p]=x!=0;
        }
    }
};

__device__ double log_cdf(double x) {
    constexpr double inv_sqrt2 = 0.70710678118654752440;
    const double a = x * inv_sqrt2;
    return a<0 ? log(0.5*erfcx(-a))-a*a : log1p(-0.5*erfc(a));
}

enum Apply {
    COPY, NEGATE, NOT, ABS, SIGN, FINITE, SQUARE, SQRT, RSQRT, LOG,
    LOG1P, EXP, EXPM1, ERFINV, ATANH, LOG_CDF, SIGMOID, SOFTPLUS,
    ADD, SUBTRACT, MULTIPLY, DIVIDE, POWER, LESS, GREATER, LE, GE,
    EQUAL, NE, AND, OR, MINIMUM, MAXIMUM, HYPOT, WHERE, CLAMP, ADD_SCALED, SIGNBIT, SIGNED_SQRT, SIGNED_LOG1P
};

extern "C" __global__ void apply(View out,View a,View b,View c,int op,idx count,idx m,idx n) {
    const idx tid = idx(blockIdx.x)*blockDim.x + threadIdx.x;
    if (tid>=count) return;
    const idx j=tid%n, i=(tid/n)%m, h=tid/(n*m);
    const double x=a.at(h,i,j);
    double y=0, z=0, result=0;
    if (op>=ADD) y=b.at(h,i,j);
    if (op>=WHERE) z=c.at(h,i,j);
    switch(op) {
        case SIGNED_SQRT: result=copysign(sqrt(fabs(x)),x); break;
        case SIGNED_LOG1P: result=copysign(log1p(y*fabs(x)),x); break;
        case SIGNBIT: result=signbit(x); break;
        case COPY: result=x; break;
        case NEGATE: result=-x; break;
        case NOT: result=!x; break;
        case ABS: result=fabs(x); break;
        case SIGN: result=(x>0)-(x<0); break;
        case FINITE: result=isfinite(x); break;
        case SQUARE: result=x*x; break;
        case SQRT: result=sqrt(x); break;
        case RSQRT: result=rsqrt(x); break;
        case LOG: result=log(x); break;
        case LOG1P: result=log1p(x); break;
        case EXP: result=exp(x); break;
        case EXPM1: result=expm1(x); break;
        case ERFINV: result=erfinv(x); break;
        case ATANH: result=atanh(x); break;
        case LOG_CDF: result=log_cdf(x); break;
        case SIGMOID: result=x>=0 ? 1./(1.+exp(-x)) : exp(x)/(1.+exp(x)); break;
        case SOFTPLUS: result=x>20 ? x : log1p(exp(x)); break;
        case ADD: result=x+y; break;
        case SUBTRACT: result=x-y; break;
        case MULTIPLY: result=x*y; break;
        case DIVIDE: result=x/y; break;
        case POWER: result=pow(x,y); break;
        case LESS: result=x<y; break;
        case GREATER: result=x>y; break;
        case LE: result=x<=y; break;
        case GE: result=x>=y; break;
        case EQUAL: result=x==y; break;
        case NE: result=x!=y; break;
        case AND: result=x && y; break;
        case OR: result=x || y; break;
        case MINIMUM: result=(isnan(x)||x<y) ? x : y; break;
        case MAXIMUM: result=(isnan(x)||x>y) ? x : y; break;
        case HYPOT: result=hypot(x,y); break;
        case WHERE: result=x ? y : z; break;
        case CLAMP: result=x<y ? y : (x>z ? z : x); break;
        case ADD_SCALED: result=x+y*z; break;
    }
    out.put(out.offset(h,i,j),result);
}

enum Reduce { SUM, MEAN, LO, HI, ANY, ALL, L2 };

__device__ __forceinline__ double init_reduction(int op) {
    if (op==LO) return __longlong_as_double(0x7ff0000000000000LL);
    if (op==HI) return -__longlong_as_double(0x7ff0000000000000LL);
    return op==ALL ? 1 : 0;
}
__device__ __forceinline__ double combine(int op, double x, double y) {
    if (op==LO) return isnan(x)||x<y ? x : y;
    if (op==HI) return isnan(x)||x>y ? x : y;
    if (op==ANY) return x||y;
    if (op==ALL) return x&&y;
    return x+y;
}
__device__ __forceinline__ double post_reduction(int op,double x,idx n) {
    if (op==MEAN) return x/n;
    if (op==L2) return sqrt(x);
    return x;
}
__device__ __forceinline__ double warp_fold(int op,double x) {
    #pragma unroll
    for (int step=16; step; step>>=1)
        x=combine(op,x,__shfl_down_sync(0xffffffff,x,step));
    return x;
}

// Two-stage reduction of a row, a column or a complete matrix. Divide long
// axes into independent fragments for occupancy and for pairwise accuracy.
// The partial for a norm is a sum of squares, for a mean a sum. Square root
// and division by the FULL sample size happen exactly once, in the last pass.
extern "C" __global__ void fold_rows(View out,View a,View b,int op,idx n,idx full,int parts,int first) {
    const idx i=blockIdx.x/parts, p=blockIdx.x%parts;
    double x=init_reduction(op);
    for (idx j=p*blockDim.x+threadIdx.x;j<n;j+=idx(parts)*blockDim.x) {
        double y=a.get(i*a.row+j*a.col);
            if(b.ptr) y*=b.get(i*b.row+j*b.col);
        x=combine(op,x,(first && op==L2) ? y*y : y);
    }
    __shared__ double acc[32];
    int lane=threadIdx.x%32,warp=threadIdx.x/32;
    x=warp_fold(op,x);
    if (!lane) acc[warp]=x;
    __syncthreads();
    if (!warp) {
        x=lane<blockDim.x/32 ? acc[lane] : init_reduction(op);
        x=warp_fold(op,x);
        if (!lane) out.put(blockIdx.x,parts==1 ? post_reduction(op,x,full) : x);
    }
}

// Across columns adjacent lanes read adjacent values, and different warps
// and blocks own disjoint stripes of rows.
extern "C" __global__ void fold_cols(View out,View a,View b,int op,idx m,idx full,int parts,int first,int n) {
    const int lane=threadIdx.x, stripe=threadIdx.y;
    const int j=32*(blockIdx.x/parts)+lane, p=blockIdx.x%parts;
    double x=init_reduction(op);
    if (j<n) {
        for (idx i=p*blockDim.y+stripe;i<m;i+=idx(parts)*blockDim.y) {
            double y=a.get(i*a.row+j*a.col);
            if(b.ptr) y*=b.get(i*b.row+j*b.col);
            x=combine(op,x,(first && op==L2) ? y*y : y);
        }
    }
    __shared__ double acc[8][32];
    acc[stripe][lane]=x;
    __syncthreads();
    if (!stripe && j<n) {
        x=acc[0][lane];
        #pragma unroll
        for (int i=1;i<8;++i) x=combine(op,x,acc[i][lane]);
        out.put(idx(p)*n+j,parts==1 ? post_reduction(op,x,full) : x);
    }
}

extern "C" __global__ void prefix(View out,View a,int m,int n) {
    const int j=blockIdx.x*blockDim.x+threadIdx.x;
    if (j>=n) return;
    double sum=0;
    for (int i=0;i<m;++i) {
        sum+=a.get(i*a.row+j*a.col);
        out.put(i*out.row+j*out.col,sum);
    }
}

// Gather and scatter share a strided map plus at most two index arrays.
// Guard every dynamic coordinate before touching storage. The error word is
// checked when the device scope returns, even if the result was never read.
struct Axis {
    View index;
    idx stride, size;
    __device__ __forceinline__ bool offset(idx b,idx i,idx j,idx &p) const {
        if (!index.ptr) return true;
        idx v=idx(index.at(b,i,j));
        if (v<0) v+=size;
        if (v<0 || v>=size) return false;
        p += v*stride;
        return true;
    }
};

extern "C" __global__ void indexed(View data, View values, Axis a, Axis b,
                                   idx count, idx m, idx n, int scatter, int* error) {
    const idx tid=idx(blockIdx.x)*blockDim.x+threadIdx.x;
    if (tid>=count) return;
    const idx j=tid%n, i=(tid/n)%m, h=tid/(n*m);
    idx p=data.offset(h,i,j);
    if (!a.offset(h,i,j,p) || !b.offset(h,i,j,p)) {
        atomicExch(error,1);
        return;
    }
    if (scatter) data.put(p,values.at(h,i,j));
    else values.put(tid,data.get(p));
}

extern "C" __global__ void buckets(View out, View index, View values,
                                   idx count, idx extent, int op, int* error) {
    idx tid=idx(blockIdx.x)*blockDim.x+threadIdx.x;
    if (tid>=count) return;
    idx j=idx(index.get(tid*index.col));
    if (j<0 || j>=extent) {atomicExch(error,1); return;}
    auto* ptr = ((unsigned long long*)out.ptr)+j*out.col;
    if (op==SUM) {
        atomicAdd(ptr,1ULL);
        return;
    }
    double x=values.get(tid*values.col);
    unsigned long long prev=*ptr;
    while (true) {
        double old=__longlong_as_double(prev);
        if (!(op==LO ? x<old : x>old)) break;
        unsigned long long got=atomicCAS(ptr,prev,(unsigned long long)__double_as_longlong(x));
        if (got==prev) break;
        prev=got;
    }
}

// The input has been canonicalized before storage; each output entry has one
// owner, and the CSR matvec never uses atomic floating-point accumulation.
extern "C" __global__ void csr(View out, const int* row, const int* col,
                               View values, View vector, int m, int n, int nnz, int* error) {
    const int lane=threadIdx.x%32;
    const idx i=(idx(blockIdx.x)*blockDim.x+threadIdx.x)/32;
    if (i>=m) return;
    if (row[i]<0 || row[i]>row[i+1] || row[i+1]>nnz) {atomicExch(error,1); return;}
    double s=0;
    for (idx k=idx(row[i])+lane;k<row[i+1];k+=32) {
        const int j=col[k];
        if (j<0 || j>=n) {atomicExch(error,1); continue;}
        const double value=values.get(k*values.col);
        if (vector.ptr) s=madd(value,vector.get(idx(j)*vector.col),s);
        else out.put(i*out.row+idx(j)*out.col,value);
    }
    if (vector.ptr) {
        s=warp_fold(SUM,s);
        if (!lane) out.put(i,s);
    }
}

extern "C" __global__ void row_argmax(idx* out, View a, int n, int m) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<n) {
        double best=a.get(i*a.row);
        int pos=0;
        for (int j=1;j<m;++j) {
            double x=a.get(i*a.row+j*a.col);
            if (x>best) {best=x;pos=j;}
        }
        out[i]=pos;
    }
}

// Sort along the last axis. NaNs sort after all finite and infinite values;
// equal keys retain original order. Each initial run occupies one CTA.
__device__ __forceinline__ bool before(double a,int ia,double b,int ib) {
    if (isnan(a) != isnan(b)) return !isnan(a);
    return a<b || ((a==b || isnan(a)) && ia<ib);
}

extern "C" __global__ void sort_tile(View a,View out,int* index,int n) {
    constexpr int B=256;
    __shared__ double values[B];
    __shared__ int ids[B];
    const int tiles=(n+B-1)/B;
    const int row=blockIdx.x/tiles, tid=threadIdx.x;
    const int j=(blockIdx.x%tiles)*B+tid;
    values[tid]=j<n ? a.at(0,row,j) : __longlong_as_double(0x7ff8000000000000LL);
    ids[tid]=j;
    __syncthreads();
    for (int width=2;width<=B;width*=2) {
        bool up=!(tid&width);
        for (int s=width/2;s;s>>=1) {
            int other=tid^s;
            if (other>tid) {
                double x=values[tid], y=values[other];
                int i=ids[tid], k=ids[other];
                if (before(y,k,x,i)==up) {
                    values[tid]=y; values[other]=x;
                    ids[tid]=k; ids[other]=i;
                }
            }
            __syncthreads();
        }
    }
    if (j<n) {
        idx p=idx(row)*n+j;
        out.put(p,values[tid]);
        index[p]=ids[tid];
    }
}

// Ranks of A[i] in a merge are i plus the number of keys less than it in
// B. The original index in the ordering key makes the rank unique.
extern "C" __global__ void merge_runs(View dst,int* dst_idx,View src,const int* src_idx,
                                      idx count,int n,int width) {
    idx p=idx(blockIdx.x)*blockDim.x+threadIdx.x;
    if (p>=count) return;
    int j=p%n;
    idx base=p-j;
    int mine=(j/width)*width;
    int other=mine^width;
    int lo=other, hi=min(n,other+width);
    double x=src.get(p); int id=src_idx[p];
    while (lo<hi) {
        int mid=lo+(hi-lo)/2;
        if (before(src.get(base+mid),src_idx[base+mid],x,id)) lo=mid+1;
        else hi=mid;
    }
    idx rank=base+min(mine,other)+(j-mine)+(lo-other);
    dst.put(rank,x);
    dst_idx[rank]=id;
}

extern "C" __global__ void refine_integral(View dst,View p,View z,View h,int m,int n) {
    idx j=idx(blockIdx.x)*blockDim.x+threadIdx.x;
    if (j>=idx(m)*n) return;
    int row=j/n,col=j%n;
    const double power=p.at(0,row,col), value=z.at(0,row,col);
    if (!((power+1.0)*value<=1.0)) return;
    // For the small-angle integral, successive terms are bounded by a
    // geometric tail. Stop when its upper bound is below one ulp.
    constexpr double eps=0x1.0p-52;
    double term=1,acc=0.5;
    for (int k=1;;++k) {
        term=term*value*((power+k-1.)/k);
        double add=term/(k+2.);
        acc+=add;
        double ratio=value*fmax((power+k)/(k+1.),1.);
        if (add*ratio<=eps*(1.-ratio)*acc || !isfinite(acc)) break;
    }
    dst.put(dst.offset(0,row,col),acc*exp(-power*h.at(0,row,col)));
}

// Split a floating-point row into signed base-256 digits. Each is in
// [-128,127], so K*16384*D <= INT_MAX suffices for exact per-order sums.
#if __CUDA_ARCH__ >= 800
extern "C" __global__ void exponents(Matrix<double> src,int* ex,int m,int k) {
    __shared__ double vals[8][32];
    __shared__ int bads[8][32];
    int lane=threadIdx.x%32, warp=threadIdx.x/32;
    if (src.row==1) {
        const int i=32*blockIdx.x+lane;
        double mx=0;
        int bad=0;
        if (i<m) for (int j=warp;j<k;j+=8) {
            double v=src.at(i,j);
            if (!isfinite(v)) bad=1;
            else mx=fmax(mx,fabs(v));
        }
        vals[warp][lane]=mx;
        bads[warp][lane]=bad;
        __syncthreads();
        if (i<m && !warp) {
            #pragma unroll
            for (int j=1;j<8;j++) { mx=fmax(mx,vals[j][lane]); bad|=bads[j][lane]; }
            ex[i]=bad ? 0x7fffffff : (mx>0 ? ilogb(mx)-5 : 0);
        }
    } else {
        int i=blockIdx.x;
        double mx=0;
        int bad=0;
        for (int j=threadIdx.x;j<k;j+=blockDim.x) {
            double v=src.at(i,j);
            if (!isfinite(v)) bad=1;
            else mx=fmax(mx,fabs(v));
        }
        mx=warp_fold(HI,mx);
        bad=__any_sync(0xffffffffu, bad);
        if (!lane) { vals[0][warp]=mx; bads[0][warp]=bad; }
        __syncthreads();
        if (!warp) {
            mx=warp_fold(HI,lane<8 ? vals[0][lane] : 0.);
            bad=__any_sync(0xffffffffu, lane<8 ? bads[0][lane] : 0);
            if (!lane) ex[i]=bad ? 0x7fffffff : (mx>0 ? ilogb(mx)-5 : 0);
        }
    }
}

// Layout is (panel,order,half,row,four words). Each set of eight rows
// occupies exactly one aligned 128-byte MMA fragment.
template<int D>
__device__ void pack_digits(const Matrix<double> src,const int* ex,unsigned* out,
                            int m,int k,int ld) {
    int i=src.row==1 ? 128*blockIdx.x+threadIdx.x : 32*blockIdx.x+threadIdx.x/4;
    if (i>=ld) return;
    int t=src.row==1 ? blockIdx.y : blockIdx.y*4+threadIdx.x%4;
    int half=t/4, word=t%4;
    unsigned stack[D]={};
    #pragma unroll
    for (int r=0;r<4;r++) {
        int j=blockIdx.z*32+4*t+r;
        // The leading digit is scaled below 64, so x * 2^56 fits signed
        // int64. Bias the eight bytes together: a high bit in one byte
        // carries one unit into its neighbour. Toggling each byte's sign
        // bit then gives an exact signed-byte decomposition of q.
        constexpr unsigned long long bias = 0x8080808080808080ULL;
        unsigned long long q=0;
        if (i<m && j<k) q=__double2ll_rn(ldexp(src.at(i,j),56-ex[i]));
        unsigned long long bits=(q+bias)^bias;
        #pragma unroll
        for (int d=0; d<D; ++d) {
            unsigned digit=(bits >> ((D-1-d)*8)) & 255u;
            stack[d] |= digit<<(r*8);
        }
    }
    #pragma unroll
    for (int d=0;d<D;d++) {
        idx p=(((idx(blockIdx.z)*D+d)*2+half)*ld+i)*4+word;
        out[p]=stack[d];
    }
}

__device__ __forceinline__ void imm(int *z, const unsigned* a, const unsigned* b) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+r"(z[0]), "+r"(z[1]), "+r"(z[2]), "+r"(z[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

template<int D,int REUSE>
__device__ void packed_product(Matrix<double> out,const unsigned* a,const unsigned* b,
                               const int* ax,const int* bx,int m,int n,int np,
                               int lda,int ldb,int sym,int add) {
    constexpr int M=32*REUSE, N=32;
    if (sym && blockIdx.x*N>=blockIdx.y*M+M) return;
    int lane=threadIdx.x,warp=threadIdx.y;
    int r0=blockIdx.y*M+16*(warp/(4/REUSE));
    int c0=blockIdx.x*N+8*REUSE*(warp%(4/REUSE));
    if (sym && c0>=r0+16) return;
    // A warp's column group is eight values (or sixteen with REUSE=2).
    // For symmetry only, the diagonal region computes both halves locally.
    int acc[D][REUSE][4]={};
    for (int p=0;p<np;++p) {
        const unsigned* ar=a+(idx(p)*D*2*lda+r0)*4+lane;
        const unsigned* bc=b+(idx(p)*D*2*ldb+c0)*4+lane;
        unsigned v[D][REUSE][2];
        #pragma unroll
        for (int j=0;j<D;j++) {
            #pragma unroll
            for (int h=0;h<REUSE;h++) {
                v[j][h][0]=bc[j*8*ldb+32*h];
                v[j][h][1]=bc[(j*8+4)*ldb+32*h];
            }
        }
        #pragma unroll
        for (int i=0;i<D;i++) {
            unsigned u[4]={ar[i*8*lda], ar[i*8*lda+32], ar[(i*8+4)*lda], ar[(i*8+4)*lda+32]};
            #pragma unroll
            for (int j=0;j<D-i;j++) {
                #pragma unroll
                for (int h=0;h<REUSE;h++) imm(&acc[i+j][h][0],u,v[j][h]);
            }
        }
    }
    #pragma unroll
    for (int h=0;h<REUSE;h++) {
        #pragma unroll
        for (int e=0;e<4;e++) {
            int row=r0+lane/4+(e/2)*8, col=c0+8*h+(lane%4)*2+(e%2);
            if (row<m && col<n && (!sym || row>=col)) {
                double x=0;
                if (ax[row]==0x7fffffff || bx[col]==0x7fffffff) {
                    x=__longlong_as_double(0x7ff8000000000000LL);
                } else {
                    #pragma unroll
                    for (int d=D-1;d>=0;--d) x=madd(x,1./256.,double(acc[d][h][e]));
                    x=ldexp(x,ax[row]+bx[col]);
                }
                out.at(row,col)=add ? out.at(row,col)+x : x;
                if (sym && row!=col) out.at(col,row)=add ? out.at(col,row)+x : x;
            }
        }
    }
}

#define DPACK(NAME,D) extern "C" __global__ void NAME(Matrix<double> a,const int* e,unsigned* b,int m,int k,int ld) { pack_digits<D>(a,e,b,m,k,ld); }
#define DPROD(NAME,D,H) extern "C" __global__ void NAME(Matrix<double> c,const unsigned* a,const unsigned* b,const int* ax,const int* bx,int m,int n,int np,int lda,int ldb,int sym,int add) { packed_product<D,H>(c,a,b,ax,bx,m,n,np,lda,ldb,sym,add); }
DPACK(split8,8)
DPROD(octets,8,2)
#endif

// The likelihood weights change each iteration; the columns of the design
// do not. Represent V.T diag(w) V by its independent triangular entries.
__device__ __forceinline__ int triangle(int i,int j) {return i*(i+1)/2+j;}
extern "C" __global__ void quadratic_basis(Matrix<double> p,Matrix<double> v,int rows,int width) {
    const idx t=idx(blockIdx.x)*blockDim.x+threadIdx.x;
    if (t<idx(rows)*width) {
        const int u=int(t%width), r=int(t/width);
        int i=(int)(sqrt(2.*u+.25)-.5);
        int j=u-triangle(i,0);
        p.at(r,u)=v.at(r,i)*v.at(r,j);
    }
}

// Per-system batched Cholesky. Each CTA owns one SPD system. A 96-column
// basis takes 37,248 bytes packed, allowing the solve to stay in shared
// memory without allocating a dense three-dimensional array of factors.
extern "C" __global__ void solve_packed(Matrix<double> lhs,Matrix<double> rhs,Matrix<double> ridge,int k) {
    constexpr int K=96;
    __shared__ double a[K*(K+1)/2], y[K], v[K];
    const int t=threadIdx.x,b=blockIdx.x;
    for (int u=t;u<k*(k+1)/2;u+=blockDim.x) a[u]=lhs.at(b,u);
    if (t<k) y[t]=rhs.at(b,t);
    __syncthreads();
    if (t<k) a[triangle(t,t)]+=ridge.at(t,t);
    __syncthreads();
    for (int s=0;s<k;s++) {
        if (!t) {
            double d=sqrt(a[triangle(s,s)]);
            a[triangle(s,s)]=d;
            y[s]/=d;
        }
        __syncthreads();
        if (t>s && t<k) {
            v[t]=a[triangle(t,s)]/a[triangle(s,s)];
            a[triangle(t,s)]=v[t];
            y[t]=madd(-v[t],y[s],y[t]);
        }
        __syncthreads();
        for (int r=s+1+t/16;r<k;r+=16) {
            for (int j=s+1+t%16;j<=r;j+=16) {
                int z=triangle(r,j);
                a[z]=madd(-v[r],v[j],a[z]);
            }
        }
        __syncthreads();
    }
    for (int s=k-1;s>=0;--s) {
        if (t==s) y[s]/=a[triangle(s,s)];
        __syncthreads();
        if (t<s) y[t]=madd(-a[triangle(s,t)],y[s],y[t]);
        __syncthreads();
    }
    if (t<k) rhs.at(b,t)=y[t];
}

// Invert one lower Cholesky diagonal block. The lower triangle holds L;
// its inverse is transposed into the upper triangle once L is complete.
// The leading minor index is 1-based, as in LAPACK potrf.
extern "C" __global__ void inverse_cholesky_tile(Matrix<double> dst,Matrix<double> src,
                                                int k, int offset, int* info) {
    constexpr int B=64;
    __shared__ double buf[B][B+1];
    const int t=threadIdx.x;
    for (int v=t;v<k*k;v+=blockDim.x) {
        int i=v/k, j=v%k;
        if (i>=j) buf[i][j]=src.at(i,j);
    }
    __syncthreads();
    for (int s=0;s<k;s++) {
        if (!t) {
            if (!(buf[s][s]>0.)) {
                atomicCAS(info,0,offset+s+1);
                buf[s][s]=0.;
            } else buf[s][s]=sqrt(buf[s][s]);
        }
        __syncthreads();
        if (buf[s][s]==0.) return;
        if (t>s && t<k) buf[t][s]/=buf[s][s];
        __syncthreads();
        for (int i=s+1+t/16;i<k;i+=16) {
            for (int j=s+1+t%16;j<=i;j+=16)
                buf[i][j]=madd(-buf[i][s],buf[j][s],buf[i][j]);
        }
        __syncthreads();
    }
    for (int s=0;s<k;s++) {
        if (!t) buf[s][s]=1./buf[s][s];
        __syncthreads();
        if (t<s) {
            double sum=0.;
            for (int j=t;j<s;j++) sum=madd(buf[s][j],buf[t][j],sum);
            buf[t][s]=-sum*buf[s][s];
        }
        __syncthreads();
    }
    for (int v=t;v<k*k;v+=blockDim.x) {
        int i=v/k,j=v%k;
        dst.at(i,j)=i>=j ? buf[j][i] : 0.;
    }
}

template<int OP>
__device__ __forceinline__ double scalar_fold(double x,double *work) {
    int warp=threadIdx.x/32,lane=threadIdx.x%32;
    x=warp_fold(OP,x);
    if (!lane) work[warp]=x;
    __syncthreads();
    if (!warp) {
        x=warp_fold(OP,lane<blockDim.x/32?work[lane]:0.);
        if (!lane) work[0]=x;
    }
    __syncthreads();
    double result=work[0];
    __syncthreads();
    return result;
}

#if __CUDA_ARCH__ >= 700
// Cooperative launches are bounded by occupancy. Each CTA arrives once per
// generation. Release/acquire establishes visibility across CTA boundaries.
__device__ __forceinline__ void grid_wait(unsigned *word) {
    __syncthreads();
    if (!threadIdx.x) {
        unsigned index,done;
        asm volatile("atom.global.acq_rel.gpu.add.u32 %0,[%1],1;" : "=r"(index):"l"(word):"memory");
        unsigned end=index-index%gridDim.x+gridDim.x;
        do { asm volatile("ld.global.acquire.gpu.u32 %0,[%1];" : "=r"(done):"l"(word):"memory"); }
        while (done<end);
    }
    __syncthreads();
}

// H = I - vv', v'v = 2. Store the vectors in the eliminated rows.
// With w = y - (v'y)v/2 and y = Av, the next active block is
// A - vw' - wv'. Fuse this rank-two update into the next matrix-vector
// multiplication; the eliminator CTA uses the same formula on its pivot.
extern "C" __global__ void reflect(double* a, double *buf, int n,unsigned *tickets) {
    __shared__ double scratch[32];
    const int tid=threadIdx.x, lane=tid%32;
    const int q=(blockDim.x*blockIdx.x+tid)/32, stride=blockDim.x*gridDim.x/32;
    double *d=buf, *e=d+n, *y=e+n, *w=y+n;
    for (int k=0;k<n;++k) {
        double *v=a+idx(k)*n, *prev=k?v-n:v;
        if (blockIdx.x==0) {
            double dot=0.;
            if (k) {
                for (int j=k+tid;j<n;j+=blockDim.x) dot=madd(prev[j],y[j],dot);
                dot=0.5*scalar_fold<SUM>(dot,scratch);
            }
            const double pk=k?prev[k]:0., wk=k?y[k]-pk*dot:0.;
            if (!tid) d[k]=v[k]-2.*pk*wk;
            double scale=0., bad=0.;
            for (int j=k+1+tid;j<n;j+=blockDim.x) {
                const double pj=k?prev[j]:0.;
                const double wj=k?y[j]-pj*dot:0.;
                double x=madd(-pk,wj,madd(-wk,pj,v[j]));
                w[j]=wj;v[j]=x;
                if (isfinite(x)) scale=fmax(scale,fabs(x)); else bad=1.;
            }
            __syncthreads();
            scale=scalar_fold<HI>(scale,scratch);
            bad=scalar_fold<SUM>(bad,scratch);
            if (bad>0. || !isfinite(scale)) {
                const double qnan=__longlong_as_double(0x7ff8000000000000LL);
                if (!tid) e[k]=qnan;
                for (int j=k+1+tid;j<n;j+=blockDim.x) v[j]=0.;
            } else if (scale>0.) {
                double nrm=0.;
                for (int j=k+1+tid;j<n;j+=blockDim.x) {
                    double z=v[j]/scale;nrm=madd(z,z,nrm);
                }
                double x0=v[k+1]/scale;
                double r=sqrt(scalar_fold<SUM>(nrm,scratch));
                double h=-copysign(r,x0), inv=rsqrt(r*(r+fabs(x0)));
                if (!tid) e[k]=scale*h;
                for (int j=k+1+tid;j<n;j+=blockDim.x) v[j]=(v[j]/scale-(j==k+1?h:0.))*inv;
            } else if (!tid) e[k]=0.;
        }
        grid_wait(tickets);
        for (int i=k+1+q;i<n;i+=stride) {
            double pi=k?prev[i]:0., wi=k?w[i]:0.;
            double *row=a+idx(i)*n;
            double sums[4]={};
            for (int col=k+1+lane;col<n;col+=128) {
                #pragma unroll
                for (int l=0;l<4;l++) {
                    int j=col+32*l;
                    if (j<n) {
                        double z=k?madd(-pi,w[j],madd(-wi,prev[j],row[j])):row[j];
                        if (k) row[j]=z;
                        sums[l]=madd(z,v[j],sums[l]);
                    }
                }
            }
            double row_sum=warp_fold(SUM,(sums[0]+sums[1])+(sums[2]+sums[3]));
            if (!lane) y[i]=row_sum;
        }
        grid_wait(tickets);
    }
}

// One CTA applies all reflectors to each selected eigenvector. No material
// Q matrix is needed and exact deflations are represented by zero vectors.
extern "C" __global__ void backtransform(double *a, double *z,int n) {
    __shared__ double scratch[32];
    extern __shared__ double temp[];
    const int tid=threadIdx.x;
    double *col=z+idx(blockIdx.x)*n;
    for (int i=tid;i<n;i+=blockDim.x) temp[i]=col[i];
    __syncthreads();
    for (int k=n-2;k>=0;k--) {
        const double *v=a+idx(k)*n;
        double sum=0.;
        for (int i=k+1+tid;i<n;i+=blockDim.x) sum=madd(v[i],temp[i],sum);
        sum=scalar_fold<SUM>(sum,scratch);
        for (int i=k+1+tid;i<n;i+=blockDim.x) temp[i]=madd(-sum,v[i],temp[i]);
        __syncthreads();
    }
    for (int i=tid;i<n;i+=blockDim.x) col[i]=temp[i];
}
#endif

// A warp brackets one order statistic. Its 32 Sturm counts cover a
// uniform partition of the current interval; the last count below the
// rank selects the next interval. Divide by the largest tridiagonal
// entry first, so the absolute stopping width is one ulp of that scale.
extern "C" __global__ void spectrum(const double *d,const double *e,double *out,
                                     const int* orders,int n,double lo,double hi) {
    const int lane=threadIdx.x;
    const int order=orders[blockIdx.x];
    const double tiny=0x1p-1022;
    while (hi-lo>0x1p-52) {
        const double mid=lo+(hi-lo)*.5;
        if (!(lo<mid && mid<hi)) break;
        const double x=lo+(hi-lo)*(double(lane)/32.);
        double pivot=d[0]-x;
        if (fabs(pivot)<tiny) pivot=-tiny;
        int count=pivot<0.;
        for (int j=1;j<n;j++) {
            pivot=(d[j]-x)-e[j-1]/pivot;
            if (fabs(pivot)<tiny) pivot=-tiny;
            count+=pivot<0.;
        }
        const unsigned mask=__ballot_sync(0xffffffff,count<=order);
        const int i=31-__clz(mask|1u);
        const double next_lo=__shfl_sync(0xffffffff,x,i);
        const double next_hi=__shfl_sync(0xffffffff,x,(i+1)&31);
        lo=next_lo;
        if (i<31) hi=next_hi;
    }
    if (!lane) out[blockIdx.x]=lo+(hi-lo)*.5;
}

// Map each IEEE double to an unsigned integer with the same total order
// on non-NaN numbers. The inverse restores the original significand bits.
using Radix = unsigned long long;
constexpr Radix sign_mask=Radix(1)<<63;
__device__ __forceinline__ Radix order_key(double x) {
    Radix bits=__double_as_longlong(x);
    return bits&(sign_mask)?~bits:bits^sign_mask;
}
__device__ __forceinline__ double from_key(Radix key) {
    return __longlong_as_double(key&sign_mask?key^sign_mask:~key);
}
struct Fraction { Radix key; idx rank; double fraction; };

// One exact quantile needs at most two adjacent ranks. Resolve the most
// significant byte of these ranks in parallel, then descend 7 times. A
// histogram for a partition contains at most INT_MAX elements.
extern "C" __global__ void digit_count(View x, int rows, idx n, int parts, int shift,
                                         const Fraction* state, unsigned* bins) {
    __shared__ unsigned counts[256];
    const int tid=threadIdx.x, slot=blockIdx.x/parts, part=blockIdx.x%parts;
    const int row=(slot/2)%rows;
    const Radix target=shift==56?0:state[slot].key;
    const bool need=shift==56 || state[slot].rank>=0;
    counts[tid]=0;
    __syncthreads();
    if (need) for (idx i=part*idx(blockDim.x)+tid;i<n;i+=idx(parts)*blockDim.x) {
        double x0=x.get(idx(row)*x.row+i*x.col);
        Radix z=(order_key(x0)^target)>>shift;
        if (z<256 && !isnan(x0)) {
#if __CUDA_ARCH__ >= 700
            unsigned same=__match_any_sync(__activemask(),unsigned(z));
            if (__ffs(same)==(tid&31)+1) atomicAdd(&counts[z],__popc(same));
#else
            atomicAdd(&counts[z],1u);
#endif
        }
    }
    __syncthreads();
    bins[idx(blockIdx.x)*256+tid]=counts[tid];
}

extern "C" __global__ void digit_select(View q, int rows, idx n, int parts, int shift,
                                         Fraction* state,const unsigned* bins,int skip_nan) {
    __shared__ idx prefix[256];
    int tid=threadIdx.x, slot=blockIdx.x;
    idx count=0;
    for (int i=0;i<parts;i++) count+=bins[(idx(slot)*parts+i)*256+tid];
    idx sum=count;
    for (int gap=1;gap<32;gap*=2) {
        idx val=__shfl_up_sync(0xffffffff,sum,gap);
        if ((tid&31)>=gap) sum+=val;
    }
    if ((tid&31)==31) prefix[tid>>5]=sum;
    __syncthreads();
    idx carry=0;
    for (int w=0;w<(tid>>5);w++) carry+=prefix[w];
    sum+=carry;
    __syncthreads();
    prefix[tid]=sum;
    __syncthreads();
    idx order;
    double fraction=0.;
    if (shift==56) {
        idx total=prefix[255];
        if (!total || (!skip_nan && total<n)) {
            if (!tid) state[slot]={0,-1,0.};
            return;
        }
        double f=q.get(idx(slot/(rows*2))*q.col)*(total-1);
        order=(slot&1)?idx(ceil(f)):idx(floor(f));
        fraction=f-floor(f);
    } else {
        order=state[slot].rank;
    }
    // Read the current rank exactly once before overwriting it.
    __syncthreads();
    if (order>=sum-count && order<sum) {
        Radix old_key=shift==56?0:state[slot].key;
        state[slot].key=old_key|(Radix(tid)<<shift);
        state[slot].rank=order-(sum-count);
        if (shift==56) state[slot].fraction=fraction;
    }
}

extern "C" __global__ void interpolate(View dst,const Fraction* state,idx size) {
    idx i=idx(blockIdx.x)*blockDim.x+threadIdx.x;
    if (i>=size) return;
    Fraction left=state[2*i],right=state[2*i+1];
    double a=from_key(left.key), b=from_key(right.key);
    double f=left.fraction;
    double y=(f==0.||a==b)?a:(f<.5?a+(b-a)*f:b-(b-a)*(1.-f));
    dst.put(i,left.rank<0?__longlong_as_double(0x7ff8000000000000LL):y);
}

// Each pair owns both transpose locations. Read the unmodified values
// before writing: no other pair touches either location.
extern "C" __global__ void normalize_symmetric(Matrix<double> g, View w, int n) {
    int i=blockIdx.y*blockDim.y+threadIdx.y;
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<n && j<=i) {
        double factor=w.get(i*w.col)*w.get(j*w.col);
        double value=.5*(g.at(i,j)*factor+g.at(j,i)*factor);
        g.at(i,j)=value;
        g.at(j,i)=value;
    }
}

// Sort one column in shared memory, then scatter its tie-averaged scores
// directly to the original row numbers. Stable tie keys make each output
// position unique, including signed zeros. Padding is sorted past all data.
extern "C" __global__ void rank_columns(View dst, View src, const double* z,
                                         int n,int span) {
    extern __shared__ double values[];
    int *pos=(int*)(values+span);
    const int j=blockIdx.x;
    for(int r=threadIdx.x; r<span; r+=blockDim.x) {
        pos[r]=r;
        values[r]=(r<n ? src.at(0,r,j) : __longlong_as_double(0x7ff8000000000000LL));
    }
    __syncthreads();
    for(int width=2;width<=span;width*=2) {
        for(int step=width/2;step;step/=2) {
            for(int k=threadIdx.x;k<span/2;k+=blockDim.x) {
                int i=(k&-step)+k, r=i+step;
                double x=values[i], y=values[r];
                int a=pos[i], b=pos[r];
                if(before(y,b,x,a)==!(i&width)) {
                    values[i]=y; values[r]=x;
                    pos[i]=b; pos[r]=a;
                }
            }
            __syncthreads();
        }
    }
    for(int i=threadIdx.x; i<n; i+=blockDim.x) {
        double x=values[i];
        int lo=i,hi=i;
        if(i && values[i-1]==x) {
            int r=i; lo=0;
            while(lo<r) {
                int mid=(lo+r)/2;
                if(values[mid]==x) r=mid; else lo=mid+1;
            }
        }
        if(i+1<n && values[i+1]==x) {
            int r=n-1;
            while(hi<r) {
                int mid=(hi+r+1)/2;
                if(values[mid]==x) hi=mid; else r=mid-1;
            }
        }
        dst.put(dst.offset(0,pos[i],j),z[lo+hi]);
    }
}

// One block per (column,power). Reuse the actual transformed samples for
// the centered variance: subtracting two large moments here loses accuracy.
extern "C" __global__ void profile_grid(View ll,View log_x,View log_origin,View sign,
                                          View active,View grid,int n) {
    extern __shared__ double sample[];
    __shared__ double part[32];
    const int j=blockIdx.x, li=blockIdx.y;
    if(!active.at(0,0,j)) return;
    const double lam=grid.at(0,0,li), origin=log_origin.at(0,0,j);
    const double b=exp(fmin(65.,fmax(-65.,lam*origin)));
    double sx=0., sy=0.;
    for(int i=threadIdx.x;i<n;i+=blockDim.x) {
        double x=log_x.at(0,j,i);
        double y=fabs(lam)<1.e-6 ? x-origin :
                 (exp(fmin(65.,fmax(-65.,lam*x)))-b)/lam;
        sx+=x;
        sample[i]=y*sign.at(0,j,i);
        sy+=sample[i];
    }
    sx=scalar_fold<SUM>(sx,part)/n;
    sy=scalar_fold<SUM>(sy,part)/n;
    double sq=0.;
    for(int i=threadIdx.x;i<n;i+=blockDim.x) {
        double u=sample[i]-sy;
        sq+=u*u;
    }
    double var=fmax(1.e-24,scalar_fold<SUM>(sq,part)/n);
    if(!threadIdx.x) ll.put(ll.offset(0,li,j),-0.5*n*log(var)+n*(lam-1.)*sx);
}

// Evaluate the fitted exposure law in a single pass. The denominator is
// computed once by the host, using the original expression.
extern "C" __global__ void exposure(View dst,View src,idx n,idx count,double scale,double c,double base) {
    idx p=idx(blockIdx.x)*blockDim.x+threadIdx.x;
    if(p>=count)return;
    double x=src.at(0,p/n,p%n);
    double u=fmin(fabs(x)/scale,1.);
    dst.put(p,((x>0)-(x<0))*(expm1(c*u)/base));
}

// Local variability after projecting out group means and the depth axis.
// Three distinct sums retain the original ordering (including diagonal
// correction) without materializing three cell-by-gene correction arrays.
extern "C" __global__ void dispersion(double *out, View rates, View root, View unit,
                                      View groups, View offsets, View depth, View means,
                                      View diagonal, int n, int g, int parts) {
    const int lane=threadIdx.x, stripe=threadIdx.y;
    const int j=32*(blockIdx.x/parts)+lane, part=blockIdx.x%parts;
    double s=0, q=0, d=0;
    if (j<g) {
        const double u=means.at(0,0,j);
        for (int i=part*8+stripe; i<n; i+=8*parts) {
            const int h=int(groups.at(0,0,i));
            const double x=rates.at(0,i,j);
            const double center=unit.at(0,0,i)*offsets.at(0,h,j);
            const double residual=(root.at(0,0,i)*x-center)-depth.at(0,0,i)*u;
            const double w=diagonal.at(0,0,i);
            s+=residual*residual;
            q+=w*(x*x);
            d+=w*fabs(x);
        }
    }
    __shared__ double sums[3][8][32];
    sums[0][stripe][lane]=s;
    sums[1][stripe][lane]=q;
    sums[2][stripe][lane]=d;
    __syncthreads();
    if (!stripe && j<g) {
        for (int k=0;k<3;k++) {
            double total=sums[k][0][lane];
            #pragma unroll
            for (int v=1;v<8;v++) total+=sums[k][v][lane];
            out[(idx(k)*parts+part)*g+j]=total;
        }
    }
}

// Partial correlations from precision diagonals and each target's
// unexplained variance. Read only the current entry of the output.
extern "C" __global__ void partial_scale(Matrix<double> a, View row, View col,
                                          int m, int n, int target) {
    const idx id=idx(blockIdx.x)*blockDim.x+threadIdx.x;
    if (id>=idx(m)*n) return;
    const int i=id/n, j=id%n;
    double x=a.at(i,j), scale=row.at(0,0,i)*col.at(0,0,j);
    if (target) a.at(i,j)=x/sqrt(scale+x*x);
    else a.at(i,j)=i==j ? 0. : -x/sqrt(scale);
}


// Fused exposure link + rate/signed_sqrt/signed_log1p/abs/occupancy views in one pass.
extern "C" __global__ void rate_views(
    View rt, View sq, View lg, View ms, View oc,
    View blk, View denom, View wref,
    idx n, idx g, double scale, double c, double base, int use_link, int use_w) {
    const idx p = idx(blockIdx.x) * blockDim.x + threadIdx.x;
    const idx count = n * g;
    if (p >= count) return;
    const idx i = p / g, j = p % g;
    const double x = blk.at(0, i, j);
    double prof = x;
    if (use_link) {
        const double u = fmin(fabs(x) / scale, 1.);
        prof = ((x > 0.) - (x < 0.)) * (expm1(c * u) / base);
    }
    const double r = prof / denom.at(0, 0, i);
    const double ar = fabs(r);
    rt.put(p, r);
    sq.put(p, copysign(sqrt(ar), r));
    lg.put(p, copysign(log1p(double(g) * ar), r));
    const double w = use_w ? wref.at(0, 0, j) : 1.;
    if (ms.ptr) ms.put(p, ar * w);
    if (oc.ptr) oc.put(p, (x != 0. ? 1. : 0.) * w);
}
