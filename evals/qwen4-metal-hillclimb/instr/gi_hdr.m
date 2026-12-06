
#include <stdatomic.h>
#include <pthread.h>
static double gi_iv[2][400000]; static atomic_int gi_n = 0;
static void gi_dump(void) {
    int n = atomic_load(&gi_n); if (n < 10) return;
    // sort by start
    for (int i = 1; i < n; i++) { double a=gi_iv[0][i], b=gi_iv[1][i]; int j=i-1; while (j>=0 && gi_iv[0][j]>a){gi_iv[0][j+1]=gi_iv[0][j];gi_iv[1][j+1]=gi_iv[1][j];j--;} gi_iv[0][j+1]=a; gi_iv[1][j+1]=b; }
    // windows separated by >5ms idle; report the longest
    int bs=0,be=0,s=0;
    for (int i=1;i<=n;i++){ if (i==n || gi_iv[0][i]-gi_iv[1][i-1] > 0.005){ if (i-s > be-bs){bs=s;be=i;} s=i; } }
    double busy=0, end=gi_iv[1][bs], idle=0; int gaps=0;
    for (int i=bs;i<be;i++){ double a=gi_iv[0][i], b=gi_iv[1][i]; if (a>end){ idle+=a-end; gaps++; busy+=b-a; end=b;} else if (b>end){ busy+=b-end; end=b; } }
    double span=end-gi_iv[0][bs];
    fprintf(stderr, "GI_GPU_IDLE: cbs=%d span_ms=%.1f busy=%.1f%% idle_ms=%.2f gaps=%d mean_gap_us=%.1f\n", be-bs, span*1e3, busy/span*100, idle*1e3, gaps, gaps? idle/gaps*1e6:0);
}
static void gi_track(id<MTLCommandBuffer> cb) {
    static int inited = 0; if (!getenv("GI_GPU_IDLE")) return;
    if (!inited) { inited = 1; atexit(gi_dump); }
    [cb addCompletedHandler:^(id<MTLCommandBuffer> c) { int i = atomic_fetch_add(&gi_n, 1); if (i < 400000) { gi_iv[0][i] = c.GPUStartTime; gi_iv[1][i] = c.GPUEndTime; } else atomic_fetch_sub(&gi_n,1); }];
}
