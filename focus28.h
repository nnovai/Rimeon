// The final convolution leaves the 6x6 hidden map in b and output map in a.
// Unclipped logits select the peak for display. The normalized gains below
// actually participate in classification; no box information enters inference.
static float eye[65], intensity[36];
static int peak;
inline Scores focus28(const Frame &frame, bool enabled=true) {
  const float *w = features(frame, 0);
  float den = 0;
  peak = 0;
  for (int i=0; i<36; ++i) {
    float p = eye[64];
    for (int c=0; c<64; ++c) p += eye[c]*b[64*i+c];
    intensity[i] = p;
    if (p>intensity[peak]) peak=i;
  }
  for (int i=0; i<36; ++i) {
    float g=1+.5f*intensity[i];
    g=g<.02f?.02f:g>3?3:g;
    intensity[i]=g*g;
    den+=g*g;
  }
  float pooled[256]={};
  for (int i=0; i<36; ++i) {
    float gain=enabled?.5f+18*intensity[i]/den:1;
    intensity[i]=gain;
    int q=i/18*2+(i%6)/3;
    for (int c=0; c<64; ++c) pooled[c*4+q]+=a[i*64+c]*gain;
  }
  Scores z{};
  for (int u=0;u<4;++u) {
    float sum=0;
    for (int i=0;i<256;++i) sum+=pooled[i]*w[256*u+i];
    z[u]=w[1024+u]+sum/9;
  }
  return z;
}
