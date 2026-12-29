// C++17, little-endian float32. HWC activations, weights unpacked once.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>
#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#define RIM_SIMD
#endif
using namespace std;
using V=vector<float>;
struct Map {
  int n,c;
  V v;
  Map(int n,int c):n(n),c(c),v(n*n*c){}
  float* at(int y,int x){return v.data()+(y*n+x)*c;}
};
void readFloats(istream& f,float* a,int n){
  if(!f.read((char*)a,n*4)||!all_of(a,a+n,[](float x){return isfinite(x);}))
    throw runtime_error("damaged model");
}
struct Layer {
  int ci,co,k,s;
  bool dw,relu;
  V w,b;
  Layer(istream& f,int i,int o,int k,int s,bool depth,bool rel):
    ci(i),co(o),k(k),s(s),dw(depth),relu(rel),w(o*k*k*(depth?1:i)),b(o){
    V sc(o);
    readFloats(f,sc.data(),o);readFloats(f,b.data(),o);
    for(int j=0;j<o;++j)for(int h=0;h<(dw?1:ci);++h)for(int p=0;p<k*k;++p){
      int8_t q;
      if(!f.read((char*)&q,1))throw runtime_error("truncated filter");
      w[(p*(dw?1:ci)+h)*co+j]=q*sc[j];
    }
  }
  // Four adjacent pixels share each 24- or 16-output filter tile.
#ifdef RIM_SIMD
  template<int W>
  void point(float* src,float* dst,int pixels){
    for(int p=0;p<pixels;p+=4){
      int remain=min(4,pixels-p);
      for(int j=0;j<co;j+=W){
        __m256 acc[4][W/8];
        for(int l=0;l<4;l++)for(int t=0;t<W/8;t++)
          acc[l][t]=_mm256_loadu_ps(b.data()+j+8*t);
        auto ptr=w.data()+j;
        for(int i=0;i<ci;i++,ptr+=co){
          __m256 weights[W/8];
          for(int t=0;t<W/8;t++)weights[t]=_mm256_loadu_ps(ptr+8*t);
          for(int l=0;l<4;l++){
            auto q=_mm256_set1_ps(src[(p+(l<remain?l:0))*ci+i]);
            for(int t=0;t<W/8;t++)acc[l][t]=_mm256_fmadd_ps(q,weights[t],acc[l][t]);
          }
        }
        for(int l=0;l<remain;l++)for(int t=0;t<W/8;t++)
          _mm256_storeu_ps(dst+(p+l)*co+j+8*t,_mm256_max_ps(acc[l][t],_mm256_setzero_ps()));
      }
    }
  }
#endif
  Map run(Map& x){
    if(x.c!=ci)throw runtime_error("bad input channels");
    Map y((x.n+s-1)/s,co);
#ifdef RIM_SIMD
    if(dw||k==3){
      // One output pixel at a time, 24 channels per iteration.
      for(int r=0;r<y.n;r++)for(int c=0;c<y.n;c++){
        float* dst=y.at(r,c);
        for(int h=0;h<co;h+=24){
          __m256 a0=_mm256_loadu_ps(&b[h]),a1=_mm256_loadu_ps(&b[h+8]),a2=_mm256_loadu_ps(&b[h+16]);
          for(int row=0;row<3;row++)for(int col=0;col<3;col++){
            int iy=r*s+row-1,ix=c*s+col-1;
            if(unsigned(iy)>=unsigned(x.n)||unsigned(ix)>=unsigned(x.n))continue;
            auto src=x.at(iy,ix);
            if(dw){
              auto p=w.data()+(row*3+col)*co+h;
              a0=_mm256_fmadd_ps(_mm256_loadu_ps(src+h),_mm256_loadu_ps(p),a0);
              a1=_mm256_fmadd_ps(_mm256_loadu_ps(src+h+8),_mm256_loadu_ps(p+8),a1);
              a2=_mm256_fmadd_ps(_mm256_loadu_ps(src+h+16),_mm256_loadu_ps(p+16),a2);
            }else for(int i=0;i<3;i++){
              auto p=w.data()+((row*3+col)*3+i)*24;
              auto v=_mm256_set1_ps(src[i]);
              a0=_mm256_fmadd_ps(v,_mm256_loadu_ps(p),a0);
              a1=_mm256_fmadd_ps(v,_mm256_loadu_ps(p+8),a1);
              a2=_mm256_fmadd_ps(v,_mm256_loadu_ps(p+16),a2);
            }
          }
          if(relu){
            a0=_mm256_max_ps(a0,_mm256_setzero_ps());
            a1=_mm256_max_ps(a1,_mm256_setzero_ps());
            a2=_mm256_max_ps(a2,_mm256_setzero_ps());
          }
          _mm256_storeu_ps(dst+h,a0);_mm256_storeu_ps(dst+h+8,a1);_mm256_storeu_ps(dst+h+16,a2);
        }
      }
      return y;
    }
    if(k==1 && relu){
      if(co%24==0)point<24>(x.v.data(),y.v.data(),x.n*x.n);
      else point<16>(x.v.data(),y.v.data(),x.n*x.n);
      return y;
    }
#endif
    for(int r=0;r<y.n;r++)for(int c=0;c<y.n;c++){
      float* dest=y.at(r,c);
      copy(b.begin(),b.end(),dest);
      for(int a=0;a<k;a++)for(int l=0;l<k;l++){
        int row=r*s+a-k/2,col=c*s+l-k/2;
        if(row<0||row>=x.n||col<0||col>=x.n)continue;
        auto src=x.at(row,col);auto p=w.data()+(a*k+l)*(dw?1:ci)*co;
        if(dw){
          for(int j=0;j<co;j++)dest[j]+=src[j]*p[j];
        }else for(int i=0;i<ci;i++,p+=co){
          for(int j=0;j<co;j++)dest[j]+=src[i]*p[j];
        }
      }
      if(relu)for(int j=0;j<co;j++)dest[j]=max(0.f,dest[j]);
    }
    return y;
  }
};
struct Model {
  vector<Layer> layers;
  float cal[4];
  V heat;
  Model(const char* name){
    ifstream f(name,ios::binary);
    char tag[8];
    if(!f.read(tag,8)||string(tag,8)!="RIM32Q08")throw runtime_error("wrong model");
    auto point=[&](int i,int o){layers.emplace_back(f,i,o,1,1,false,true);};
    auto depth=[&](int i,int s){layers.emplace_back(f,i,i,3,s,true,false);};
    layers.emplace_back(f,3,24,3,2,false,true);
    int i=24;
    for(int count:{4,8,4}){
      depth(i,2);point(i,i);
      for(int j=0;j<count;j++){point(i,i);depth(i,j?1:2);point(i,i);}
      i*=2;
    }
    point(192,1024);
    layers.emplace_back(f,1024,7,1,1,false,false);
    layers.emplace_back(f,192,3,1,1,false,false);
    readFloats(f,cal,4);
    if(f.peek()!=EOF)throw runtime_error("extra bytes");
  }
  V run(const unsigned char* in){
    Map x(224,3);
    const float mean[]={.485f,.456f,.406f},sd[]={.229f,.224f,.225f};
    for(int p=0;p<224*224;p++)for(int c=0;c<3;c++)
      x.v[3*p+c]=(in[3*p+2-c]/255.f-mean[c])/sd[c];
    int pos=0;
    auto next=[&](Map& a){return layers.at(pos++).run(a);};
    auto stem=next(x);
    Map u(56,24);
    for(int r=0;r<56;r++)for(int c=0;c<56;c++)
      for(int i=max(0,2*r-1);i<=2*r+1;i++)for(int j=max(0,2*c-1);j<=2*c+1;j++)
        for(int h=0;h<24;h++)u.at(r,c)[h]=max(u.at(r,c)[h],stem.at(i,j)[h]);
    for(int count:{4,8,4})for(int j=0;j<count;j++){
      int n=j?u.c/2:u.c;
      Map a(j?u.n:0,n),b(j?u.n:0,n);
      if(j){
        for(int p=0;p<u.n*u.n;p++){
          copy_n(u.v.data()+p*2*n,n,a.v.data()+p*n);
          copy_n(u.v.data()+p*2*n+n,n,b.v.data()+p*n);
        }
      }else{
        a=next(u);a=next(a);b=move(u);
      }
      b=next(b);b=next(b);b=next(b);
      u=Map(b.n,n*2);
      for(size_t p=0;p<b.v.size();p++){u.v[2*p]=a.v[p];u.v[2*p+1]=b.v[p];}
    }
    heat=layers.back().run(u).v;
    float att[49],total=0;
    for(int p=0;p<49;p++){
      auto h=heat.data()+3*p;
      att[p]=1.f/(1.f+exp(-max(h[0],max(h[1],h[2]))));
      total+=att[p];
    }
    auto z=next(u);
    Map h(1,1024);
    for(int p=0;p<49;p++)for(int i=0;i<1024;i++)h.v[i]+=z.v[p*1024+i]*(.72f+.28f*att[p]/(.05f+total/49))/49;
    return next(h).v;
  }
};
int main(int argc,char** argv)try{
  if(argc!=2 && !(argc==3 && string(argv[2])=="--maps"))return 1;
  Model m(argv[1]);
  ios::sync_with_stdio(false);cout<<setprecision(9);
  array<unsigned char,224*224*3> frame;
  while(cin.read((char*)frame.data(),frame.size())){
    auto start=chrono::steady_clock::now();
    V z=m.run(frame.data());
    z[1]+=m.cal[0];
    int label=max_element(z.begin(),z.begin()+4)-z.begin();
    int peaks[3]={};
    for(int p=1;p<49;p++)for(int c=0;c<3;c++)
      if(m.heat[3*p+c]>m.heat[3*peaks[c]+c])peaks[c]=p;
    double us=chrono::duration<double,micro>(chrono::steady_clock::now()-start).count();
    cout<<label;
    for(int i=0;i<3;i++)cout<<" "<<(z[i+4]>=m.cal[1+i]);
    for(float v:z)cout<<" "<<v;
    for(int i:peaks)cout<<" "<<i;
    if(argc==3)for(float v:m.heat)cout<<" "<<v;
    cout<<" "<<us<<"\n";
  }
  return cin.gcount()||!cin.eof()||!cout?3:0;
}catch(const exception& e){cerr<<e.what()<<"\n";return 2;}
