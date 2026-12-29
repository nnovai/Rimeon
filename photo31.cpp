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
  Map run(Map& x){
    if(x.c!=ci)throw runtime_error("bad input channels");
    Map y((x.n+s-1)/s,co);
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
  Model(const char* name){
    ifstream f(name,ios::binary);
    char tag[8];
    if(!f.read(tag,8)||string(tag,8)!="RIM31Q08")throw runtime_error("wrong model");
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
      Map a(u.n,n),b(u.n,n);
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
    auto z=next(u);
    Map h(1,1024);
    for(int p=0;p<49;p++)for(int i=0;i<1024;i++)h.v[i]+=z.v[p*1024+i]/49;
    return next(h).v;
  }
};
int main(int argc,char** argv)try{
  if(argc!=2)return 1;
  Model m(argv[1]);
  ios::sync_with_stdio(false);cout<<setprecision(9);
  array<unsigned char,224*224*3> frame;
  while(cin.read((char*)frame.data(),frame.size())){
    auto start=chrono::steady_clock::now();
    V z=m.run(frame.data());
    z[1]+=m.cal[0];
    int label=max_element(z.begin(),z.begin()+4)-z.begin();
    cout<<label;
    for(int i=0;i<3;i++)cout<<" "<<(z[i+4]>=m.cal[1+i]);
    for(float v:z)cout<<" "<<v;
    cout<<" "<<chrono::duration<double,micro>(chrono::steady_clock::now()-start).count()<<"\n";
  }
  return cin.gcount()||!cin.eof()||!cout?3:0;
}catch(const exception& e){cerr<<e.what()<<"\n";return 2;}
