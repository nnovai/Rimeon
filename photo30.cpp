#define RIMEON_LIBRARY
#include "rimeon.cpp"
#include "focus29.h"
#include "src/retina30.hpp"
#include <memory>
#include <iomanip>

int main(int argc,char** argv) try {
  if(argc!=4) {cerr<<"photo30 29.bin head30.bin dual|coarse|features\n";return 1;}
  string mode=argv[3];
  if(mode!="features" && mode!="coarse" && mode!="dual")return 1;
  ifstream f(argv[1],ios::binary);
  char tag[8];
  if(!f.read(tag,8)||string(tag,8)!="RIM29F32"||
     !f.read((char*)model,sizeof model)||!f.read((char*)spatial29,sizeof spatial29)||
     !f.read((char*)settings29,sizeof settings29)||f.peek()!=EOF)return 2;
  unique_ptr<rimeon30::Head> head;
  if(mode!="features")head=make_unique<rimeon30::Head>(argv[2]);
  ios::sync_with_stdio(false);
  cout<<setprecision(9);
  Frame x;
  float fine[144*48], coarse[36*128];
  while(cin.read((char*)x.data(),x.size())){
    auto start=chrono::steady_clock::now();
    features(x,0,mode=="coarse"?nullptr:fine);
    for(int i=0;i<36;i++){
      copy_n(b+i*64,64,coarse+i*128);
      copy_n(a+i*64,64,coarse+i*128+64);
    }
    if(!head){
      cout.write((char*)coarse,sizeof coarse).write((char*)fine,sizeof fine);
      continue;
    }
    auto out=head->run(coarse,36*128,fine,144*48,mode=="dual");
    cout<<chrono::duration<double,micro>(chrono::steady_clock::now()-start).count();
    for(auto d:out) cout<<" "<<d.score<<" "<<d.present<<" "<<d.x<<" "<<d.y<<" "<<d.scale;
    cout<<"\n";
  }
  return cin.gcount()||!cin.eof()||!cout?3:0;
} catch(const exception& e){cerr<<e.what()<<"\n";return 4;}
