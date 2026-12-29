#define RIMEON_LIBRARY
#include "rimeon.cpp"
#include "focus29.h"
#include <cstring>

struct Last29 {
  Frame coarse;
  Field29 fine;
  Scores scores;
  int focus[6];
  bool valid=false;
};

int main(int argc,char** argv){
  if(argc<2 || argc>3)return 1;
  string opt=argc==3?argv[2]:"--on";
  bool remember=opt=="--memory";
  int mode=opt=="--off"?0:opt=="--map"?1:opt=="--on"||remember?2:opt=="--probe"?3:-1;
  if(mode<0)return 1;
  ifstream f(argv[1],ios::binary);
  char tag[8];
  if(!f.read(tag,8)||string(tag,8)!="RIM29F32"||
     !f.read((char*)model,sizeof model)||!f.read((char*)spatial29,sizeof spatial29)||
     (mode!=3&&!f.read((char*)settings29,sizeof settings29))||f.peek()!=EOF)return 2;
  Frame x;
  Field29 hi;
  Last29 cache;
  while(cin.read((char*)x.data(),x.size())){
    if(mode>=2&&!cin.read((char*)hi,sizeof hi))return 3;
    auto t=chrono::steady_clock::now();
    Scores scores;
    if(remember&&cache.valid&&memcmp(x.data(),cache.coarse.data(),x.size())==0&&
       memcmp(hi,cache.fine,sizeof hi)==0){
      scores=cache.scores;
      copy_n(cache.focus,6,info29);
      info29[3]=1;
      info29[2]=0;
    }else{
      scores=retina29(x,hi,mode);
      if(remember){
        cache.coarse=x;
        memcpy(cache.fine,hi,sizeof hi);
        cache.scores=scores;
        copy_n(info29,6,cache.focus);
        cache.valid=true;
      }
    }
    if(mode==3){
      for(auto row:parts29)for(float v:row)cout<<v<<" ";
      cout<<"\n";continue;
    }
    float mx=*max_element(scores.begin(),scores.end()),sum=0;
    for(auto& s:scores)sum+=(s=exp(s-mx));
    for(auto& s:scores)s/=sum;
    int label=max_element(scores.begin(),scores.end())-scores.begin();
    double us=chrono::duration<double,micro>(chrono::steady_clock::now()-t).count();
    cout<<label<<" "<<info29[0]<<" "<<us;
    for(float s:scores)cout<<" "<<s;
    cout<<" "<<info29[2]<<" "<<info29[1]<<" "<<info29[3]<<"\n";
  }
  if(cin.gcount()||!cin.eof())return 3;
  ifstream status("/proc/self/status");
  string line;
  while(getline(status,line))if(line.find("VmHWM:")==0)cerr<<line<<"\n";
}
