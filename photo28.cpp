// Single-thread BGR96 harness shared by both checkpoints for paired timing.
#define RIMEON_LIBRARY
#include "rimeon.cpp"
#include "focus28.h"

int main(int argc,char** argv) {
  if (argc<2 || argc>3) return 1;
  bool enabled=argc==2;
  if (!enabled && string(argv[2])!="--uniform") return 1;
  ifstream file(argv[1],ios::binary);
  char tag[8];
  if(!file.read(tag,8)) return 2;
  bool current=string(tag,8)=="RIM28F32";
  if(!current && (string(tag,8)!="RIM24F32" || !enabled)) return 2;
  if(!file.read((char*)model,sizeof model) ||
     (current && !file.read((char*)eye,sizeof eye)) || file.peek()!=EOF) return 2;
  Frame frame;
  while(cin.read((char*)frame.data(),frame.size())) {
    auto t=chrono::steady_clock::now();
    Scores scores;
    if(current) {
      scores=focus28(frame,enabled);
      float top=*max_element(scores.begin(),scores.end()),sum=0;
      for(auto &s:scores) sum+=(s=exp(s-top));
      for(auto &s:scores) s/=sum;
    } else scores=predict(frame);
    int label=max_element(scores.begin(),scores.end())-scores.begin();
    double us=chrono::duration<double,micro>(chrono::steady_clock::now()-t).count();
    cout<<label<<" "<<(current&&enabled?peak:-1)<<" "<<us;
    for(float s:scores)cout<<" "<<s;
    cout<<"\n";
  }
  if(cin.gcount()||!cin.eof())return 3;
  ifstream status("/proc/self/status");
  string line;
  while(getline(status,line)) if(line.find("VmHWM:")==0)cerr<<line<<"\n";
}
