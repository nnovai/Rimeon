#include "retina30.hpp"
#include <chrono>
#include <iomanip>
#include <iostream>
#include <sys/resource.h>
int main(int argc,char**argv){
 try{
  if(argc<4)throw std::runtime_error("usage: check head.bin features.bin coarse|dual [repeats]");
  rimeon30::Head head(argv[1]);std::ifstream in(argv[2],std::ios::binary);
  auto count=rimeon30::Head::u32(in);if(!count||count>100000)throw std::runtime_error("bad count");
  bool dual=std::string(argv[3])=="dual";if(!dual&&std::string(argv[3])!="coarse")throw std::runtime_error("bad mode");
  int repeats=argc>=5?std::stoi(argv[4]):1;if(repeats<1||repeats>10000)throw std::runtime_error("bad repeats");
  std::vector<float>a(36*head.c6),b(144*head.c12);double ns=0;volatile float sink=0;
  std::cout<<std::setprecision(9);
  for(unsigned i=0;i<count;i++){
   for(auto&x:a)x=rimeon30::Head::f32(in);
   for(auto&x:b)x=rimeon30::Head::f32(in);
   auto r=head.run(a.data(),a.size(),b.data(),b.size(),dual);
   auto t=std::chrono::steady_clock::now();
   for(int j=0;j<repeats;j++){auto v=head.run(a.data(),a.size(),b.data(),b.size(),dual);sink+=v[0].score;}
   ns+=std::chrono::duration<double,std::nano>(std::chrono::steady_clock::now()-t).count();
   for(int c=0;c<3;c++)std::cout<<r[c].score<<","<<r[c].present<<","<<r[c].scale<<","<<r[c].x<<","<<r[c].y<<(c==2?'\n':',');
  }
  if(in.peek()!=EOF)throw std::runtime_error("trailing features");
  struct rusage u{};getrusage(RUSAGE_SELF,&u);
  std::cerr<<"{\"head_us\":"<<ns/(count*repeats)/1000<<",\"peak_rss_kib\":"<<u.ru_maxrss<<"}\n";
 }catch(const std::exception&e){std::cerr<<e.what()<<"\n";return 1;}
}
