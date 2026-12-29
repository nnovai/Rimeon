#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <vector>
namespace rimeon30 {
struct Detection {float score=0; int x=-1,y=-1,scale=0; bool present=false;};
struct Head {
    unsigned c6=0,c12=0;
    std::array<std::vector<float>,2> w;
    std::array<std::array<float,3>,2> b{},threshold{};
    static uint32_t u32(std::istream& f) {
        unsigned char a[4];if(!f.read(reinterpret_cast<char*>(a),4))throw std::runtime_error("truncated head");
        return uint32_t(a[0])|(uint32_t(a[1])<<8)|(uint32_t(a[2])<<16)|(uint32_t(a[3])<<24);
    }
    static float f32(std::istream& f){
        static_assert(sizeof(float)==4 && std::numeric_limits<float>::is_iec559);
        uint32_t u=u32(f);float x;std::memcpy(&x,&u,4);
        if(!std::isfinite(x))throw std::runtime_error("nonfinite weight");
        return x;
    }
    explicit Head(const char* path){
        std::ifstream f(path,std::ios::binary);char magic[4];
        if(!f.read(magic,4)||std::memcmp(magic,"RM30",4)||u32(f)!=1)throw std::runtime_error("wrong model format/version");
        c6=u32(f);c12=u32(f);
        if(!c6||!c12||c6>256||c12>256)throw std::runtime_error("invalid channels");
        for(int k=0;k<2;k++){
            w[k].resize(3*(k?c12:c6));for(float& x:w[k])x=f32(f);
            for(float& x:b[k])x=f32(f);
        }
        for(auto &t:threshold)for(float& x:t){x=f32(f);if(x<0||x>1.00001f)throw std::runtime_error("invalid threshold");}
        if(f.peek()!=EOF)throw std::runtime_error("unexpected trailing bytes");
    }
    std::array<Detection,3> run(const float* a,size_t n6,const float* z,size_t n12,bool dual=true) const {
        if(!a||n6!=36*c6||(dual&&(!z||n12!=144*c12)))throw std::invalid_argument("feature map dimensions");
        std::array<Detection,3> r{};std::array<float,3> maxlogit{-INFINITY,-INFINITY,-INFINITY};
        for(int k=0;k<(dual?2:1);k++){
            unsigned side=k?12:6,ch=k?c12:c6;auto* map=k?z:a;
            for(unsigned i=0;i<side*side;i++){
                std::array<float,3> t=b[k];
                for(unsigned j=0;j<ch;j++){
                    float v=map[i*ch+j];if(!std::isfinite(v))throw std::invalid_argument("nonfinite feature");
                    for(int c=0;c<3;c++) t[c]+=v*w[k][j*3+c];
                }
                for(int c=0;c<3;c++){
                    if(!std::isfinite(t[c]))throw std::runtime_error("logit overflow");
                    if(t[c]>maxlogit[c]){maxlogit[c]=t[c];r[c].x=i%side;r[c].y=i/side;r[c].scale=side;}
                }
            }
        }
        for(int c=0;c<3;c++){
            r[c].score=1.f/(1.f+std::exp(-std::clamp(maxlogit[c],-60.f,60.f)));
            r[c].present=r[c].score>=threshold[dual?1:0][c];
        }
        return r;
    }
};
}
