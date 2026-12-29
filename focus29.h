// V2 uses the same CNN for the peripheral view and local high resolution views.
// Three spatial channels (person, car, bicycle) are learned on the training set.
static float spatial29[195], settings29[8];
static float gains29[36];
static int info29[6]; // first peak, second peak, local reads, hit, first x,y
static Frame patch29;
using Field29=unsigned char[192*192*3];

inline Scores pool29(const float* w, bool useAttention) {
  float pooled[256]={};
  for(int i=0;i<36;i++) {
    int quadrant=i/18*2+(i%6)/3;
    float gain=useAttention?gains29[i]:1;
    for(int j=0;j<64;j++) pooled[4*j+quadrant]+=gain*a[64*i+j];
  }
  Scores z{};
  for(int k=0;k<4;k++){
    float s=0;
    for(int j=0;j<256;j++)s+=w[256*k+j]*pooled[j];
    z[k]=w[1024+k]+s/9;
  }
  return z;
}
inline int left29(int index){
  int x=index*32-32;
  return x<0?0:(x>96?96:x);
}
inline void map29(){
  float heat[36],sum=0;
  int p=0;
  for(int i=0;i<36;i++){
    float best=-1e9f;
    for(int k=0;k<3;k++){
      float q=spatial29[192+k];
      for(int j=0;j<64;j++) q+=b[64*i+j]*spatial29[64*k+j];
      if(q>best)best=q;
    }
    heat[i]=best;
    if(best>heat[p]) p=i;
    float g=1+best*.5f;
    g=g<.03f?.03f:(g>3?3:g);
    sum+=(gains29[i]=g*g);
  }
  int second=-1;
  int x=left29(p%6), y=left29(p/6);
  for(int i=0;i<36;i++){
    gains29[i]=.6f+14.4f*gains29[i]/sum;
    int dx=left29(i%6)-x,dy=left29(i/6)-y;
    if(dx*dx+dy*dy>=64*64 && (second<0 || heat[i]>heat[second])) second=i;
  }
  info29[0]=p;info29[1]=second;info29[4]=x;info29[5]=y;
}
inline Scores local29(const unsigned char* field,int peak29){
  int x=left29(peak29%6),y=left29(peak29/6);
  for(int r=0;r<96;r++)
    for(int i=0;i<288;i++)
      patch29[288*r+i]=field[(192*(r+y)+x)*3+i];
  const float* w=features(patch29,0);
  return pool29(w,false);
}
inline float gap29(Scores z){
  float first=-1e9f,second=-1e9f;
  for(int k=0;k<4;k++){
    if(z[k]>first){second=first;first=z[k];}
    else if(z[k]>second)second=z[k];
  }
  return first-second;
}
inline Scores adjust29(Scores z){
  for(int k=0;k<4;k++) z[k]+=settings29[k];
  return z;
}
inline Scores combine29(Scores base,Scores local,float frac){
  for(int k=0;k<4;k++) base[k]+=(local[k]-base[k])*frac;
  return base;
}
// mode 0 is uniform 0.29, mode 1 learned weighting, mode 2 adaptive foveation.
// Calibration collects all three predictions in a single pass via mode 3.
static Scores parts29[3];
inline Scores retina29(const Frame& frame,const unsigned char *field,int mode){
  info29[0]=info29[1]=-1;
  info29[2]=info29[3]=0;
  const float* w=features(frame,0);
  if(!mode)return adjust29(pool29(w,false));
  map29();
  Scores base=pool29(w,true);
  if(mode==3)parts29[0]=base;
  Scores out=adjust29(base);
  if(mode==1 || (mode!=3 && gap29(out)>=settings29[4])) return out;
  Scores one=local29(field,info29[0]);
  if(mode==3)parts29[1]=one;
  info29[2]=1;
  out=adjust29(combine29(base,one,settings29[5]));
  if(mode!=3 && gap29(out)>=settings29[6])return out;
  Scores two=local29(field,info29[1]);
  if(mode==3)parts29[2]=two;
  info29[2]=2;
  return adjust29(combine29(base,combine29(one,two,settings29[7]),settings29[5]));
}
