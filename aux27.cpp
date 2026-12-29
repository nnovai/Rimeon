// Native test adapter for the exact same auxiliary weights and operations.
#include <cstdio>
#include "detail.cpp"

int main(int argc,char** argv) {
  if (argc != 2) return 1;
  FILE *f = fopen(argv[1],"rb");
  if (!f || fread(weights(),1,bytes,f) != bytes || fgetc(f)!=EOF) return 2;
  fclose(f);
  while (auto len = fread(pixels(),1,96*96*3,stdin)) {
    if (len!=96*96*3) return 3;
    if (fwrite(infer(),sizeof(float),4,stdout)!=4) return 4;
  }
  return ferror(stdin)?5:0;
}
