#ifndef CONV_GPU_H
#define CONV_GPU_H

#define TILE_SIZE 14
#define BLOCK_SIZE 16

void uploadMask(const float* mask);

__device__  float d_clamp(float x, float min, float max);
__global__ void convCuda1(unsigned char* img, float* mask, unsigned char* res, int height, int width);
__global__ void convCuda2(unsigned char* img, unsigned char* res, int height, int width);
__global__ void convCuda3(unsigned char* img, unsigned char* res, int height, int width);

#endif