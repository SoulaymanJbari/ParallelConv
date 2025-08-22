#include <vector>
#include <cuda_runtime.h>
#include <iostream>

using namespace std;

__constant__ float d_mask[9];
__device__ float d_clamp(float x, float min, float max){
    if (x < min) return min;
    if (x > max) return max;
    return x;
}

__global__ void convCuda1(unsigned char* img, float* mask, unsigned char* res, int height, int width){
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    if (i > 0 && i < height-1 && j > 0 && j < width -1){
        float subRes = 0.0f;
        int dx[9] = {-1, -1, -1,  0, 0, 0,  1, 1, 1};
        int dy[9] = {-1,  0,  1, -1, 0, 1, -1, 0, 1};

        for (int k=0;k<9;k++){
            subRes+=img[(i+dx[k]) * width + (j+dy[k])]*mask[k];
        }

        res[(i-1)*(width-2)+(j-1)]=static_cast<unsigned char>(d_clamp(subRes,0.0f,255.0f));
    }
}

__global__ void convCuda3(unsigned char* img, float* mask, unsigned char* res, int height, int width){
    __shared__ unsigned char tile[18][18];
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    
    int x0 = blockIdx.x * blockDim.x -1;
    int y0 = blockIdx.y * blockDim.y -1;

    for (int dy=ty; dy < 18; dy+=blockDim.y){
        int y = y0+dy;
        y = d_clamp(y,0,height-1);
        for (int dx=tx; dx <18; dx+=blockDim.x){
            int x = x0+dx;
            x= d_clamp(x,0,width-1);
            tile[dy][dx] = img[y*width+x];
        }
    }
    __syncthreads();

    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    if (i > 0 && i < height-1 && j > 0 && j < width -1){
        float subRes = 0.0f;
        int dx[9] = {-1, -1, -1,  0, 0, 0,  1, 1, 1};
        int dy[9] = {-1,  0,  1, -1, 0, 1, -1, 0, 1};

        for (int k=0;k<9;k++){
            subRes+=tile[ty+1+dx[k]][(tx+1+dy[k])]*mask[k];
        }

        res[(i-1)*(width-2)+(j-1)]=static_cast<unsigned char>(d_clamp(subRes,0.0f,255.0f));
    }
}

__global__ void convCuda2(unsigned char* img, unsigned char* res, int height, int width){
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    if (i > 0 && i < height-1 && j > 0 && j < width -1){
        float subRes = 0.0f;
        int dx[9] = {-1, -1, -1,  0, 0, 0,  1, 1, 1};
        int dy[9] = {-1,  0,  1, -1, 0, 1, -1, 0, 1};

        for (int k=0;k<9;k++){
            subRes+=img[(i+dx[k]) * width + (j+dy[k])]*d_mask[k];
        }

        res[(i-1)*(width-2)+(j-1)]=static_cast<unsigned char>(d_clamp(subRes,0.0f,255.0f));
    }
}

extern "C" void convCudaWrapper1(unsigned char* img, vector<float> mask, unsigned char* res, int height, int width){
    unsigned char* d_img;
    float* d_mask;
    unsigned char* d_res;
    cudaMalloc((void**) &d_img, height * width * sizeof(unsigned char));
    cudaMalloc((void**) &d_mask, 9 * sizeof(float));
    cudaMalloc((void**) &d_res, (height-2) * (width-2) * sizeof(unsigned char));
    cudaMemcpy(d_img, img, height * width * sizeof(unsigned char), cudaMemcpyHostToDevice);
    cudaMemcpy(d_mask, mask.data(), 9 * sizeof(float), cudaMemcpyHostToDevice);
    dim3 threadsPerBlock(16,16);
    dim3 numBlocks( (width + threadsPerBlock.x -1) / threadsPerBlock.x,
                    (height + threadsPerBlock.y -1) / threadsPerBlock.y);
    convCuda1<<<numBlocks,threadsPerBlock>>>(d_img,d_mask,d_res,height,width);
    cudaDeviceSynchronize();
    cudaMemcpy(res, d_res, (height-2) * (width-2) * sizeof(unsigned char), cudaMemcpyDeviceToHost);
    cudaFree(d_img);
    cudaFree(d_mask);
    cudaFree(d_res);
}

extern "C" void convCudaWrapper3(unsigned char* img, vector<float> mask, unsigned char* res, int height, int width){
    unsigned char* d_img;
    float* d_mask;
    unsigned char* d_res;
    cudaMalloc((void**) &d_img, height * width * sizeof(unsigned char));
    cudaMalloc((void**) &d_mask, 9 * sizeof(float));
    cudaMalloc((void**) &d_res, (height-2) * (width-2) * sizeof(unsigned char));
    cudaMemcpy(d_img, img, height * width * sizeof(unsigned char), cudaMemcpyHostToDevice);
    cudaMemcpy(d_mask, mask.data(), 9 * sizeof(float), cudaMemcpyHostToDevice);
    dim3 threadsPerBlock(16,16);
    dim3 numBlocks( (width + threadsPerBlock.x -1) / threadsPerBlock.x,
                    (height + threadsPerBlock.y -1) / threadsPerBlock.y);
    convCuda3<<<numBlocks,threadsPerBlock>>>(d_img,d_mask,d_res,height,width);
    cudaDeviceSynchronize();
    cudaMemcpy(res, d_res, (height-2) * (width-2) * sizeof(unsigned char), cudaMemcpyDeviceToHost);
    cudaFree(d_img);
    cudaFree(d_mask);
    cudaFree(d_res);
}

extern "C" void convCudaWrapper2(unsigned char* img, vector<float> mask, unsigned char* res, int height, int width){
    unsigned char* d_img;
    unsigned char* d_res;
    cudaMalloc((void**) &d_img, height * width * sizeof(unsigned char));
    cudaMalloc((void**) &d_res, (height-2) * (width-2) * sizeof(unsigned char));
    cudaMemcpy(d_img, img, height * width * sizeof(unsigned char), cudaMemcpyHostToDevice);
    cudaMemcpyToSymbol(d_mask, mask.data(), 9 * sizeof(float));
    dim3 threadsPerBlock(16,16);
    dim3 numBlocks( (width + threadsPerBlock.x -1) / threadsPerBlock.x,
                    (height + threadsPerBlock.y -1) / threadsPerBlock.y);
    convCuda2<<<numBlocks,threadsPerBlock>>>(d_img,d_res,height,width);
    cudaDeviceSynchronize();
    cudaMemcpy(res, d_res, (height-2) * (width-2) * sizeof(unsigned char), cudaMemcpyDeviceToHost);
    cudaFree(d_img);
    cudaFree(d_mask);
    cudaFree(d_res);
}

