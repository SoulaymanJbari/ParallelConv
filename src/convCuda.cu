#include <vector>
#include <cuda_runtime.h>
#include <iostream>

#define TILE_SIZE 14
#define BLOCK_SIZE 16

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

__global__ void convCuda3(unsigned char* img, unsigned char* res, int height, int width){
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
            subRes+=tile[ty+1+dx[k]][(tx+1+dy[k])]*d_mask[k];
        }

        res[(i-1)*(width-2)+(j-1)]=static_cast<unsigned char>(d_clamp(subRes,0.0f,255.0f));
    }
}

__global__ void convCuda4(unsigned char* img, unsigned char* res, int height, int width){
    __shared__ unsigned char tile[BLOCK_SIZE][BLOCK_SIZE];
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    
    int row_o = ty + blockIdx.y * TILE_SIZE;
    int col_o = tx + blockIdx.x * TILE_SIZE;

    int row_i = ty + row_o -1;
    int col_i = tx + col_o -1;

    if (row_i >= 0 && row_i < height && col_i>=0 && col_i < width){
        tile[ty][tx] = img[row_i * width + col_i];
    }
    __syncthreads();

    if (tx >=1 &&  tx <= TILE_SIZE && ty>=1 && ty < TILE_SIZE && row_o < height-2 && col_o < width-2){
        float subRes = 0.0f;
        int dx[9] = {-1, -1, -1,  0, 0, 0,  1, 1, 1};
        int dy[9] = {-1,  0,  1, -1, 0, 1, -1, 0, 1};

        for (int k=0;k<9;k++){
            subRes+=tile[ty+dx[k]][(tx+dy[k])]*d_mask[k];
        }

        res[row_o*(width-2)+col_o]=static_cast<unsigned char>(d_clamp(subRes,0.0f,255.0f));
    }
}

extern "C" void convCudaWrapper1(unsigned char* img, vector<float> mask, unsigned char* res, int height, int width){
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start);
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
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float milliseconds = 0;
    cudaEventElapsedTime(&milliseconds, start, stop);
    printf("Kernel execution time: %f ms\n", milliseconds);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFree(d_img);
    cudaFree(d_mask);
    cudaFree(d_res);
}

extern "C" void convCudaWrapper2(unsigned char* img, vector<float> mask, unsigned char* res, int height, int width){
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start);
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
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float milliseconds = 0;
    cudaEventElapsedTime(&milliseconds, start, stop);
    printf("Kernel execution time: %f ms\n", milliseconds);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFree(d_img);
    cudaFree(d_mask);
    cudaFree(d_res);
}

extern "C" void convCudaWrapper3(unsigned char* img, vector<float> mask, unsigned char* res, int height, int width){
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start);
    unsigned char* d_img;
    unsigned char* d_res;
    cudaMalloc((void**) &d_img, height * width * sizeof(unsigned char));
    cudaMalloc((void**) &d_mask, 9 * sizeof(float));
    cudaMalloc((void**) &d_res, (height-2) * (width-2) * sizeof(unsigned char));
    cudaMemcpy(d_img, img, height * width * sizeof(unsigned char), cudaMemcpyHostToDevice);
    cudaMemcpyToSymbol(d_mask, mask.data(), 9 * sizeof(float));
    dim3 threadsPerBlock(16,16);
    dim3 numBlocks( (width + threadsPerBlock.x -1) / threadsPerBlock.x,
                    (height + threadsPerBlock.y -1) / threadsPerBlock.y);
    convCuda3<<<numBlocks,threadsPerBlock>>>(d_img,d_res,height,width);
    cudaDeviceSynchronize();
    cudaMemcpy(res, d_res, (height-2) * (width-2) * sizeof(unsigned char), cudaMemcpyDeviceToHost);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float milliseconds = 0;
    cudaEventElapsedTime(&milliseconds, start, stop);
    printf("Kernel execution time: %f ms\n", milliseconds);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFree(d_img);
    cudaFree(d_mask);
    cudaFree(d_res);
}

extern "C" void convCudaWrapper4(unsigned char* img, vector<float> mask, unsigned char* res, int height, int width){
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start);
    unsigned char* d_img;
    unsigned char* d_res;
    cudaMalloc((void**) &d_img, height * width * sizeof(unsigned char));
    cudaMalloc((void**) &d_mask, 9 * sizeof(float));
    cudaMalloc((void**) &d_res, (height-2) * (width-2) * sizeof(unsigned char));
    cudaMemcpy(d_img, img, height * width * sizeof(unsigned char), cudaMemcpyHostToDevice);
    cudaMemcpyToSymbol(d_mask, mask.data(), 9 * sizeof(float));
    dim3 threadsPerBlock(BLOCK_SIZE,BLOCK_SIZE);
    dim3 numBlocks( (width + TILE_SIZE -1) / TILE_SIZE,
                    (height + TILE_SIZE -1) / TILE_SIZE);
    convCuda4<<<numBlocks,threadsPerBlock>>>(d_img,d_res,height,width);
    cudaDeviceSynchronize();
    cudaMemcpy(res, d_res, (height-2) * (width-2) * sizeof(unsigned char), cudaMemcpyDeviceToHost);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float milliseconds = 0;
    cudaEventElapsedTime(&milliseconds, start, stop);
    printf("Kernel execution time: %f ms\n", milliseconds);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFree(d_img);
    cudaFree(d_mask);
    cudaFree(d_res);
}

extern "C" void convCudaWrapper5(unsigned char* img, vector<float> mask, unsigned char* res, int height, int width){
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start);
    
    unsigned char *h_img, *h_res;
    cudaHostAlloc((void**)&h_img, height * width * sizeof(unsigned char), cudaHostAllocDefault);
    cudaHostAlloc((void**)&h_res, (height-2) * (width-2) * sizeof(unsigned char), cudaHostAllocDefault);
    memcpy(h_img, img, height * width * sizeof(unsigned char));
    
    
    unsigned char* d_img;
    unsigned char* d_res;
    cudaMalloc((void**) &d_img, height * width * sizeof(unsigned char));
    cudaMalloc((void**) &d_mask, 9 * sizeof(float));
    cudaMalloc((void**) &d_res, (height-2) * (width-2) * sizeof(unsigned char));


    cudaMemcpy(d_img, h_img, height * width * sizeof(unsigned char), cudaMemcpyHostToDevice);
    cudaMemcpyToSymbol(d_mask, mask.data(), 9 * sizeof(float));

    dim3 threadsPerBlock(BLOCK_SIZE,BLOCK_SIZE);
    dim3 numBlocks( (width + TILE_SIZE -1) / TILE_SIZE,
                    (height + TILE_SIZE -1) / TILE_SIZE);
    convCuda2<<<numBlocks,threadsPerBlock>>>(d_img,d_res,height,width);
    cudaDeviceSynchronize();
    cudaMemcpy(h_res, d_res, (height-2) * (width-2) * sizeof(unsigned char), cudaMemcpyDeviceToHost);
    memcpy(res, h_res, (height-2) * (width-2) * sizeof(unsigned char));
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float milliseconds = 0;
    cudaEventElapsedTime(&milliseconds, start, stop);
    printf("Kernel execution time: %f ms\n", milliseconds);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFree(d_img);
    cudaFree(d_mask);
    cudaFree(d_res);
    cudaFreeHost(h_img);
    cudaFreeHost(h_res);
}

