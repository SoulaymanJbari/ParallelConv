#include "Conv_GPU.cuh"

using namespace std;

__constant__ float d_mask[9];

void uploadMask(const float* mask){
    cudaMemcpyToSymbol(d_mask, mask, 9 * sizeof(float));
}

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
        #pragma unroll 9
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
        #pragma unroll 9
        for (int k=0;k<9;k++){
            subRes+=img[(i+dx[k]) * width + (j+dy[k])]*d_mask[k];
        }

        res[(i-1)*(width-2)+(j-1)]=static_cast<unsigned char>(d_clamp(subRes,0.0f,255.0f));
    }
}

__global__ void convCuda3(unsigned char* img, unsigned char* res, int height, int width){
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
        #pragma unroll 9
        for (int k=0;k<9;k++){
            subRes+=tile[ty+dx[k]][(tx+dy[k])]*d_mask[k];
        }

        res[row_o*(width-2)+col_o]=static_cast<unsigned char>(d_clamp(subRes,0.0f,255.0f));
    }
}

