#include <vector>
#include <chrono>
#include <iostream>

using namespace std;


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
            subRes+=img[(i+dx[k] * width + (j+dy[k]))]*mask[k];
        }

        res[(i-1)*(width-2)+(j-1)]=static_cast<unsigned char>(d_clamp(subRes,0.0f,255.0f));
    }
}

extern "C" void convCudaWrapper1(unsigned char* img, vector<float> mask, unsigned char* res, int height, int width){
    auto start = chrono::high_resolution_clock::now();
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
    auto end = chrono::high_resolution_clock::now();
    chrono::duration<double> elapsed = end - start;
    cout << "Temps écoulé : "<< elapsed.count() << " secondes"<<endl;
}


