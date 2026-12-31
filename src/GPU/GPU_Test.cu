#include "GPU_Test.cuh"
#include "stb_image.h"
#include "stb_image_write.h"
#include "Masks.h"
#include "Conv_GPU.cuh"
#include <iostream> 
#include <vector>
#include <cuda_runtime.h>
using namespace std;

int GPU_Wrapper1(char* img_path, string mask_name, std::vector<unsigned char>& out){
    const char* filename = img_path;
    int width,height,channels;

    unsigned char* img = stbi_load(filename,&width,&height,&channels,1);

    if(!img){
        cerr<< "Erreur chargement de l'image : " << filename << endl;
        return -1;
    }
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    unsigned char* res = (unsigned char *)malloc((height-2) * (width-2) * sizeof(unsigned char));
    vector<float> mask = Masks::masks_Cuda[mask_name];
    cudaEventRecord(start);
    unsigned char* d_img;
    float* d_mask;
    unsigned char* d_res;
    cudaMalloc((void**) &d_img, height * width * sizeof(unsigned char));
    cudaMalloc((void**) &d_mask, 9 * sizeof(float));
    cudaMalloc((void**) &d_res, (height-2) * (width-2) * sizeof(unsigned char));
    cudaMemcpy(d_img, img, height * width * sizeof(unsigned char), cudaMemcpyHostToDevice);
    stbi_image_free(img);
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
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float milliseconds = 0;
    cudaEventElapsedTime(&milliseconds, start, stop);
    cout << "Temps écoulé : " << milliseconds << " ms" << endl;
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    out.assign(res, res + (height-2) * (width-2));
    stbi_write_jpg("./img/imgResult.jpg",(width-2),(height-2),1,res,100);
    free(res);
    return 0;
}

int GPU_Wrapper2(char* img_path, string mask_name, std::vector<unsigned char>& out){
    const char* filename = img_path;
    int width,height,channels;

    unsigned char* img = stbi_load(filename,&width,&height,&channels,1);

    if(!img){
        cerr<< "Erreur chargement de l'image : " << filename << endl;
        return -1;
    }
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    unsigned char* res = (unsigned char *)malloc((height-2) * (width-2) * sizeof(unsigned char));
    vector<float> mask = Masks::masks_Cuda[mask_name];
    cudaEventRecord(start);
    unsigned char* d_img;
    unsigned char* d_res;
    cudaMalloc((void**) &d_img, height * width * sizeof(unsigned char));
    cudaMalloc((void**) &d_res, (height-2) * (width-2) * sizeof(unsigned char));
    cudaMemcpy(d_img, img, height * width * sizeof(unsigned char), cudaMemcpyHostToDevice);
    stbi_image_free(img);
    uploadMask(mask.data());
    dim3 threadsPerBlock(16,16);
    dim3 numBlocks( (width + threadsPerBlock.x -1) / threadsPerBlock.x,
                    (height + threadsPerBlock.y -1) / threadsPerBlock.y);
    convCuda2<<<numBlocks,threadsPerBlock>>>(d_img,d_res,height,width);
    cudaDeviceSynchronize();
    cudaMemcpy(res, d_res, (height-2) * (width-2) * sizeof(unsigned char), cudaMemcpyDeviceToHost);
    cudaFree(d_img);
    cudaFree(d_res);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float milliseconds = 0;
    cudaEventElapsedTime(&milliseconds, start, stop);
    cout << "Temps écoulé : " << milliseconds << " ms" << endl;
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    out.assign(res, res + (height-2) * (width-2));
    stbi_write_jpg("./img/imgResult.jpg",(width-2),(height-2),1,res,100);
    free(res);
    return 0;
}

int GPU_Wrapper3(char* img_path, string mask_name, std::vector<unsigned char>& out){
    const char* filename = img_path;
    int width,height,channels;

    unsigned char* img = stbi_load(filename,&width,&height,&channels,1);

    if(!img){
        cerr<< "Erreur chargement de l'image : " << filename << endl;
        return -1;
    }
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    unsigned char* res = (unsigned char *)malloc((height-2) * (width-2) * sizeof(unsigned char));
    vector<float> mask = Masks::masks_Cuda[mask_name];
    cudaEventRecord(start);
    unsigned char* d_img;
    unsigned char* d_res;
    cudaMalloc((void**) &d_img, height * width * sizeof(unsigned char));
    cudaMalloc((void**) &d_res, (height-2) * (width-2) * sizeof(unsigned char));
    cudaMemcpy(d_img, img, height * width * sizeof(unsigned char), cudaMemcpyHostToDevice);
    stbi_image_free(img);
    uploadMask(mask.data());
    dim3 threadsPerBlock(BLOCK_SIZE,BLOCK_SIZE);
    dim3 numBlocks( (width + TILE_SIZE -1) / TILE_SIZE,
                    (height + TILE_SIZE -1) / TILE_SIZE);
    convCuda3<<<numBlocks,threadsPerBlock>>>(d_img,d_res,height,width);
    cudaDeviceSynchronize();
    cudaMemcpy(res, d_res, (height-2) * (width-2) * sizeof(unsigned char), cudaMemcpyDeviceToHost);
    cudaFree(d_img);
    cudaFree(d_res);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float milliseconds = 0;
    cudaEventElapsedTime(&milliseconds, start, stop);
    cout << "Temps écoulé : " << milliseconds << " ms" << endl;
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    out.assign(res, res + (height-2) * (width-2));
    stbi_write_jpg("./img/imgResult.jpg",(width-2),(height-2),1,res,100);
    free(res);
    return 0;
}

int GPU_Wrapper4(char* img_path, string mask_name, std::vector<unsigned char>& out){
    const char* filename = img_path;
    int width,height,channels;

    unsigned char* img = stbi_load(filename,&width,&height,&channels,1);

    if(!img){
        cerr<< "Erreur chargement de l'image : " << filename << endl;
        return -1;
    }
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    unsigned char* res;
    cudaMallocHost((void**) &res,(height-2) * (width-2) * sizeof(unsigned char));
    vector<float> mask = Masks::masks_Cuda[mask_name];
    cudaEventRecord(start);
    unsigned char* d_img;
    unsigned char* d_res;
    cudaMalloc((void**) &d_img, height * width * sizeof(unsigned char));
    cudaMalloc((void**) &d_res, (height-2) * (width-2) * sizeof(unsigned char));
    cudaMemcpy(d_img, img, height * width * sizeof(unsigned char), cudaMemcpyHostToDevice);
    stbi_image_free(img);
    uploadMask(mask.data());
    dim3 threadsPerBlock(16,16);
    dim3 numBlocks( (width + threadsPerBlock.x -1) / threadsPerBlock.x,
                    (height + threadsPerBlock.y -1) / threadsPerBlock.y);
    convCuda2<<<numBlocks,threadsPerBlock>>>(d_img,d_res,height,width);
    cudaDeviceSynchronize();
    cudaMemcpy(res, d_res, (height-2) * (width-2) * sizeof(unsigned char), cudaMemcpyDeviceToHost);
    cudaFree(d_img);
    cudaFree(d_res);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float milliseconds = 0;
    cudaEventElapsedTime(&milliseconds, start, stop);
    cout << "Temps écoulé : " << milliseconds << " ms" << endl;
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    out.assign(res, res + (height-2) * (width-2));
    stbi_write_jpg("./img/imgResult.jpg",(width-2),(height-2),1,res,100);
    cudaFreeHost(res);
    return 0;
}

unordered_map<string, int(*)(char*, string, std::vector<unsigned char>&)> test_List = {{"ConvCuda1", GPU_Wrapper1},{"ConvCuda2", GPU_Wrapper2},{"ConvCuda3", GPU_Wrapper3},{"ConvCuda4", GPU_Wrapper4}};

int GPU_TestConv(char* img_path, string mask_name, string convFunc, std::vector<unsigned char>& out){
    int ret = test_List[convFunc](img_path, mask_name, out);
    return ret;
}