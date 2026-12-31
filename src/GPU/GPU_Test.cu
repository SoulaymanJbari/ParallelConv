#include "GPU_Test.cuh"
#include "stb_image.h"
#include "stb_image_write.h"
#include "Masks.h"
#include "Conv_GPU.cuh"
#include <iostream> 
#include <vector>
#include <cuda_runtime.h>
using namespace std;

static void print_times(cudaEvent_t t[4]){
    cudaEventSynchronize(t[3]);
    float in, kernel, out, total;
    cudaEventElapsedTime(&in, t[0], t[1]);
    cudaEventElapsedTime(&kernel, t[1], t[2]);
    cudaEventElapsedTime(&out, t[2], t[3]);
    cudaEventElapsedTime(&total, t[0], t[3]);
    cout << "Kernel : " << kernel << " ms | Transferts : " << in + out
         << " ms | Total : " << total << " ms" << endl;
}

int GPU_Wrapper1(char* img_path, string mask_name, vector<unsigned char>& out){
    int width,height,channels;
    unsigned char* img = stbi_load(img_path,&width,&height,&channels,1);
    if(!img){
        cerr<< "Erreur chargement de l'image : " << img_path << endl;
        return -1;
    }
    size_t img_size = height * width * sizeof(unsigned char);
    size_t res_size = (height-2) * (width-2) * sizeof(unsigned char);
    vector<float> mask = Masks::masks_Cuda[mask_name];

    cudaEvent_t t[4];
    for (int i=0;i<4;i++) cudaEventCreate(&t[i]);

    unsigned char* res = (unsigned char*) malloc(res_size);
    unsigned char* d_img;
    unsigned char* d_res;
    float* d_mask;
    cudaMalloc((void**) &d_img, img_size);
    cudaMalloc((void**) &d_res, res_size);
    cudaMalloc((void**) &d_mask, 9 * sizeof(float));

    cudaEventRecord(t[0]);
    cudaMemcpy(d_img, img, img_size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_mask, mask.data(), 9 * sizeof(float), cudaMemcpyHostToDevice);
    cudaEventRecord(t[1]);

    dim3 threadsPerBlock(16,16);
    dim3 numBlocks( (width + threadsPerBlock.x -1) / threadsPerBlock.x,
                    (height + threadsPerBlock.y -1) / threadsPerBlock.y);
    convCuda1<<<numBlocks,threadsPerBlock>>>(d_img,d_mask,d_res,height,width);
    cudaEventRecord(t[2]);

    cudaMemcpy(res, d_res, res_size, cudaMemcpyDeviceToHost);
    cudaEventRecord(t[3]);

    print_times(t);

    out.assign(res, res + res_size);
    stbi_write_jpg("./img/imgResult.jpg",(width-2),(height-2),1,res,100);

    stbi_image_free(img);
    cudaFree(d_mask);
    cudaFree(d_img);
    cudaFree(d_res);
    free(res);
    for (int i=0;i<4;i++) cudaEventDestroy(t[i]);
    return 0;
}

int GPU_Wrapper2(char* img_path, string mask_name, vector<unsigned char>& out){
    int width,height,channels;
    unsigned char* img = stbi_load(img_path,&width,&height,&channels,1);
    if(!img){
        cerr<< "Erreur chargement de l'image : " << img_path << endl;
        return -1;
    }
    size_t img_size = height * width * sizeof(unsigned char);
    size_t res_size = (height-2) * (width-2) * sizeof(unsigned char);
    vector<float> mask = Masks::masks_Cuda[mask_name];

    cudaEvent_t t[4];
    for (int i=0;i<4;i++) cudaEventCreate(&t[i]);

    unsigned char* res = (unsigned char*) malloc(res_size);
    unsigned char* d_img;
    unsigned char* d_res;
    cudaMalloc((void**) &d_img, img_size);
    cudaMalloc((void**) &d_res, res_size);

    cudaEventRecord(t[0]);
    cudaMemcpy(d_img, img, img_size, cudaMemcpyHostToDevice);
    uploadMask(mask.data());
    cudaEventRecord(t[1]);

    dim3 threadsPerBlock(16,16);
    dim3 numBlocks( (width + threadsPerBlock.x -1) / threadsPerBlock.x,
                    (height + threadsPerBlock.y -1) / threadsPerBlock.y);
    convCuda2<<<numBlocks,threadsPerBlock>>>(d_img,d_res,height,width);
    cudaEventRecord(t[2]);

    cudaMemcpy(res, d_res, res_size, cudaMemcpyDeviceToHost);
    cudaEventRecord(t[3]);

    print_times(t);

    out.assign(res, res + res_size);
    stbi_write_jpg("./img/imgResult.jpg",(width-2),(height-2),1,res,100);

    stbi_image_free(img);
    cudaFree(d_img);
    cudaFree(d_res);
    free(res);
    for (int i=0;i<4;i++) cudaEventDestroy(t[i]);
    return 0;
}

int GPU_Wrapper3(char* img_path, string mask_name, vector<unsigned char>& out){
    int width,height,channels;
    unsigned char* img = stbi_load(img_path,&width,&height,&channels,1);
    if(!img){
        cerr<< "Erreur chargement de l'image : " << img_path << endl;
        return -1;
    }
    size_t img_size = height * width * sizeof(unsigned char);
    size_t res_size = (height-2) * (width-2) * sizeof(unsigned char);
    vector<float> mask = Masks::masks_Cuda[mask_name];

    cudaEvent_t t[4];
    for (int i=0;i<4;i++) cudaEventCreate(&t[i]);

    unsigned char* res = (unsigned char*) malloc(res_size);
    unsigned char* d_img;
    unsigned char* d_res;
    cudaMalloc((void**) &d_img, img_size);
    cudaMalloc((void**) &d_res, res_size);

    cudaEventRecord(t[0]);
    cudaMemcpy(d_img, img, img_size, cudaMemcpyHostToDevice);
    uploadMask(mask.data());
    cudaEventRecord(t[1]);

    dim3 threadsPerBlock(BLOCK_SIZE,BLOCK_SIZE);
    dim3 numBlocks( (width + TILE_SIZE -1) / TILE_SIZE,
                    (height + TILE_SIZE -1) / TILE_SIZE);
    convCuda3<<<numBlocks,threadsPerBlock>>>(d_img,d_res,height,width);
    cudaEventRecord(t[2]);

    cudaMemcpy(res, d_res, res_size, cudaMemcpyDeviceToHost);
    cudaEventRecord(t[3]);

    print_times(t);

    out.assign(res, res + res_size);
    stbi_write_jpg("./img/imgResult.jpg",(width-2),(height-2),1,res,100);

    stbi_image_free(img);
    cudaFree(d_img);
    cudaFree(d_res);
    free(res);
    for (int i=0;i<4;i++) cudaEventDestroy(t[i]);
    return 0;
}

int GPU_Wrapper4(char* img_path, string mask_name, vector<unsigned char>& out){
    int width,height,channels;
    unsigned char* img = stbi_load(img_path,&width,&height,&channels,1);
    if(!img){
        cerr<< "Erreur chargement de l'image : " << img_path << endl;
        return -1;
    }
    size_t img_size = height * width * sizeof(unsigned char);
    size_t res_size = (height-2) * (width-2) * sizeof(unsigned char);
    vector<float> mask = Masks::masks_Cuda[mask_name];

    cudaEvent_t t[4];
    for (int i=0;i<4;i++) cudaEventCreate(&t[i]);

    unsigned char* res;
    cudaMallocHost((void**) &res, res_size);
    unsigned char* d_img;
    unsigned char* d_res;
    cudaMalloc((void**) &d_img, img_size);
    cudaMalloc((void**) &d_res, res_size);
    cudaHostRegister(img, img_size, cudaHostRegisterDefault);

    cudaEventRecord(t[0]);
    cudaMemcpy(d_img, img, img_size, cudaMemcpyHostToDevice);
    uploadMask(mask.data());
    cudaEventRecord(t[1]);

    dim3 threadsPerBlock(16,16);
    dim3 numBlocks( (width + threadsPerBlock.x -1) / threadsPerBlock.x,
                    (height + threadsPerBlock.y -1) / threadsPerBlock.y);
    convCuda2<<<numBlocks,threadsPerBlock>>>(d_img,d_res,height,width);
    cudaEventRecord(t[2]);

    cudaMemcpy(res, d_res, res_size, cudaMemcpyDeviceToHost);
    cudaEventRecord(t[3]);

    print_times(t);

    out.assign(res, res + res_size);
    stbi_write_jpg("./img/imgResult.jpg",(width-2),(height-2),1,res,100);
    cudaHostUnregister(img);
    stbi_image_free(img);
    cudaFree(d_img);
    cudaFree(d_res);
    cudaFreeHost(res);
    for (int i=0;i<4;i++) cudaEventDestroy(t[i]);
    return 0;
}

unordered_map<string, int(*)(char*, string, vector<unsigned char>&)> test_List = {{"ConvCuda1", GPU_Wrapper1},{"ConvCuda2", GPU_Wrapper2},{"ConvCuda3", GPU_Wrapper3},{"ConvCuda4", GPU_Wrapper4}};

int GPU_TestConv(char* img_path, string mask_name, string convFunc, std::vector<unsigned char>& out){
    int ret = test_List[convFunc](img_path, mask_name, out);
    return ret;
}