#include "CPU_Test.h"
#include "stb_image.h"
#include "stb_image_write.h"
#include<iostream>
#include "Adapt.h"
#include "Masks.h"
#include "Conv_CPU.h"
#include <chrono>
using namespace std;

int CPU_Test::CPU_TestConv(char* img_path, string mask_name, string convFunc, Result& out){
    const char* filename = img_path;
    int width,height,channels;

    unsigned char* img = stbi_load(filename,&width,&height,&channels,1);

    if(!img){
        cerr<< "Erreur chargement de l'image : " << filename << endl;
        return -1;
    }
    vector<vector<float>> mask = Masks::masks[mask_name];
    vector<vector<float>> base_img = Adapt::contiguous_to_matrix(width,height,img);
    stbi_image_free(img);
    auto start = chrono::high_resolution_clock::now();
    vector<vector<float>> res_img = Conv_CPU::convList[convFunc](base_img,mask);
    auto end = chrono::high_resolution_clock::now();
    out.pixels = Adapt::matrix_to_contiguous(res_img);
    out.width = width-2;
    out.height = height-2;
    out.total = chrono::duration<double, milli>(end - start).count();
    out.kernel = out.total;
    out.transfer = 0;
    return 0;
}