#define STB_IMAGE_IMPLEMENTATION
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image.h"
#include "stb_image_write.h"
#include "Adapt.h"
#include "Masks.h"
#include "Conv.h"
#include <iostream>
#include <unordered_set>
#include <filesystem>
using namespace std;

extern "C" void convCudaWrapper1(unsigned char* img, vector<float> mask, unsigned char* res, int height, int width);
extern "C" void convCudaWrapper2(unsigned char* img, vector<float> mask, unsigned char* res, int height, int width);
extern "C" void convCudaWrapper3(unsigned char* img, vector<float> mask, unsigned char* res, int height, int width);
extern "C" void convCudaWrapper4(unsigned char* img, vector<float> mask, unsigned char* res, int height, int width);
extern "C" void convCudaWrapper5(unsigned char* img, vector<float> mask, unsigned char* res, int height, int width);

int main(int argc, char* argv[]){
    if (argc != 4){
        cerr <<"Nombre de paramètre inexact" << endl;
        return -1;
    }
    if (!filesystem::exists(argv[1])){
        cerr << "Image introuvable" << endl;
        return -1;
    }
    if (!Masks::masks.count(argv[2])){
        cerr << "Mask introuvable" << endl;
        return -1;
    }
    if (!Conv::convList.count(argv[3])){
        cerr << "Fonction de convolution introuvable" << endl;
        return -1;
    }
    const char* filename = argv[1];
    int width,height,channels;

    unsigned char* img = stbi_load(filename,&width,&height,&channels,1);

    if(!img){
        cerr<< "Erreur chargement de l'image : " << filename << endl;
        return -1;
    }
    if (Conv::convList[argv[3]] == nullptr){
        unsigned char* res = (unsigned char *)malloc((height-2) * (width-2) * sizeof(unsigned char));
        vector<float> mask = Masks::masks_Cuda[argv[2]];
        if (string(argv[3]) == "ConvCuda1"){
            convCudaWrapper1(img,mask,res,height,width);
        } else if (string(argv[3]) == "ConvCuda2"){
            convCudaWrapper2(img,mask,res,height,width);
        } else if (string(argv[3]) == "ConvCuda3"){
            convCudaWrapper3(img,mask,res,height,width);
        } else if (string(argv[3]) == "ConvCuda4"){
            convCudaWrapper4(img,mask,res,height,width);
        } else if (string(argv[3]) == "ConvCuda5"){
            convCudaWrapper5(img,mask,res,height,width);
        }
        stbi_write_jpg("./img/imgResult.jpg",(width-2),(height-2),1,res,1);
        return 0;
    }

    vector<vector<float>> mask = Masks::masks[argv[2]];
    vector<vector<float>> base_img = Adapt::contiguous_to_matrix(width,height,img);
    stbi_image_free(img);
    vector<vector<float>> res_img = Conv::convList[argv[3]](base_img,mask);
    vector<unsigned char> output_image = Adapt::matrix_to_contiguous(res_img);
    stbi_write_jpg("./img/imgResult.jpg",width-2,height-2,1,output_image.data(),1);
    return 0;
}