#define STB_IMAGE_IMPLEMENTATION
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image.h"
#include "stb_image_write.h"
#include "Adapt.h"
#include "Masks.h"
#include "Conv.h"
#include <iostream>
#include <unordered_set>
#include <chrono>
#include <filesystem>
using namespace std;

struct pair_hash {
    template <class T1, class T2>
    size_t operator() (const pair<T1,T2>& p) const {
        return hash<T1>()(p.first) ^ (hash<T2>()(p.second) << 1);
    }
};
unordered_set<pair<int,int>, pair_hash> convDirection = {
        {-1,-1}, {-1,0}, {-1,1},
        {0,-1},  {0,0},  {0,1},
        {1,-1},  {1,0},  {1,1}
};


int main(int argc, char* argv[]){
    if (argc != 4){
        cout <<"Nombre de paramètre inexact" << endl;
        return -1;
    }
    if (!filesystem::exists(argv[1])){
        cout << "Image introuvable" << endl;
        return -1;
    }
    if (!Masks::masks.count(argv[2])){
        cout << "Image introuvable" << endl;
        return -1;
    }
    if (!Conv::convList.count(argv[3])){
        cout << "Fonction de convolution introuvable" << endl;
        return -1;
    }
    const char* filename = argv[1];
    vector<vector<float>> mask = Masks::masks[argv[2]];
    int width,height,channels;

    unsigned char* img = stbi_load(filename,&width,&height,&channels,1);

    if(!img){
        cerr<< "Erreur chargement de l'image : " << filename << endl;
        return -1;
    }

    vector<vector<float>> base_img = Adapt::contiguous_to_matrix(width,height,img);
    stbi_image_free(img);
    auto start = chrono::high_resolution_clock::now();
    vector<vector<float>> res_img = Conv::convList[argv[3]](base_img,mask);
    auto end = chrono::high_resolution_clock::now();
    chrono::duration<double> elapsed = end - start;
    cout << "Temps écoulé : "<< elapsed.count() << " secondes"<<endl; 
    vector<unsigned char> output_image = Adapt::matrix_to_contiguous(res_img);
    stbi_write_png("./img/imgResult.png",res_img[0].size(),res_img.size(),1,output_image.data(),res_img[0].size());
    return 0;
}