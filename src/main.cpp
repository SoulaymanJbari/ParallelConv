#define STB_IMAGE_IMPLEMENTATION
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image.h"
#include "stb_image_write.h"
#include <iostream>
#include <vector>
#include <unordered_set>
#include <algorithm>
using namespace std;

struct pair_hash {
    template <class T1, class T2>
    size_t operator() (const pair<T1,T2>& p) const {
        return hash<T1>()(p.first) ^ (hash<T2>()(p.second) << 1);
    }
};


int main(int argc, char* argv[]){
    if (argc != 2){
        cout <<"Nombre de paramètre inexact" << endl;
        return -1;
    }
    const char* filename = argv[1];
    int width,height,channels;

    unsigned char* img = stbi_load(filename,&width,&height,&channels,1);

    if(!img){
        cerr<< "Erreur chargement de l'image : " << filename << endl;
        return -1;
    }
    vector<vector<float>> blur_mask(3,vector<float>(3,1.0f/9.0f));
    vector<vector<float>> sobelX = {
        {-1, 0, 1},
        {-2, 0, 2},
        {-1, 0, 1}
    };
    vector<vector<float>> sobelY = {
        {-1, -2, -1},
        { 0,  0,  0},
        { 1,  2,  1}
    };
    vector<vector<float>> sharpen = {
        { 0, -1,  0},
        {-1,  5, -1},
        { 0, -1,  0}
    };
    vector<vector<float>> emboss = {
        {-2, -1, 0},
        {-1,  1, 1},
        { 0,  1, 2}
    };
    vector<vector<float>> edge_detect = {
        {-1, -1, -1},
        {-1,  8, -1},
        {-1, -1, -1}
    };




    std::unordered_set<std::pair<int,int>, pair_hash> convDirection = {
        {-1,-1}, {-1,0}, {-1,1},
        {0,-1},  {0,0},  {0,1},
        {1,-1},  {1,0},  {1,1}
    };

    vector<vector<float>> base_img(height,vector<float>(width));
    for (int i=0;i<height;i++){
        for (int j=0;j<width;j++){
            base_img[i][j] = img[i*width+j];
        }
    }
    stbi_image_free(img);
    vector<vector<float>> res_img(height-3+1,vector<float>(width-3+1));
    for (int i=1;i<height-1;i++){
        for (int j=1;j<width-1;j++){
            int sum=0;
            for (pair<int,int> dir : convDirection){
                sum+=base_img[i+dir.first][j+dir.second]*edge_detect[1+dir.first][1+dir.second];
            }
            res_img[i-1][j-1] = sum;
        }
    }
    int res_width = res_img[0].size();
    int res_height = res_img.size();
    vector<unsigned char> output_image(res_width * res_height);
    for (int i=0;i<res_height;i++){
        for (int j=0;j<res_width;j++){
            output_image[i*res_width + j] = static_cast<unsigned char>(clamp(res_img[i][j], 0.0f, 255.0f));
        }
    }
    stbi_write_png("../img/imgResult.png",res_width,res_height,1,output_image.data(),res_width);
    return 0;
}