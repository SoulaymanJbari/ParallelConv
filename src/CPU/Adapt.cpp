#include "Adapt.h"
#include <algorithm>
using namespace std;

vector<vector<float>> Adapt::contiguous_to_matrix(int width,int height, unsigned char* img){
    vector<vector<float>> base_img(height,vector<float>(width));
    for (int i=0;i<height;i++){
        for (int j=0;j<width;j++){
            base_img[i][j] = img[i*width+j];
        }
    }
    return base_img;
}

vector<unsigned char> Adapt::matrix_to_contiguous(vector<vector<float>> res_img){
    int res_width = res_img[0].size();
    int res_height = res_img.size();
    vector<unsigned char> output_image(res_width * res_height);
    for (int i=0;i<res_height;i++){
        for (int j=0;j<res_width;j++){
            output_image[i*res_width + j] = static_cast<unsigned char>(clamp(res_img[i][j], 0.0f, 255.0f));
        }
    }
    return output_image;
}