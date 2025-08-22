#include "Conv.h"
#include <omp.h>
#include <iostream>
#include <immintrin.h>
#include <chrono>
using namespace std;

vector<pair<int,int>> Conv::convDirection = {
        {-1,-1}, {-1,0}, {-1,1},
        {0,-1},  {0,0},  {0,1},
        {1,-1},  {1,0},  {1,1}
};


vector<vector<float>> Conv::convSeq(vector<vector<float>> base_img, vector<vector<float>> mask){
    auto start = chrono::high_resolution_clock::now();
    int res_height = base_img.size() - mask.size() + 1;
    int res_width = base_img[0].size() - mask[0].size() + 1;
    vector<vector<float>> res_img(res_height,vector<float>(res_width));
    for (int i=1;i<base_img.size()-1;i++){
        for (int j=1;j<base_img[0].size()-1;j++){
            int sum=0;
            for (pair<int,int> dir : convDirection){
                sum+=base_img[i+dir.first][j+dir.second]*mask[1+dir.first][1+dir.second];
            }
            res_img[i-1][j-1] = sum;
        }
    }
    auto end = chrono::high_resolution_clock::now();
    chrono::duration<double> elapsed = end - start;
    cout << "Temps écoulé : "<< elapsed.count() << " secondes"<<endl; 
    return res_img; 
}


vector<vector<float>> Conv::convOpenMP(vector<vector<float>> base_img, vector<vector<float>> mask){
    auto start = chrono::high_resolution_clock::now();
    int res_height = base_img.size() - mask.size() + 1;
    int res_width = base_img[0].size() - mask[0].size() + 1;
    vector<vector<float>> res_img(res_height,vector<float>(res_width));
    #pragma omp parallel for
    for (int i=1;i<base_img.size()-1;i++){
        for (int j=1;j<base_img[0].size()-1;j++){
            int sum=0;
            for (pair<int,int> dir : convDirection){
                sum+=base_img[i+dir.first][j+dir.second]*mask[1+dir.first][1+dir.second];
            }
            res_img[i-1][j-1] = sum;
        }
    }
    auto end = chrono::high_resolution_clock::now();
    chrono::duration<double> elapsed = end - start;
    cout << "Temps écoulé : "<< elapsed.count() << " secondes"<<endl; 
    return res_img; 
}

vector<vector<float>> Conv::convAVX(vector<vector<float>> base_img, vector<vector<float>> mask){
    auto start = chrono::high_resolution_clock::now();
    int res_height = base_img.size() - mask.size() + 1;
    int res_width = base_img[0].size() - mask[0].size() + 1;
    vector<vector<float>> res_img(res_height,vector<float>(res_width));
    for (int i=1;i<base_img.size()-1;i++){
        for (int j=1;j<base_img[0].size()-1;j++){
            float sum=mask[2][2] * base_img[i+1][j+1];
            __m256 mask_reg = _mm256_set_ps(mask[2][1],mask[2][0],mask[1][2],mask[1][1],mask[1][0],mask[0][2],mask[0][1],mask[0][0]);
            __m256 img_reg = _mm256_set_ps(base_img[i+1][j],base_img[i+1][j-1],base_img[i][j+1],base_img[i][j],base_img[i][j-1],
            base_img[i-1][j+1],base_img[i-1][j],base_img[i-1][j-1]);
            __m256 res = _mm256_mul_ps(img_reg,mask_reg);
            res = _mm256_hadd_ps(res, res);
            res = _mm256_hadd_ps(res, res);
            float subSum = _mm256_cvtss_f32(res) + _mm_cvtss_f32(_mm256_extractf128_ps(res, 1));
            sum+=subSum;
            res_img[i-1][j-1] = sum;
        }
    }
    auto end = chrono::high_resolution_clock::now();
    chrono::duration<double> elapsed = end - start;
    cout << "Temps écoulé : "<< elapsed.count() << " secondes"<<endl; 
    return res_img; 
}

vector<vector<float>> Conv::convOpenMPAVX(vector<vector<float>> base_img, vector<vector<float>> mask){
    auto start = chrono::high_resolution_clock::now();
    int res_height = base_img.size() - mask.size() + 1;
    int res_width = base_img[0].size() - mask[0].size() + 1;
    vector<vector<float>> res_img(res_height,vector<float>(res_width));
    __m256 mask_reg = _mm256_set_ps(mask[2][1],mask[2][0],mask[1][2],mask[1][1],mask[1][0],mask[0][2],mask[0][1],mask[0][0]);
    #pragma omp parallel for
    for (int i=1;i<base_img.size()-1;i++){
        for (int j=1;j<base_img[0].size()-1;j++){
            float sum=mask[2][2] * base_img[i+1][j+1];
            __m256 img_reg = _mm256_set_ps(base_img[i+1][j],base_img[i+1][j-1],base_img[i][j+1],base_img[i][j],base_img[i][j-1],
            base_img[i-1][j+1],base_img[i-1][j],base_img[i-1][j-1]);
            __m256 res = _mm256_mul_ps(img_reg,mask_reg);
            res = _mm256_hadd_ps(res, res);
            res = _mm256_hadd_ps(res, res);
            float subSum = _mm256_cvtss_f32(res) + _mm_cvtss_f32(_mm256_extractf128_ps(res, 1));
            sum+=subSum;
            res_img[i-1][j-1] = sum;
        }
    }
    auto end = chrono::high_resolution_clock::now();
    chrono::duration<double> elapsed = end - start;
    cout << "Temps écoulé : "<< elapsed.count() << " secondes"<<endl; 
    return res_img; 
}

unordered_map<string,vector<vector<float>>(*)(vector<vector<float>>,vector<vector<float>>)> Conv::convList = {{"ConvSeq",Conv::convSeq},
{"ConvOpenMP",Conv::convOpenMP},{"ConvAVX",Conv::convAVX},{"ConvOpenMPAVX",Conv::convOpenMPAVX},{"ConvCuda1",nullptr},{"ConvCuda2",nullptr},{"ConvCuda3",nullptr},{"ConvCuda4",nullptr},{"ConvCuda5",nullptr}};
