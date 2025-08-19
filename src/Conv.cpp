#include "Conv.h"
#include <omp.h>
using namespace std;

unordered_set<pair<int,int>,Conv::pair_hash> Conv::convDirection = {
        {-1,-1}, {-1,0}, {-1,1},
        {0,-1},  {0,0},  {0,1},
        {1,-1},  {1,0},  {1,1}
};


vector<vector<float>> Conv::convSeq(vector<vector<float>> base_img, vector<vector<float>> mask){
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
    return res_img; 
}


vector<vector<float>> Conv::convOpenMP(vector<vector<float>> base_img, vector<vector<float>> mask){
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
    return res_img; 
}

unordered_map<string,vector<vector<float>>(*)(vector<vector<float>>,vector<vector<float>>)> Conv::convList = {{"ConvSeq",Conv::convSeq},{"ConvOpenMP",Conv::convOpenMP}};
