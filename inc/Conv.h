#ifndef CONV_H
#define CONV_H
#include <unordered_map>
#include <string>
#include <vector>

class Conv{
private:
    static std::vector<std::pair<int,int>> convDirection;
public:
    static std::unordered_map<std::string,std::vector<std::vector<float>>(*)(std::vector<std::vector<float>>,std::vector<std::vector<float>>)> convList;
    static std::vector<std::vector<float>> convSeq(std::vector<std::vector<float>> base_img, std::vector<std::vector<float>> mask);
    static std::vector<std::vector<float>> convOpenMP(std::vector<std::vector<float>> base_img, std::vector<std::vector<float>> mask);
    static std::vector<std::vector<float>> convAVX(std::vector<std::vector<float>> base_img, std::vector<std::vector<float>> mask);
    static std::vector<std::vector<float>> convOpenMPAVX(std::vector<std::vector<float>> base_img, std::vector<std::vector<float>> mask);
};



#endif