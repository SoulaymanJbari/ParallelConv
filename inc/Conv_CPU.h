#ifndef CONV_CPU_H
#define CONV_CPU_H
#include <unordered_map>
#include <string>
#include <vector>

class Conv_CPU{
private:
    static std::vector<std::pair<int,int>> convDirection;
public:
    static std::unordered_map<std::string,std::vector<std::vector<float>>(*)(const std::vector<std::vector<float>>&,std::vector<std::vector<float>>)> convList;
    static std::vector<std::vector<float>> convSeq(const std::vector<std::vector<float>>& base_img, std::vector<std::vector<float>> mask);
    static std::vector<std::vector<float>> convOpenMP(const std::vector<std::vector<float>>& base_img, std::vector<std::vector<float>> mask);
    static std::vector<std::vector<float>> convAVX(const std::vector<std::vector<float>>& base_img, std::vector<std::vector<float>> mask);
    static std::vector<std::vector<float>> convOpenMPAVX(const std::vector<std::vector<float>>& base_img, std::vector<std::vector<float>> mask);
};



#endif