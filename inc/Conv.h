#ifndef CONV_H
#define CONV_H
#include <unordered_set>
#include <unordered_map>
#include <string>
#include <vector>

class Conv{
private:
    struct pair_hash {
        template <class T1, class T2>
        std::size_t operator() (const std::pair<T1,T2>& p) const {
            return std::hash<T1>()(p.first) ^ (std::hash<T2>()(p.second) << 1);
        }
    };
    static std::unordered_set<std::pair<int,int>, pair_hash> convDirection;
public:
    static std::unordered_map<std::string,std::vector<std::vector<float>>(*)(std::vector<std::vector<float>>,std::vector<std::vector<float>>)> convList;
    static std::vector<std::vector<float>> convSeq(std::vector<std::vector<float>> base_img, std::vector<std::vector<float>> mask);
    static std::vector<std::vector<float>> convOpenMP(std::vector<std::vector<float>> base_img, std::vector<std::vector<float>> mask);
};



#endif