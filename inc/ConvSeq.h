#ifndef CONV_SEQ_H
#define CONV_SEQ_H
#include <unordered_set>
#include <vector>

class ConvSeq{
private:
    struct pair_hash {
        template <class T1, class T2>
        std::size_t operator() (const std::pair<T1,T2>& p) const {
            return std::hash<T1>()(p.first) ^ (std::hash<T2>()(p.second) << 1);
        }
    };
    static std::unordered_set<std::pair<int,int>, pair_hash> convDirection;
public:
    static std::vector<std::vector<float>> conv(std::vector<std::vector<float>> base_img, std::vector<std::vector<float>> mask);
};



#endif