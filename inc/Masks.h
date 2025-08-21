#ifndef MASKS_H
#define MASKS_H

#include <vector>
#include <unordered_map>
#include <string>

class Masks {
public:
    static std::unordered_map<std::string,std::vector<std::vector<float>>> masks;
    static std::unordered_map<std::string,std::vector<float>> masks_Cuda;

};
#endif