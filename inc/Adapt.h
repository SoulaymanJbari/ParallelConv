#ifndef ADAPT_H
#define ADAPT_H
#include <vector>


class Adapt {
public:
    static std::vector<std::vector<float>> contiguous_to_matrix(int width,int height, unsigned char* img);
    static std::vector<unsigned char> matrix_to_contiguous(std::vector<std::vector<float>>);

};
#endif