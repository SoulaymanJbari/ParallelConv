#ifndef RESULT_H
#define RESULT_H

#include <vector>

struct Result {
    std::vector<unsigned char> pixels;
    int width = 0;
    int height = 0;
    double kernel = 0;    // ms
    double transfer = 0;  // ms, toujours 0 sur CPU
    double total = 0;     // ms
};

#endif
