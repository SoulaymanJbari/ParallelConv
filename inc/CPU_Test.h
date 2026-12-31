#ifndef CPU_TEST_H
#define CPU_TEST_H
#include <string>
#include <vector>

class CPU_Test {
public:
    static int CPU_TestConv(char* img_path, std::string mask_name, std::string convFunc, std::vector<unsigned char>& out);
};




#endif