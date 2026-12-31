#ifndef CPU_TEST_H
#define CPU_TEST_H
#include <string>
#include "Result.h"

class CPU_Test {
public:
    static int CPU_TestConv(char* img_path, std::string mask_name, std::string convFunc, Result& out);
};




#endif