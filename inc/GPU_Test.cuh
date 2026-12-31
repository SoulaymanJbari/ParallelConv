#ifndef GPU_TEST_H
#define GPU_TEST_H
#include <string>
#include <unordered_map>
#include "Result.h"

int GPU_Wrapper1(char* img_path, std::string mask_name, Result& out);
int GPU_Wrapper2(char* img_path, std::string mask_name, Result& out);
int GPU_Wrapper3(char* img_path, std::string mask_name, Result& out);
int GPU_Wrapper4(char* img_path, std::string mask_name, Result& out);
extern std::unordered_map<std::string,int(*)(char*,std::string, Result&)> test_List;
int GPU_TestConv(char* img_path, std::string mask_name, std::string convFunc, Result& out);

#endif