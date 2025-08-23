#ifndef GPU_TEST_H
#define GPU_TEST_H
#include <string>
#include <unordered_map>

int GPU_Wrapper1(char* img_path, std::string mask_name);
int GPU_Wrapper2(char* img_path, std::string mask_name);
int GPU_Wrapper3(char* img_path, std::string mask_name);
int GPU_Wrapper4(char* img_path, std::string mask_name);
extern std::unordered_map<std::string,int(*)(char*,std::string)> test_List;
int GPU_TestConv(char* img_path, std::string mask_name, std::string convFunc);

#endif