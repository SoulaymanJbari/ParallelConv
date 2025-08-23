#include "stb_image.h"
#include "stb_image_write.h"
#include "Conv_CPU.h"
#include "Verif.h"
#include "CPU_Test.h"
#include "GPU_Test.cuh"
#include <iostream>
using namespace std;

int main(int argc, char* argv[]){
    if (Verif::verif_cond(argc,argv[1],argv[2],argv[3]) == -1){
        return -1;
    }
    if (Conv_CPU::convList.count(argv[3])){
        int ret = CPU_Test::CPU_TestConv(argv[1],argv[2],argv[3]);
        return ret;
    } else if (test_List.count(argv[3])){
        int ret = GPU_TestConv(argv[1],argv[2],argv[3]);
        return ret;
    } else {
        cout << "Fonction de convolution inexistante" << endl;
        return -1;
    }
}