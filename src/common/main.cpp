#include "stb_image.h"
#include "stb_image_write.h"
#include "Conv_CPU.h"
#include "Verif.h"
#include "CPU_Test.h"
#include "GPU_Test.cuh"
#include <iostream>
#include <string>
#include <stdio.h>
using namespace std;

int main(int argc, char* argv[]){
    if (Verif::verif_cond(argc,argv[1],argv[2]) == -1){
        return -1;
    }
    vector<unsigned char> out;
    if (string(argv[3]) == "test"){
        vector<unsigned char> ref;
        if (CPU_Test::CPU_TestConv(argv[1],argv[2],"ConvSeq",ref) == -1) return -1;
        int failed = 0;
        auto check = [&](const string& name){
            int diff = Verif::max_diff(ref,out);
            bool ok = diff <= 1;
            cout << (ok ? "[OK]    " : "[ECHEC] ") << name << " (écart max : " << diff << ")" << endl;
            if (!ok) failed++;
        };
        for (const auto& conv : Conv_CPU::convList){
            if (CPU_Test::CPU_TestConv(argv[1],argv[2],conv.first,out) == -1) return -1;
            check(conv.first);
        }
        for (const auto& conv : test_List){
            if (GPU_TestConv(argv[1],argv[2],conv.first,out) == -1) return -1;
            check(conv.first);
        }
        return failed == 0 ? 0 : 1;
    } else if (string(argv[3]) == "all"){
        for (const auto& convGPU : test_List){
            cout << convGPU.first << " | ";
            float ret = GPU_TestConv(argv[1],argv[2],convGPU.first, out);
            if (ret == -1) return -1;
        }
        for (const auto& convCPU : Conv_CPU::convList){
            cout << convCPU.first << " | ";
            double ret = CPU_Test::CPU_TestConv(argv[1],argv[2],convCPU.first, out);
            if (ret == -1) return -1;
        }
        return 0;
    } else if (Conv_CPU::convList.count(argv[3])){
        double ret = CPU_Test::CPU_TestConv(argv[1],argv[2],argv[3], out);
        return 0;
    } else if (test_List.count(argv[3])){
        float ret = GPU_TestConv(argv[1],argv[2],argv[3], out);
        return 0;
    } else {
        cerr << "Fonction de convolution inexistante" << endl;
        return -1;
    }
}