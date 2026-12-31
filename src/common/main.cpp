#include "stb_image_write.h"
#include "Conv_CPU.h"
#include "Verif.h"
#include "CPU_Test.h"
#include "GPU_Test.cuh"
#include "Result.h"
#include <algorithm>
#include <cstdio>
#include <iostream>
#include <string>
#include <vector>
using namespace std;

static const vector<string> versions = {
    "ConvSeq", "ConvOpenMP", "ConvAVX", "ConvOpenMPAVX",
    "ConvCuda1", "ConvCuda2", "ConvCuda3", "ConvCuda4"
};

static void run(char* img, const string& mask, const string& version, Result& out){
    int ret = Conv_CPU::convList.count(version)
            ? CPU_Test::CPU_TestConv(img, mask, version, out)
            : GPU_TestConv(img, mask, version, out);
    if (ret == -1) exit(1);
}

static void print_result(const string& version, const Result& r){
    printf("%-14s | Kernel : %8.3f ms | Transferts : %8.3f ms | Total : %8.3f ms\n",
           version.c_str(), r.kernel, r.transfer, r.total);
}

static double median(vector<double> v){
    sort(v.begin(), v.end());
    return v[v.size()/2];
}

static int run_test(char* img, const string& mask){
    Result ref, out;
    run(img, mask, "ConvSeq", ref);
    int failed = 0;
    for (const string& version : versions){
        run(img, mask, version, out);
        int diff = Verif::max_diff(ref.pixels, out.pixels);
        bool ok = diff <= 1;
        cout << (ok ? "[OK]    " : "[ECHEC] ") << version << " (écart max : " << diff << ")" << endl;
        if (!ok) failed++;
    }
    return failed == 0 ? 0 : 1;
}

static void print_header(){
    printf("| %-13s | %11s | %15s | %10s | %5s |\n", "Version", "Calcul (ms)", "Transferts (ms)", "Total (ms)", "Gain");
    printf("|---------------|------------:|----------------:|-----------:|------:|\n");
}

static void print_row(const string& version, double kernel, double transfer, double total, double gain){
    char t[16] = "-";
    if (transfer > 0) snprintf(t, sizeof(t), "%.2f", transfer);
    printf("| %-13s | %11.2f | %15s | %10.2f | x%4.1f |\n", version.c_str(), kernel, t, total, gain);
}

static int run_bench(char* img, const string& mask){
    const int RUNS = 11;
    double seq = 0;
    for (const string& version : versions){
        Result out;
        run(img, mask, version, out);
        if (version == "ConvSeq"){
            print_header();
        }
        vector<double> kernel, transfer, total;
        for (int i=0;i<RUNS;i++){
            run(img, mask, version, out);
            kernel.push_back(out.kernel);
            transfer.push_back(out.transfer);
            total.push_back(out.total);
        }
        double med = median(total);
        if (version == "ConvSeq") seq = med;
        print_row(version, median(kernel), median(transfer), med, seq / med);
        fflush(stdout);
    }
    return 0;
}

int main(int argc, char* argv[]){
    if (Verif::verif_cond(argc,argv[1],argv[2]) == -1) return -1;
    string mode = argv[3];
    if (mode == "test") return run_test(argv[1], argv[2]);
    if (mode == "bench"){
        run_bench(argv[1], argv[2]);
        return 0;
    }

    Result out;
    if (mode == "all"){
        for (const string& version : versions){
            run(argv[1], argv[2], version, out);
            print_result(version, out);
        }
        return 0;
    }
    if (count(versions.begin(), versions.end(), mode) == 0){
        cerr << "Fonction de convolution inexistante" << endl;
        return -1;
    }
    run(argv[1], argv[2], mode, out);
    print_result(mode, out);
    stbi_write_jpg("./img/imgResult.jpg", out.width, out.height, 1, out.pixels.data(), 100);
    return 0;
}
