#include "Verif.h"
#include "Masks.h"
#include <filesystem>
#include <iostream>
using namespace std;

int Verif::verif_cond(int argc, char argv1[],char argv2[]){
    if (argc != 4){
        cerr <<"Usage: ./ParallelConv <image> <mask> <mode>" << endl;
        return -1;
    }
    if (!filesystem::exists(argv1)){
        cerr << "Image not found" << endl;
        return -1;
    }
    if (!Masks::masks.count(argv2)){
        cerr << "Unknown mask" << endl;
        return -1;
    }
    return 0;
}

int Verif::max_diff(const vector<unsigned char>& ref, const vector<unsigned char>& res){
    if (ref.size() != res.size()) return 256;
    int max = 0;
    for (size_t i=0;i<ref.size();i++){
        int diff = abs(ref[i] - res[i]);
        if (diff > max) max = diff;
    }
    return max;
}