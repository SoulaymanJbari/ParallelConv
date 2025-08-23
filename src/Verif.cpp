#include "Verif.h"
#include "Masks.h"
#include <filesystem>
#include <iostream>
using namespace std;

int Verif::verif_cond(int argc, char argv1[],char argv2[],char argv3[]){
    if (argc != 4){
        cerr <<"Nombre de paramètre inexact" << endl;
        return -1;
    }
    if (!filesystem::exists(argv1)){
        cerr << "Image introuvable" << endl;
        return -1;
    }
    if (!Masks::masks.count(argv2)){
        cerr << "Mask introuvable" << endl;
        return -1;
    }
    return 0;
}