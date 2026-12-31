#ifndef VERIF_H
#define VERIF_H

#include <vector>

class Verif{
public:
    static int verif_cond(int argc, char argv1[],char argv2[]);
    static int max_diff(const std::vector<unsigned char>& ref, const std::vector<unsigned char>& res);
};



#endif