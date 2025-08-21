#include "Masks.h"
using namespace std;

unordered_map<string,vector<vector<float>>> Masks::masks = {
    {"blur",{
        {1.0f/9, 1.0f/9, 1.0f/9},
        {1.0f/9, 1.0f/9, 1.0f/9},
        {1.0f/9, 1.0f/9, 1.0f/9}
    }},
    {"sobelX",{
        {-1, 0, 1},
        {-2, 0, 2},
        {-1, 0, 1}
    }},
    {"sobelY",{
        {-1, -2, -1},
        { 0,  0,  0},
        { 1,  2,  1}
    }},
    {"sharpen",{
        { 0, -1,  0},
        {-1,  5, -1},
        { 0, -1,  0}
    }},
    {"emboss",{
        {-2, -1, 0},
        {-1,  1, 1},
        { 0,  1, 2}
    }},
    {"edge_detect",{
        {-1, -1, -1},
        {-1,  8, -1},
        {-1, -1, -1}
    }}
};

unordered_map<string,vector<float>> Masks::masks_Cuda = {
    {"blur",{
        1.0f/9, 1.0f/9, 1.0f/9,
        1.0f/9, 1.0f/9, 1.0f/9,
        1.0f/9, 1.0f/9, 1.0f/9
    }},
    {"sobelX",{
        -1, 0, 1,
        -2, 0, 2,
        -1, 0, 1
    }},
    {"sobelY",{
        -1, -2, -1,
         0,  0,  0,
         1,  2,  1
    }},
    {"sharpen",{
         0, -1,  0,
        -1,  5, -1,
         0, -1,  0
    }},
    {"emboss",{
        -2, -1, 0,
        -1,  1, 1,
         0,  1, 2
    }},
    {"edge_detect",{
        -1, -1, -1,
        -1,  8, -1,
        -1, -1, -1
    }}
};