#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#include <iostream>
using namespace std;

int main(){
    const char* filename = "../img/conference-yalta.jpg";
    int width,height,channels;

    unsigned char* img = stbi_load(filename,&width,&height,&channels,1);

    if(!img){
        cerr<< "Erreur chargement de l'image : " << filename << endl;
        return -1;
    }

    cout << "l'image est de taille : " << width << " x " << height << endl;

    stbi_image_free(img); 
    return 0;
}