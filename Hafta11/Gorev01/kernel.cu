
#include <iostream>
#include <opencv2/opencv.hpp>

using namespace std;
using namespace cv;

int main() {
    string yol = "C:/Users/USER/Desktop/GoruntuIsleme/Hafta11/Gorev01/goruntu.jpg";

    Mat goruntu = imread(yol, IMREAD_GRAYSCALE);

    if (goruntu.empty()) {
        cout << "Goruntu yuklenemedi!" << endl;
        return -1;
    }

    int n = 3;

    if (n % 2 == 0 || n < 1) {
        cout << "Komşuluk boyutu tek sayi olmalidir!" << endl;
        return -1;
    }

    Mat cikti = Mat::zeros(goruntu.size(), CV_8UC1);

    int r = n / 2;

    for (int y = 0; y < goruntu.rows; y++) {
        for (int x = 0; x < goruntu.cols; x++) {

            int histogram[8] = { 0 };

            for (int ky = max(0, y - r); ky <= min(goruntu.rows - 1, y + r); ky++) {
                for (int kx = max(0, x - r); kx <= min(goruntu.cols - 1, x + r); kx++) {

                    int parlaklik = goruntu.at<uchar>(ky, kx);
                    int seleID = parlaklik / 32;

                    histogram[seleID]++;
                }
            }

            int enYuksekSele = 0;

            for (int i = 1; i < 8; i++) {
                if (histogram[i] > histogram[enYuksekSele]) {
                    enYuksekSele = i;
                }
            }

            cikti.at<uchar>(y, x) = enYuksekSele * 32;
        }
    }

    imshow("Orijinal Goruntu", goruntu);
    imshow("8 Seleli Yerel Histogram", cikti);

    imwrite("8_Seleli_Histogram.png", cikti);

    waitKey(0);

    return 0;
}
