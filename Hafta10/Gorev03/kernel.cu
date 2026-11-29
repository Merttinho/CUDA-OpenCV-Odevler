
#include <iostream>
#include <opencv2/opencv.hpp>
#include <cmath>

using namespace std;
using namespace cv;

double blokSAD(const Mat& sol, const Mat& sag, int y, int x, int d, int blokBoyutu) {

    int r = blokBoyutu / 2;
    double toplam = 0;

    for (int by = -r; by <= r; by++) {
        for (int bx = -r; bx <= r; bx++) {

            int p1 = sol.at<uchar>(y + by, x + bx);
            int p2 = sag.at<uchar>(y + by, x - d + bx);

            toplam += abs(p1 - p2);
        }
    }

    return toplam;
}

double blokSSD(const Mat& sol, const Mat& sag, int y, int x, int d, int blokBoyutu) {

    int r = blokBoyutu / 2;
    double toplam = 0;

    for (int by = -r; by <= r; by++) {
        for (int bx = -r; bx <= r; bx++) {

            int p1 = sol.at<uchar>(y + by, x + bx);
            int p2 = sag.at<uchar>(y + by, x - d + bx);

            double fark = p1 - p2;
            toplam += fark * fark;
        }
    }

    return toplam;
}

double blokZNCC(const Mat& sol, const Mat& sag, int y, int x, int d, int blokBoyutu) {

    int r = blokBoyutu / 2;
    int n = blokBoyutu * blokBoyutu;

    double toplam1 = 0;
    double toplam2 = 0;

    for (int by = -r; by <= r; by++) {
        for (int bx = -r; bx <= r; bx++) {

            toplam1 += sol.at<uchar>(y + by, x + bx);
            toplam2 += sag.at<uchar>(y + by, x - d + bx);
        }
    }

    double ort1 = toplam1 / n;
    double ort2 = toplam2 / n;

    double pay = 0;
    double kare1 = 0;
    double kare2 = 0;

    for (int by = -r; by <= r; by++) {
        for (int bx = -r; bx <= r; bx++) {

            double a = sol.at<uchar>(y + by, x + bx) - ort1;
            double b = sag.at<uchar>(y + by, x - d + bx) - ort2;

            pay += a * b;
            kare1 += a * a;
            kare2 += b * b;
        }
    }

    double payda = sqrt(kare1 * kare2);

    if (payda == 0)
        return 1.0;

    double korelasyon = pay / payda;

    return 1.0 - korelasyon;
}

using BenzerlikFonksiyonu = double (*)(const Mat&, const Mat&, int, int, int, int);

Mat blokEsleme(const Mat& sol, const Mat& sag, int blokBoyutu, int maxDisparity, BenzerlikFonksiyonu fonksiyon) {

    int r = blokBoyutu / 2;

    Mat disparity = Mat::zeros(sol.size(), CV_8UC1);

    for (int y = r; y < sol.rows - r; y++) {

        for (int x = maxDisparity + r; x < sol.cols - r; x++) {

            double enIyiDeger = 1e18;
            int enIyiDisparity = 0;

            for (int d = 0; d < maxDisparity; d++) {

                double deger = fonksiyon(sol, sag, y, x, d, blokBoyutu);

                if (deger < enIyiDeger) {
                    enIyiDeger = deger;
                    enIyiDisparity = d;
                }
            }

            disparity.at<uchar>(y, x) =
                (uchar)(enIyiDisparity * 255 / maxDisparity);
        }
    }

    return disparity;
}

int main() {

    string solYol = "C:/Users/USER/Desktop/GoruntuIsleme/Hafta10/Gorev03/sol.png";
    string sagYol = "C:/Users/USER/Desktop/GoruntuIsleme/Hafta10/Gorev03/deneme.png";

    Mat sol = imread(solYol);
    Mat sag = imread(sagYol);

    if (sol.empty() || sag.empty()) {
        cout << "Goruntuler yuklenemedi!" << endl;
        return -1;
    }

    resize(sag, sag, sol.size());

    Mat solGri, sagGri;

    cvtColor(sol, solGri, COLOR_BGR2GRAY);
    cvtColor(sag, sagGri, COLOR_BGR2GRAY);

    int blokBoyutu = 5;
    int maxDisparity = 32;

    Mat sonucSAD = blokEsleme(solGri, sagGri, blokBoyutu, maxDisparity, blokSAD);
    Mat sonucSSD = blokEsleme(solGri, sagGri, blokBoyutu, maxDisparity, blokSSD);
    Mat sonucZNCC = blokEsleme(solGri, sagGri, blokBoyutu, maxDisparity, blokZNCC);

    Mat renkSAD, renkSSD, renkZNCC;

    applyColorMap(sonucSAD, renkSAD, COLORMAP_JET);
    applyColorMap(sonucSSD, renkSSD, COLORMAP_JET);
    applyColorMap(sonucZNCC, renkZNCC, COLORMAP_JET);

    imshow("orijinal", sol);
    imshow("SAD", renkSAD);
    imshow("SSD", renkSSD);
    imshow("ZNCC", renkZNCC);

    imwrite("SAD.png", renkSAD);
    imwrite("SSD.png", renkSSD);
    imwrite("ZNCC.png", renkZNCC);

    waitKey(0);

    return 0;
}
