
#include <iostream>
#include <opencv2/opencv.hpp>
#include <vector>
#include <algorithm>
#include <cmath>

using namespace std;
using namespace cv;

void maliyetBiriktir(
    const vector<float>& maliyet,
    vector<float>& toplam,
    int w, int h, int D,
    int dx, int dy,
    float P1, float P2
) {
    vector<float> L(w * h * D, 0);

    for (int yi = 0; yi < h; yi++) {
        int y = dy == 1 ? yi : h - 1 - yi;

        for (int xi = 0; xi < w; xi++) {
            int x = dx == 1 ? xi : w - 1 - xi;

            int p = y * w + x;
            int oncekiX = x - dx;
            int oncekiY = y - dy;

            for (int d = 0; d < D; d++) {
                int i = p * D + d;

                if (oncekiX < 0 || oncekiX >= w ||
                    oncekiY < 0 || oncekiY >= h) {
                    L[i] = maliyet[i];
                    continue;
                }

                int oncekiP = oncekiY * w + oncekiX;
                int oncekiI = oncekiP * D;

                float minOnceki = L[oncekiI];

                for (int k = 1; k < D; k++)
                    minOnceki = min(minOnceki, L[oncekiI + k]);

                float enIyi = L[oncekiI + d];

                if (d > 0)
                    enIyi = min(enIyi, L[oncekiI + d - 1] + P1);

                if (d < D - 1)
                    enIyi = min(enIyi, L[oncekiI + d + 1] + P1);

                enIyi = min(enIyi, minOnceki + P2);

                L[i] = maliyet[i] + enIyi - minOnceki;
                toplam[i] += L[i];
            }
        }
    }
}

Mat SGMBasit(const Mat& sol, const Mat& sag, int D, int blokBoyutu,
    float P1, float P2) {

    int w = sol.cols;
    int h = sol.rows;
    int r = blokBoyutu / 2;

    vector<float> maliyet(w * h * D, 0);
    vector<float> toplam(w * h * D, 0);

    for (int y = 0; y < h; y++) {
        for (int x = 0; x < w; x++) {
            for (int d = 0; d < D; d++) {
                float fark = 0;
                int sayac = 0;

                for (int by = -r; by <= r; by++) {
                    for (int bx = -r; bx <= r; bx++) {
                        int sy = y + by;
                        int sx = x + bx;
                        int sagX = x - d + bx;

                        if (sy >= 0 && sy < h &&
                            sx >= 0 && sx < w &&
                            sagX >= 0 && sagX < w) {

                            fark += abs(
                                (int)sol.at<uchar>(sy, sx) -
                                (int)sag.at<uchar>(sy, sagX)
                            );

                            sayac++;
                        }
                    }
                }

                int i = (y * w + x) * D + d;
                maliyet[i] = sayac > 0 ? fark / sayac : 100000;
            }
        }
    }

    maliyetBiriktir(maliyet, toplam, w, h, D, 1, 0, P1, P2);
    maliyetBiriktir(maliyet, toplam, w, h, D, -1, 0, P1, P2);
    maliyetBiriktir(maliyet, toplam, w, h, D, 0, 1, P1, P2);
    maliyetBiriktir(maliyet, toplam, w, h, D, 0, -1, P1, P2);

    Mat disparity(h, w, CV_8UC1);

    for (int y = 0; y < h; y++) {
        for (int x = 0; x < w; x++) {
            int p = (y * w + x) * D;
            int enIyiD = 0;
            float enDusuk = toplam[p];

            for (int d = 1; d < D; d++) {
                if (toplam[p + d] < enDusuk) {
                    enDusuk = toplam[p + d];
                    enIyiD = d;
                }
            }

            disparity.at<uchar>(y, x) =
                (uchar)(enIyiD * 255 / (D - 1));
        }
    }

    return disparity;
}

int main() {
    string solYol = "C:/Users/USER/Desktop/GoruntuIsleme/Hafta10/Gorev04/sol.png";
    string sagYol = "C:/Users/USER/Desktop/GoruntuIsleme/Hafta10/Gorev04/deneme.png";

    Mat sol = imread(solYol, IMREAD_GRAYSCALE);
    Mat sag = imread(sagYol, IMREAD_GRAYSCALE);

    if (sol.empty() || sag.empty()) {
        cout << "Goruntuler yuklenemedi!" << endl;
        return -1;
    }

    if (sol.size() != sag.size())
        resize(sag, sag, sol.size());

    int maxDisparity = 32;
    int blokBoyutu = 3;

    float P1 = 8;
    float P2 = 80;

    Mat disparity = SGMBasit(
        sol, sag, maxDisparity, blokBoyutu, P1, P2
    );

    Mat renkli;
    applyColorMap(disparity, renkli, COLORMAP_JET);

    imshow("Sol Goruntu", sol);
    imshow("SGM Disparity", renkli);

    imwrite("SGM_Disparity.png", disparity);
    imwrite("SGM_Renkli.png", renkli);

    waitKey(0);

    return 0;
}
