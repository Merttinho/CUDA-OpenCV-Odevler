#include <iostream>
#include <opencv2/opencv.hpp>

using namespace std;
using namespace cv;

Mat blokEsleme(Mat sol, Mat sag, int blokBoyutu, int maxDisparity) {

    int yaricap = blokBoyutu / 2;

    Mat disparity = Mat::zeros(sol.size(), CV_8UC1);

    for (int y = yaricap; y < sol.rows - yaricap; y++) {

        for (int x = maxDisparity + yaricap; x < sol.cols - yaricap; x++) {

            int enIyiFark = 999999;
            int enIyiDisparity = 0;

            for (int d = 0; d < maxDisparity; d++) {

                int sad = 0;

                for (int by = -yaricap; by <= yaricap; by++) {

                    for (int bx = -yaricap; bx <= yaricap; bx++) {

                        int solPiksel = sol.at<uchar>(y + by, x + bx);
                        int sagPiksel = sag.at<uchar>(y + by, x - d + bx);

                        sad += abs(solPiksel - sagPiksel);
                    }
                }

                if (sad < enIyiFark) {
                    enIyiFark = sad;
                    enIyiDisparity = d;
                }
            }

            disparity.at<uchar>(y, x) = (uchar)(enIyiDisparity * 255 / maxDisparity);
        }
    }

    return disparity;
}

int main() {

    string solYol = "C:/Users/USER/Desktop/GoruntuIsleme/Hafta10/Gorev02/sol.png";
    string sagYol = "C:/Users/USER/Desktop/GoruntuIsleme/Hafta10/Gorev02/deneme.png";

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

    Mat disparity = blokEsleme(solGri, sagGri, 9, 64);

    Mat renkliDisparity;

    applyColorMap(disparity, renkliDisparity, COLORMAP_JET);

    imshow("Sol Goruntu", sol);
    imshow("Sag Goruntu", sag);
    imshow("Blok Esleme - Gri", disparity);
    imshow("Blok Esleme - Renkli", renkliDisparity);

    imwrite("blok_esleme_gri.png", disparity);
    imwrite("blok_esleme_renkli.png", renkliDisparity);

    waitKey(0);

    return 0;
}