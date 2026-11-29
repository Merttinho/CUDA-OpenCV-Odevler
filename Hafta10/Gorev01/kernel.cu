#include <iostream>
#include <opencv2/opencv.hpp>

using namespace std;
using namespace cv;

int main() {

    string solYol = "C:/Users/USER/Desktop/GoruntuIsleme/Hafta10/Gorev01/sol.png";
    string sagYol = "C:/Users/USER/Desktop/GoruntuIsleme/Hafta10/Gorev01/deneme.png";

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

    Ptr<StereoBM> stereo = StereoBM::create(64, 15);

    Mat disparity;

    stereo->compute(solGri, sagGri, disparity);

    Mat disparityGosterim;

    normalize(disparity, disparityGosterim, 0, 255, NORM_MINMAX, CV_8U);

    Mat renkliDisparity;

    applyColorMap(disparityGosterim, renkliDisparity, COLORMAP_JET);

    imshow("Sol Goruntu", sol);
    imshow("Sag Goruntu", sag);
    imshow("Disparity Map - Gri", disparityGosterim);
    imshow("Disparity Map - Renkli", renkliDisparity);

    imwrite("disparity_gri.png", disparityGosterim);
    imwrite("disparity_renkli.png", renkliDisparity);

    waitKey(0);

    return 0;
}