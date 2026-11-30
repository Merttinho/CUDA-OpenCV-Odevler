
#include <iostream>
#include <opencv2/opencv.hpp>

using namespace std;
using namespace cv;

int main() {
    string yol = "C:/Users/USER/Desktop/GoruntuIsleme/Hafta11/Gorev02/goruntu.jpg";

    Mat goruntu = imread(yol, IMREAD_GRAYSCALE);

    if (goruntu.empty()) {
        cout << "Goruntu yuklenemedi!" << endl;
        return -1;
    }

    Mat LBP = Mat::zeros(goruntu.size(), CV_8UC1);

    int dx[8] = { -1, 0, 1, 1, 1, 0, -1, -1 };
    int dy[8] = { -1, -1, -1, 0, 1, 1, 1, 0 };

    for (int y = 1; y < goruntu.rows - 1; y++) {
        for (int x = 1; x < goruntu.cols - 1; x++) {

            int merkez = goruntu.at<uchar>(y, x);
            int lbpDegeri = 0;

            for (int i = 0; i < 8; i++) {
                int komsu = goruntu.at<uchar>(y + dy[i], x + dx[i]);

                if (komsu >= merkez) {
                    lbpDegeri |= (1 << i);
                }
            }

            LBP.at<uchar>(y, x) = lbpDegeri;
        }
    }

    imshow("Orijinal Goruntu", goruntu);
    imshow("LBP Oznitelik Goruntusu", LBP);

    imwrite("LBP_Oznitelik.png", LBP);

    waitKey(0);

    return 0;
}
