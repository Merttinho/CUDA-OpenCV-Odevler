
#include <iostream>
#include <opencv2/opencv.hpp>
#include <cmath>
#include <algorithm>

using namespace std;
using namespace cv;

int main() {
    string yol = "C:/Users/USER/Desktop/GoruntuIsleme/Hafta11/Gorev03/goruntu.jpg";

    Mat goruntu = imread(yol, IMREAD_GRAYSCALE);

    if (goruntu.empty()) {
        cout << "Goruntu yuklenemedi!" << endl;
        return -1;
    }

    int cellSize = 8;
    int binSayisi = 9;
    float binGenisligi = 180.0f / binSayisi;

    int cellCols = goruntu.cols / cellSize;
    int cellRows = goruntu.rows / cellSize;

    vector<vector<float>> histogram(cellRows * cellCols, vector<float>(binSayisi, 0));

    for (int y = 1; y < cellRows * cellSize - 1; y++) {
        for (int x = 1; x < cellCols * cellSize - 1; x++) {

            int gx = (int)goruntu.at<uchar>(y, x + 1) -
                (int)goruntu.at<uchar>(y, x - 1);

            int gy = (int)goruntu.at<uchar>(y + 1, x) -
                (int)goruntu.at<uchar>(y - 1, x);

            float magnitude = sqrt((float)(gx * gx + gy * gy));
            float angle = atan2((float)gy, (float)gx) * 180.0f / CV_PI;

            if (angle < 0)
                angle += 180.0f;

            if (angle >= 180.0f)
                angle -= 180.0f;

            int bin = (int)(angle / binGenisligi);

            if (bin >= binSayisi)
                bin = binSayisi - 1;

            int cellX = x / cellSize;
            int cellY = y / cellSize;
            int cellIndex = cellY * cellCols + cellX;

            histogram[cellIndex][bin] += magnitude;
        }
    }

    int scale = 12;
    Mat hogGoruntu = Mat::zeros(cellRows * cellSize * scale,
        cellCols * cellSize * scale,
        CV_8UC1);

    for (int cy = 0; cy < cellRows; cy++) {
        for (int cx = 0; cx < cellCols; cx++) {

            int cellIndex = cy * cellCols + cx;

            float enBuyuk = 0;

            for (int b = 0; b < binSayisi; b++) {
                enBuyuk = max(enBuyuk, histogram[cellIndex][b]);
            }

            if (enBuyuk == 0)
                continue;

            int merkezX = cx * cellSize * scale + (cellSize * scale) / 2;
            int merkezY = cy * cellSize * scale + (cellSize * scale) / 2;

            for (int b = 0; b < binSayisi; b++) {

                float oran = histogram[cellIndex][b] / enBuyuk;

                if (oran < 0.05f)
                    continue;

                float aci = (b + 0.5f) * binGenisligi;
                float radyan = aci * CV_PI / 180.0f;

                int uzunluk = (int)(oran * cellSize * scale * 0.45f);

                int x1 = merkezX - (int)(cos(radyan) * uzunluk);
                int y1 = merkezY - (int)(sin(radyan) * uzunluk);
                int x2 = merkezX + (int)(cos(radyan) * uzunluk);
                int y2 = merkezY + (int)(sin(radyan) * uzunluk);

                line(hogGoruntu, Point(x1, y1), Point(x2, y2), Scalar(255), 1);
            }
        }
    }

    imshow("Orijinal Goruntu", goruntu);
    imshow("HOG Oznitelik Goruntusu", hogGoruntu);

    imwrite("HOG_Oznitelik.png", hogGoruntu);

    waitKey(0);

    return 0;
}
