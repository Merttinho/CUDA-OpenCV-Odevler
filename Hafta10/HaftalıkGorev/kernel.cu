
#include <opencv2/opencv.hpp>
#include <iostream>
#include <chrono>

using namespace cv;
using namespace std;
using namespace std::chrono;

int main()
{
    Mat left = imread("C:/Users/USER/Desktop/GoruntuIsleme/Hafta10/EvOdevi/sol.png");
    Mat right = imread("C:/Users/USER/Desktop/GoruntuIsleme/Hafta10/EvOdevi/deneme.png");

    if (left.empty() || right.empty())
    {
        cout << "Goruntuler yuklenemedi!" << endl;
        return -1;
    }

    int width = min(left.cols, right.cols);
    int height = min(left.rows, right.rows);

    left = left(Rect(0, 0, width, height));
    right = right(Rect(0, 0, width, height));

    Mat grayLeft, grayRight;

    cvtColor(left, grayLeft, COLOR_BGR2GRAY);
    cvtColor(right, grayRight, COLOR_BGR2GRAY);

    Mat edges;

    Canny(grayLeft, edges, 50, 150);

    Mat sparse = Mat::zeros(height, width, CV_8UC1);

    int maxDisparity = 64;
    int radius = 2;

    auto sparseStart = high_resolution_clock::now();

    for (int y = radius; y < height - radius; y++)
    {
        for (int x = maxDisparity + radius; x < width - radius; x++)
        {
            if (edges.at<uchar>(y, x) == 0)
                continue;

            int bestDisparity = 0;
            int minCost = INT_MAX;

          
            for (int d = 0; d < maxDisparity; d++)
            {
                int cost = 0;

                for (int ky = -radius; ky <= radius; ky++)
                {
                    for (int kx = -radius; kx <= radius; kx++)
                    {
                        int leftPixel =
                            grayLeft.at<uchar>(y + ky, x + kx);

                        int rightPixel =
                            grayRight.at<uchar>(y + ky, x - d + kx);

                        cost += abs(leftPixel - rightPixel);
                    }
                }

                if (cost < minCost)
                {
                    minCost = cost;
                    bestDisparity = d;
                }
            }

            sparse.at<uchar>(y, x) =
                (uchar)(bestDisparity * 255 / maxDisparity);
        }
    }

    auto sparseEnd = high_resolution_clock::now();

    double sparseTime =
        duration<double, milli>(sparseEnd - sparseStart).count();

   
    auto denseStart = high_resolution_clock::now();

    Ptr<StereoBM> stereo = StereoBM::create(64, 15);

    Mat denseDisparity;
    stereo->compute(grayLeft, grayRight, denseDisparity);

    auto denseEnd = high_resolution_clock::now();

    double denseTime =
        duration<double, milli>(denseEnd - denseStart).count();

    
    Mat denseDisplay;

    normalize(denseDisparity, denseDisplay,
        0, 255, NORM_MINMAX, CV_8UC1);

    
    imshow("Sol Goruntu", grayLeft);
    imshow("Kenar Goruntusu", edges);
    imshow("Sparse Stereo", sparse);
    imshow("Dense StereoBM", denseDisplay);

    cout << "Sparse Stereo Suresi: "
        << sparseTime << " ms" << endl;

    cout << "Dense Stereo Suresi: "
        << denseTime << " ms" << endl;

    waitKey(0);

    return 0;
}
