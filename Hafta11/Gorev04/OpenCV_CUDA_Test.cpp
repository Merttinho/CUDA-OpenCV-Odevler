
#include <iostream>
#include <opencv2/opencv.hpp>
#include <opencv2/features2d.hpp>

using namespace std;
using namespace cv;

int main()
{
    string yol = "C:/Users/USER/Desktop/GoruntuIsleme/Hafta11/Gorev04/goruntu.jpg";

    Mat goruntu = imread(yol);

    if (goruntu.empty())
    {
        cout << "Goruntu yuklenemedi!" << endl;
        return -1;
    }

    Mat gri;
    cvtColor(goruntu, gri, COLOR_BGR2GRAY);

    Ptr<SIFT> sift = SIFT::create();

    vector<KeyPoint> keypoints;
    Mat descriptors;

    sift->detect(gri, keypoints);
    sift->compute(gri, keypoints, descriptors);

    Mat siftGoruntu;

    drawKeypoints(goruntu, keypoints, siftGoruntu,
        Scalar(0, 255, 0), DrawMatchesFlags::DRAW_RICH_KEYPOINTS);

    cout << "Bulunan keypoint sayisi: " << keypoints.size() << endl;
    cout << "Descriptor boyutu: " << descriptors.cols << endl;

    imshow("Orijinal Goruntu", goruntu);
    imshow("SIFT Oznitelikleri", siftGoruntu);

    imwrite("SIFT_Oznitelik.png", siftGoruntu);

    waitKey(0);

    return 0;
}
