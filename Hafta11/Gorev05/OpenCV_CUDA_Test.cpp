
#include <iostream>
#include <opencv2/opencv.hpp>
#include <opencv2/features2d.hpp>

using namespace std;
using namespace cv;

int main()
{
    string yol = "C:/Users/USER/Desktop/GoruntuIsleme/Hafta11/Gorev05/goruntu.jpg";

    Mat goruntu = imread(yol);

    if (goruntu.empty())
    {
        cout << "Goruntu yuklenemedi!" << endl;
        return -1;
    }

    Mat gri;
    cvtColor(goruntu, gri, COLOR_BGR2GRAY);

    Ptr<ORB> orb = ORB::create();

    vector<KeyPoint> keypoints;
    Mat descriptors;

    orb->detectAndCompute(gri, noArray(), keypoints, descriptors);

    Mat orbGoruntu;

    drawKeypoints(goruntu, keypoints, orbGoruntu,
        Scalar(0, 255, 0), DrawMatchesFlags::DRAW_RICH_KEYPOINTS);

    cout << "Bulunan keypoint sayisi: " << keypoints.size() << endl;
    cout << "Descriptor satir sayisi: " << descriptors.rows << endl;
    cout << "Descriptor boyutu: " << descriptors.cols << endl;

    imshow("Orijinal Goruntu", goruntu);
    imshow("ORB Oznitelikleri", orbGoruntu);

    imwrite("ORB_Oznitelik.png", orbGoruntu);

    waitKey(0);

    return 0;
}
