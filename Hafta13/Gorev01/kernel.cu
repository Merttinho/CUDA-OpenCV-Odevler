
#include <opencv2/opencv.hpp>
#include <iostream>
#include <vector>
#include <fstream>
#include <iomanip>

using namespace cv;
using namespace std;

int main()
{
    Mat image = imread("resim.jpg");

    if (image.empty())
    {
        cout << "Goruntu yuklenemedi!" << endl;
        return -1;
    }

    Rect roiRect = selectROI("ROI Sec", image);
    destroyWindow("ROI Sec");

    if (roiRect.width == 0 || roiRect.height == 0)
    {
        cout << "ROI secilmedi!" << endl;
        return -1;
    }

    Mat roi = image(roiRect);

    vector<float> featureVector;

    int histSize = 256;
    float range[] = { 0, 256 };
    const float* histRange[] = { range };

    for (int channel = 0; channel < 3; channel++)
    {
        Mat histogram;

        calcHist(
            &roi,
            1,
            &channel,
            Mat(),
            histogram,
            1,
            &histSize,
            histRange,
            true,
            false
        );

        normalize(histogram, histogram, 1.0, 0.0, NORM_L1);

        for (int i = 0; i < histSize; i++)
        {
            featureVector.push_back(histogram.at<float>(i));
        }
    }

    cout << "Renk histogrami vektor boyutu: "
        << featureVector.size() << endl;

    ofstream file("renk_oz nitelik.csv");

    if (!file.is_open())
    {
        cout << "Dosya olusturulamadi!" << endl;
        return -1;
    }

    file << fixed << setprecision(8);

    for (size_t i = 0; i < featureVector.size(); i++)
    {
        file << featureVector[i] << endl;
    }

    file.close();

    imshow("Secilen ROI", roi);
    waitKey(0);

    cout << "Renk histogrami vektoru kaydedildi." << endl;

    return 0;
}
