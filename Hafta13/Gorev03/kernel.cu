
#include <opencv2/opencv.hpp>
#include <iostream>
#include <vector>
#include <cmath>

using namespace cv;
using namespace std;

vector<float> extractColorHistogram(const Mat& image)
{
    vector<float> features;

    int histSize = 256;
    float range[] = { 0, 256 };
    const float* histRange[] = { range };

    for (int channel = 0; channel < 3; channel++)
    {
        Mat histogram;

        calcHist(
            &image,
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
            features.push_back(histogram.at<float>(i));
    }

    return features;
}

vector<float> extractLBP(const Mat& gray)
{
    vector<float> histogram(256, 0.0f);

    for (int y = 1; y < gray.rows - 1; y++)
    {
        for (int x = 1; x < gray.cols - 1; x++)
        {
            uchar center = gray.at<uchar>(y, x);

            int code = 0;

            if (gray.at<uchar>(y - 1, x - 1) >= center) code |= 1;
            if (gray.at<uchar>(y - 1, x) >= center)     code |= 2;
            if (gray.at<uchar>(y - 1, x + 1) >= center) code |= 4;
            if (gray.at<uchar>(y, x + 1) >= center)     code |= 8;
            if (gray.at<uchar>(y + 1, x + 1) >= center) code |= 16;
            if (gray.at<uchar>(y + 1, x) >= center)     code |= 32;
            if (gray.at<uchar>(y + 1, x - 1) >= center) code |= 64;
            if (gray.at<uchar>(y, x - 1) >= center)     code |= 128;

            histogram[code]++;
        }
    }

    float total = static_cast<float>((gray.rows - 2) * (gray.cols - 2));

    for (float& value : histogram)
        value /= total;

    return histogram;
}

vector<float> extractHOG(const Mat& gray)
{
    HOGDescriptor hog(
        Size(128, 128),
        Size(16, 16),
        Size(8, 8),
        Size(8, 8),
        9
    );

    vector<float> descriptor;
    hog.compute(gray, descriptor);

    float normValue = 0.0f;

    for (float value : descriptor)
        normValue += value * value;

    normValue = sqrt(normValue);

    if (normValue > 0)
    {
        for (float& value : descriptor)
            value /= normValue;
    }

    return descriptor;
}

vector<float> extractFeatures(const Mat& roi)
{
    Mat resized;
    resize(roi, resized, Size(128, 128));

    Mat gray;
    cvtColor(resized, gray, COLOR_BGR2GRAY);

    vector<float> color = extractColorHistogram(resized);
    vector<float> lbp = extractLBP(gray);
    vector<float> hog = extractHOG(gray);

    vector<float> features;

    features.insert(features.end(), color.begin(), color.end());
    features.insert(features.end(), lbp.begin(), lbp.end());
    features.insert(features.end(), hog.begin(), hog.end());

    return features;
}

double euclideanDistance(
    const vector<float>& A,
    const vector<float>& B
)
{
    if (A.size() != B.size() || A.empty())
        return -1.0;

    double sum = 0.0;

    for (size_t i = 0; i < A.size(); i++)
    {
        double difference = A[i] - B[i];
        sum += difference * difference;
    }

    return sqrt(sum);
}

int main()
{
    Mat image = imread("resim.jpg");

    if (image.empty())
    {
        cout << "Goruntu yuklenemedi!" << endl;
        return -1;
    }

    cout << "Birinci ROI'yi secin." << endl;

    Rect rectA = selectROI("Birinci ROI", image);
    destroyWindow("Birinci ROI");

    if (rectA.width == 0 || rectA.height == 0)
    {
        cout << "Birinci ROI secilmedi!" << endl;
        return -1;
    }

    cout << "Ikinci ROI'yi secin." << endl;

    Rect rectB = selectROI("Ikinci ROI", image);
    destroyWindow("Ikinci ROI");

    if (rectB.width == 0 || rectB.height == 0)
    {
        cout << "Ikinci ROI secilmedi!" << endl;
        return -1;
    }

    Mat roiA = image(rectA);
    Mat roiB = image(rectB);

    vector<float> featureA = extractFeatures(roiA);
    vector<float> featureB = extractFeatures(roiB);

    double distance = euclideanDistance(featureA, featureB);

    cout << endl;
    cout << "Birinci vektor boyutu: " << featureA.size() << endl;
    cout << "Ikinci vektor boyutu: " << featureB.size() << endl;

    if (distance < 0)
    {
        cout << "Vektor boyutlari uyusmuyor!" << endl;
        return -1;
    }

    cout << "Oklid uzakligi: " << distance << endl;

    imshow("Birinci ROI", roiA);
    imshow("Ikinci ROI", roiB);

    waitKey(0);

    return 0;
}
