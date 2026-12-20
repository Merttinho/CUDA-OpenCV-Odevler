
#include <opencv2/opencv.hpp>
#include <iostream>
#include <vector>
#include <fstream>
#include <iomanip>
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

void saveVector(const string& filename, const vector<float>& features)
{
    ofstream file(filename);

    file << fixed << setprecision(8);

    for (float value : features)
        file << value << endl;

    file.close();
}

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

    Mat resized;
    resize(roi, resized, Size(128, 128));

    Mat gray;
    cvtColor(resized, gray, COLOR_BGR2GRAY);

    vector<float> colorFeatures = extractColorHistogram(resized);
    vector<float> lbpFeatures = extractLBP(gray);
    vector<float> hogFeatures = extractHOG(gray);

    vector<float> combinedFeatures;

    combinedFeatures.insert(
        combinedFeatures.end(),
        colorFeatures.begin(),
        colorFeatures.end()
    );

    combinedFeatures.insert(
        combinedFeatures.end(),
        lbpFeatures.begin(),
        lbpFeatures.end()
    );

    combinedFeatures.insert(
        combinedFeatures.end(),
        hogFeatures.begin(),
        hogFeatures.end()
    );

    cout << "Renk histogrami boyutu: "
        << colorFeatures.size() << endl;

    cout << "LBP histogrami boyutu: "
        << lbpFeatures.size() << endl;

    cout << "HOG vektor boyutu: "
        << hogFeatures.size() << endl;

    cout << "Birlesik vektor boyutu: "
        << combinedFeatures.size() << endl;

    saveVector("renk_vektoru.csv", colorFeatures);
    saveVector("lbp_vektoru.csv", lbpFeatures);
    saveVector("hog_vektoru.csv", hogFeatures);
    saveVector("birlesik_oz nitelik.csv", combinedFeatures);

    imshow("ROI", roi);
    imshow("Gri ROI", gray);

    waitKey(0);

    cout << "Tum vektorler kaydedildi." << endl;

    return 0;
}
