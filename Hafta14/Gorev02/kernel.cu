#include <opencv2/opencv.hpp>
#include <opencv2/objdetect.hpp>
#include <iostream>
#include <vector>
#include <string>

using namespace cv;
using namespace std;

const string splitPath =
"C:/Users/USER/Desktop/GoruntuIsleme/Hafta14/Gorev02/Split";

const vector<string> classNames = {
    "airplanes",
    "Motorbikes",
    "watch",
    "bonsai",
    "butterfly"
};

vector<float> extractColorHistogram(const Mat& image)
{
    vector<float> features;

    vector<Mat> channels;
    split(image, channels);

    for (int i = 0; i < 3; i++)
    {
        int histSize = 256;
        float range[] = { 0, 256 };
        const float* histRange[] = { range };

        Mat histogram;

        calcHist(
            &channels[i],
            1,
            0,
            Mat(),
            histogram,
            1,
            &histSize,
            histRange,
            true,
            false
        );

        normalize(histogram, histogram, 1.0, 0.0, NORM_L1);

        for (int j = 0; j < 256; j++)
        {
            features.push_back(histogram.at<float>(j));
        }
    }

    return features;
}

vector<float> extractLBP(const Mat& image)
{
    Mat gray;
    cvtColor(image, gray, COLOR_BGR2GRAY);

    Mat lbp = Mat::zeros(gray.size(), CV_8UC1);

    for (int y = 1; y < gray.rows - 1; y++)
    {
        for (int x = 1; x < gray.cols - 1; x++)
        {
            uchar center = gray.at<uchar>(y, x);

            unsigned char code = 0;

            code |= (gray.at<uchar>(y - 1, x - 1) >= center) << 7;
            code |= (gray.at<uchar>(y - 1, x) >= center) << 6;
            code |= (gray.at<uchar>(y - 1, x + 1) >= center) << 5;
            code |= (gray.at<uchar>(y, x + 1) >= center) << 4;
            code |= (gray.at<uchar>(y + 1, x + 1) >= center) << 3;
            code |= (gray.at<uchar>(y + 1, x) >= center) << 2;
            code |= (gray.at<uchar>(y + 1, x - 1) >= center) << 1;
            code |= (gray.at<uchar>(y, x - 1) >= center);

            lbp.at<uchar>(y, x) = code;
        }
    }

    int histSize = 256;
    float range[] = { 0, 256 };
    const float* histRange[] = { range };

    Mat histogram;

    calcHist(
        &lbp,
        1,
        0,
        Mat(),
        histogram,
        1,
        &histSize,
        histRange,
        true,
        false
    );

    normalize(histogram, histogram, 1.0, 0.0, NORM_L1);

    vector<float> features;

    for (int i = 0; i < 256; i++)
    {
        features.push_back(histogram.at<float>(i));
    }

    return features;
}

vector<float> extractHOG(const Mat& image)
{
    Mat gray;
    cvtColor(image, gray, COLOR_BGR2GRAY);

    HOGDescriptor hog(
        Size(128, 128),
        Size(16, 16),
        Size(8, 8),
        Size(8, 8),
        9
    );

    vector<float> descriptor;
    hog.compute(gray, descriptor);

    Mat hogMat(descriptor, true);
    hogMat = hogMat.reshape(1, 1);

    normalize(hogMat, hogMat, 1.0, 0.0, NORM_L2);

    vector<float> features(
        hogMat.begin<float>(),
        hogMat.end<float>()
    );

    return features;
}

vector<float> extractFeatures(const Mat& image)
{
    Mat resized;
    resize(image, resized, Size(128, 128));

    vector<float> colorFeatures = extractColorHistogram(resized);
    vector<float> lbpFeatures = extractLBP(resized);
    vector<float> hogFeatures = extractHOG(resized);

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

    return combinedFeatures;
}

void createDataset(
    const string& splitName,
    Mat& featureMatrix,
    Mat& labelVector
)
{
    int totalImages = 0;

    for (int classIndex = 0; classIndex < classNames.size(); classIndex++)
    {
        string folderPath =
            splitPath + "/" + splitName + "/" + classNames[classIndex];

        vector<String> imageFiles;
        glob(folderPath + "/*", imageFiles, false);

        cout << "\nSinif: " << classNames[classIndex] << endl;

        for (const String& file : imageFiles)
        {
            Mat image = imread(file);

            if (image.empty())
                continue;

            vector<float> features = extractFeatures(image);

            Mat featureRow(1, (int)features.size(), CV_32F);
            for (int i = 0; i < features.size(); i++)
            {
                featureRow.at<float>(0, i) = features[i];
            }

            featureMatrix.push_back(featureRow);

            Mat label(1, 1, CV_32S);
            label.at<int>(0, 0) = classIndex;

            labelVector.push_back(label);

            totalImages++;
        }
    }

    cout << "\n" << splitName
        << " veri setindeki goruntu sayisi: "
        << totalImages << endl;

    cout << "Ozellik matrisi boyutu: "
        << featureMatrix.rows << " x "
        << featureMatrix.cols << endl;

    cout << "Etiket vektoru boyutu: "
        << labelVector.rows << " x "
        << labelVector.cols << endl;
}

int main()
{
    Mat trainFeatures;
    Mat trainLabels;

    Mat testFeatures;
    Mat testLabels;

    cout << "========== EGITIM VERISI ==========" << endl;

    createDataset(
        "train",
        trainFeatures,
        trainLabels
    );

    cout << "\n========== TEST VERISI ==========" << endl;

    createDataset(
        "test",
        testFeatures,
        testLabels
    );

    FileStorage trainFile(
        splitPath + "/train_features.yml",
        FileStorage::WRITE
    );

    trainFile << "features" << trainFeatures;
    trainFile << "labels" << trainLabels;
    trainFile.release();

    FileStorage testFile(
        splitPath + "/test_features.yml",
        FileStorage::WRITE
    );

    testFile << "features" << testFeatures;
    testFile << "labels" << testLabels;
    testFile.release();

    cout << "\n========== SONUC ==========" << endl;

    cout << "Egitim matrisi: "
        << trainFeatures.rows << " x "
        << trainFeatures.cols << endl;

    cout << "Egitim etiketleri: "
        << trainLabels.rows << " x "
        << trainLabels.cols << endl;

    cout << "Test matrisi: "
        << testFeatures.rows << " x "
        << testFeatures.cols << endl;

    cout << "Test etiketleri: "
        << testLabels.rows << " x "
        << testLabels.cols << endl;

    cout << "\nDosyalar basariyla kaydedildi." << endl;

    return 0;
}
