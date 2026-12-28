
#include <opencv2/opencv.hpp>
#include <opencv2/ml.hpp>
#include <iostream>
#include <vector>
#include <string>
#include <filesystem>
#include <algorithm>
#include <fstream>
#include <iomanip>

using namespace cv;
using namespace cv::ml;
using namespace std;
namespace fs = std::filesystem;

const string basePath =
"C:/Users/USER/Desktop/GoruntuIsleme/Hafta14";

const string dataPath =
basePath + "/Gorev04/Split";

const string modelPath =
basePath + "/Gorev04";

const string testImagePath =
basePath + "/Gorev03/Split/test";

const string outputPath =
basePath + "/Gorev05";

const int CLASS_COUNT = 5;

const vector<string> classNames = {
    "airplanes",
    "Motorbikes",
    "watch",
    "bonsai",
    "butterfly"
};

Mat convertPredictionsToInt(const Mat& predictions)
{
    Mat result(predictions.rows, 1, CV_32S);

    for (int i = 0; i < predictions.rows; i++)
    {
        result.at<int>(i, 0) =
            (int)round(predictions.at<float>(i, 0));
    }

    return result;
}

Mat predictModel(
    const Ptr<StatModel>& model,
    const Mat& testFeatures)
{
    Mat predictions;

    model->predict(testFeatures, predictions);

    return convertPredictionsToInt(predictions);
}

double calculateAccuracy(
    const Mat& predictions,
    const Mat& actualLabels)
{
    int correct = 0;

    for (int i = 0; i < actualLabels.rows; i++)
    {
        if (predictions.at<int>(i, 0) ==
            actualLabels.at<int>(i, 0))
        {
            correct++;
        }
    }

    return 100.0 * correct / actualLabels.rows;
}

Mat calculateConfusionMatrix(
    const Mat& predictions,
    const Mat& actualLabels)
{
    Mat confusion =
        Mat::zeros(CLASS_COUNT, CLASS_COUNT, CV_32S);

    for (int i = 0; i < actualLabels.rows; i++)
    {
        int actual = actualLabels.at<int>(i, 0);
        int predicted = predictions.at<int>(i, 0);

        if (actual >= 0 && actual < CLASS_COUNT &&
            predicted >= 0 && predicted < CLASS_COUNT)
        {
            confusion.at<int>(actual, predicted)++;
        }
    }

    return confusion;
}

void printConfusionMatrix(
    const string& modelName,
    const Mat& confusion)
{
    cout << "\n========== " << modelName
        << " CONFUSION MATRIX ==========" << endl;

    cout << setw(15) << "Gercek/Tahmin";

    for (const string& name : classNames)
        cout << setw(13) << name;

    cout << endl;

    for (int i = 0; i < CLASS_COUNT; i++)
    {
        cout << setw(15) << classNames[i];

        for (int j = 0; j < CLASS_COUNT; j++)
        {
            cout << setw(13)
                << confusion.at<int>(i, j);
        }

        cout << endl;
    }
}

Mat selectFeatureColumns(
    const Mat& features,
    int startColumn,
    int columnCount)
{
    return features.colRange(
        startColumn,
        startColumn + columnCount
    ).clone();
}

Ptr<SVM> trainRbfSVM(
    const Mat& trainFeatures,
    const Mat& trainLabels)
{
    Ptr<SVM> svm = SVM::create();

    svm->setType(SVM::C_SVC);
    svm->setKernel(SVM::RBF);
    svm->setTermCriteria(
        TermCriteria(
            TermCriteria::MAX_ITER + TermCriteria::EPS,
            10000,
            1e-6
        )
    );

    Mat labelsFloat;
    trainLabels.convertTo(labelsFloat, CV_32F);

    Ptr<TrainData> trainingData =
        TrainData::create(
            trainFeatures,
            ROW_SAMPLE,
            labelsFloat
        );

    cout << "RBF SVM trainAuto ile egitiliyor..." << endl;

    bool trained = svm->trainAuto(trainingData, 3);

    if (!trained)
    {
        cout << "SVM egitimi basarisiz!" << endl;
        return nullptr;
    }

    return svm;
}

void runFeatureExperiment(
    const string& experimentName,
    const Mat& trainFeatures,
    const Mat& trainLabels,
    const Mat& testFeatures,
    const Mat& testLabels,
    ofstream& csvFile)
{
    cout << "\n========== "
        << experimentName
        << " ==========" << endl;

    Ptr<SVM> svm = trainRbfSVM(
        trainFeatures,
        trainLabels
    );

    if (svm.empty())
        return;

    Mat predictions = predictModel(
        svm,
        testFeatures
    );

    double accuracy = calculateAccuracy(
        predictions,
        testLabels
    );

    cout << "Dogruluk: "
        << accuracy << "%" << endl;

    csvFile << experimentName << ","
        << accuracy << "\n";
}

vector<string> getTestImagePaths()
{
    vector<string> paths;

    for (const string& className : classNames)
    {
        string folder = testImagePath + "/" + className;

        if (!fs::exists(folder))
        {
            cout << "Klasor bulunamadi: "
                << folder << endl;
            continue;
        }

        vector<string> classPaths;

        for (const auto& entry : fs::directory_iterator(folder))
        {
            if (!entry.is_regular_file())
                continue;

            string extension =
                entry.path().extension().string();

            transform(
                extension.begin(),
                extension.end(),
                extension.begin(),
                ::tolower
            );

            if (extension == ".jpg" ||
                extension == ".jpeg" ||
                extension == ".png" ||
                extension == ".bmp")
            {
                classPaths.push_back(
                    entry.path().string()
                );
            }
        }

        sort(classPaths.begin(), classPaths.end());

        for (const string& path : classPaths)
            paths.push_back(path);
    }

    return paths;
}

void showMisclassifiedImages(
    const Mat& predictions,
    const Mat& actualLabels,
    const vector<string>& imagePaths)
{
    cout << "\n========== YANLIS SINIFLANDIRILAN GORUNTULER =========="
        << endl;

    int shown = 0;

    for (int i = 0; i < actualLabels.rows; i++)
    {
        int actual = actualLabels.at<int>(i, 0);
        int predicted = predictions.at<int>(i, 0);

        if (actual == predicted)
            continue;

        if (shown >= 5)
            break;

        cout << "\nGoruntu: " << i << endl;

        if (i < (int)imagePaths.size())
        {
            cout << "Dosya: "
                << imagePaths[i] << endl;
        }

        cout << "Gercek sinif: "
            << classNames[actual] << endl;

        cout << "Tahmin edilen sinif: "
            << classNames[predicted] << endl;

        cout << "Olası hata nedeni: "
            << "Goruntunun renk, doku veya sekil ozelliklerinin "
            << "baska bir sinifla benzerlik gostermesi."
            << endl;

        if (i < (int)imagePaths.size())
        {
            Mat image = imread(imagePaths[i]);

            if (!image.empty())
            {
                string windowName =
                    "Gercek: " + classNames[actual] +
                    " | Tahmin: " + classNames[predicted];

                imshow(windowName, image);
                waitKey(0);
                destroyWindow(windowName);
            }
        }

        shown++;
    }

    cout << "\nGosterilen yanlis siniflandirma sayisi: "
        << shown << endl;

    if (shown < 5)
    {
        cout << "Test kumesinde 5'ten az yanlis siniflandirma var."
            << endl;
    }
}

int main()
{
    fs::create_directories(outputPath);

    Mat trainFeatures;
    Mat trainLabels;
    Mat testFeatures;
    Mat testLabels;

    FileStorage trainFile(
        dataPath + "/train_features.yml",
        FileStorage::READ
    );

    FileStorage testFile(
        dataPath + "/test_features.yml",
        FileStorage::READ
    );

    if (!trainFile.isOpened() || !testFile.isOpened())
    {
        cout << "YML dosyalari acilamadi!" << endl;
        return -1;
    }

    trainFile["features"] >> trainFeatures;
    trainFile["labels"] >> trainLabels;

    testFile["features"] >> testFeatures;
    testFile["labels"] >> testLabels;

    trainFile.release();
    testFile.release();

    if (trainFeatures.empty() ||
        trainLabels.empty() ||
        testFeatures.empty() ||
        testLabels.empty())
    {
        cout << "Veri matrisleri bos!" << endl;
        return -1;
    }

    if (trainFeatures.cols != 9124 ||
        testFeatures.cols != 9124)
    {
        cout << "Ozellik boyutu 9124 olmali!" << endl;
        return -1;
    }

    if (trainFeatures.rows != trainLabels.rows ||
        testFeatures.rows != testLabels.rows ||
        trainFeatures.cols != testFeatures.cols)
    {
        cout << "Matris boyutlari uyusmuyor!" << endl;
        return -1;
    }

    cout << "Egitim goruntu sayisi: "
        << trainFeatures.rows << endl;

    cout << "Test goruntu sayisi: "
        << testFeatures.rows << endl;

    cout << "Ozellik sayisi: "
        << trainFeatures.cols << endl;

    // 1. MEVCUT MODELLERIN YUKLENMESI

    cout << "\n========== MEVCUT MODELLER =========="
        << endl;

    Ptr<SVM> svmLinear = SVM::load(
        modelPath + "/SVM_Linear.xml"
    );

    Ptr<SVM> svmRbf = SVM::load(
        modelPath + "/SVM_RBF.xml"
    );

    Ptr<RTrees> rTrees = RTrees::load(
        modelPath + "/RTrees.xml"
    );

    if (svmLinear.empty() ||
        svmRbf.empty() ||
        rTrees.empty())
    {
        cout << "Model dosyalari yuklenemedi!" << endl;
        return -1;
    }

    Mat linearPredictions =
        predictModel(svmLinear, testFeatures);

    Mat rbfPredictions =
        predictModel(svmRbf, testFeatures);

    Mat rTreesPredictions =
        predictModel(rTrees, testFeatures);

    double linearAccuracy =
        calculateAccuracy(linearPredictions, testLabels);

    double rbfAccuracy =
        calculateAccuracy(rbfPredictions, testLabels);

    double rTreesAccuracy =
        calculateAccuracy(rTreesPredictions, testLabels);

    cout << "\nSVM Linear dogrulugu: "
        << linearAccuracy << "%" << endl;

    cout << "SVM RBF dogrulugu: "
        << rbfAccuracy << "%" << endl;

    cout << "RTrees dogrulugu: "
        << rTreesAccuracy << "%" << endl;

    // 2. CONFUSION MATRIX

    Mat linearCM = calculateConfusionMatrix(
        linearPredictions, testLabels
    );

    Mat rbfCM = calculateConfusionMatrix(
        rbfPredictions, testLabels
    );

    Mat rTreesCM = calculateConfusionMatrix(
        rTreesPredictions, testLabels
    );

    printConfusionMatrix("SVM LINEAR", linearCM);
    printConfusionMatrix("SVM RBF", rbfCM);
    printConfusionMatrix("RTREES", rTreesCM);

    // 3. OZELLIK KARSILASTIRMASI

    cout << "\n========== OZELLIK KARSILASTIRMASI =========="
        << endl;

    ofstream csvFile(
        outputPath + "/ozellik_karsilastirmasi.csv"
    );

    if (!csvFile.is_open())
    {
        cout << "CSV dosyasi olusturulamadi!" << endl;
        return -1;
    }

    csvFile << "Deney,Dogruluk\n";

    Mat trainColor = selectFeatureColumns(
        trainFeatures, 0, 768
    );

    Mat testColor = selectFeatureColumns(
        testFeatures, 0, 768
    );

    Mat trainLBP = selectFeatureColumns(
        trainFeatures, 768, 256
    );

    Mat testLBP = selectFeatureColumns(
        testFeatures, 768, 256
    );

    Mat trainHOG = selectFeatureColumns(
        trainFeatures, 1024, 8100
    );

    Mat testHOG = selectFeatureColumns(
        testFeatures, 1024, 8100
    );

    runFeatureExperiment(
        "Yalniz Renk",
        trainColor,
        trainLabels,
        testColor,
        testLabels,
        csvFile
    );

    runFeatureExperiment(
        "Yalniz LBP",
        trainLBP,
        trainLabels,
        testLBP,
        testLabels,
        csvFile
    );

    runFeatureExperiment(
        "Yalniz HOG",
        trainHOG,
        trainLabels,
        testHOG,
        testLabels,
        csvFile
    );

    runFeatureExperiment(
        "Renk + LBP + HOG",
        trainFeatures,
        trainLabels,
        testFeatures,
        testLabels,
        csvFile
    );

    csvFile.close();

    // 4. YANLIS SINIFLANDIRILAN GORUNTULER

    vector<string> imagePaths = getTestImagePaths();

    cout << "\nTest klasorundeki goruntu sayisi: "
        << imagePaths.size() << endl;

    if (imagePaths.size() != testLabels.rows)
    {
        cout << "UYARI: Goruntu sayisi test satir sayisiyla "
            << "eslesmiyor. Goruntu eslestirmesini kontrol edin."
            << endl;
    }

    cout << "\nEn iyi mevcut model: SVM RBF" << endl;

    showMisclassifiedImages(
        rbfPredictions,
        testLabels,
        imagePaths
    );

    cout << "\n========== GOREV 05 TAMAMLANDI =========="
        << endl;

    cout << "Confusion matrix hesaplandi." << endl;
    cout << "Oznitelik karsilastirmasi yapildi." << endl;
    cout << "CSV sonucu kaydedildi." << endl;

    waitKey(0);

    return 0;
}
