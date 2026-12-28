#include <opencv2/opencv.hpp>
#include <opencv2/ml.hpp>
#include <iostream>
#include <string>
#include <cmath>
#include <map>

using namespace cv;
using namespace cv::ml;
using namespace std;

const string dataPath =
"C:/Users/USER/Desktop/GoruntuIsleme/Hafta14/Gorev04/Split";

const string modelPath =
"C:/Users/USER/Desktop/GoruntuIsleme/Hafta14/Gorev04";

double calculateAccuracy(
    const Ptr<StatModel>& model,
    const Mat& testFeatures,
    const Mat& testLabels
)
{
    int correct = 0;

    for (int i = 0; i < testFeatures.rows; i++)
    {
        float prediction = model->predict(testFeatures.row(i));

        int predictedLabel = static_cast<int>(round(prediction));
        int actualLabel = testLabels.at<int>(i, 0);

        if (predictedLabel == actualLabel)
            correct++;
    }

    return 100.0 * correct / testLabels.rows;
}

bool trainAndTestSVM(
    int kernelType,
    const string& modelName,
    const string& fileName,
    const Ptr<TrainData>& trainingData,
    const Mat& testFeatures,
    const Mat& testLabels
)
{
    cout << "\n========== " << modelName << " ==========" << endl;

    Ptr<SVM> svm = SVM::create();

    svm->setType(SVM::C_SVC);
    svm->setKernel(kernelType);

    cout << modelName << " egitiliyor..." << endl;

    ParamGrid cGrid(1e-2, 1e3, 10.0);
    ParamGrid gammaGrid = SVM::getDefaultGrid(SVM::GAMMA);
    ParamGrid pGrid = SVM::getDefaultGrid(SVM::P);
    ParamGrid nuGrid = SVM::getDefaultGrid(SVM::NU);
    ParamGrid coeffGrid = SVM::getDefaultGrid(SVM::COEF);
    ParamGrid degreeGrid = SVM::getDefaultGrid(SVM::DEGREE);
    ParamGrid disabledGrid(0.0, 0.0, 0.0);

    bool trained = false;

    try
    {
        if (kernelType == SVM::LINEAR)
        {
            trained = svm->trainAuto(
                trainingData,
                3,
                cGrid,
                disabledGrid,
                disabledGrid,
                disabledGrid,
                disabledGrid,
                disabledGrid,
                false
            );
        }
        else
        {
            trained = svm->trainAuto(
                trainingData,
                3,
                cGrid,
                gammaGrid,
                pGrid,
                nuGrid,
                coeffGrid,
                degreeGrid,
                false
            );
        }
    }
    catch (const cv::Exception& e)
    {
        cout << "OpenCV Exception (" << modelName << "): " << e.what() << endl;
        return false;
    }

    if (!trained)
    {
        cout << modelName << " egitilemedi!" << endl;
        return false;
    }

    string fullPath = modelPath + "/" + fileName;

    try
    {
        svm->save(fullPath);
    }
    catch (const cv::Exception& e)
    {
        cout << "Model kaydedilemedi (" << fileName << "): " << e.what() << endl;
        return false;
    }

    cout << "Model kaydedildi: " << fileName << endl;

    Ptr<SVM> loadedModel = SVM::load(fullPath);

    if (loadedModel.empty() || !loadedModel->isTrained())
    {
        cout << "Model dosyadan yuklenemedi!" << endl;
        return false;
    }

    double accuracy = calculateAccuracy(
        loadedModel,
        testFeatures,
        testLabels
    );

    cout << modelName << " dogrulugu: "
        << accuracy << "%" << endl;

    cout << "Secilen C: " << loadedModel->getC() << endl;

    if (kernelType == SVM::RBF)
    {
        cout << "Secilen Gamma: "
            << loadedModel->getGamma() << endl;
    }

    return true;
}

int main()
{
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
        cout << "Veri dosyalari acilamadi!" << endl;
        return -1;
    }

    trainFile["features"] >> trainFeatures;
    trainFile["labels"] >> trainLabels;

    testFile["features"] >> testFeatures;
    testFile["labels"] >> testLabels;

    trainFile.release();
    testFile.release();

    if (trainFeatures.empty() || trainLabels.empty() ||
        testFeatures.empty() || testLabels.empty())
    {
        cout << "Veri matrisleri bos!" << endl;
        return -1;
    }

    if (trainFeatures.type() != CV_32F ||
        testFeatures.type() != CV_32F ||
        trainLabels.type() != CV_32S ||
        testLabels.type() != CV_32S)
    {
        cout << "Veri turleri hatali!" << endl;
        return -1;
    }

    if (trainFeatures.cols != testFeatures.cols ||
        trainFeatures.rows != trainLabels.rows ||
        testFeatures.rows != testLabels.rows)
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

    map<int, int> classCounts;
    for (int i = 0; i < trainLabels.rows; i++)
    {
        classCounts[trainLabels.at<int>(i, 0)]++;
    }
    for (const auto& kv : classCounts)
    {
        cout << "Sinif " << kv.first << " ornek sayisi: " << kv.second << endl;
    }

    Mat trainLabelsFloat;
    trainLabels.convertTo(trainLabelsFloat, CV_32F);

    Mat varType(1, trainFeatures.cols + 1, CV_8U, Scalar(VAR_NUMERICAL));
    varType.at<uchar>(0, trainFeatures.cols) = VAR_CATEGORICAL;

    Ptr<TrainData> trainingData = TrainData::create(
        trainFeatures,
        ROW_SAMPLE,
        trainLabelsFloat,
        noArray(),
        noArray(),
        noArray(),
        varType
    );

    bool linearSuccess = trainAndTestSVM(
        SVM::LINEAR,
        "SVM LINEAR",
        "SVM_Linear.xml",
        trainingData,
        testFeatures,
        testLabels
    );

    if (!linearSuccess)
        return -1;

    bool rbfSuccess = trainAndTestSVM(
        SVM::RBF,
        "SVM RBF",
        "SVM_RBF.xml",
        trainingData,
        testFeatures,
        testLabels
    );

    if (!rbfSuccess)
        return -1;

    cout << "\n========== RANDOM FOREST ==========" << endl;

    Ptr<RTrees> randomForest = RTrees::create();

    randomForest->setMaxDepth(15);
    randomForest->setMinSampleCount(2);
    randomForest->setRegressionAccuracy(0);
    randomForest->setUseSurrogates(false);
    randomForest->setMaxCategories(5);
    randomForest->setCalculateVarImportance(true);
    randomForest->setActiveVarCount(0);

    randomForest->setTermCriteria(
        TermCriteria(
            TermCriteria::MAX_ITER,
            100,
            0
        )
    );

    cout << "RTrees egitiliyor..." << endl;

    bool forestTrained = randomForest->train(
        trainFeatures,
        ROW_SAMPLE,
        trainLabelsFloat
    );

    if (!forestTrained)
    {
        cout << "RTrees egitilemedi!" << endl;
        return -1;
    }

    randomForest->save(modelPath + "/RTrees.xml");

    cout << "RTrees modeli kaydedildi." << endl;

    Ptr<RTrees> loadedForest =
        RTrees::load(modelPath + "/RTrees.xml");

    if (loadedForest.empty() || !loadedForest->isTrained())
    {
        cout << "RTrees modeli yuklenemedi!" << endl;
        return -1;
    }

    double forestAccuracy = calculateAccuracy(
        loadedForest,
        testFeatures,
        testLabels
    );

    cout << "RTrees dogrulugu: "
        << forestAccuracy << "%" << endl;

    cout << "\n========== GOREV SONUCLARI ==========" << endl;

    cout << "Linear SVM ve RBF SVM modelleri "
        << "egitildi ve dosyadan yuklenerek test edildi."
        << endl;

    cout << "RTrees modeli egitildi ve dosyadan "
        << "yuklenerek test edildi." << endl;

    cout << "\nGorev04 tamamlandi." << endl;

    return 0;
}