#include <opencv2/opencv.hpp>
#include <opencv2/ml.hpp>
#include <iostream>
#include <string>
#include <vector>
#include <map>
#include <iomanip>
#include <cmath>
#include <algorithm>

using namespace cv;
using namespace cv::ml;
using namespace std;

const string dataPath =
"C:/Users/USER/Desktop/GoruntuIsleme/Hafta14/Gorev04/Split";

const string modelPath =
"C:/Users/USER/Desktop/GoruntuIsleme/Hafta14/Gorev04";

struct ModelEvalResult
{
    string name;
    double accuracy;
    Mat confusionMatrix;
    vector<int> predictions;
};

Mat buildConfusionMatrix(const Mat& actualLabels, const vector<int>& predictions, const vector<int>& classes)
{
    int numClasses = static_cast<int>(classes.size());
    map<int, int> classToIdx;
    for (int i = 0; i < numClasses; i++)
    {
        classToIdx[classes[i]] = i;
    }

    Mat cm = Mat::zeros(numClasses, numClasses, CV_32S);
    for (int i = 0; i < actualLabels.rows; i++)
    {
        int a = actualLabels.at<int>(i, 0);
        int p = predictions[i];
        if (classToIdx.count(a) && classToIdx.count(p))
        {
            cm.at<int>(classToIdx[a], classToIdx[p])++;
        }
    }
    return cm;
}

void printConfusionMatrix(const Mat& cm, const vector<int>& classes)
{
    cout << setw(10) << "G\\T";
    for (int c : classes)
    {
        cout << setw(8) << c;
    }
    cout << endl;

    for (int r = 0; r < cm.rows; r++)
    {
        cout << setw(10) << classes[r];
        for (int c = 0; c < cm.cols; c++)
        {
            cout << setw(8) << cm.at<int>(r, c);
        }
        cout << endl;
    }
}

ModelEvalResult evaluateModel(
    const string& name,
    const Ptr<StatModel>& model,
    const Mat& testFeatures,
    const Mat& testLabels,
    const vector<int>& classes
)
{
    ModelEvalResult res;
    res.name = name;
    res.predictions.resize(testFeatures.rows);

    int correct = 0;
    for (int i = 0; i < testFeatures.rows; i++)
    {
        float pred = model->predict(testFeatures.row(i));
        int predLabel = static_cast<int>(round(pred));
        int actualLabel = testLabels.at<int>(i, 0);

        res.predictions[i] = predLabel;
        if (predLabel == actualLabel)
            correct++;
    }

    res.accuracy = 100.0 * correct / testLabels.rows;
    res.confusionMatrix = buildConfusionMatrix(testLabels, res.predictions, classes);
    return res;
}

Ptr<StatModel> trainBestModelType(
    const string& bestModelName,
    const Mat& trainFeat,
    const Mat& trainLabels
)
{
    Mat trainLabelsFloat;
    trainLabels.convertTo(trainLabelsFloat, CV_32F);

    Mat varType(1, trainFeat.cols + 1, CV_8U, Scalar(VAR_NUMERICAL));
    varType.at<uchar>(0, trainFeat.cols) = VAR_CATEGORICAL;

    Ptr<TrainData> trainingData = TrainData::create(
        trainFeat,
        ROW_SAMPLE,
        trainLabelsFloat,
        noArray(),
        noArray(),
        noArray(),
        varType
    );

    if (bestModelName == "SVM LINEAR" || bestModelName == "SVM RBF")
    {
        Ptr<SVM> svm = SVM::create();
        svm->setType(SVM::C_SVC);
        svm->setKernel(bestModelName == "SVM LINEAR" ? SVM::LINEAR : SVM::RBF);

        ParamGrid cGrid(1e-2, 1e3, 10.0);
        ParamGrid gammaGrid = SVM::getDefaultGrid(SVM::GAMMA);
        ParamGrid pGrid = SVM::getDefaultGrid(SVM::P);
        ParamGrid nuGrid = SVM::getDefaultGrid(SVM::NU);
        ParamGrid coeffGrid = SVM::getDefaultGrid(SVM::COEF);
        ParamGrid degreeGrid = SVM::getDefaultGrid(SVM::DEGREE);
        ParamGrid disabledGrid(0.0, 0.0, 0.0);

        bool trained = false;
        if (bestModelName == "SVM LINEAR")
        {
            trained = svm->trainAuto(
                trainingData, 3, cGrid,
                disabledGrid, disabledGrid, disabledGrid, disabledGrid, disabledGrid, false
            );
        }
        else
        {
            trained = svm->trainAuto(
                trainingData, 3, cGrid,
                gammaGrid, pGrid, nuGrid, coeffGrid, degreeGrid, false
            );
        }

        if (!trained) return Ptr<StatModel>();
        return svm;
    }

    Ptr<RTrees> rf = RTrees::create();
    rf->setMaxDepth(15);
    rf->setMinSampleCount(2);
    rf->setRegressionAccuracy(0);
    rf->setUseSurrogates(false);
    rf->setMaxCategories(5);
    rf->setCalculateVarImportance(true);
    rf->setActiveVarCount(0);
    rf->setTermCriteria(TermCriteria(TermCriteria::MAX_ITER, 100, 0));

    if (!rf->train(trainFeat, ROW_SAMPLE, trainLabelsFloat))
        return Ptr<StatModel>();

    return rf;
}

int main()
{
    Mat trainFeatures, trainLabels;
    Mat testFeatures, testLabels;
    vector<string> testImagePaths;

    FileStorage trainFile(dataPath + "/train_features.yml", FileStorage::READ);
    FileStorage testFile(dataPath + "/test_features.yml", FileStorage::READ);

    if (!trainFile.isOpened() || !testFile.isOpened())
    {
        cout << "Veri dosyalari acilamadi!" << endl;
        return -1;
    }

    trainFile["features"] >> trainFeatures;
    trainFile["labels"] >> trainLabels;

    testFile["features"] >> testFeatures;
    testFile["labels"] >> testLabels;

    if (!testFile["imagePaths"].empty())
        testFile["imagePaths"] >> testImagePaths;
    else if (!testFile["paths"].empty())
        testFile["paths"] >> testImagePaths;
    else if (!testFile["files"].empty())
        testFile["files"] >> testImagePaths;

    int colorDim = 0;
    int lbpDim = 0;
    int hogDim = 0;

    if (!trainFile["color_dim"].empty()) trainFile["color_dim"] >> colorDim;
    if (!trainFile["lbp_dim"].empty()) trainFile["lbp_dim"] >> lbpDim;
    if (!trainFile["hog_dim"].empty()) trainFile["hog_dim"] >> hogDim;

    trainFile.release();
    testFile.release();

    if (trainFeatures.empty() || trainLabels.empty() ||
        testFeatures.empty() || testLabels.empty())
    {
        cout << "Veri matrisleri bos!" << endl;
        return -1;
    }

    if (colorDim <= 0 || lbpDim <= 0 || hogDim <= 0 ||
        colorDim + lbpDim + hogDim != trainFeatures.cols)
    {
        colorDim = 48;
        lbpDim = 256;
        hogDim = trainFeatures.cols - colorDim - lbpDim;
    }

    if (hogDim <= 0 || colorDim + lbpDim + hogDim != trainFeatures.cols)
    {
        cout << "Ozellik boyutlari (Renk/LBP/HOG) eslesmedi! Toplam sutun: " << trainFeatures.cols << endl;
        return -1;
    }

    vector<int> classes;
    for (int i = 0; i < trainLabels.rows; i++)
    {
        int lbl = trainLabels.at<int>(i, 0);
        if (find(classes.begin(), classes.end(), lbl) == classes.end())
            classes.push_back(lbl);
    }
    sort(classes.begin(), classes.end());

    Ptr<SVM> linearModel = SVM::load(modelPath + "/SVM_Linear.xml");
    Ptr<SVM> rbfModel = SVM::load(modelPath + "/SVM_RBF.xml");
    Ptr<RTrees> rtreesModel = RTrees::load(modelPath + "/RTrees.xml");

    if (linearModel.empty() || rbfModel.empty() || rtreesModel.empty())
    {
        cout << "Kaydedilmis modellerden biri yuklenemedi!" << endl;
        return -1;
    }

    vector<ModelEvalResult> results;
    results.push_back(evaluateModel("SVM LINEAR", linearModel, testFeatures, testLabels, classes));
    results.push_back(evaluateModel("SVM RBF", rbfModel, testFeatures, testLabels, classes));
    results.push_back(evaluateModel("RTREES", rtreesModel, testFeatures, testLabels, classes));

    cout << "\n========== MODEL DEGERLENDIRME SONUCLARI ==========" << endl;
    int bestIdx = 0;
    for (size_t i = 0; i < results.size(); i++)
    {
        cout << "\n--- " << results[i].name << " ---" << endl;
        cout << "Dogruluk Orani: " << fixed << setprecision(2) << results[i].accuracy << "%" << endl;
        cout << "Karisiklik Matrisi (Satir: Gercek, Sutun: Tahmin):" << endl;
        printConfusionMatrix(results[i].confusionMatrix, classes);

        if (results[i].accuracy > results[bestIdx].accuracy)
            bestIdx = static_cast<int>(i);
    }

    const ModelEvalResult& bestResult = results[bestIdx];
    cout << "\nEn iyi model: " << bestResult.name
        << " (" << fixed << setprecision(2) << bestResult.accuracy << "%)" << endl;

    Range colorRange(0, colorDim);
    Range lbpRange(colorDim, colorDim + lbpDim);
    Range hogRange(colorDim + lbpDim, colorDim + lbpDim + hogDim);

    struct FeatureSet
    {
        string label;
        Mat trainF;
        Mat testF;
    };

    vector<FeatureSet> featureSets = {
        { "Yalniz Renk", trainFeatures.colRange(colorRange).clone(), testFeatures.colRange(colorRange).clone() },
        { "Yalniz LBP", trainFeatures.colRange(lbpRange).clone(), testFeatures.colRange(lbpRange).clone() },
        { "Yalniz HOG", trainFeatures.colRange(hogRange).clone(), testFeatures.colRange(hogRange).clone() },
        { "Hepsi Birlikte", trainFeatures.clone(), testFeatures.clone() }
    };

    cout << "\n========== EN IYI MODEL OZELLIK KARSILASTIRMA TABLOSU ==========" << endl;
    cout << left << setw(20) << "Ozellik Grubu"
        << setw(15) << "Boyut"
        << setw(15) << "Dogruluk (%)" << endl;
    cout << string(50, '-') << endl;

    for (const auto& fs : featureSets)
    {
        Ptr<StatModel> model = trainBestModelType(bestResult.name, fs.trainF, trainLabels);
        if (model.empty())
        {
            cout << left << setw(20) << fs.label
                << setw(15) << fs.trainF.cols
                << setw(15) << "EGITILEMEDI" << endl;
            continue;
        }

        ModelEvalResult eval = evaluateModel(bestResult.name, model, fs.testF, testLabels, classes);
        cout << left << setw(20) << fs.label
            << setw(15) << fs.trainF.cols
            << fixed << setprecision(2) << eval.accuracy << "%" << endl;
    }

    cout << "\n========== YANLIS SINIFLANDIRILAN ORNEKLER ==========" << endl;
    int shown = 0;
    for (int i = 0; i < testLabels.rows && shown < 5; i++)
    {
        int actual = testLabels.at<int>(i, 0);
        int pred = bestResult.predictions[i];

        if (actual != pred)
        {
            shown++;
            string imgInfo = (i < static_cast<int>(testImagePaths.size())) ? testImagePaths[i] : ("TestIndeks_" + to_string(i));
            cout << shown << ". Goruntu: " << imgInfo
                << " | Gercek Sinif: " << actual
                << " | Tahmin: " << pred << endl;

            if (i < static_cast<int>(testImagePaths.size()))
            {
                Mat img = imread(testImagePaths[i]);
                if (!img.empty())
                {
                    string text = "G:" + to_string(actual) + " T:" + to_string(pred);
                    putText(img, text, Point(10, 30), FONT_HERSHEY_SIMPLEX, 0.8, Scalar(0, 0, 255), 2);
                    string winName = "Yanlis_" + to_string(shown);
                    imshow(winName, img);
                }
            }
        }
    }

    if (shown == 0)
    {
        cout << "Test kumesinde yanlis siniflandirilan ornek yok." << endl;
    }
    else if (!testImagePaths.empty())
    {
        waitKey(0);
    }

    return 0;
}