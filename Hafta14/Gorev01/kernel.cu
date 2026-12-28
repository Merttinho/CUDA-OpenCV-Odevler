
#include <opencv2/opencv.hpp>
#include <iostream>
#include <vector>
#include <string>
#include <random>
#include <algorithm>
#include <fstream>
#include <windows.h>

using namespace std;
using namespace cv;

int main()
{
    const string sourcePath =
        "C:/Users/USER/Desktop/GoruntuIsleme/Hafta14/Gorev01";

    const string outputPath =
        "C:/Users/USER/Desktop/GoruntuIsleme/Hafta14/Gorev01/Split";

    const int maxImagesPerClass = 100;
    const unsigned int seed = 42;

    vector<string> classes = {
        "airplanes",
        "Motorbikes",
        "watch",
        "bonsai",
        "butterfly"
    };

    mt19937 generator(seed);

    CreateDirectoryA(outputPath.c_str(), NULL);

    string trainPath = outputPath + "/train";
    string testPath = outputPath + "/test";

    CreateDirectoryA(trainPath.c_str(), NULL);
    CreateDirectoryA(testPath.c_str(), NULL);

    ofstream trainCSV(outputPath + "/train.csv");
    ofstream testCSV(outputPath + "/test.csv");

    if (!trainCSV.is_open() || !testCSV.is_open())
    {
        cout << "CSV dosyalari olusturulamadi!" << endl;
        return -1;
    }

    trainCSV << "image,class\n";
    testCSV << "image,class\n";

    int totalTrain = 0;
    int totalTest = 0;

    for (const string& className : classes)
    {
        cout << "\nSinif: " << className << endl;

        string classSource = sourcePath + "/" + className;

        vector<String> images;

        vector<String> extensions = {
            "*.jpg",
            "*.jpeg",
            "*.png",
            "*.bmp"
        };

        for (const String& extension : extensions)
        {
            vector<String> found;

            glob(classSource + "/" + extension, found, false);

            images.insert(
                images.end(),
                found.begin(),
                found.end()
            );
        }

        sort(images.begin(), images.end());

        images.erase(
            unique(images.begin(), images.end()),
            images.end()
        );

        cout << "Bulunan resim: " << images.size() << endl;

        if (images.empty())
        {
            cout << "Bu sinifta resim bulunamadi!" << endl;
            continue;
        }

        shuffle(images.begin(), images.end(), generator);

        if (images.size() > maxImagesPerClass)
        {
            images.resize(maxImagesPerClass);
        }

        int totalImages = static_cast<int>(images.size());

        int trainCount = static_cast<int>(
            round(totalImages * 0.70)
            );

        int testCount = totalImages - trainCount;

        string classTrainPath = trainPath + "/" + className;
        string classTestPath = testPath + "/" + className;

        CreateDirectoryA(classTrainPath.c_str(), NULL);
        CreateDirectoryA(classTestPath.c_str(), NULL);

        int copiedTrain = 0;
        int copiedTest = 0;

        for (int i = 0; i < totalImages; i++)
        {
            string sourceFile = images[i];

            size_t lastSlash = sourceFile.find_last_of("/\\");

            string fileName = sourceFile.substr(lastSlash + 1);

            bool isTrain = (i < trainCount);

            string destination;

            if (isTrain)
            {
                destination = classTrainPath + "/" + fileName;
            }
            else
            {
                destination = classTestPath + "/" + fileName;
            }

            if (CopyFileA(
                sourceFile.c_str(),
                destination.c_str(),
                TRUE
            ))
            {
                if (isTrain)
                {
                    trainCSV << className << "/" << fileName
                        << "," << className << "\n";

                    copiedTrain++;
                }
                else
                {
                    testCSV << className << "/" << fileName
                        << "," << className << "\n";

                    copiedTest++;
                }
            }
            else
            {
                cout << "Kopyalama hatasi: "
                    << sourceFile << endl;
            }
        }

        totalTrain += copiedTrain;
        totalTest += copiedTest;

        cout << "Egitim: " << copiedTrain << endl;
        cout << "Test: " << copiedTest << endl;
    }

    trainCSV.close();
    testCSV.close();

    cout << "\n========== SONUC ==========" << endl;

    cout << "Toplam egitim resmi: "
        << totalTrain << endl;

    cout << "Toplam test resmi: "
        << totalTest << endl;

    cout << "Toplam resim: "
        << totalTrain + totalTest << endl;

    cout << "Rastgelelik tohumu: "
        << seed << endl;

    cout << "Veri seti ayirma islemi tamamlandi."
        << endl;

    return 0;
}
