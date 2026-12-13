
#include <opencv2/opencv.hpp>
#include <opencv2/dnn.hpp>
#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <cmath>
#include <iomanip>

using namespace cv;
using namespace std;

struct Track {
    Point2f center;
    float previousX;
    int lost;
    int id;
    bool counted;
};

vector<Rect> detectObjects(const Mat& gray, const Mat& templ, float thresholdValue) {
    vector<Rect> boxes;
    vector<float> scores;

    if (gray.cols < templ.cols || gray.rows < templ.rows)
        return boxes;

    Mat result;
    matchTemplate(gray, templ, result, TM_CCOEFF_NORMED);

    Mat dilated;
    dilate(result, dilated, Mat());

    Mat thresholdMask;
    Mat localMaxMask;
    Mat finalMask;

    compare(result, thresholdValue, thresholdMask, CMP_GE);
    compare(result, dilated, localMaxMask, CMP_GE);
    bitwise_and(thresholdMask, localMaxMask, finalMask);

    vector<Point> locations;
    findNonZero(finalMask, locations);

    for (const Point& p : locations) {
        boxes.push_back(Rect(p.x, p.y, templ.cols, templ.rows));
        scores.push_back(result.at<float>(p.y, p.x));
    }

    vector<int> indices;
    dnn::NMSBoxes(boxes, scores, thresholdValue, 0.3f, indices);

    vector<Rect> filtered;

    for (int index : indices)
        filtered.push_back(boxes[index]);

    return filtered;
}

void runExperiment(
    const string& videoPath,
    const Mat& templ,
    const string& templateName,
    float thresholdValue,
    ofstream& csv
) {
    VideoCapture cap(videoPath);

    if (!cap.isOpened()) {
        cout << "Video acilamadi: " << videoPath << endl;
        return;
    }

    vector<Track> tracks;

    int totalCount = 0;
    int totalDetections = 0;
    int nextID = 1;
    int frameNumber = 0;

    const int countLine = 480;
    const float maxDistance = 80.0f;
    const int maxLostFrames = 8;

    Mat frame;

    while (cap.read(frame)) {
        frameNumber++;

        Mat gray;
        cvtColor(frame, gray, COLOR_BGR2GRAY);

        vector<Rect> detections =
            detectObjects(gray, templ, thresholdValue);

        totalDetections += static_cast<int>(detections.size());

        vector<bool> matched(tracks.size(), false);

        for (const Rect& box : detections) {
            Point2f center(
                box.x + box.width / 2.0f,
                box.y + box.height / 2.0f
            );

            int bestTrack = -1;
            float bestDistance = maxDistance;

            for (int i = 0; i < static_cast<int>(tracks.size()); i++) {
                if (matched[i])
                    continue;

                float distance = norm(tracks[i].center - center);

                if (distance < bestDistance) {
                    bestDistance = distance;
                    bestTrack = i;
                }
            }

            if (bestTrack != -1) {
                Track& track = tracks[bestTrack];

                track.previousX = track.center.x;
                track.center = center;
                track.lost = 0;

                if (!track.counted &&
                    track.previousX < countLine &&
                    center.x >= countLine) {

                    track.counted = true;
                    totalCount++;

                    cout << templateName
                        << " | Esik: " << thresholdValue
                        << " | Parca sayildi: " << totalCount
                        << " | ID: " << track.id << endl;
                }

                matched[bestTrack] = true;
            }
            else {
                Track newTrack;

                newTrack.center = center;
                newTrack.previousX = center.x;
                newTrack.lost = 0;
                newTrack.id = nextID++;
                newTrack.counted = false;

                tracks.push_back(newTrack);
                matched.push_back(true);
            }
        }

        for (int i = 0; i < static_cast<int>(tracks.size()); i++) {
            if (!matched[i])
                tracks[i].lost++;
        }

        for (int i = static_cast<int>(tracks.size()) - 1; i >= 0; i--) {
            if (tracks[i].lost > maxLostFrames) {
                tracks.erase(tracks.begin() + i);
            }
        }
    }

    cout << "\nSablon: " << templateName
        << " | Esik: " << thresholdValue
        << " | Sayilan parca: " << totalCount
        << " | Toplam tespit: " << totalDetections
        << " | Kare: " << frameNumber << endl;

    csv << templateName << ";"
        << fixed << setprecision(2) << thresholdValue << ";"
        << totalCount << ";"
        << totalDetections << ";"
        << frameNumber << "\n";

    cap.release();
}

int main() {
    string videoPath = "konveyor_zor.mp4";
    string originalTemplatePath = "sablon_konveyor.png";

    Mat originalTemplate = imread(
        originalTemplatePath,
        IMREAD_GRAYSCALE
    );

    if (originalTemplate.empty()) {
        cout << "Mevcut sablon yuklenemedi!" << endl;
        return -1;
    }

    VideoCapture cap(videoPath);

    if (!cap.isOpened()) {
        cout << "Zor video acilamadi!" << endl;
        return -1;
    }

    Mat selectionFrame;

    cap.set(CAP_PROP_POS_FRAMES, 100);

    if (!cap.read(selectionFrame)) {
        cout << "Video karesi okunamadi!" << endl;
        return -1;
    }

    cap.release();

    cout << "Videodan bir parca sec." << endl;
    cout << "Fareyle parcayi dikdortgen icine al ve ENTER'a bas." << endl;

    Rect selectedROI = selectROI(
        "Videodan Sablon Sec",
        selectionFrame,
        false,
        false
    );

    destroyWindow("Videodan Sablon Sec");

    if (selectedROI.width <= 0 || selectedROI.height <= 0) {
        cout << "Gecerli bir alan secilmedi!" << endl;
        return -1;
    }

    Mat videoTemplateColor = selectionFrame(selectedROI).clone();
    Mat videoTemplate;

    cvtColor(videoTemplateColor, videoTemplate, COLOR_BGR2GRAY);

    if (!imwrite("sablon_videodan.png", videoTemplate)) {
        cout << "Video sablonu kaydedilemedi!" << endl;
        return -1;
    }

    cout << "Video sablonu kaydedildi: sablon_videodan.png" << endl;

    vector<float> thresholds = {
        0.50f, 0.55f, 0.60f,
        0.65f, 0.70f, 0.75f,
        0.80f, 0.85f, 0.90f
    };

    ofstream csv("esik_analiz_sonuclari.csv");

    if (!csv.is_open()) {
        cout << "CSV dosyasi olusturulamadi!" << endl;
        return -1;
    }

    csv << "Sablon;Esik;Sayilan_Parca;Toplam_Tespit;Islenen_Kare\n";

    for (float thresholdValue : thresholds) {
        cout << "\n========== MEVCUT SABLON ==========" << endl;

        runExperiment(
            videoPath,
            originalTemplate,
            "Mevcut_Sablon",
            thresholdValue,
            csv
        );
    }

    for (float thresholdValue : thresholds) {
        cout << "\n========== VIDEO SABLONU ==========" << endl;

        runExperiment(
            videoPath,
            videoTemplate,
            "Video_Sablonu",
            thresholdValue,
            csv
        );
    }

    csv.close();

    cout << "\nTum deneyler tamamlandi!" << endl;
    cout << "CSV: esik_analiz_sonuclari.csv" << endl;
    cout << "Video sablonu: sablon_videodan.png" << endl;

    return 0;
}
