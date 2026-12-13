
#include <opencv2/opencv.hpp>
#include <opencv2/dnn.hpp>
#include <iostream>
#include <vector>
#include <string>
#include <algorithm>

using namespace cv;
using namespace std;

const string klasor = "C:/Users/USER/Desktop/GoruntuIsleme/Hafta12/Gorev04/";

const int sayimCizgisi = 480;
const float esik = 0.78f;
const float nmsEsigi = 0.3f;
const float maksimumTakipMesafesi = 80.0f;
const int maksimumKayipKare = 8;

struct Track
{
    Point2f merkez;
    float oncekiX;
    int kayipKare;
    int id;
    bool sayildi;
};

vector<Rect> parcalariBul(
    const Mat& kareGri,
    const Mat& sablonGri
)
{
    Mat skorHaritasi;

    matchTemplate(
        kareGri,
        sablonGri,
        skorHaritasi,
        TM_CCOEFF_NORMED
    );

    Mat genisletilmis;
    Mat yerelMaksimum;
    Mat esikMaskesi;
    Mat adayMaskesi;

    Mat cekirdek = getStructuringElement(
        MORPH_RECT,
        Size(3, 3)
    );

    dilate(
        skorHaritasi,
        genisletilmis,
        cekirdek
    );

    compare(
        skorHaritasi,
        genisletilmis,
        yerelMaksimum,
        CMP_GE
    );

    compare(
        skorHaritasi,
        Scalar(esik),
        esikMaskesi,
        CMP_GE
    );

    bitwise_and(
        yerelMaksimum,
        esikMaskesi,
        adayMaskesi
    );

    vector<Rect> kutular;
    vector<float> skorlar;

    for (int y = 0; y < adayMaskesi.rows; y++)
    {
        for (int x = 0; x < adayMaskesi.cols; x++)
        {
            if (adayMaskesi.at<uchar>(y, x) > 0)
            {
                kutular.push_back(
                    Rect(
                        x,
                        y,
                        sablonGri.cols,
                        sablonGri.rows
                    )
                );

                skorlar.push_back(
                    skorHaritasi.at<float>(y, x)
                );
            }
        }
    }

    vector<int> secilenler;

    dnn::NMSBoxes(
        kutular,
        skorlar,
        esik,
        nmsEsigi,
        secilenler
    );

    vector<Rect> tespitler;

    for (int indeks : secilenler)
    {
        tespitler.push_back(
            kutular[indeks]
        );
    }

    return tespitler;
}

void takipVeSayim(
    const vector<Rect>& tespitler,
    vector<Track>& takipler,
    int& toplamSayim,
    int& sonrakiID
)
{
    vector<bool> tespitKullanildi(
        tespitler.size(),
        false
    );

    for (int i = 0; i < takipler.size(); i++)
    {
        float enKisaMesafe = maksimumTakipMesafesi;
        int enIyiTespit = -1;

        for (int j = 0; j < tespitler.size(); j++)
        {
            if (tespitKullanildi[j])
                continue;

            Point2f yeniMerkez(
                tespitler[j].x + tespitler[j].width / 2.0f,
                tespitler[j].y + tespitler[j].height / 2.0f
            );

            float mesafe = norm(
                takipler[i].merkez - yeniMerkez
            );

            if (mesafe < enKisaMesafe)
            {
                enKisaMesafe = mesafe;
                enIyiTespit = j;
            }
        }

        if (enIyiTespit != -1)
        {
            Point2f yeniMerkez(
                tespitler[enIyiTespit].x +
                tespitler[enIyiTespit].width / 2.0f,

                tespitler[enIyiTespit].y +
                tespitler[enIyiTespit].height / 2.0f
            );

            takipler[i].oncekiX = takipler[i].merkez.x;
            takipler[i].merkez = yeniMerkez;
            takipler[i].kayipKare = 0;

            tespitKullanildi[enIyiTespit] = true;

            if (!takipler[i].sayildi &&
                takipler[i].oncekiX < sayimCizgisi &&
                takipler[i].merkez.x >= sayimCizgisi)
            {
                toplamSayim++;
                takipler[i].sayildi = true;

                cout << "Parca sayildi. ID: "
                    << takipler[i].id
                    << " | Toplam: "
                    << toplamSayim
                    << endl;
            }
        }
        else
        {
            takipler[i].kayipKare++;
        }
    }

    for (int j = 0; j < tespitler.size(); j++)
    {
        if (!tespitKullanildi[j])
        {
            Point2f merkez(
                tespitler[j].x + tespitler[j].width / 2.0f,
                tespitler[j].y + tespitler[j].height / 2.0f
            );

            Track yeniTrack;

            yeniTrack.merkez = merkez;
            yeniTrack.oncekiX = merkez.x;
            yeniTrack.kayipKare = 0;
            yeniTrack.id = sonrakiID++;
            yeniTrack.sayildi = false;

            takipler.push_back(yeniTrack);
        }
    }

    takipler.erase(
        remove_if(
            takipler.begin(),
            takipler.end(),
            [](const Track& t)
            {
                return t.kayipKare > maksimumKayipKare;
            }
        ),
        takipler.end()
    );
}

void videoIsle(
    const string& videoAdi,
    const string& ciktiAdi,
    const Mat& sablonGri
)
{
    VideoCapture video(
        klasor + videoAdi
    );

    if (!video.isOpened())
    {
        cout << videoAdi << " acilamadi!" << endl;
        return;
    }

    int genislik = static_cast<int>(
        video.get(CAP_PROP_FRAME_WIDTH)
        );

    int yukseklik = static_cast<int>(
        video.get(CAP_PROP_FRAME_HEIGHT)
        );

    double fps = video.get(CAP_PROP_FPS);

    if (fps <= 0)
        fps = 30.0;

    if (genislik <= sayimCizgisi)
    {
        cout << "Video genisligi sayim cizgisi icin yetersiz!" << endl;
        return;
    }

    VideoWriter ciktiVideo(
        klasor + ciktiAdi,
        VideoWriter::fourcc('m', 'p', '4', 'v'),
        fps,
        Size(genislik, yukseklik)
    );

    if (!ciktiVideo.isOpened())
    {
        cout << "Cikti videosu olusturulamadi!" << endl;
        return;
    }

    vector<Track> takipler;

    int toplamSayim = 0;
    int sonrakiID = 1;
    int kareSayisi = 0;

    Mat kare;

    cout << "\n========== "
        << videoAdi
        << " =========="
        << endl;

    while (video.read(kare))
    {
        kareSayisi++;

        Mat kareGri;

        cvtColor(
            kare,
            kareGri,
            COLOR_BGR2GRAY
        );

        vector<Rect> tespitler = parcalariBul(
            kareGri,
            sablonGri
        );

        takipVeSayim(
            tespitler,
            takipler,
            toplamSayim,
            sonrakiID
        );

        line(
            kare,
            Point(sayimCizgisi, 0),
            Point(sayimCizgisi, yukseklik),
            Scalar(0, 0, 255),
            2
        );

        for (int i = 0; i < takipler.size(); i++)
        {
            Track& t = takipler[i];

            Scalar renk = t.sayildi
                ? Scalar(0, 255, 0)
                : Scalar(0, 255, 255);

            circle(
                kare,
                t.merkez,
                5,
                renk,
                FILLED
            );

            putText(
                kare,
                "ID: " + to_string(t.id),
                Point(
                    static_cast<int>(t.merkez.x),
                    static_cast<int>(t.merkez.y) - 12
                ),
                FONT_HERSHEY_SIMPLEX,
                0.5,
                renk,
                1
            );
        }

        for (const Rect& kutu : tespitler)
        {
            rectangle(
                kare,
                kutu,
                Scalar(255, 0, 0),
                2
            );
        }

        putText(
            kare,
            "Parca Sayisi: " + to_string(toplamSayim),
            Point(30, 50),
            FONT_HERSHEY_SIMPLEX,
            1.0,
            Scalar(0, 255, 0),
            2
        );

        putText(
            kare,
            "Frame: " + to_string(kareSayisi),
            Point(30, 90),
            FONT_HERSHEY_SIMPLEX,
            0.7,
            Scalar(255, 255, 255),
            2
        );

        ciktiVideo.write(kare);
    }

    video.release();
    ciktiVideo.release();

    cout << "\nVideo tamamlandi: " << ciktiAdi << endl;
    cout << "Islenen kare sayisi: " << kareSayisi << endl;
    cout << "Toplam parca sayisi: " << toplamSayim << endl;
}

int main()
{
    Mat sablon = imread(
        klasor + "sablon_konveyor.png"
    );

    if (sablon.empty())
    {
        cout << "Sablon goruntusu yuklenemedi!" << endl;
        return -1;
    }

    Mat sablonGri;

    if (sablon.channels() == 3)
    {
        cvtColor(
            sablon,
            sablonGri,
            COLOR_BGR2GRAY
        );
    }
    else if (sablon.channels() == 4)
    {
        cvtColor(
            sablon,
            sablonGri,
            COLOR_BGRA2GRAY
        );
    }
    else
    {
        sablonGri = sablon.clone();
    }

    if (sablonGri.cols > 480 || sablonGri.rows > 480)
    {
        cout << "Sablon boyutu uygun degil!" << endl;
        return -1;
    }

    videoIsle(
        "konveyor_kolay.mp4",
        "konveyor_kolay_sonuc.mp4",
        sablonGri
    );

    videoIsle(
        "konveyor_zor.mp4",
        "konveyor_zor_sonuc.mp4",
        sablonGri
    );

    cout << "\nTum videolar islendi." << endl;

    return 0;
}
