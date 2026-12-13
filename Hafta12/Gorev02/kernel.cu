
#include <opencv2/opencv.hpp>
#include <opencv2/dnn.hpp>
#include <iostream>
#include <vector>
#include <string>
#include <fstream>
#include <cmath>

using namespace cv;
using namespace std;

const string klasor = "C:/Users/USER/Desktop/GoruntuIsleme/Hafta12/Gorev02/";

const int merkezX[6] = { 100, 210, 320, 430, 540, 650 };
const int merkezY[4] = { 100, 210, 320, 430 };

const string beklenenA[4][6] = {
    {"dogru", "dogru", "dogru", "dogru", "bos", "dogru"},
    {"dogru", "dogru", "egik", "dogru", "dogru", "dogru"},
    {"dogru", "bos", "dogru", "dogru", "dogru", "dogru"},
    {"dogru", "dogru", "dogru", "dogru", "dogru", "bos"}
};

const string beklenenB[4][6] = {
    {"bos", "dogru", "dogru", "egik", "dogru", "dogru"},
    {"dogru", "dogru", "dogru", "bos", "dogru", "dogru"},
    {"dogru", "dogru", "egik", "dogru", "dogru", "bos"},
    {"dogru", "dogru", "bos", "dogru", "kusurlu", "dogru"}
};

Mat sablonOlustur(const Mat& goruntu)
{
    if (goruntu.cols < 135 || goruntu.rows < 135)
        return Mat();

    Rect sablonBolgesi(65, 65, 70, 70);

    return goruntu(sablonBolgesi).clone();
}

Mat sablonDondur(const Mat& sablon, double aci)
{
    Point2f merkez(
        sablon.cols / 2.0f,
        sablon.rows / 2.0f
    );

    Mat donusum = getRotationMatrix2D(merkez, aci, 1.0);

    Mat sonuc;

    warpAffine(
        sablon,
        sonuc,
        donusum,
        sablon.size(),
        INTER_LINEAR,
        BORDER_CONSTANT,
        Scalar(0)
    );

    return sonuc;
}

vector<int> nmsUygula(
    const Mat& skorHaritasi,
    float esik,
    float nmsEsigi
)
{
    Mat genisletilmis;
    Mat yerelMaksimum;
    Mat esikMaskesi;
    Mat adayMaskesi;

    Mat cekirdek = getStructuringElement(
        MORPH_RECT,
        Size(3, 3)
    );

    dilate(skorHaritasi, genisletilmis, cekirdek);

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
                    Rect(x, y, 70, 70)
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

    return secilenler;
}

void skorHaritasiKaydet(
    const string& dosyaAdi,
    const Mat& skorHaritasi
)
{
    FileStorage fs(
        klasor + dosyaAdi,
        FileStorage::WRITE
    );

    if (fs.isOpened())
    {
        fs << "skor_haritasi" << skorHaritasi;
        fs.release();
    }
    else
    {
        cout << dosyaAdi << " kaydedilemedi!" << endl;
    }
}

void eslesmeGorsellestir(
    const Mat& goruntu,
    const Mat& skorHaritasi,
    float esik,
    const string& dosyaAdi
)
{
    vector<int> secilenler = nmsUygula(
        skorHaritasi,
        esik,
        0.3f
    );

    Mat sonuc = goruntu.clone();

    Mat gri;
    cvtColor(sonuc, gri, COLOR_BGR2GRAY);

    Mat sablonBoyutu(70, 70, CV_8UC1);

    for (int i = 0; i < secilenler.size(); i++)
    {
        int indeks = secilenler[i];

        Point konum(
            0,
            0
        );

        vector<Rect> kutular;
        vector<float> skorlar;

        Mat genisletilmis;
        Mat yerelMaksimum;
        Mat esikMaskesi;
        Mat adayMaskesi;

        Mat cekirdek = getStructuringElement(
            MORPH_RECT,
            Size(3, 3)
        );

        dilate(skorHaritasi, genisletilmis, cekirdek);

        compare(skorHaritasi, genisletilmis, yerelMaksimum, CMP_GE);
        compare(skorHaritasi, Scalar(esik), esikMaskesi, CMP_GE);
        bitwise_and(yerelMaksimum, esikMaskesi, adayMaskesi);

        int sayac = 0;

        for (int y = 0; y < adayMaskesi.rows; y++)
        {
            for (int x = 0; x < adayMaskesi.cols; x++)
            {
                if (adayMaskesi.at<uchar>(y, x) > 0)
                {
                    if (sayac == indeks)
                    {
                        konum = Point(x, y);
                        break;
                    }

                    sayac++;
                }
            }

            if (sayac > indeks)
                break;
        }

        rectangle(
            sonuc,
            Rect(konum.x, konum.y, 70, 70),
            Scalar(0, 255, 0),
            2
        );
    }

    imwrite(klasor + dosyaAdi, sonuc);

    cout << dosyaAdi
        << " kaydedildi. Esik: "
        << esik
        << " | NMS sonucu: "
        << secilenler.size()
        << endl;
}

string cepSiniflandir(
    const Mat& griGoruntu,
    int merkezX,
    int merkezY,
    const Mat& sablonGri
)
{
    int baslangicX = merkezX - 45;
    int baslangicY = merkezY - 45;

    if (baslangicX < 0 ||
        baslangicY < 0 ||
        baslangicX + 90 > griGoruntu.cols ||
        baslangicY + 90 > griGoruntu.rows)
    {
        return "bilinmiyor";
    }

    Rect cepBolgesi(
        baslangicX,
        baslangicY,
        90,
        90
    );

    Mat cep = griGoruntu(cepBolgesi);

    double enIyiSkor = -1.0;
    int enIyiAci = 0;

    for (int aci = -90; aci <= 90; aci += 2)
    {
        Mat donmusSablon = sablonDondur(
            sablonGri,
            aci
        );

        Mat sonuc;

        matchTemplate(
            cep,
            donmusSablon,
            sonuc,
            TM_CCOEFF_NORMED
        );

        double minDeger, maxDeger;
        Point minKonum, maxKonum;

        minMaxLoc(
            sonuc,
            &minDeger,
            &maxDeger,
            &minKonum,
            &maxKonum
        );

        if (maxDeger > enIyiSkor)
        {
            enIyiSkor = maxDeger;
            enIyiAci = aci;
        }
    }

    if (enIyiSkor < 0.35)
        return "bos";

    if (enIyiSkor < 0.60)
        return "kusurlu";

    if (abs(enIyiAci) >= 5)
        return "egik";

    return "dogru";
}

void fiksturAnaliz(
    const Mat& goruntu,
    const Mat& sablonGri,
    const string& fiksturAdi,
    const string beklenen[4][6]
)
{
    Mat gri;

    cvtColor(
        goruntu,
        gri,
        COLOR_BGR2GRAY
    );

    cout << "\n========== "
        << fiksturAdi
        << " ==========\n";

    int dogru = 0;
    int bos = 0;
    int egik = 0;
    int kusurlu = 0;

    Mat gorsel = goruntu.clone();

    for (int satir = 0; satir < 4; satir++)
    {
        for (int sutun = 0; sutun < 6; sutun++)
        {
            string durum = cepSiniflandir(
                gri,
                merkezX[sutun],
                merkezY[satir],
                sablonGri
            );

            cout << "Cep ["
                << satir + 1
                << "]["
                << sutun + 1
                << "] Beklenen: "
                << beklenen[satir][sutun]
                << " | Bulunan: "
                << durum
                << endl;

            if (durum == "dogru")
                dogru++;
            else if (durum == "bos")
                bos++;
            else if (durum == "egik")
                egik++;
            else if (durum == "kusurlu")
                kusurlu++;

            Point merkez(
                merkezX[sutun],
                merkezY[satir]
            );

            Scalar renk;

            if (durum == "dogru")
                renk = Scalar(0, 255, 0);
            else if (durum == "bos")
                renk = Scalar(255, 0, 0);
            else if (durum == "egik")
                renk = Scalar(0, 255, 255);
            else
                renk = Scalar(0, 0, 255);

            rectangle(
                gorsel,
                Point(merkez.x - 45, merkez.y - 45),
                Point(merkez.x + 45, merkez.y + 45),
                renk,
                2
            );

            putText(
                gorsel,
                durum,
                Point(merkez.x - 35, merkez.y - 30),
                FONT_HERSHEY_SIMPLEX,
                0.4,
                renk,
                1
            );
        }
    }

    cout << "\nToplam Sonuclar:\n";
    cout << "Dogru: " << dogru << endl;
    cout << "Bos: " << bos << endl;
    cout << "Egik: " << egik << endl;
    cout << "Kusurlu: " << kusurlu << endl;

    imwrite(
        klasor + fiksturAdi + "_siniflandirma.png",
        gorsel
    );
}

int main()
{
    Mat fiksturA = imread(
        klasor + "fikstur_A.png"
    );

    Mat fiksturB = imread(
        klasor + "fikstur_B.png"
    );

    if (fiksturA.empty() || fiksturB.empty())
    {
        cout << "Goruntuler yuklenemedi!" << endl;
        cout << "Dosya yollarini ve dosya isimlerini kontrol et." << endl;
        return -1;
    }

    cout << "Goruntuler basariyla yuklendi." << endl;

    Mat sablon = sablonOlustur(fiksturA);

    if (sablon.empty())
    {
        cout << "Sablon olusturulamadi!" << endl;
        return -1;
    }

    Mat sablonGri;
    cvtColor(
        sablon,
        sablonGri,
        COLOR_BGR2GRAY
    );

    Mat griA, griB;

    cvtColor(
        fiksturA,
        griA,
        COLOR_BGR2GRAY
    );

    cvtColor(
        fiksturB,
        griB,
        COLOR_BGR2GRAY
    );

    Mat skorHaritasiA;
    Mat skorHaritasiB;

    matchTemplate(
        griA,
        sablonGri,
        skorHaritasiA,
        TM_CCOEFF_NORMED
    );

    matchTemplate(
        griB,
        sablonGri,
        skorHaritasiB,
        TM_CCOEFF_NORMED
    );

    skorHaritasiKaydet(
        "fikstur_A_CCOEFF_NORMED.yml",
        skorHaritasiA
    );

    skorHaritasiKaydet(
        "fikstur_B_CCOEFF_NORMED.yml",
        skorHaritasiB
    );

    cout << "\nFikstur A eslesme sayilari:\n";

    vector<int> A06 = nmsUygula(
        skorHaritasiA,
        0.6f,
        0.3f
    );

    vector<int> A08 = nmsUygula(
        skorHaritasiA,
        0.8f,
        0.3f
    );

    cout << "0.6 esigi: " << A06.size() << endl;
    cout << "0.8 esigi: " << A08.size() << endl;

    cout << "\nFikstur B eslesme sayilari:\n";

    vector<int> B06 = nmsUygula(
        skorHaritasiB,
        0.6f,
        0.3f
    );

    vector<int> B08 = nmsUygula(
        skorHaritasiB,
        0.8f,
        0.3f
    );

    cout << "0.6 esigi: " << B06.size() << endl;
    cout << "0.8 esigi: " << B08.size() << endl;

    eslesmeGorsellestir(
        fiksturA,
        skorHaritasiA,
        0.6f,
        "fikstur_A_eslesme_06.png"
    );

    eslesmeGorsellestir(
        fiksturA,
        skorHaritasiA,
        0.8f,
        "fikstur_A_eslesme_08.png"
    );

    eslesmeGorsellestir(
        fiksturB,
        skorHaritasiB,
        0.6f,
        "fikstur_B_eslesme_06.png"
    );

    eslesmeGorsellestir(
        fiksturB,
        skorHaritasiB,
        0.8f,
        "fikstur_B_eslesme_08.png"
    );

    fiksturAnaliz(
        fiksturA,
        sablonGri,
        "fikstur_A",
        beklenenA
    );

    fiksturAnaliz(
        fiksturB,
        sablonGri,
        "fikstur_B",
        beklenenB
    );

    cout << "\nTum islemler tamamlandi." << endl;

    waitKey(0);

    return 0;
}
