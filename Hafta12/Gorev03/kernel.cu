
#include <opencv2/opencv.hpp>
#include <iostream>
#include <string>
#include <chrono>
#include <cmath>

using namespace cv;
using namespace std;
using namespace std::chrono;

const string klasor = "C:/Users/USER/Desktop/GoruntuIsleme/Hafta12/Gorev02/";

Mat my_ssd(const Mat& goruntu, const Mat& sablon)
{
    int sonucSatir = goruntu.rows - sablon.rows + 1;
    int sonucSutun = goruntu.cols - sablon.cols + 1;

    Mat sonuc(sonucSatir, sonucSutun, CV_32F);

    double sablonKareToplam = 0.0;

    for (int y = 0; y < sablon.rows; y++)
    {
        for (int x = 0; x < sablon.cols; x++)
        {
            double deger = sablon.at<uchar>(y, x);
            sablonKareToplam += deger * deger;
        }
    }

    parallel_for_(Range(0, sonucSatir), [&](const Range& aralik)
        {
            for (int y = aralik.start; y < aralik.end; y++)
            {
                for (int x = 0; x < sonucSutun; x++)
                {
                    double toplam = 0.0;

                    for (int ty = 0; ty < sablon.rows; ty++)
                    {
                        const uchar* goruntuSatir = goruntu.ptr<uchar>(y + ty);
                        const uchar* sablonSatir = sablon.ptr<uchar>(ty);

                        for (int tx = 0; tx < sablon.cols; tx++)
                        {
                            double fark =
                                static_cast<double>(goruntuSatir[x + tx]) -
                                static_cast<double>(sablonSatir[tx]);

                            toplam += fark * fark;
                        }
                    }

                    sonuc.at<float>(y, x) = static_cast<float>(toplam);
                }
            }
        });

    return sonuc;
}

Mat my_ncc(const Mat& goruntu, const Mat& sablon)
{
    int sonucSatir = goruntu.rows - sablon.rows + 1;
    int sonucSutun = goruntu.cols - sablon.cols + 1;

    Mat sonuc(sonucSatir, sonucSutun, CV_32F);

    int pikselSayisi = sablon.rows * sablon.cols;

    double sablonToplam = 0.0;
    double sablonKareToplam = 0.0;

    for (int y = 0; y < sablon.rows; y++)
    {
        for (int x = 0; x < sablon.cols; x++)
        {
            double deger = sablon.at<uchar>(y, x);

            sablonToplam += deger;
            sablonKareToplam += deger * deger;
        }
    }

    double sablonVaryansToplami =
        sablonKareToplam -
        (sablonToplam * sablonToplam / pikselSayisi);

    parallel_for_(Range(0, sonucSatir), [&](const Range& aralik)
        {
            for (int y = aralik.start; y < aralik.end; y++)
            {
                for (int x = 0; x < sonucSutun; x++)
                {
                    double goruntuToplam = 0.0;
                    double goruntuKareToplam = 0.0;
                    double carpimToplam = 0.0;

                    for (int ty = 0; ty < sablon.rows; ty++)
                    {
                        const uchar* goruntuSatir = goruntu.ptr<uchar>(y + ty);
                        const uchar* sablonSatir = sablon.ptr<uchar>(ty);

                        for (int tx = 0; tx < sablon.cols; tx++)
                        {
                            double g = goruntuSatir[x + tx];
                            double s = sablonSatir[tx];

                            goruntuToplam += g;
                            goruntuKareToplam += g * g;
                            carpimToplam += g * s;
                        }
                    }

                    double pay =
                        carpimToplam -
                        (goruntuToplam * sablonToplam / pikselSayisi);

                    double goruntuVaryansToplami =
                        goruntuKareToplam -
                        (goruntuToplam * goruntuToplam / pikselSayisi);

                    double payda =
                        sqrt(max(0.0, sablonVaryansToplami) *
                            max(0.0, goruntuVaryansToplami));

                    double deger = 0.0;

                    if (payda > 1e-10)
                    {
                        deger = pay / payda;
                    }

                    deger = max(-1.0, min(1.0, deger));

                    sonuc.at<float>(y, x) = static_cast<float>(deger);
                }
            }
        });

    return sonuc;
}

void farkHesapla(
    const Mat& benimSonucum,
    const Mat& opencvSonucu,
    const string& yontem
)
{
    Mat fark;

    absdiff(
        benimSonucum,
        opencvSonucu,
        fark
    );

    double maksimumFark;
    double ortalamaFark;

    minMaxLoc(
        fark,
        nullptr,
        &maksimumFark
    );

    Scalar ortalama = mean(fark);
    ortalamaFark = ortalama[0];

    cout << "\n" << yontem << " piksel farki:" << endl;
    cout << "Maksimum fark: " << maksimumFark << endl;
    cout << "Ortalama fark: " << ortalamaFark << endl;

    Mat farkGorsel;

    normalize(
        fark,
        farkGorsel,
        0,
        255,
        NORM_MINMAX
    );

    farkGorsel.convertTo(
        farkGorsel,
        CV_8U
    );

    imwrite(
        klasor + yontem + "_piksel_farki.png",
        farkGorsel
    );
}

void sonucGorseliOlustur(
    const Mat& goruntu,
    const Mat& skorHaritasi,
    const string& dosyaAdi,
    bool sqdiff
)
{
    double minDeger, maxDeger;
    Point minKonum, maxKonum;

    minMaxLoc(
        skorHaritasi,
        &minDeger,
        &maxDeger,
        &minKonum,
        &maxKonum
    );

    Point enIyiKonum = sqdiff ? minKonum : maxKonum;

    Mat sonuc = goruntu.clone();

    rectangle(
        sonuc,
        Rect(
            enIyiKonum.x,
            enIyiKonum.y,
            70,
            70
        ),
        Scalar(0, 255, 0),
        3
    );

    putText(
        sonuc,
        sqdiff ? "SSD Best Match" : "NCC Best Match",
        Point(enIyiKonum.x, enIyiKonum.y - 10),
        FONT_HERSHEY_SIMPLEX,
        0.7,
        Scalar(0, 255, 0),
        2
    );

    imwrite(
        klasor + dosyaAdi,
        sonuc
    );

    cout << "\n" << dosyaAdi << endl;
    cout << "En iyi konum: "
        << enIyiKonum
        << endl;

    cout << "En iyi skor: "
        << (sqdiff ? minDeger : maxDeger)
        << endl;
}

void skorHaritasiKaydet(
    const string& dosyaAdi,
    const Mat& skorHaritasi
)
{
    Mat gorsel;

    normalize(
        skorHaritasi,
        gorsel,
        0,
        255,
        NORM_MINMAX
    );

    gorsel.convertTo(
        gorsel,
        CV_8U
    );

    imwrite(
        klasor + dosyaAdi,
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
        return -1;
    }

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

    Rect sablonBolgesi(
        65,
        65,
        70,
        70
    );

    Mat sablon = griA(sablonBolgesi).clone();

    cout << "Sablon boyutu: "
        << sablon.cols << "x" << sablon.rows
        << endl;

    Mat benimSSD;
    Mat benimNCC;

    Mat opencvSSD;
    Mat opencvNCC;

    cout << "\nMy SSD hesaplanıyor..." << endl;

    auto baslangic = high_resolution_clock::now();

    benimSSD = my_ssd(
        griB,
        sablon
    );

    auto bitis = high_resolution_clock::now();

    double ssdSure = duration<double, milli>(
        bitis - baslangic
    ).count();

    cout << "My SSD suresi: "
        << ssdSure << " ms"
        << endl;

    cout << "\nOpenCV TM_SQDIFF hesaplanıyor..." << endl;

    baslangic = high_resolution_clock::now();

    matchTemplate(
        griB,
        sablon,
        opencvSSD,
        TM_SQDIFF
    );

    bitis = high_resolution_clock::now();

    double opencvSSDSure = duration<double, milli>(
        bitis - baslangic
    ).count();

    cout << "OpenCV SSD suresi: "
        << opencvSSDSure << " ms"
        << endl;

    cout << "\nMy NCC hesaplanıyor..." << endl;

    baslangic = high_resolution_clock::now();

    benimNCC = my_ncc(
        griB,
        sablon
    );

    bitis = high_resolution_clock::now();

    double nccSure = duration<double, milli>(
        bitis - baslangic
    ).count();

    cout << "My NCC suresi: "
        << nccSure << " ms"
        << endl;

    cout << "\nOpenCV TM_CCOEFF_NORMED hesaplanıyor..." << endl;

    baslangic = high_resolution_clock::now();

    matchTemplate(
        griB,
        sablon,
        opencvNCC,
        TM_CCOEFF_NORMED
    );

    bitis = high_resolution_clock::now();

    double opencvNCCSure = duration<double, milli>(
        bitis - baslangic
    ).count();

    cout << "OpenCV NCC suresi: "
        << opencvNCCSure << " ms"
        << endl;

    farkHesapla(
        benimSSD,
        opencvSSD,
        "SSD"
    );

    farkHesapla(
        benimNCC,
        opencvNCC,
        "NCC"
    );

    cout << "\n========== SURE KARSILASTIRMASI ==========" << endl;

    cout << "My SSD: "
        << ssdSure << " ms"
        << endl;

    cout << "OpenCV TM_SQDIFF: "
        << opencvSSDSure << " ms"
        << endl;

    cout << "My NCC: "
        << nccSure << " ms"
        << endl;

    cout << "OpenCV TM_CCOEFF_NORMED: "
        << opencvNCCSure << " ms"
        << endl;

    sonucGorseliOlustur(
        fiksturB,
        benimSSD,
        "fikstur_B_my_ssd.png",
        true
    );

    sonucGorseliOlustur(
        fiksturB,
        opencvSSD,
        "fikstur_B_opencv_ssd.png",
        true
    );

    sonucGorseliOlustur(
        fiksturB,
        benimNCC,
        "fikstur_B_my_ncc.png",
        false
    );

    sonucGorseliOlustur(
        fiksturB,
        opencvNCC,
        "fikstur_B_opencv_ncc.png",
        false
    );

    skorHaritasiKaydet(
        "fikstur_B_my_ssd_harita.png",
        benimSSD
    );

    skorHaritasiKaydet(
        "fikstur_B_my_ncc_harita.png",
        benimNCC
    );

    cout << "\nTum islemler tamamlandi." << endl;

    waitKey(0);

    return 0;
}
