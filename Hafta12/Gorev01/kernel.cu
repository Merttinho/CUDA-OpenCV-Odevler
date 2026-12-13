
#include <iostream>
#include <opencv2/opencv.hpp>
#include <vector>
#include <string>

using namespace std;
using namespace cv;

int main()
{
    string anaYol = "C:/Users/USER/Desktop/GoruntuIsleme/Hafta12/Gorev01/fikstur_A.png";
    string sablonYol = "C:/Users/USER/Desktop/GoruntuIsleme/Hafta12/Gorev01/sablon_parca.png";

    Mat anaGoruntu = imread(anaYol);
    Mat sablon = imread(sablonYol);

    if (anaGoruntu.empty() || sablon.empty())
    {
        cout << "Goruntuler yuklenemedi!" << endl;
        return -1;
    }

    if (sablon.cols > anaGoruntu.cols || sablon.rows > anaGoruntu.rows)
    {
        cout << "Sablon ana goruntuden buyuk olamaz!" << endl;
        return -1;
    }

    vector<int> yontemler = {
        TM_SQDIFF,
        TM_SQDIFF_NORMED,
        TM_CCORR,
        TM_CCORR_NORMED,
        TM_CCOEFF,
        TM_CCOEFF_NORMED
    };

    vector<string> isimler = {
        "TM_SQDIFF",
        "TM_SQDIFF_NORMED",
        "TM_CCORR",
        "TM_CCORR_NORMED",
        "TM_CCOEFF",
        "TM_CCOEFF_NORMED"
    };

    vector<Mat> skorHaritalari;

    int w = sablon.cols;
    int h = sablon.rows;

    for (int i = 0; i < yontemler.size(); i++)
    {
        Mat sonuc;

        matchTemplate(anaGoruntu, sablon, sonuc, yontemler[i]);
        if (yontemler[i] == TM_CCOEFF_NORMED)
        {
            imwrite(
                "C:/Users/USER/Desktop/GoruntuIsleme/Hafta11/Gorev01/CCOEFF_NORMED_Skor_Haritasi.jpg",
                sonuc
            );
        }

        double minVal, maxVal;
        Point minLoc, maxLoc;

        minMaxLoc(sonuc, &minVal, &maxVal, &minLoc, &maxLoc);

        Point enIyiKonum;
        double enIyiSkor;

        if (yontemler[i] == TM_SQDIFF ||
            yontemler[i] == TM_SQDIFF_NORMED)
        {
            enIyiKonum = minLoc;
            enIyiSkor = minVal;
        }
        else
        {
            enIyiKonum = maxLoc;
            enIyiSkor = maxVal;
        }

        Mat isaretli = anaGoruntu.clone();

        rectangle(
            isaretli,
            enIyiKonum,
            Point(enIyiKonum.x + w, enIyiKonum.y + h),
            Scalar(0, 255, 0),
            3
        );

        Mat normalizeSonuc;
        normalize(sonuc, normalizeSonuc, 0, 255, NORM_MINMAX);
        normalizeSonuc.convertTo(normalizeSonuc, CV_8U);

        if (yontemler[i] == TM_SQDIFF ||
            yontemler[i] == TM_SQDIFF_NORMED)
        {
            normalizeSonuc = 255 - normalizeSonuc;
        }

        Mat renkliSonuc;
        applyColorMap(normalizeSonuc, renkliSonuc, COLORMAP_JET);

        circle(renkliSonuc, enIyiKonum, 8, Scalar(255, 255, 255), 2);

        resize(renkliSonuc, renkliSonuc, Size(400, 300));

        putText(
            renkliSonuc,
            isimler[i],
            Point(10, 25),
            FONT_HERSHEY_SIMPLEX,
            0.6,
            Scalar(255, 255, 255),
            2
        );

        skorHaritalari.push_back(renkliSonuc);

        cout << isimler[i] << endl;
        cout << "En iyi konum: " << enIyiKonum << endl;
        cout << "En iyi skor: " << enIyiSkor << endl;
        cout << "--------------------------" << endl;

        imshow(isimler[i] + " - Bulunan Parca", isaretli);
    }

    Mat ustSatir, altSatir, birlesik;

    hconcat(
        vector<Mat>(skorHaritalari.begin(), skorHaritalari.begin() + 3),
        ustSatir
    );

    hconcat(
        vector<Mat>(skorHaritalari.begin() + 3, skorHaritalari.end()),
        altSatir
    );

    vconcat(ustSatir, altSatir, birlesik);

    imshow("Alti Yontemin Skor Haritalari", birlesik);

    imwrite("Altı_Yontem_Skor_Haritalari.png", birlesik);

    waitKey(0);

    destroyAllWindows();

    return 0;
}
