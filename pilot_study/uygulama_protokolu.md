# Uygulama Protokolü (araştırmacı için)

Her katılımcıyla birebir yapılır. Toplam süre ≈ 40 dakika. Her oturumda aynı
cümleleri kullanın; katılımcıya LearnLens hakkında olumlu/olumsuz yorum
yapmayın (beklenti etkisi).

## Oturumdan önce (bir kez)

1. Uygulamayı **çok kullanıcılı modda** başlatın; böylece her katılımcının
   öğrenci modeli ayrı olur ve birbirini etkilemez:

   ```powershell
   $env:LEARNLENS_MULTI_USER = "1"; streamlit run app.py
   ```

2. Gemini kotanızı kontrol edin: bir katılımcı yaklaşık 20–30 API çağrısı
   kullanır. Ücretsiz katmanda günlük sınıra takılmamak için günde en fazla
   birkaç katılımcı planlayın.
3. Yazdırın: her katılımcı için 1 onam formu, 1 Form 1, 1 Form 2, 1 anket.
4. Katılımcı kodlarını ve grupları sırayla atayın (aşağıdaki tablo). Aynı
   sayıda katılımcı her gruba düşsün diye sırayı bozmayın.

| Katılımcı | Grup | LearnLens ile çalışılan konu | Ön test | Son test |
|---|---|---|---|---|
| P01, P05, P09, P13 … | G1 | k-means | Form 1 | Form 2 |
| P02, P06, P10, P14 … | G2 | Hiyerarşik kümeleme | Form 1 | Form 2 |
| P03, P07, P11, P15 … | G3 | k-means | Form 2 | Form 1 |
| P04, P08, P12, P16 … | G4 | Hiyerarşik kümeleme | Form 2 | Form 1 |

Konu sırası herkes için aynıdır: **önce k-means, sonra hiyerarşik kümeleme.**
Hangi konunun LearnLens ile çalışıldığı gruba göre değişir.

## Oturum akışı

### 0. Karşılama ve onam (3 dk)

> "Bu çalışmada iki farklı çalışma yöntemini karşılaştırıyoruz. Test
> sonuçları sizi değil yöntemleri değerlendirmek için. İstediğiniz an
> bırakabilirsiniz."

Onam formunu imzalatın, katılımcı kodunu forma yazın. Onam formunu cevap
formlarından **ayrı** saklayın.

### 1. Ön test (8 dk)

Gruba göre Form 1 veya Form 2'yi verin, "Ön test" kutusunu işaretleyin.

> "Bilmediğiniz soruda tahmin etmek yerine E'yi işaretleyin."

8 dakika sonra formu alın. Cevapları **göstermeyin**.

### 2. Çalışma bölümü 1 — k-means (10 dk)

İlgili materyal: `kmeans_notes.pdf` (2 sayfa) ve `Clustering_Lecture.pptx`
slayt 7–8.

- **LearnLens koşulu (G1, G3):** Uygulamayı yeni bir sekmede açın (adres
  çubuğunda `?learner=` olmadan; uygulama yeni bir kimlik üretir). Üç örnek
  dosyayı (`sample_materials/`) yükleyin. Katılımcıya:

  > "10 dakika boyunca k-means konusunu çalışın. 🎓 Unified Tutor'a soru
  > sorabilir ve 🧠 Adaptive Assessment'ta soru çözebilirsiniz. Cevaplardaki
  > kaynaklara tıklayarak ilgili sayfayı görebilirsiniz."

- **Materyal koşulu (G2, G4):** PDF'i ve sunumu normal görüntüleyicilerde
  açın. Katılımcıya:

  > "10 dakika boyunca k-means konusunu bu materyallerden çalışın. Not
  > alabilirsiniz."

Her iki koşulda da internet araması ve başka yapay zekâ araçları yasaktır.

### 3. Çalışma bölümü 2 — Hiyerarşik kümeleme (10 dk)

İlgili materyal: `Clustering_Lecture.pptx` slayt 4–6 ve
`hierarchical_clustering_lecture.mp4` (≈ 2 dk).

Koşullar yer değiştirir: G1 ve G3 **yalnızca materyalle**, G2 ve G4
**LearnLens ile** çalışır. Aynı yönergeleri konu adını değiştirerek okuyun.
LearnLens koşulunda bölüm 1'deki sekmeyi kullanabilirsiniz.

### 4. Son test (8 dk)

Diğer formu verin (Form 1 → Form 2 veya tersi), "Son test" kutusunu
işaretleyin. Notlar ve ekranlar kapalı olmalı.

### 5. Anket (5 dk)

Anketi verin. Açık uçlu sorularda katılımcıyı yönlendirmeyin.

### 6. Kapanış (1 dk)

Teşekkür edin. İsterse doğru cevapları şimdi gösterebilirsiniz. Diğer
katılımcılarla soruları paylaşmamasını rica edin.

## Oturum sırasında not alın

`notes` sütunu için: teknik sorunlar (hata mesajı, kota, yavaşlık),
katılımcının takıldığı yerler, uygulamanın verdiği yanlış veya kaynaksız
cevaplar. Bunlar sayılar kadar değerlidir.

## Oturumdan sonra

Cevapları `pilot_study/data/responses.csv` dosyasına girin (şablon:
`responses_template.csv`, açıklama: `README.md`). İsim yazmayın. Sonra
analizi çalıştırın:

```powershell
python pilot_study/analyze.py
```
