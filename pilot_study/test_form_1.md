# Bilgi Testi — Form 1

Katılımcı kodu: ________ Grup: ____ Uygulama: ☐ Ön test ☐ Son test

Her soru için **tek** bir seçeneği işaretleyin. Bilmiyorsanız tahmin etmek
yerine **E (Bilmiyorum)** seçeneğini işaretleyebilirsiniz. Süre: 8 dakika.

---

## Bölüm 1 — k-means

**K1.** k-means algoritması hangi değeri en küçük yapmaya çalışır?

- A) Kümeler arasındaki en yakın iki gözlemin uzaklığını
- B) Küme içi hata kareleri toplamını (SSE)
- C) Dendrogramdaki en yüksek birleşme noktasını
- D) Küme sayısı K'yı
- E) Bilmiyorum

**K2.** Gözlemler 2, 4, 10, 12, 20, 30 ve başlangıç merkezleri 4 ve 12 olsun.
İlk atamadan sonra yeniden hesaplanan merkezler nedir?

- A) 5,33 ve 20,67
- B) 4 ve 12
- C) 6 ve 21
- D) 3 ve 18
- E) Bilmiyorum

**K3.** k-means neden her zaman yakınsar (durur)?

- A) Her iterasyon SSE'yi yalnızca azaltabildiği için
- B) K önceden seçildiği için
- C) Tam uzaklık matrisini kullandığı için
- D) Merkezler medyan olarak hesaplandığı için
- E) Bilmiyorum

**K4.** Dirsek (elbow) yönteminde neden en küçük SSE'yi veren K seçilmez?

- A) En küçük SSE her zaman K = 1'de elde edildiği için
- B) SSE'nin hesaplanması çok uzun sürdüğü için
- C) K arttıkça SSE her zaman azaldığı için
- D) SSE, K'dan bağımsız olduğu için
- E) Bilmiyorum

**K5.** k-means aykırı değerlere (outlier) neden duyarlıdır?

- A) Merkezler ortalama olarak hesaplandığı için
- B) Manhattan uzaklığı kullandığı için
- C) Kümeleri birleştirerek ilerlediği için
- D) Değişkenleri standartlaştırdığı için
- E) Bilmiyorum

**K6.** k-means genellikle neden farklı başlangıç merkezleriyle birkaç kez
çalıştırılır?

- A) K değerini otomatik bulmak için
- B) Uzaklık matrisini simetrik yapmak için
- C) Dendrogram çizebilmek için
- D) Sonuç başlangıç merkezlerine bağlı olduğu ve yerel minimuma takılabildiği için
- E) Bilmiyorum

---

## Bölüm 2 — Hiyerarşik kümeleme

**H1.** Birleştirici (agglomerative) hiyerarşik kümeleme nasıl başlar?

- A) Tüm gözlemler tek bir kümededir
- B) Her gözlem kendi başına bir kümedir
- C) K adet rastgele merkez seçilir
- D) Gözlemler rastgele iki kümeye ayrılır
- E) Bilmiyorum

**H2.** Tek bağlantı (single linkage) iki küme arasındaki uzaklığı nasıl tanımlar?

- A) İki kümenin en uzak iki gözlemi arasındaki uzaklık
- B) Tüm gözlem çiftlerinin ortalama uzaklığı
- C) İki kümenin en yakın iki gözlemi arasındaki uzaklık
- D) Birleşme sonrası küme içi varyans artışı
- E) Bilmiyorum

**H3.** Ward yöntemi genellikle nasıl kümeler üretir?

- A) Uzun, zincir şeklinde kümeler
- B) Tek bir büyük küme ve çok sayıda tekil gözlem
- C) Rastgele şekilli kümeler
- D) Benzer büyüklükte, küresel kümeler
- E) Bilmiyorum

**H4.** Bir dendrogramda birleşmenin yüksekliği neyi gösterir?

- A) İki kümenin birleştirildiği uzaklığı
- B) Kümedeki gözlem sayısını
- C) Algoritmanın kaçıncı iterasyonda olduğunu
- D) Kümenin merkezini
- E) Bilmiyorum

**H5.** Hiyerarşik kümeleme büyük veri setlerinde neden yavaştır?

- A) K'yı önceden seçmek gerektiği için
- B) Tam uzaklık matrisine ihtiyaç duyduğu için
- C) Her adımda merkezleri yeniden hesapladığı için
- D) Yalnızca kategorik verilerle çalıştığı için
- E) Bilmiyorum

**H6.** Uzaklık matrisinin köşegenindeki değerler nedir?

- A) Bir
- B) Gözlemlerin ortalaması
- C) Sıfır
- D) En büyük uzaklık
- E) Bilmiyorum
