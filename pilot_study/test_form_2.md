# Bilgi Testi — Form 2

Katılımcı kodu: ________ Grup: ____ Uygulama: ☐ Ön test ☐ Son test

Her soru için **tek** bir seçeneği işaretleyin. Bilmiyorsanız tahmin etmek
yerine **E (Bilmiyorum)** seçeneğini işaretleyebilirsiniz. Süre: 8 dakika.

---

## Bölüm 1 — k-means

**K1.** k-means'in her iterasyonunda bir küme merkezi nasıl yeniden hesaplanır?

- A) Kümeye atanan gözlemlerin ortalaması olarak
- B) Kümedeki en uzak gözlem olarak
- C) Kümeye atanan gözlemlerin medyanı olarak
- D) Rastgele yeni bir gözlem seçilerek
- E) Bilmiyorum

**K2.** Gözlemler 2, 4, 10, 12, 20, 30 ve başlangıç merkezleri 4 ve 12 olsun.
Algoritma durduğunda kümeler hangileridir?

- A) {2, 4} ve {10, 12, 20, 30}
- B) {2, 4, 10, 12} ve {20, 30}
- C) {2, 4, 10} ve {12, 20, 30}
- D) {2} ve {4, 10, 12, 20, 30}
- E) Bilmiyorum

**K3.** k-means her zaman en iyi (global) çözümü bulur mu?

- A) Evet, SSE her iterasyonda azaldığı için
- B) Hayır, yerel bir minimuma yakınsayabilir
- C) Evet, ancak yalnızca K = 2 için
- D) Hayır, çünkü hiçbir zaman yakınsamaz
- E) Bilmiyorum

**K4.** Dirsek (elbow) yönteminde ne çizilir ve K nasıl seçilir?

- A) Uzaklık matrisi çizilir; köşegen seçilir
- B) Dendrogram çizilir; en yüksek birleşme seçilir
- C) Gözlem sayısına karşı K çizilir; en büyük K seçilir
- D) K'ya karşı SSE çizilir; bir küme daha eklemenin SSE'yi az düşürdüğü nokta seçilir
- E) Bilmiyorum

**K5.** k-means kümelerin şekli hakkında ne varsayar?

- A) Kümelerin uzun ve zincir şeklinde olduğunu
- B) Kümelerin iç içe geçmiş halkalar olduğunu
- C) Kümelerin yaklaşık küresel ve benzer büyüklükte olduğunu
- D) Hiçbir varsayımda bulunmaz
- E) Bilmiyorum

**K6.** k-means++ ne için kullanılır?

- A) Başlangıç merkezlerini seçmek için
- B) K'yı otomatik belirlemek için
- C) Aykırı değerleri silmek için
- D) Dendrogramı kesmek için
- E) Bilmiyorum

---

## Bölüm 2 — Hiyerarşik kümeleme

**H1.** Birleştirici hiyerarşik kümeleme ne zaman durur?

- A) K küme oluştuğunda
- B) Merkezler değişmediğinde
- C) Tek bir küme kaldığında
- D) Uzaklık matrisi sıfırlandığında
- E) Bilmiyorum

**H2.** Tam bağlantı (complete linkage) iki küme arasındaki uzaklığı nasıl tanımlar?

- A) İki kümenin en uzak iki gözlemi arasındaki uzaklık
- B) İki kümenin en yakın iki gözlemi arasındaki uzaklık
- C) Küme merkezleri arasındaki uzaklık
- D) Birleşme sonrası küme içi varyans artışı
- E) Bilmiyorum

**H3.** Tek bağlantı (single linkage) hangi tür kümeler oluşturabilir?

- A) Benzer çapta, kompakt kümeler
- B) Uzun, zincir şeklinde kümeler
- C) Her zaman eşit büyüklükte kümeler
- D) Yalnızca küresel kümeler
- E) Bilmiyorum

**H4.** Bir dendrogramdan kümeler nasıl elde edilir?

- A) En alttaki yaprak sayısı kadar küme alınır
- B) Dendrogramdaki en uzun dal silinir
- C) Her birleşme ayrı bir küme sayılır
- D) Dendrogram belirli bir yükseklikten kesilir
- E) Bilmiyorum

**H5.** Hiyerarşik kümeleme ile k-means'i birleştiren yaygın uygulama hangisidir?

- A) Önce k-means, sonra sonuçlara dendrogram çizmek
- B) Bir örneklem üzerinde hiyerarşik kümeleme ile K'yı seçip tüm veride k-means çalıştırmak
- C) İki algoritmayı aynı anda çalıştırıp ortalamasını almak
- D) k-means merkezlerini uzaklık matrisinin köşegenine yazmak
- E) Bilmiyorum

**H6.** Uzaklık matrisinin neden yalnızca bir üçgeninin saklanması yeterlidir?

- A) Köşegen her zaman bir olduğu için
- B) Matris simetrik olduğu için: d(i,j) = d(j,i)
- C) Üçgenin diğer yarısı her zaman sıfır olduğu için
- D) Hiyerarşik kümeleme yalnızca komşu gözlemleri kullandığı için
- E) Bilmiyorum
