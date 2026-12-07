# SkillLens: NLP sunumu konuşma notları ve soru-cevap provası

> Bu dosya yalnızca senin hazırlığın için; teslim edilmeyecek. Notları ezberleme; kendi cümlelerinle,
> doğal konuş. Toplam süre hedefi: yaklaşık 10–12 dakika sunum + 5 dakika Colab demosu.

---

## Bölüm A: Slayt slayt ne söyleyeceğin

### 1. Kapak: "SkillLens"
- "Merhaba, ben Rabia Demir. Projem SkillLens: iş ilanlarından beceri ve bilgi gereksinimlerini
  çıkaran derin öğrenme modellerini karşılaştırdım ve bunu bir uygulamada kullandım."
- "Ana soru: bir iş ilanı gerçekte ne istiyor, ve bunu hangi model en iyi buluyor?"

### 2. "One job ad, one CV" (Ayşe'nin hikâyesi)
- "Ayşe yeni mezun bir yazılımcı. Bir ilan okuyor ve şunu soruyor: hangi araçlar lazım, hangi işleri
  yapabilmeliyim, bende ne var, önce ne öğrenmeliyim?"
- "Sorun: aynı gereksinim farklı kelimelerle yazılıyor. Postgres, PostgreSQL, relational databases…
  Anahtar kelime aramak yetmiyor."

### 3. "The task: two kinds of requirements"
- Örnek cümleyi göster: "turuncu olan **Skill**, yani yapılacak iş; mavi olan **Knowledge**, yani araç
  veya teknoloji."
- "Her kelimeye B, I ya da O etiketi veriyoruz: başlangıç, devam, dışarıda."
- "İki tür bazen aynı kelimede çakışıyor, o yüzden her modelin iki ayrı çıkışı var."
- "Bir beceri ancak sınırları ve türü tam tutarsa doğru sayılıyor. Yarım yakalamak puan almıyor."

### 4. "Data: SkillSpan"
- "SkillSpan veri setini kullandım: NAACL 2022'de yayımlanmış, İngilizce iş ilanları."
- "Hazır train, validation ve test ayrımı var. Test setine yalnızca en sonda, bir kez dokundum."

### 5. "The benchmark pipeline" (diyagram)
- Soldan sağa anlat: "Veri iki etiket katmanına dönüşüyor → beş model eğitiliyor → hepsi aynı kodla
  değerlendiriliyor → en iyisi uygulamada kullanılıyor."
- "Önemli nokta: tüm modeller aynı veri, aynı etiket yapısı ve aynı ölçüyle karşılaştırıldı; yani adil."

### 6. "Five taggers, three adaptation ideas"
- **BiLSTM:** "Cümleyi iki yönden okuyan, sıfırdan eğittiğim küçük bir ağ."
- **BiLSTM + CRF:** "Harf bilgisi ve etiketleri birlikte seçen bir katman ekledim; BiLSTM'e haksızlık
  etmemek için."
- **DistilBERT, tam fine-tuning:** "Dili önceden öğrenmiş bir transformer; tüm ağırlıklarını kendi
  görevime uyarladım."
- **LoRA:** "Modeli dondurdum, yalnızca küçük ek matrisleri eğittim; ağırlıkların %0,46'sı."
- **Pruning:** "Eğitilmiş modelin en küçük ağırlıklarını sıfırlayıp ne kadar dayandığına baktım."

### 7. "Who reads the ad best?"
- "DistilBERT 0,530 F1 ile en iyisi; BiLSTM 0,400. LoRA 0,487."
- "Hız tarafında BiLSTM daha hızlı (2,2 ms'ye karşı 6,2 ms), ama ikisi de bir uygulama için yeterince hızlı."
- "Her modelde en zor kısım Skill ifadeleri, çünkü uzun ve sınırları belirsiz."

### 8. "Inside the predictions" (confusion matrix ve ROC)
- "Token doğruluğu %95 civarında, ama bu yanıltıcı; kelimelerin çoğu zaten 'O'."
- "Confusion matrix'te en sık hata, beceri olan kelimeyi 'O' sanmak; yani model gereksinimin bir
  kısmını kaçırıyor, B ile I'yı pek karıştırmıyor."
- "ROC/AUC değerleri 0,95–0,99. Farklar düşük yanlış-pozitif bölgesinde görünüyor; orada DistilBERT öne
  çıkıyor."

### 9. "LoRA: %0,46 of the weights"
- "LoRA, ağırlıkların yalnızca %0,46'sını eğitti ve tam fine-tuning başarısının yaklaşık %92'sine
  ulaştı."
- "GPU belleği 1.956 MiB'den 1.356 MiB'ye indi. Göreve özel kısım yalnızca yaklaşık 1,2 MB."
- "Eğitim süresi neredeyse aynı, çünkü veri yine modelin tamamından geçiyor. LoRA'nın asıl kazancı
  bellek ve depolama."

### 10. "Pruning"
- "%30 budama neredeyse hiç kayıp vermiyor (0,530 → 0,524)."
- "%50'de 0,474, %70'te 0,258, %90'da model çalışmıyor."
- "İlginç olan: %70'te Skill çıkışı tamamen çöküyor, Knowledge kısmen ayakta. Uzun ifadeler modelin
  daha fazlasına ihtiyaç duyuyor."

### 11. "Is it luck? Seeds and 5-fold CV"
- "Sonuçlar şans mı diye iki şey yaptım: 3 farklı seed ve 5-fold cross-validation."
- "Her fold'da DistilBERT BiLSTM'den açıkça iyi; sıralama hiç değişmiyor." (CV ortalamalarını
  slayttaki tablodan oku.)

### 12. "Where the best model still fails"
- "DistilBERT'in hatalarının %39'u sınır hatası: doğru gereksinimi buluyor ama erken bitiriyor."
- Örnekleri oku: "'across multiple environments' kısmını kaçırıyor."

### 13. "Compared with published SkillSpan results"
- "Makaledeki BERT-base 57,7, JobBERT 59,2; benim DistilBERT'im 53,8."
- "Birebir karşılaştırılamaz: onların test setinde yayımlanmamış bir kaynak var, modelleri daha büyük
  ve iş ilanı metniyle ek ön-eğitim almış. Aradaki birkaç puanlık fark bu farklarla uyumlu."

### 14. "Back to Ayşe" (uygulama)
- "En iyi modeli SkillLens uygulamasında kullandım: CV taranıyor, ilanlar eşleşiyor, eksikler için
  önkoşullu bir yol haritası çıkıyor."
- "Uygulamada bir bulgu daha çıktı: modelin bulduğu ifadelerin %90'ı 66 becerilik sözlükte yok. Yani
  uygulamadaki darboğaz model değil, beceri sözlüğü."

### 15. "Live demo on Google Colab"
- "Şimdi kodu Colab'da çalıştıracağım." (Demo bölümüne geç.)

### 16. "What we learned"
- Dört araştırma sorusunun kısa cevabını söyle, sonra sınırlamaları: "Skill sınırları hâlâ zor, tek bir
  laptop GPU'su kullandım, LoRA'yı tek seed ile çalıştırdım, pruning sonrası yeniden eğitim yapmadım."
- "Teşekkürler, sorularınızı alabilirim."

---

## Bölüm B: Colab demosu (5 dakika)

**Sunumdan önce** notebook'u bir kez baştan sona çalıştır. Sunumda hücreleri yeniden çalıştırmak
yerine çıktıları göster; eğitim zaman alır.

1. **Kurulum hücresi:** "Repoyu klonluyor, kütüphaneleri kuruyor; GPU T4."
2. **Veri hücresi:** "SkillSpan yükleniyor; örnek cümlede her kelimenin Skill ve Knowledge etiketi var."
3. **Eğitim hücreleri:** "BiLSTM, DistilBERT ve LoRA eğitiliyor. LoRA hücresinin çıktısında eğitilen
   parametre sayısını göster: 299.526'ya karşı 65 milyon."
4. **Test tablosu:** "Precision, recall, F1 ve gecikme."
5. **Grafikler:** Confusion matrix, ROC ve pruning.
6. **Cross-validation:** "5 fold'un sonuçları ve grafiği."
7. **Demo hücresi:** "Model yeni bir ilanı okuyor; Skill ve Knowledge ifadelerini çıkarıyor." En etkileyici
   an bu, sona sakla.

---

## Bölüm C: Hocanın sorabileceği sorular ve kısa cevaplar

**1. Neden BiLSTM ve DistilBERT'i seçtin?**
İki farklı aileyi karşılaştırmak için: sıfırdan eğitilen klasik bir sıralı model ile önceden eğitilmiş
bir transformer. DistilBERT, BERT'in daha küçük ve hızlı hali; 4 GB'lık GPU'mda çalışabiliyordu.

**2. Fine-tuning ile LoRA arasındaki fark ne?**
Fine-tuning modelin tüm ağırlıklarını günceller. LoRA ağırlıkları dondurur, attention katmanlarına
küçük iki matris (B ve A) ekler ve yalnızca onları eğitir: ΔW = (α/r)·B·A. Bizde rank r=8, α=16.

**3. LoRA neden tam fine-tuning'den biraz düşük?**
Daha az parametreyle öğreniyor; özellikle Knowledge'ta kaybediyor (0,550'ye karşı 0,621). Teknik
isimleri tanımak alt katmanlardaki temsilleri değiştirmeyi gerektiriyor olabilir; bunu ayrıca test
etmedim.

**4. LoRA neden eğitimi hızlandırmadı?**
Veri yine modelin tamamından geçiyor (ileri ve geri yayılım). Kazanç bellekte (optimizer durumu yok) ve
depolamada (göreve özel kısım 1,2 MB).

**5. Pruning'de neden yeniden eğitim yapmadın?**
Modelin budamaya ne kadar dayanıklı olduğunu görmek istedim. Yeniden eğitim genelde kaybı azaltır; bunu
sınırlama ve gelecek çalışma olarak yazdım. Ayrıca budama yapılandırılmamış (unstructured), yani hız
kazancı için özel seyrek hesaplama gerekir.

**6. Entity-level F1 neden 0,5 civarında? Düşük değil mi?**
Bir beceri ancak başı, sonu ve türü tam tutarsa doğru sayılıyor; yarım yakalama puan almıyor. Skill
ifadeleri uzun ve sınırları belirsiz. Makaledeki daha büyük modeller de 0,58–0,63 arasında.

**7. Token accuracy %95, F1 0,53; neden bu kadar farklı?**
Kelimelerin çok büyük kısmı "O". Hepsine "O" deyince bile doğruluk yüksek çıkar. Bu yüzden ana ölçü F1.

**8. ROC eğrisini bir etiketleme görevinde nasıl çizdin?**
Her kelime için modelin O, B ve I olasılıkları var. Her etiket için "bu etiket mi, değil mi" (one-vs-rest)
diye ROC çizdim ve AUC hesapladım.

**9. Cross-validation'ı nasıl yaptın? Test setini kullandın mı?**
Train ve validation birleştirildi (7.974 cümle), 5 parçaya bölündü. Her seferinde 4 parçayla eğitip
1 parçada ölçtüm. Epoch sayısı sabitti, son epoch alındı; ayrılan parça model seçiminde kullanılmadı.
Test setine CV'de hiç dokunulmadı.

**10. CV puanları neden test puanından yüksek?**
CV'de model daha fazla veriyle eğitiliyor (6.379'a karşı 4.800 cümle). Ayrıca test seti biraz farklı
ilanlar içeriyor. Önemli olan sıralamanın değişmemesi.

**11. Neden iki çıkış (head) var?**
Skill ve Knowledge aynı kelimede çakışabiliyor; train setinde 97 cümlede bu var. Tek bir etiket dizisi bu
bilgiyi kaybederdi.

**12. Alt kelime (subword) sorunu nasıl çözüldü?**
DistilBERT kelimeleri parçalara bölüyor. Etiketi yalnızca her kelimenin ilk parçasına koydum; diğer
parçalar kayıp hesabına girmiyor. Tahminleri de ilk parçadan kelimeye geri taşıdım.

**13. Sonuçların şans olmadığını nasıl biliyorsun?**
3 farklı seed'de ve 5 CV fold'unun hepsinde DistilBERT BiLSTM'den açıkça iyi. Seed'ler arası oynama
yaklaşık ±0,01; modeller arası fark yaklaşık 0,14.

**14. Makaledeki sonuçlarla neden birebir karşılaştıramıyorsun?**
Onların test setinde lisans nedeniyle yayımlanmayan BIG kaynağı var; modelleri daha büyük (BERT-base
yaklaşık 110M, XLM-R large yaklaşık 560M) ve iş ilanı metniyle ek ön-eğitim almış.

**15. Uygulamada model ne işe yarıyor?**
İlanı okuyup gereksinimleri çıkarıyor; bunlar CV ve quiz kanıtıyla karşılaştırılıyor, eksikler önkoşullu
bir yol haritasına dönüşüyor. Bulgu: modelin ifadelerinin %90'ı beceri sözlüğünde yok; yani
uygulamadaki sınır sözlük.

**16. Yapay zekâ araçlarını kullandın mı?**
Evet. Hocamın izniyle; raporun sonunda "Use of AI tools" bölümünde açıkça yazdım. Deneyler benim
bilgisayarımda çalıştırıldı, tüm sayılar ölçülen dosyalardan geliyor.

---

## Bölüm D: Son kontrol listesi (sunum günü)
- [ ] Colab notebook bir kez baştan sona çalıştı, çıktılar duruyor.
- [ ] Sunum PDF'i açık.
- [ ] VS Code'da şu dosyalar açık: `core/distilbert.py`, `core/bilstm.py`, `scripts/train_distilbert.py`
      (LoRA kısmı), `core/metrics.py`, `core/data.py` (`cv_split`).
- [ ] Rapordaki dört araştırma sorusunu (RQ1–RQ4) ve kısa cevaplarını biliyorsun.
