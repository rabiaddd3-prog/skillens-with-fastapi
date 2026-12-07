# SkillLens: NLP sunumu konuşma notları ve soru-cevap provası

> Bu dosya yalnızca senin hazırlığın için; teslim edilmeyecek. Notları ezberleme; kendi cümlelerinle,
> doğal konuş. Toplam süre hedefi: yaklaşık 14–15 dakika sunum (uygulama turu ~4 dk, modeller ~5 dk, sonuçlar ~5 dk) + 5 dakika Colab demosu.

---

## Bölüm A: Slayt slayt ne söyleyeceğin

Sunum beş perdeden oluşuyor: **soru → uygulama turu → modellerin içi → sonuçlar → demo**. Önce
uygulamayı adım adım gösterip dinleyicinin "ne işe yarıyor" sorusunu cevaplıyorsun; sonra "bunu
yapan modeller nasıl çalışıyor" kısmında hâkimiyetini gösteriyorsun. Ağır tablolar sondaki
**Backup** slaytlarında; hoca sorarsa oraya atla.

### Perde 1: Soru

#### 1. Kapak: "SkillLens"
- "Merhaba, ben Rabia Demir. Projem SkillLens: bir iş ilanının gerçekte ne istediğini bulan derin
  öğrenme modellerini karşılaştırdım ve en iyisini bir kariyer uygulamasında kullandım."

#### 2. "One job ad, one CV" (Ayşe'nin hikâyesi)
- "Ayşe yeni mezun bir yazılımcı. Bir ilan okuyor: hangi araçlar lazım, hangi işleri yapabilmeliyim,
  bende ne var, önce ne öğrenmeliyim?"
- "Sorun: aynı gereksinim farklı kelimelerle yazılıyor. Anahtar kelime aramak yetmiyor; metni
  anlayan bir model gerekiyor."

#### 3. "The NLP task: two kinds of requirements"
- Örnek cümleyi göster: "turuncu satır **Skill**, yani yapılacak iş: *working on a cloud-based
  application*. Mavi satır **Knowledge**, yani araç: *Docker*."
- "Her kelimeye B, I ya da O veriyorum: başlangıç, devam, dışarıda. Buna **sequence labelling**
  deniyor; NER ile aynı görev ailesi."
- "İki tür bazen aynı kelimede çakışıyor, bu yüzden iki etiket katmanı ve iki çıkış var."
- "Bir ifade ancak iki sınırı ve türü tam tutarsa doğru sayılıyor."

### Perde 2: Uygulama turu (sırayla, uygulamalı)

#### 4. "SkillLens in five steps"
- "Önce uygulamanın nasıl işlediğini göstereyim, sonra arkasındaki modellere geçeceğim."
- Akışı soldan sağa oku: "CV → ilan → quiz → eşleşmeler → yol haritası."
- "İlanları okuyan, birazdan anlatacağım **fine-tune edilmiş DistilBERT**. CV ve quiz ayrı kanıt
  olarak tutuluyor; her puan kullanıcıya açıklanabiliyor."

#### 5. "Step 1 · The CV is scanned"
- "CV yükleniyor ya da yapıştırılıyor. Beceriler 66 becerilik bir sözlükle, eş anlamlılarıyla
  bulunuyor: JS = JavaScript."
- "Her becerinin yanında CV'deki satırı görünüyor; kullanıcı yanlışları silebiliyor."
- **Hoca sorarsa:** "Neden burada NLP modeli yok? Çünkü model iş ilanlarıyla eğitildi, CV ile değil.
  Eğitilmediği bir metin türünde kullanmak dürüst olmazdı."

#### 6. "Step 2 · The model reads the job ad"
- "Burada modelim çalışıyor: ilanda Skill ve Knowledge ifadelerini işaretliyor."
- "Her ifade bir beceriye bağlanıyor: 'Write SQL queries' → SQL. Bağlanamayan ifadeler gizlenmiyor,
  'not matched' olarak görünüyor."
- "CV'nin ilanı ne kadar kapsadığına göre ilanlar öneriliyor."

#### 7. "Step 3 · A short quiz checks the claims"
- "CV'de yazanı kontrol etmek için kısa bir quiz: 225 soru, beş konu, üç seviye."
- "Sonuçta konu bazında puan var; %60 altı zayıf kanıt sayılıyor. Bu örnekte Python iyi, SQL zayıf."

#### 8. "Step 4 · Every job gets an explained score"
- Formülü göster: "Birleşik puan = 0,5 × CV kapsaması + 0,5 × quiz başarısı."
- "Her beceri etiketleniyor: CV + quiz, sadece CV, sadece quiz, zayıf, eksik. Kullanıcı puanın
  nereden geldiğini görüyor."

#### 9. "Step 5 · A learning roadmap for the gaps"
- "Zayıf ve eksik beceriler öğrenme adımlarına dönüşüyor. Önkoşullar önce geliyor: 24 konuluk bir
  grafik, döngü olmadığı kontrol ediliyor."
- "Her adımda neden gerektiği, hedef ve ücretsiz kaynaklar var. Şimdi bunu mümkün kılan kısma geçelim."

### Perde 3: Modellerin içi (hâkimiyeti gösterdiğin yer)

#### 10. "Data: SkillSpan"
- "SkillSpan: NAACL 2022, İngilizce ilanlar; TECH ve HOUSE kaynakları herkese açık."
- "Validation ile en iyi epoch'u seçtim; test setine yalnızca en sonda bir kez dokundum."

#### 11. "The benchmark pipeline"
- "Veri → beş model/adaptasyon → hepsi aynı değerlendirme kodu → en iyisi uygulamaya."
- "Tüm modeller aynı veri, aynı etiket yapısı ve aynı ölçüyle karşılaştırıldı; adil bir kıyas."

#### 12. "Model A · BiLSTM" (diyagramı parmakla takip et)
- Alttan yukarı anlat: "Her kelime bir **embedding** vektörüne dönüşüyor (100 boyut). Sözlük yalnızca
  train setinden; nadir kelimeler `<unk>`."
- "Mavi LSTM cümleyi soldan sağa, turuncu sağdan sola okuyor. İkisinin çıktısı birleşince her kelime
  hem önündeki hem arkasındaki bağlamı görüyor. 2 katman, yön başına 128 birim."
- "LSTM'in kapıları (input, forget, output) uzun cümlelerde bilginin kaybolmasını azaltıyor."
- "En üstte iki doğrusal çıkış: her kelime için Skill'de O/B/I, Knowledge'ta O/B/I. Kayıp ikisinin
  toplamı (cross-entropy). 1,1 milyon parametre, sıfırdan eğitildi."
- **Zayıf noktası:** "Dil bilgisini yalnızca 4.800 cümleden öğrenmek zorunda; görmediği kelimeleri
  tanımıyor."

#### 13. "Model B · DistilBERT" (diyagramı alttan yukarı)
- "**Transfer learning**: model İngilizceyi büyük, etiketsiz metinlerden zaten öğrenmiş. DistilBERT,
  BERT'ten **knowledge distillation** ile küçültülmüş hali: 6 katman, 66 milyon parametre."
- "Kelimeler alt parçalara bölünüyor: PostgreSQL → Post, ##gre, ##SQL. Bu sayede bilinmeyen kelime
  sorunu yok. Etiketi yalnızca ilk parçaya koyuyorum; diğerleri kayıpta yok sayılıyor."
- "**Self-attention**: her kelime cümledeki tüm kelimelere aynı anda bakıyor ve hangisinin önemli
  olduğunu ağırlıklandırıyor. BiLSTM'deki gibi sırayla taşımak gerekmiyor."
- "Üstüne aynı iki çıkışı koydum. **Full fine-tuning**: tüm ağırlıklar güncelleniyor (AdamW, öğrenme
  oranı 5·10⁻⁵, warm-up, fp16). 'cased' model seçtim çünkü C#, SQL, iOS'ta büyük harf bilgi taşıyor."

#### 14. "Adaptation 1 · LoRA (PEFT)" (formülü göster)
- "PEFT = parameter-efficient fine-tuning. LoRA'da önceden eğitilmiş W dondurulur."
- "Yanına iki küçük matris eklenir: A (r×768) ve B (768×r), r=8. Çıktı h = Wx + (α/r)·BAx."
- "Fikir: göreve uyum için gereken değişiklik düşük ranklı bir matrisle ifade edilebilir. 768×768
  yerine iki ince matris eğitiyoruz."
- "B sıfırla başlıyor; yani eğitimin ilk adımında model tam olarak önceden eğitilmiş model."
- "Attention'daki q, k, v ve çıkış projeksiyonlarına koydum; artı iki çıkış katmanı. Sonuç: 299.526
  ağırlık, modelin %0,46'sı."
- "Eğitimden sonra BA, W'nin içine katılıyor; tahmin sırasında ek maliyet yok."

#### 15. "Adaptation 2 · Pruning, and BiLSTM-CRF"
- **Pruning:** "Eğitilmiş DistilBERT'in encoder ağırlıklarını büyüklüğe göre sıraladım, en küçük
  %30/50/70/90'ını sıfırladım, yeniden eğitmedim. Soru: görev gerçekte kaç ağırlığa ihtiyaç duyuyor?"
- **CRF:** "BiLSTM'e haksızlık etmemek için güçlü bir versiyon da kurdum: her kelimeye harf düzeyinde
  bir BiLSTM (C#, PostgreSQL gibi kelimeleri harflerinden tanısın) ve üstte **CRF**."
- "CRF etiketleri tek tek değil, dizinin tamamı olarak seçiyor: O'dan sonra I gelmesi gibi geçersiz
  geçişleri cezalandırıyor. En iyi dizi **Viterbi** algoritmasıyla bulunuyor."

#### 16. "How we measure"
- "Precision: bulduklarımın ne kadarı doğru. Recall: gerçek ifadelerin ne kadarını buldum. F1 ikisinin
  harmonik ortalaması."
- "Ayrıca token doğruluğu, confusion matrix, O/B/I olasılıklarından ROC/AUC ve gecikme."
- Izgarayı göster: "**5-fold CV**: train + validation birleşip 5 parçaya bölünüyor; her seferinde bir
  parça (turuncu) ölçüm, dördü eğitim. Test setine hiç dokunulmuyor."

### Perde 4: Sonuçlar

#### 17. "Same ad, two models"
- "Aynı ilanı iki modele verdim. İkisi de araçları buluyor; fark uzun Skill ifadelerinde: biri
  'write unit tests'i bütün buluyor, diğeri parçalıyor. Sayılardaki fark tam olarak bu."

#### 18. "Who reads the ad best?"
- "DistilBERT 0,530 F1, BiLSTM 0,400, LoRA 0,487. Harf + CRF ekleyince BiLSTM 0,448'e çıkıyor ama
  DistilBERT'e yetişemiyor. Yani fark mimariden değil, **ön-eğitimden** geliyor."
- "Her modelde en zor kısım Skill: uzun ve sınırları belirsiz."

#### 19. "Inside the predictions"
- "Token doğruluğu %95 civarında ama yanıltıcı; kelimelerin çoğu zaten O."
- "Confusion matrix'te en sık hata, ifade kelimesini O sanmak: model kaçırıyor, B ile I'yı pek
  karıştırmıyor."
- "ROC/AUC 0,95–0,99; farklar düşük yanlış-pozitif bölgesinde, orada DistilBERT önde."

#### 20. "Lighter models"
- "LoRA ağırlıkların %0,46'sıyla 0,487 F1; tam fine-tuning'in yaklaşık %92'si. GPU belleği 1.956'dan
  1.356 MiB'ye indi."
- "Pruning: %30 neredeyse bedava (0,530 → 0,524). %70'te Skill çıkışı çöküyor, Knowledge kısmen
  ayakta: uzun ifadeler modelin daha fazlasına ihtiyaç duyuyor."

#### 21. "Is it luck? Seeds and 5-fold CV"
- "Her fold'da sıralama aynı: DistilBERT > LoRA > BiLSTM. Fold'lar arası oynama yaklaşık 0,02;
  modeller arası fark bundan çok büyük."

#### 22. "Where the best model still fails"
- "Hataların %39'u sınır hatası: doğru ifadeyi buluyor ama erken bitiriyor."

#### 23. "Compared with published SkillSpan results"
- "Makaledeki BERT-base 57,7, JobBERT 59,2; benim DistilBERT'im 3 seed ortalamasıyla 53,8."
- "Birebir karşılaştırılamaz: onların testinde yayımlanmamış BIG kaynağı var ve modelleri daha büyük."

### Perde 5: Demo ve kapanış

#### 24. "Live demo on Google Colab"
- "Şimdi kodu Colab'da göstereceğim." (Bölüm B'ye geç.)

#### 25. "What we learned"
- Dört araştırma sorusunun kısa cevabı, sonra sınırlamalar. "Teşekkürler, sorularınızı alabilirim."

#### Backup slaytları (26–30)
- Hoca bir sayı sorarsa: tam test tablosu (27), fine-tuning vs LoRA (28), seed/CV/CRF tabloları
  (29), token doğruluğu ve AUC (30).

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


### Modeller hakkında hâkimiyet soruları

**17. LSTM, basit RNN'den neden daha iyi?**
Basit RNN'de uzun dizilerde gradyan kayboluyor (vanishing gradient). LSTM'in hücre durumu ve kapıları
(forget, input, output) hangi bilginin tutulacağını öğreniyor; bu yüzden uzun bağımlılıkları daha iyi
taşıyor.

**18. Neden çift yönlü (bidirectional)?**
Bir kelimenin etiketi sonrasına da bağlı: "experience in *working on* ..." ifadesinin nerede bittiğini
anlamak için sağdaki kelimeleri görmek gerekiyor. İki yönün çıktısı her kelimede birleştiriliyor.

**19. Self-attention ne yapıyor?**
Her kelime için query, key ve value vektörleri hesaplanıyor. Bir kelimenin query'si ile diğer
kelimelerin key'leri karşılaştırılıyor (softmax(QKᵀ/√d)), bu ağırlıklarla value'lar toplanıyor. Böylece
her kelime cümlenin tamamına doğrudan bakıyor. LoRA'yı tam da bu q, k, v ve çıkış projeksiyonlarına koydum.

**20. DistilBERT ile BERT farkı ne?**
DistilBERT, knowledge distillation ile eğitilmiş küçük bir öğrenci model: 12 yerine 6 katman, yaklaşık
%40 daha küçük ve %60 daha hızlı, BERT başarısının büyük kısmını koruyor. 4 GB GPU'mda rahat çalıştığı
için seçtim.

**21. LoRA'da rank r ve α ne demek? B neden sıfırla başlıyor?**
r, eklenen güncellemenin rankı: küçük r daha az parametre demek (bizde 8). α/r bir ölçek katsayısı
(α=16 → 2). B=0 olduğu için başta BA=0; model eğitime tam olarak önceden eğitilmiş haliyle başlıyor ve
rastgele bir sapma eklenmiyor.

**22. Adapter ile LoRA farkı ne?**
Adapter'lar katmanların arasına küçük yeni katmanlar ekler; tahmin sırasında ek hesap getirir. LoRA ise
var olan ağırlık matrisinin yanına paralel bir güncelleme ekler ve eğitimden sonra W'ye katılabilir;
tahminde ek maliyet yok. İkisi de PEFT ailesinden.

**23. CRF ne ekliyor, Viterbi ne yapıyor?**
Softmax her kelimeyi bağımsız etiketler; CRF ayrıca etiketler arası geçiş puanları öğrenir (örneğin
O → I geçersiz). Viterbi, dinamik programlama ile toplam puanı en yüksek etiket dizisini bulur.

**24. Kayıp fonksiyonun ne?**
Her çıkış için kelime düzeyinde cross-entropy; toplam kayıp = Skill kaybı + Knowledge kaybı. Etiketsiz
alt parçalar ve dolgu (padding) kayba girmiyor (ignore index). CRF modelinde kayıp, dizinin negatif
log-olasılığı.

**25. Overfitting'i nasıl önledin?**
Validation F1'e göre en iyi epoch seçimi (early stopping), dropout, ve DistilBERT için küçük öğrenme
oranı + warm-up. Test setini yalnızca en sonda kullandım.

---

## Bölüm D: Son kontrol listesi (sunum günü)
- [ ] Colab notebook bir kez baştan sona çalıştı, çıktılar duruyor.
- [ ] Sunum PDF'i açık (Backup slaytları 26–30 arasında).
- [ ] VS Code'da şu dosyalar açık: `core/distilbert.py`, `core/bilstm.py`, `scripts/train_distilbert.py`
      (LoRA kısmı), `core/metrics.py`, `core/data.py` (`cv_split`).
- [ ] Rapordaki dört araştırma sorusunu (RQ1–RQ4) ve kısa cevaplarını biliyorsun.
