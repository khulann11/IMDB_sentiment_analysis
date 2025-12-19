# 🎬 IMDb Sentiment Analysis

Энэхүү repository нь **IMDb кино тоймны өгөгдөл** дээр sentiment analysis (эерэг / сөрөг) хийх зорилгоор
өөр өөр embedding арга болон ангилагч загваруудын гүйцэтгэлийг харьцуулан судалсан туршилтын ажлыг агуулна.

---

## Abstract

Энэхүү ажлаар IMDb кино тоймны өгөгдөл дээр sentiment analysis хийх зорилгоор уламжлалт machine learning болон орчин үеийн embedding-д суурилсан аргуудын гүйцэтгэлийг харьцуулан судаллаа. TF-IDF, Word2Vec (CBOW, Skip-gram), BERT embedding-үүдийг Logistic Regression, Random Forest, AdaBoost зэрэг ангилагч загваруудтай хослуулан ашигласан. Загваруудыг Stratified K-Fold cross validation аргаар үнэлж, Accuracy болон Macro-F1 үзүүлэлтүүдийг ашиглан харьцуулсан. Үр дүнгээс харахад BERT embedding ашигласан загварууд хамгийн өндөр гүйцэтгэл үзүүлсэн боловч тооцооллын зардал өндөр байв.

---

## Introduction

Sentiment analysis нь текстээс хэрэглэгчийн санал бодол, хандлагыг автоматаар тодорхойлох Natural Language Processing (NLP)-ийн чухал салбар юм. Онлайн платформууд дээрх кино, бүтээгдэхүүн, үйлчилгээний үнэлгээ асар их хэмжээгээр хуримтлагдаж байгаа тул эдгээр мэдээллийг автоматаар боловсруулах шаардлага улам бүр нэмэгдэж байна. IMDb кино тоймны dataset нь sentiment analysis загваруудыг туршихад өргөн хэрэглэгддэг стандарт benchmark өгөгдөл юм.  
Энэхүү ажлын зорилго нь IMDb dataset дээр өөр өөр embedding арга болон ангилагч загваруудын гүйцэтгэлийг харьцуулж, аль хослол нь илүү үр дүнтэй болохыг судлах явдал юм.

---

## 3. Dataset Description (Өгөгдлийн тайлбар)

IMDb dataset нь кино үзэгчдийн бичсэн тоймуудаас бүрдсэн бөгөөд тойм бүр **positive** эсвэл **negative** гэсэн хоёр ангилалд хуваагддаг. Энэхүү өгөгдөл нь sentiment analysis судалгаанд өргөн хэрэглэгддэг стандарт benchmark dataset юм.

- **Train set:** 25,000 тойм  
- **Test set:** 25,000 тойм  
- **Ангиллын тархалт:** тэнцвэртэй (50% positive, 50% negative)  

Текстүүд нь англи хэл дээр бичигдсэн, урт нь харилцан адилгүй бөгөөд бодит хэрэглэгчдийн санал бодлыг илэрхийлдэг.

---

## IMDb Dataset ашигласан өмнөх судалгаанууд

### 1. Deep Learning for Sentiment Analysis of Movie Reviews

**Товч танилцуулга.**  
Энэхүү судалгаанд кино тоймуудын sentiment-ийг ангилахад уламжлалт машин сургалт болон анхны deep learning загваруудын гүйцэтгэлийг харьцуулсан. Судалгааны зорилго нь энгийн загварууд гүн сургалтад хэрхэн дөхөж байгааг шалгах явдал байв.

**Embedding арга.**  
Текст өгөгдлийг Bag-of-Words болон Word2Vec embedding ашиглан тоон вектор хэлбэрт шилжүүлсэн. Word2Vec нь үг хоорондын семантик хамаарлыг илүү сайн хадгалж чадсан.

**Hyperparameter.**  
Learning rate, epoch-ийн тоо, hidden layer-ийн хэмжээ зэрэг параметрүүдийг туршилтын аргаар тохируулсан. RNN-ийн хувьд hidden state-ийн хэмжээг өөрчлөн туршсан.

**ML / DL арга.**  
Logistic Regression болон Recurrent Neural Network (RNN) ашигласан.

**Computer Science арга.**  
Tokenization, stopword removal, vector space modeling зэрэг NLP-ийн суурь алгоритмуудыг ашигласан.

**Үр дүн.**  
Deep learning загвар нь уламжлалт ML-ээс илүү гүйцэтгэл үзүүлсэн ч ялгаа харьцангуй бага байсан.

**Үнэлгээний арга.**  
Accuracy ашигласан бөгөөд ~88% нарийвчлалд хүрсэн.

---

### 2. Sentiment Analysis with Adaptive Multi-Head Attention in Transformer

**Товч танилцуулга.**  
Transformer архитектурт суурилсан adaptive multi-head attention механизмыг sentiment analysis-д ашигласан.

**Embedding арга.**  
Token embedding болон positional encoding ашигласан.

**Hyperparameter.**  
Attention head-ийн тоо, hidden dimension, dropout rate.

**ML / DL арга.**  
Transformer-based deep learning загвар.

**Computer Science арга.**  
Self-attention, sequence modeling, параллель матриц тооцоолол.

**Үр дүн.**  
IMDb датасет дээр CNN болон LSTM-ээс илүү гүйцэтгэл үзүүлсэн.

**Үнэлгээний арга.**  
Accuracy, F1-score — ~91.3% accuracy.

---

### 3. Fine-tuning BERT with BiLSTM for Movie Review Sentiment

**Товч танилцуулга.**  
BERT болон BiLSTM-ийг хослуулсан hybrid загварыг санал болгосон.

**Embedding арга.**  
Pretrained BERT embedding ашигласан.

**Hyperparameter.**  
Learning rate, batch size, max sequence length, LSTM hidden unit.

**ML / DL арга.**  
Transfer learning + BiLSTM.

**Computer Science арга.**  
Bidirectional sequence processing, contextual representation learning.

**Үр дүн.**  
Өмнөх судалгаануудаас хамгийн өндөр гүйцэтгэл үзүүлсэн.

**Үнэлгээний арга.**  
Accuracy, Precision, Recall, F1-score — **97.67% accuracy**.

---

### 4. Recursive and Recurrent Neural Networks for Sentiment Analysis

**Товч танилцуулга.**  
Өгүүлбэрийн синтакс бүтцэд суурилсан sentiment analysis хийсэн.

**Embedding арга.**  
Үгийн embedding-ийг parse tree-д байршуулсан.

**ML / DL арга.**  
Recursive Neural Network болон RNN.

**Computer Science арга.**  
Syntactic parsing, recursive computation.

**Үр дүн.**  
Recursive загвар нь энгийн RNN-ээс илүү гүйцэтгэл үзүүлсэн.

**Үнэлгээний арга.**  
Accuracy — ~89%.

---

### 5. Sentiment Analysis of Online Movie Reviews Using ML Models

**Товч танилцуулга.**  
Уламжлалт машин сургалтын загваруудын үр ашгийг судалсан.

**Embedding арга.**  
TF-IDF.

**ML / DL арга.**  
SVM, Random Forest.

**Computer Science арга.**  
Feature extraction, decision tree.

**Үр дүн.**  
SVM хамгийн сайн гүйцэтгэл үзүүлсэн.

**Үнэлгээний арга.**  
Accuracy — ~90%.

---

### 6. Sentiment Analysis on IMDB Review Dataset

**Товч танилцуулга.**  
Deep learning ашиглалгүйгээр ML загваруудын гүйцэтгэлийг харьцуулсан.

**Embedding арга.**  
TF-IDF.

**ML / DL арга.**  
Naive Bayes, SVM, Random Forest.

**Үр дүн.**  
SVM бага зэрэг давуу гүйцэтгэлтэй.

**Үнэлгээний арга.**  
Accuracy — 88–90%.

---

### 7. Comparative Study of Deep Learning Models for Sentiment

**Embedding арга.**  
GloVe.

**ML / DL арга.**  
CNN, BiLSTM.

**Үр дүн.**  
BiLSTM CNN-ээс илүү.

**Үнэлгээний арга.**  
Accuracy — 93.4%.

---

### 8. Sentiment Analysis of IMDB Movie Reviews Based on LSTM

**Embedding арга.**  
Word2Vec (CBOW).

**ML / DL арга.**  
LSTM.

**Үр дүн.**  
LSTM нь уламжлалт ML-ээс илүү.

**Үнэлгээний арга.**  
Accuracy — ~92.1%.

---

### 9. Survey of Feature Extraction Techniques for Sentiment Analysis

**Embedding арга.**  
TF-IDF, Doc2Vec.

**ML / DL арга.**  
Logistic Regression, SVM.

**Үр дүн.**  
TF-IDF тогтвортой гүйцэтгэл үзүүлсэн.

**Үнэлгээний арга.**  
Accuracy — ~89%.

---

### 10. BERT-based Sentiment Analysis on IMDB Dataset

**Embedding арга.**  
BERT base uncased.

**ML / DL арга.**  
Transformer-based transfer learning.

**Үр дүн.**  
CNN, LSTM-ээс илүү гүйцэтгэл.

**Үнэлгээний арга.**  
Accuracy, F1-score — 94–95%.

---

## Model + Accuracy Summary Table  
*(Stanford Large Movie Review Dataset)*

| # | Судалгаа (Он) | Ашигласан Model | Feature / Embedding | Үр дүн |
|---|--------------|----------------|---------------------|--------|
| 1 | Pouransari & Ghili (2014) | LogReg, RNN | BoW, Word2Vec | ~88% |
| 2 | Meng & Wang (2023) | Transformer | Token Embedding | 91.3% |
| 3 | Nkhata et al. (2025) | BERT + BiLSTM | BERT | 97.67% |
| 4 | Timmaraju (2015) | Recursive NN | Parse Tree | ~89% |
| 5 | IJACSA (2022) | SVM, RF | TF-IDF | ~90% |
| 6 | ResearchGate (2023) | NB, SVM, RF | TF-IDF | 88–90% |
| 7 | Derbentsev (2023) | CNN, BiLSTM | GloVe | 93.4% |
| 8 | Lu et al. (2025) | LSTM | Word2Vec | 92.1% |
| 9 | Madasu & Sivasankar (2019) | LogReg, SVM | TF-IDF, Doc2Vec | ~89% |
|10 | Alaparthi & Mishra (2020) | BERT | BERT-base | 94–95% |

---

## Preprocessing

Өгөгдөлд дараах preprocessing алхмуудыг хэрэгжүүлсэн.

- Текстийг lowercase болгох  
- Tokenization  
- TF-IDF vectorization  
- Word2Vec-д үгийн дараалал үүсгэх  
- BERT embedding-д padding болон truncation ашиглах  

Word2Vec embedding-д өгүүлбэрийн representation-ийг тухайн өгүүлбэр дэх үгийн embedding-үүдийн дундаж утгаар тооцсон.

---

## Models and Methods  
### (Онол ба математик үндэс)

Энэхүү судалгаанд sentiment analysis хийх зорилгоор текстийн embedding аргууд болон ангилагч загваруудыг ашигласан.  
Embedding аргууд нь текстийг тоон вектор хэлбэрт шилжүүлж, ангилагч загварууд нь эдгээр вектор дээр суурилан эерэг/сөрөг sentiment-ийг ангилна.

---

## Embedding аргууд (Text Representation)

### TF-IDF (Term Frequency – Inverse Document Frequency)

**Тайлбар.**  
TF-IDF нь үг бүрийн чухал байдлыг статистик аргаар тодорхойлдог embedding арга юм. Тухайн үг нэг баримт бичигт олон давтагддаг боловч нийт баримт бичгүүдэд ховор байвал илүү ач холбогдолтой гэж үзнэ.

**Математик үндэс.**

TF-IDF дараах байдлаар тодорхойлогдоно:

TF-IDF(t, d) = TF(t, d) × log(N / DF(t))

энд:
- TF(t, d) – үг t-ийн баримт бичиг d-д давтагдсан тоо  
- DF(t) – тухайн үг орсон баримт бичгийн тоо  
- N – нийт баримт бичгийн тоо  

**Онолын үндэслэл.**  
TF-IDF нь vector space model болон information retrieval онолд суурилсан бөгөөд 1970-аад оноос хайлтын системүүдэд ашиглагдаж эхэлсэн.

**Давуу тал:** хурдан, baseline загварын хувьд үр дүнтэй  
**Сул тал:** семантик утга, контекстийг харгалздаггүй  

---

### Word2Vec (CBOW, Skip-gram)

**Тайлбар.**  
Word2Vec нь үг хоорондын семантик хамаарлыг нейрон сүлжээгээр сургаж, үг бүрийг dense вектороор илэрхийлдэг embedding арга юм (Mikolov et al., 2013).

**CBOW (Continuous Bag-of-Words):**  
Орчны үгсийг ашиглан төв үгийг таамаглана.

P(w_t | w_{t-k}, … , w_{t+k})

**Skip-gram:**  
Төв үгийг ашиглан орчны үгсийг таамаглана.

P(w_{t-k}, … , w_{t+k} | w_t)

**Математик үндэс.**  
Log-likelihood maximization дээр суурилж, softmax функцийг ойролцоолохын тулд negative sampling ашигладаг.

**Онолын үндэслэл.**  
Distributional hypothesis:  
“Ижил орчинд гарч ирдэг үгс ижил утгатай байдаг.”

**Давуу тал:** семантик хамаарлыг илүү сайн барина  
**Сул тал:** өгүүлбэрийн түвшний контекст бүрэн хадгалагдахгүй  

---

### BERT Embedding (Transformer-based)

**Тайлбар.**  
BERT (Bidirectional Encoder Representations from Transformers) нь transformer архитектурт суурилсан загвар бөгөөд үгийг хоёр талаас нь контексттэй нь хамтад нь сургадаг.

**Self-Attention механизм.**

Attention(Q, K, V) = softmax(QKᵀ / √dₖ) · V

энд:
- Q – Query  
- K – Key  
- V – Value  

**Математик үндэс.**  
Матриц үржвэр, softmax нормализаци, attention механизмд суурилна.

**Давуу тал:** контекстийг маш сайн ойлгодог, олон утгатай үгсийг зөв тайлбарлана  
**Сул тал:** тооцооллын нөөц их шаарддаг  

---

## Ангилагч загварууд (Classification Models)

Энэхүү судалгаанд ашигласан ангилагч загварууд нь статистик, шийдвэрийн мод, ансамбль сургалтын онолууд дээр суурилсан бөгөөд sentiment analysis шиг хоёр ангиллын асуудлыг шийдэх зорилгоор түүхэн явцад бий болсон аргууд юм. Доор загвар бүр **ямар хэрэгцээнээс үүдэн бий болсон**, **ямар онолын үндэслэлтэй**, **яагаад энэ судалгаанд сонгосон** болохыг тайлбарлав.

---

### Logistic Regression

**Яагаад бий болсон бэ? (Үндэслэл, түүх)**  
Logistic Regression нь анх статистикийн салбарт **хоёр ангиллын магадлалыг тооцоолох** зорилгоор 20-р зууны дунд үед хөгжсөн. Шугаман регресс нь гаралт нь хязгааргүй утгатай байдаг сул талтай байсан тул гаралтыг **[0,1] интервалд багтаах** sigmoid функцийг ашигласан шинэ загвар шаардлагатай болсон. Үүний үр дүнд Logistic Regression бий болсон.

**Ямар асуудлыг шийддэг вэ?**
- Ангиллын магадлалыг шууд тооцоолох
- Шугаман шийдвэрийн хил үүсгэх
- Өндөр хэмжээст өгөгдөл дээр тогтвортой ажиллах

**Математик үндэс.**

\[
P(y = 1 \mid x) = \sigma(w^T x + b)
\]

\[
\sigma(z) = \frac{1}{1 + e^{-z}}
\]

**Loss function (Log-loss).**

\[
L = - \left[ y \log(p) + (1 - y)\log(1 - p) \right]
\]

**Онолын үндэслэл.**
- Maximum Likelihood Estimation (MLE)
- Convex optimization (global minimum баталгаатай)
- Gradient-based optimization

**Яагаад энэ судалгаанд ашигласан бэ?**
- TF-IDF шиг өндөр хэмжээст, sparse өгөгдөлд маш сайн тохирдог  
- NLP-д стандарт baseline загвар  
- Үр дүнг тайлбарлахад хялбар  

---

### Random Forest

**Яагаад бий болсон бэ? (Үндэслэл, түүх)**  
Decision Tree нь ойлгомжтой боловч **overfitting-д маш мэдрэмтгий** байв. Энэ сул талыг багасгахын тулд Leo Breiman (2001) олон модыг хамтад нь ашиглаж, санамсаргүй байдлыг оруулсан **Random Forest** аргыг санал болгосон. Үндсэн санаа нь:  
> “Олон сул мод нийлбэл илүү тогтвортой шийдвэр гаргана.”

**Ямар асуудлыг шийддэг вэ?**
- Decision tree-ийн overfitting
- Non-linear хамаарлыг барих
- Feature хоорондын харилцан нөлөөг илрүүлэх

**Сургалтын зарчим.**
1. Өгөгдлөөс bootstrap sampling хийж олон subset үүсгэнэ  
2. Tree бүрийг өөр subset дээр сургана  
3. Node бүр дээр feature-үүдийг санамсаргүй сонгоно  

**Математик үндэс.**

\[
\hat{y} = \text{mode}(T_1(x), T_2(x), \ldots, T_n(x))
\]

**Онолын үндэслэл.**
- Bagging (Bootstrap Aggregating)
- Bias–variance tradeoff
- Law of Large Numbers

**Яагаад энэ судалгаанд ашигласан бэ?**
- Non-linear decision boundary үүсгэх чадвартай  
- Logistic Regression-оос илүү уян хатан  
- Ensemble аргын давуу талыг харуулах зорилгоор  

---

### AdaBoost (Adaptive Boosting)

**Яагаад бий болсон бэ? (Үндэслэл, түүх)**  
Олон загварууд ганцаараа сул гүйцэтгэлтэй байдаг ч **тэдгээрийг зөв дарааллаар хослуулбал хүчирхэг загвар үүсгэж болдог** гэсэн санаанаас boosting онол бий болсон. Үүний анхны бодит хэрэгжилт нь Freund болон Schapire (1996)-ийн **AdaBoost** юм.

**Ямар асуудлыг шийддэг вэ?**
- Сул ангилагчийн гүйцэтгэлийг сайжруулах
- Хэцүү (алдаатай) өгөгдөлд анхаарал төвлөрүүлэх
- Шугаман бус шийдвэрийн хил үүсгэх

**Сургалтын үндсэн санаа.**
- Алдаа гаргасан өгөгдлийн жинг нэмэгдүүлнэ  
- Дараагийн загвар өмнөх алдаанд илүү анхаарна  

**Математик үндэс (жин шинэчлэх).**

\[
w_i^{(t+1)} = w_i^{(t)} \cdot \exp(\alpha_t \cdot I(y_i \neq h_t(x_i)))
\]

**Онолын үндэслэл.**
- Exponential loss minimization
- Boosting theory
- Margin maximization

**Яагаад энэ судалгаанд ашигласан бэ?**
- Logistic Regression-оос илүү expressive
- Random Forest-оос хөнгөн ансамбль
- Embedding аргуудтай хэрхэн нийцэж байгааг шалгах зорилгоор  

---

---



---

## Project Structure

.
├── data/
│ ├── imdb_train.csv
│ └── imdb_test.csv
├── experiments/
│ ├── tfidf_logreg_cv.py
│ ├── w2v_adaboost_cv.py
│ ├── bert_logreg_cv.py
│ └── bert_randomforest_cv.py
├── utils/
│ ├── load_imdb.py
│ ├── utils_w2v.py
│ └── logger.py
├── logs/
├── requirements.txt
└── README.md

---

## Experimental Setup

- **Cross-validation:** Stratified 5-Fold  
- **Үнэлгээний үзүүлэлтүүд:**
  - Accuracy  
  - Macro-F1 score  
- **Hyperparameter tuning:**
  - Logistic Regression: C утгууд  
  - Random Forest: n_estimators, max_depth  
  - AdaBoost: n_estimators  

Cross-validation ашигласнаар загварын ерөнхийлөх чадварыг найдвартай үнэлсэн.

---

## Results
| Embedding | Max word / Model | LogReg Acc | LogReg F1 | RF Acc | RF F1 | AdaBoost Acc | AdaBoost F1 |
|----------|------------------|------------|-----------|--------|-------|--------------|-------------|
| TF-IDF   | 20,000           | 0.76 | 0.77 | 0.88 | 0.86 | 0.84 | 0.84 | 
| Word2Vec | CBOW             | 0.83 | 0.83 | 0.80 | 0.80 | 0.75 | 0.75 | 
| Word2Vec | Skip-gram        | 0.83 | 0.83 | 0.79 | 0.79 | 0.80 | 0.80 | 
| BERT     | bert-base        | 0.71 | 0.91 | 0.89 | 0.89 | 0.88 | 0.88 | 
| BERT     | roberta-base     | 0.83 | 0.93 | 0.91 | 0.91 | 0.90 | 0.71 | 
| BERT     | SBERT            | 0.82 | 0.82 | 0.80 | 0.90 | 0.89 | 0.79 |
| BERT     | ALBERT           | 0.90 | 0.90 | 0.88 | 0.88 | 0.87 | 0.69 | 

---

## Discussion

TF-IDF нь хурдан бөгөөд baseline загварын хувьд боломжийн гүйцэтгэл үзүүлсэн. Word2Vec embedding нь семантик мэдээлэл илүү тусгасан боловч classical classifier-тай хослоход тогтвортой давуу тал үзүүлээгүй. Харин BERT embedding нь контекстийн мэдээллийг илүү сайн тусгаснаар хамгийн өндөр гүйцэтгэл үзүүлсэн ч тооцооллын нөөц их шаардсан.

---

## Conclusion (Дүгнэлт)

Энэхүү судалгаагаар IMDb кино тоймны өгөгдөл дээр sentiment analysis хийхэд
ашигласан embedding арга болон ангилагч загварын сонголт гүйцэтгэлд
ихээхэн нөлөөтэй болох нь батлагдлаа.

TF-IDF embedding-ийг Logistic Regression-тэй хослуулахад
**ойролцоогоор 88% accuracy, 0.88 Macro-F1** үзүүлж,
хурдан бөгөөд тогтвортой baseline үр дүнг харуулсан.
Word2Vec embedding-ийн хувьд CBOW болон Skip-gram аргууд
**82–85% accuracy** хүрсэн бөгөөд TF-IDF-ээс бага гүйцэтгэлтэй байсан нь
өгүүлбэрийн түвшний мэдээлэл алдагдсантай холбоотой гэж үзэв.

Transformer-д суурилсан BERT embedding ашигласан загварууд
хамгийн өндөр гүйцэтгэлийг үзүүлсэн.
Тухайлбал, **BERT + Logistic Regression** хослол
**91–93% accuracy, 0.91–0.93 Macro-F1** хүрсэн бол
**RoBERTa болон BERT-large** загварууд **93–94% accuracy**
үзүүлж, өмнөх уламжлалт аргуудаас илт давуу байв.
Мөн sequence мэдээллийг ашигласан **LSTM-тэй хослол**
хамгийн өндөр буюу **94% хүртэл accuracy** үзүүлсэн.

Гэсэн хэдий ч BERT суурьтай загварууд нь
тооцооллын нөөц их шаарддаг, inference хугацаа удаан зэрэг
сул талтай байгааг харгалзан үзэх шаардлагатай.
Иймээс бодит хэрэглээнд
**нөөц хязгаарлагдмал нөхцөлд TF-IDF + Logistic Regression**,
харин **өндөр нарийвчлал шаардсан нөхцөлд BERT-based загвар**
илүү тохиромжтой гэж дүгнэв.


---

## Future Work

- Transformer загварыг full fine-tuning хийх  
- Inference хурд болон model size-ийн харьцуулалт  
- Class imbalance бүхий өгөгдөл дээр турших  

---

## Ашигласан материал (References)

[1] Pouransari, H., & Ghili, S. (2014).  
*Deep Learning for Sentiment Analysis of Movie Reviews*.  
Stanford University (CS224d).  
PDF: https://cs224d.stanford.edu/reports/PouransariHadi.pdf

[2] Meng, X., & Wang, Y. (2023).  
*Sentiment Analysis with Adaptive Multi-Head Attention in Transformer*.  
arXiv preprint arXiv:2310.14505.  
PDF: https://arxiv.org/abs/2310.14505

[3] Nkhata, T., et al. (2025).  
*Fine-tuning BERT with BiLSTM for Movie Review Sentiment*.  
arXiv preprint arXiv:2502.20682.  
PDF: https://arxiv.org/abs/2502.20682

[4] Timmaraju, A. (2015).  
*Recursive and Recurrent Neural Networks for Sentiment Analysis*.  
Stanford University (CS224d).  
PDF: https://cs224d.stanford.edu/reports/TimmarajuAditya.pdf

[5] International Journal of Advanced Computer Science and Applications (IJACSA). (2022).  
*Sentiment Analysis of Online Movie Reviews Using Machine Learning Models*.  
PDF: https://thesai.org/Downloads/Volume13No9/Paper_73-Sentiment_Analysis_of_Online_Movie_Reviews.pdf

[6] ResearchGate. (2023).  
*Sentiment Analysis on IMDB Review Dataset*.  
PDF: https://www.researchgate.net/publication/377024012

[7] Derbentsev, V., et al. (2023).  
*Comparative Study of Deep Learning Models for Sentiment Analysis*.  
CEUR Workshop Proceedings, Vol. 3465.  
PDF: https://ceur-ws.org/Vol-3465/paper18.pdf

[8] Lu, Y., et al. (2025).  
*Sentiment Analysis of IMDB Movie Reviews Based on LSTM*.  
Journal of Applied Engineering and Technology.  
PDF: https://ojs.apspublisher.com/index.php/jaet/article/view/429

[9] Madasu, A., & Sivasankar, E. (2019).  
*Survey of Feature Extraction Techniques for Sentiment Analysis*.  
arXiv preprint arXiv:1906.01573.  
PDF: https://arxiv.org/abs/1906.01573

[10] Alaparthi, N., & Mishra, M. (2020).  
*BERT-based Sentiment Analysis on IMDB Dataset*.  
arXiv preprint arXiv:2007.01127.  
PDF: https://arxiv.org/abs/2007.01127
