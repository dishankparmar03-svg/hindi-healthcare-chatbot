"""Compare tokenizers using stratified CV and a small manual smoke test."""
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from train_model import HindiNaiveBayesChatbot, hindi_tokenize

bot = HindiNaiveBayesChatbot()
cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
for name, options in [('Original', {}), ('Hindi-aware', {'tokenizer': hindi_tokenize, 'token_pattern': None})]:
    for alpha in (0.1, 0.3, 1.0):
        pipeline = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), **options), MultinomialNB(alpha=alpha))
        scores = cross_validate(pipeline, bot.X_train_text, bot.y_train, cv=cv,
                                scoring=['accuracy', 'f1_macro'])
        print(f'{name:12} alpha={alpha}: accuracy={scores["test_accuracy"].mean():.3f}, macro-F1={scores["test_f1_macro"].mean():.3f}')

# Hand-written examples: diagnostic only, not an independent benchmark.
examples = [
    ('फीस कितनी लगेगी', 'consultation_fee'),
    ('मुझे अपॉइंटमेंट चाहिए', 'book_appointment'),
    ('रविवार को क्लिनिक खुला है', 'clinic_timing'),
    ('एम्बुलेंस चाहिए', 'emergency_contact'),
    ('आज मौसम कैसा है', 'fallback'),
    ('मुझे क्रिकेट खेलना है', 'fallback'),
    ('मुझे डॉक्टर नहीं चाहिए', 'fallback'),
    ('xyz', 'fallback'),
]
for sentence, expected in examples:
    tag, confidence = bot.predict_intent(sentence)
    print(f'{"PASS" if tag == expected else "FAIL"} | {sentence} | expected={expected} | predicted={tag} | {confidence:.3f}')
