"""
train_model.py
----------------
Hindi Healthcare Clinic Chatbot - NLP Pipeline
Mini Project: Hindi Healthcare Clinic Appointment & FAQ Chatbot

This module implements the core NLP + Machine Learning pipeline for a
Hindi (Devanagari script) healthcare clinic chatbot.

HOW TF-IDF + NAIVE BAYES WORK TOGETHER (in short):
---------------------------------------------------
1. TF-IDF Vectorizer converts Hindi text patterns into numeric feature
   vectors that a Machine Learning model can understand.
       - TF  (Term Frequency)       : how often a word/n-gram appears
                                       in a given sentence.
       - IDF (Inverse Doc Frequency): how rare/common that word/n-gram
                                       is across ALL training sentences.
                                       Rare, distinguishing words get a
                                       HIGHER weight; common words
                                       (jaise "है", "का") get a LOWER
                                       weight.
       - ngram_range=(1, 2) means BOTH single words (unigrams) AND
         two-word phrases (bigrams) become features. This helps the
         model capture meaningful Hindi phrases such as
         "अपॉइंटमेंट बुक" as ONE feature instead of just two unrelated
         words "अपॉइंटमेंट" and "बुक".

2. Multinomial Naive Bayes (MultinomialNB) is trained on these TF-IDF
   vectors.
       - It is a probabilistic classifier based on Bayes' Theorem,
         which assumes features (words/n-grams) are conditionally
         independent given the class (intent tag).
       - It works very well for TEXT CLASSIFICATION with sparse
         word-frequency style features, and performs well even with
         the small training datasets typical of college NLP projects.

3. predict_intent() uses model.predict_proba() to get a probability
   for EVERY possible intent, picks the highest one, and — if that
   probability is below a confidence threshold — returns a 'fallback'
   tag instead of confidently guessing the wrong intent.
"""

import json
import random
import unicodedata
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB


def hindi_tokenize(text):
    """Preserve Devanagari vowel marks; separate punctuation."""
    text = unicodedata.normalize("NFC", text)
    return "".join(
        ch if unicodedata.category(ch)[0] in "LMN" else " "
        for ch in text
    ).split()


class HindiNaiveBayesChatbot:
    """
    A Hindi-language intent-classification chatbot built using:
        Feature Extraction -> TF-IDF Vectorizer (word n-grams 1,2)
        Classifier         -> Multinomial Naive Bayes
    """

    def __init__(self, intents_path="intents.json"):
        self.intents_path = intents_path
        self.intents_data = None          # Raw parsed JSON data
        self.responses_map = {}           # tag -> list[str] of responses
        self.vectorizer = None            # Fitted TfidfVectorizer
        self.model = None                 # Trained MultinomialNB
        self.X_train_text = []            # Raw Hindi training sentences
        self.y_train = []                 # Corresponding intent tags

        self._load_intents()
        self._prepare_training_data()
        self._train()

    # ------------------------------------------------------------------
    # STEP 1: Load intents.json with STRICT utf-8 encoding.
    # This is critical on Windows, where the default encoding is often
    # 'cp1252' and NOT utf-8 -- that would corrupt Devanagari text.
    # ------------------------------------------------------------------
    def _load_intents(self):
        with open(self.intents_path, "r", encoding="utf-8") as f:
            self.intents_data = json.load(f)

    # ------------------------------------------------------------------
    # STEP 2: Flatten intents.json into two parallel lists:
    #   X_train_text -> Hindi sentences  (the "documents")
    #   y_train      -> intent tag labels (the "classes")
    # ------------------------------------------------------------------
    def _prepare_training_data(self):
        patterns = []
        tags = []

        for intent in self.intents_data["intents"]:
            tag = intent["tag"]

            # Cache responses now so get_response() is O(1) later.
            self.responses_map[tag] = intent.get("responses", [])

            # Tags like "fallback" may have NO training patterns --
            # they exist only to store responses, not to be predicted
            # directly by the classifier. Skip them during training.
            if not intent.get("patterns"):
                continue

            for pattern in intent["patterns"]:
                patterns.append(pattern)
                tags.append(tag)

        self.X_train_text = patterns
        self.y_train = tags

    # ------------------------------------------------------------------
    # STEP 3: Vectorize (TF-IDF) + Train the Naive Bayes classifier.
    # ------------------------------------------------------------------
    def _train(self):
        # word n-grams (1,2) => unigrams + bigrams, good for capturing
        # short Hindi phrases common in healthcare queries.
        self.vectorizer = TfidfVectorizer(tokenizer=hindi_tokenize, token_pattern=None,
                                          ngram_range=(1, 2))

        # fit_transform: LEARNS the vocabulary from training data AND
        # converts every training sentence into a TF-IDF weighted vector.
        X_train_vectors = self.vectorizer.fit_transform(self.X_train_text)

        # MultinomialNB models P(intent | words) using Bayes' theorem:
        #   P(intent | words) ∝ P(words | intent) * P(intent)
        # It learns, for each intent, which words/n-grams are typical.
        #
        # Initial smoothing setting; evaluate on held-out data before
        # claiming that it is optimal.
        self.model = MultinomialNB(alpha=0.1)
        self.model.fit(X_train_vectors, self.y_train)

        print(
            f"[INFO] Model trained on {len(self.X_train_text)} Hindi patterns "
            f"across {len(set(self.y_train))} intents."
        )

    # ------------------------------------------------------------------
    # STEP 4: Predict intent + confidence for a NEW Hindi sentence.
    # ------------------------------------------------------------------
    def predict_intent(self, user_text, threshold=0.55):
        """
        Predicts the intent tag for a given Hindi user sentence.

        Parameters
        ----------
        user_text : str
            Raw Hindi sentence typed by the user.
        threshold : float
            Minimum confidence (0-1) required to trust the prediction.

        Returns
        -------
        (predicted_tag: str, confidence: float)
            If the top confidence score is below `threshold`, the tag
            'fallback' is returned instead of the raw prediction, so
            the bot admits uncertainty rather than guessing wrongly.
        """
        # IMPORTANT: use transform() (NOT fit_transform) here, so the
        # user's sentence is mapped onto the SAME vocabulary/IDF
        # weights learned during training.
        user_vector = self.vectorizer.transform([user_text])

        # predict_proba returns a probability for EVERY intent class,
        # e.g. [0.02, 0.05, 0.81, 0.01, 0.03, 0.05, 0.03] for 7 intents.
        probabilities = self.model.predict_proba(user_vector)[0]

        # Pick the intent with the single highest probability.
        max_index = np.argmax(probabilities)
        predicted_tag = self.model.classes_[max_index]
        confidence = float(probabilities[max_index])

        # Confidence-based fallback: an unconfident guess is worse
        # than admitting "I don't understand" in a healthcare chatbot.
        # An empty vector has no evidence from the training vocabulary.
        if user_vector.nnz == 0 or confidence < threshold:
            return "fallback", confidence

        return predicted_tag, confidence

    # ------------------------------------------------------------------
    # STEP 5: Fetch a random Hindi response text for a predicted tag.
    # ------------------------------------------------------------------
    def get_response(self, tag):
        """
        Randomly samples one response string for the given intent tag
        from intents.json, so the bot doesn't sound repetitive.
        """
        responses = self.responses_map.get(tag)

        if not responses:
            # Absolute last-resort safety net if even 'fallback' has
            # no responses defined in intents.json.
            return "माफ़ कीजिये, मैं आपकी बात ठीक से समझ नहीं पाई। कृपया दोबारा बताएं।"

        return random.choice(responses)


# ----------------------------------------------------------------------
# Standalone self-test: `python train_model.py`
# Lets you verify the pipeline works correctly before wiring up app.py.
# ----------------------------------------------------------------------
if __name__ == "__main__":
    bot = HindiNaiveBayesChatbot("intents.json")

    test_sentences = [
        "मुझे अपॉइंटमेंट बुक करनी है",
        "क्लिनिक कब खुलता है",
        "फीस कितनी लगेगी",
        "आज मौसम कैसा है",  # unrelated sentence -> should trigger fallback
    ]

    for sentence in test_sentences:
        tag, conf = bot.predict_intent(sentence, threshold=0.55)
        response = bot.get_response(tag)
        print(f"\nUser: {sentence}")
        print(f"[Predicted Tag]: {tag} | [Confidence]: {conf:.4f}")
        print(f"Bot: {response}")
