# Hindi clinic FAQ chatbot (educational demo)
Requires Python 3 and scikit-learn / NumPy. Run from this folder:

```
python -m pip install -r requirements.txt
python app.py
python evaluate.py
```

Changes: Unicode NFC normalization and letter/mark/number tokenization preserve Hindi words; punctuation is separated. TF-IDF still uses unigrams and bigrams. Fallback rejects empty vectors or maximum model probability below 0.55 (a provisional heuristic, not calibrated confidence). Alpha remains 0.1. Evaluation uses 3-fold stratified cross-validation with vectorization inside each fold, and separate manually chosen diagnostic examples. No independent test dataset is available. The chatbot still misunderstands some negations and out-of-domain inputs; it does not book appointments. Clinic fees/timings in the dataset are fictional demo information; not for real patient use. Contact numbers and booking promises were removed. Original source files outside this folder are unchanged.
