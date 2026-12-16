"""
app.py
------
Interactive Command-Line Interface (CLI) for the Hindi Healthcare
Clinic Appointment & FAQ Chatbot.

Run:
    python app.py

Type your queries in Hindi (Devanagari). Type 'exit' or 'बाई' to quit.

This file is intentionally kept simple and readable -- it is meant to
be run LIVE during a college project viva/demo, so debug output
([Predicted Tag] and [Confidence Score]) is printed for every message
to clearly show the underlying TF-IDF + Naive Bayes pipeline at work.
"""

from train_model import HindiNaiveBayesChatbot

# Below this confidence, the bot admits it didn't understand instead
# of confidently answering with the wrong intent.
CONFIDENCE_THRESHOLD = 0.55

# Any of these (case-insensitive for the English ones) end the chat.
EXIT_COMMANDS = {"exit", "quit", "बाई", "बाय", "अलविदा"}


def print_banner():
    print("=" * 62)
    print(" 🏥  हिंदी हेल्थकेयर क्लिनिक चैटबॉट  (NLP Mini Project)")
    print("     Feature Extraction : TF-IDF (word n-grams 1,2)")
    print("     Classifier         : Multinomial Naive Bayes")
    print("-" * 62)
    print(" बातचीत शुरू करने के लिए हिंदी में अपना सवाल लिखें।")
    print(" बाहर निकलने के लिए 'exit' या 'बाई' लिखें।")
    print("=" * 62)


def main():
    print("[INFO] मॉडल को ट्रेन किया जा रहा है, कृपया प्रतीक्षा करें...")
    bot = HindiNaiveBayesChatbot("intents.json")
    print_banner()

    while True:
        try:
            user_input = input("\nआप: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n\nबॉट: धन्यवाद! अपना ख्याल रखें। 🙏")
            break

        if not user_input:
            print("बॉट: कृपया कुछ लिखें।")
            continue

        # Graceful exit check (works for 'exit', 'बाई', etc.)
        if user_input.strip().lower() in EXIT_COMMANDS:
            print("बॉट: धन्यवाद! अपना ख्याल रखें, फिर मिलेंगे। 🙏")
            break

        # ---------------- Core NLP prediction step ----------------
        predicted_tag, confidence = bot.predict_intent(
            user_input, threshold=CONFIDENCE_THRESHOLD
        )
        response = bot.get_response(predicted_tag)

        # ------- Debug output for project presentation / viva -------
        print(f"[Predicted Tag]    : {predicted_tag}")
        print(f"[Confidence Score] : {confidence:.4f}")
        print(f"बॉट: {response}")

        # If the model itself classified the message as goodbye,
        # end the conversation naturally too.
        if predicted_tag == "goodbye":
            break


if __name__ == "__main__":
    main()
