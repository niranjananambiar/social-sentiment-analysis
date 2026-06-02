import nltk
from nltk.sentiment import SentimentIntensityAnalyzer

# Initialize NLTK resources
def setup_nltk():
    try:
        nltk.data.find('vader_lexicon')
    except LookupError:
        nltk.download('vader_lexicon')

def analyze_sentiment(text):
    sia = SentimentIntensityAnalyzer()
    score = sia.polarity_scores(text)
    
    # Define sentiment labels based on compound score
    if score['compound'] >= 0.05:
        return "Positive 😊"
    elif score['compound'] <= -0.05:
        return "Negative 😞"
    else:
        return "Neutral 😐"

if __name__ == "__main__":
    setup_nltk()
    
    # Test cases representing social interactions
    test_data = [
        "I am so grateful for the support you've shown me lately.",
        "The lack of communication is making this relationship very difficult.",
        "We are scheduled to meet at the cafe tomorrow morning."
    ]
    
    print("--- Social Sentiment Analysis Results ---")
    for text in test_data:
        result = analyze_sentiment(text)
        print(f"Text: {text}\nSentiment: {result}\n")
