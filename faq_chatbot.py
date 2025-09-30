# FAQ Chatbot using NLP + Cosine Similarity
# Save this file as faq_chatbot.py and run with: python faq_chatbot.py

import nltk
import string
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ---------------------------
# Download NLTK resources
# ---------------------------
nltk.download("punkt")
nltk.download("punkt_tab") 
nltk.download("stopwords")
nltk.download("wordnet")

# ---------------------------
# Preprocessing function
# ---------------------------
stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()

def preprocess(text):
    text = text.lower()  # lowercase
    text = text.translate(str.maketrans("", "", string.punctuation))  # remove punctuation
    tokens = nltk.word_tokenize(text)  # tokenize
    tokens = [lemmatizer.lemmatize(word) for word in tokens if word not in stop_words]  # remove stopwords + lemmatize
    return " ".join(tokens)

# ---------------------------
# FAQ Data (Example)
# ---------------------------
faqs = [
    "What is Train Track Gym Management System?",
    "How do I register as a new member?",
    "Can trainers manage member progress?",
    "Does the system support online payments?",
    "How can I reset my password?",
    "Is customer support available 24/7?"
]

answers = [
    "It is a web-based system for managing gym members, attendance, billing, and schedules.",
    "You can register by filling out the sign-up form on the website or by visiting the gym reception.",
    "Yes, trainers can update and monitor member progress through the trainer dashboard.",
    "Yes, it supports multiple online payment methods for billing.",
    "You can reset your password by clicking 'Forgot Password' on the login page.",
    "Our customer support is available Monday to Friday, 9 AM to 6 PM."
]

# ---------------------------
# Vectorize FAQ questions
# ---------------------------
processed_faqs = [preprocess(q) for q in faqs]
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(processed_faqs)

# ---------------------------
# Function to get best answer
# ---------------------------
def get_answer(user_query):
    processed_query = preprocess(user_query)
    query_vec = vectorizer.transform([processed_query])
    similarity = cosine_similarity(query_vec, X).flatten()
    idx = similarity.argmax()  # best match
    return answers[idx]

# ---------------------------
# Chatbot Loop
# ---------------------------
def chatbot():
    print("🤖 FAQ Chatbot: Hello! Ask me anything (type 'exit' to quit)\n")
    while True:
        user_input = input("You: ")
        if user_input.lower() in ["exit", "quit", "bye"]:
            print("Bot: Goodbye! 👋")
            break
        response = get_answer(user_input)
        print("Bot:", response)

# ---------------------------
# Run Chatbot
# ---------------------------
if __name__ == "__main__":
    chatbot()
