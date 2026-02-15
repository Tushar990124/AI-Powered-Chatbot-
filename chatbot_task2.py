# -----------------------------------
# AI Chatbot (Rule-Based + ML)
# -----------------------------------

import datetime
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

# Step 1: Training Data (Intents)
training_sentences = [
    "hello",
    "hi",
    "good morning",
    "bye",
    "goodbye",
    "see you",
    "what is the time",
    "tell me the time",
    "current time"
]

training_labels = [
    "greeting",
    "greeting",
    "greeting",
    "goodbye",
    "goodbye",
    "goodbye",
    "time",
    "time",
    "time"
]

# Step 2: Convert text into numbers
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(training_sentences)

# Step 3: Train Model
model = MultinomialNB()
model.fit(X, training_labels)

# Step 4: Chatbot Loop
print("Chatbot Started (type 'exit' to stop)")

while True:
    user_input = input("You: ").lower()

    if user_input == "exit":
        print("Bot: Goodbye!")
        break

    # Convert input into numbers
    user_vec = vectorizer.transform([user_input])

    # Predict intent
    intent = model.predict(user_vec)[0]

    # Rule-Based Responses
    if intent == "greeting":
        print("Bot: Hello! How can I help you?")
    elif intent == "goodbye":
        print("Bot: Have a nice day!")
    elif intent == "time":
        print("Bot: Current time is",
              datetime.datetime.now().strftime("%H:%M:%S"))
    else:
        print("Bot: Sorry, I don't understand.")
