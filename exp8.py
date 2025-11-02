# Experiment 8: Prompt Engineering for Text Summarization & Q&A

from transformers import pipeline

# Summarization
summarizer = pipeline("summarization", model="facebook/bart-large-cnn")
text = "Artificial Intelligence is transforming industries by automating tasks, improving accuracy, and enabling data-driven decisions."
prompt_sum = "Summarize the following text: " + text
summary = summarizer(prompt_sum, max_length=30, min_length=5, do_sample=False)
print("Summary:", summary[0]['summary_text'])

# Question Answering
qa = pipeline("question-answering", model="distilbert-base-uncased-distilled-squad")
context = "The Eiffel Tower is located in Paris and was completed in 1889."
question = "Where is the Eiffel Tower located?"
answer = qa(question=question, context=context)
print("Answer:", answer['answer'])
